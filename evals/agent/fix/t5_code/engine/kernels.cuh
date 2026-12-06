// Quartz stage-1 kernels for Qwen4-35B-A3B. Activations are fp32; weights stay in their GGUF formats
// and are decoded on the fly (quants.cuh, bit-exact against gguf-py). "B" = tokens processed together,
// activation layout [B][n] row-major. Correctness first: every kernel here is the plain version.
#pragma once
#include "quants.cuh"
#include "device.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// ---------------- model constants ----------------
constexpr int D = 2048;              // hidden
constexpr int HC = 4;                // hyper-connection streams
constexpr int HCD = HC * D;          // 8192, the wide residual
constexpr int HC_LR = 256;           // mixer bottleneck
constexpr int NL = 40;               // trunk layers (+1 MTP block, index 40)
constexpr int VOCAB = 248320;
constexpr float EPS = 1e-6f;
// Gated DeltaNet
constexpr int LIN_KH = 16, LIN_VH = 32, LIN_DK = 128, LIN_DV = 128;
constexpr int LIN_QK = LIN_KH * LIN_DK;          // 2048
constexpr int LIN_V = LIN_VH * LIN_DV;           // 4096
constexpr int LIN_CONV = 2 * LIN_QK + LIN_V;     // 8192
constexpr int CONV_K = 4;
// full attention (QSA)
constexpr int AH = 16, AKV = 2, AHD = 256, ROT = 64;
constexpr float ROPE_BASE = 1e7f;
constexpr int IDX_H = 4, IDX_D = 128, IDX_TOPK = 2048, KPOOL = 4;
// MoE
constexpr int NE = 256, NE_USED = 8, FF = 512, FF_SH = 512;
// PLE
constexpr int PLE_HEADS = 16, PLE_HD = 128, PLE_DIM = PLE_HEADS * PLE_HD;  // 2048
constexpr int PLE_K = 4, PLE_DIL = 3, PLE_HIST = (PLE_K - 1) * PLE_DIL;    // 9

// Images (M-RoPE / IMROPE). A KV row is a cell index; its rotary position comes from the span table:
// image token o of a span sits at (t, h, w) = (pos0, pos0 + o / nx, pos0 + o % nx), text after the
// span continues at row + dend. Rotary pair i uses component i % 3 (sections 11/11/10). With no spans
// every component is the row itself (plain RoPE, bit for bit). Image rows carry token ids
// IMG_BASE + slot: their embedding is row `slot` of g_img (mapped host memory, D floats per row), and
// the PLE n-gram hash sees IMG_TOKEN.
constexpr int MAX_SPANS = 64, IMG_BASE = 1 << 24, IMG_TOKEN = 248056;
struct ImgSpan { int row0, n, nx, pos0, dend; };
__device__ ImgSpan g_spans[MAX_SPANS];
__device__ int g_nspans;
__device__ const float *g_img;
__device__ __forceinline__ int rope_pos(int row, int comp) {
    const int ns = g_nspans;
    int dl = 0;
    for (int i = 0; i < ns; i++) {
        const ImgSpan s = g_spans[i];
        if (row < s.row0) break;
        const int o = row - s.row0;
        if (o < s.n) return comp == 0 ? s.pos0 : s.pos0 + (comp == 1 ? o / s.nx : o % s.nx);
        dl = s.dend;
    }
    return row + dl;
}
__device__ __forceinline__ int hist_tok(int t) { return t >= IMG_BASE ? IMG_TOKEN : t; }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ float block_sum(float v, float *sh) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nw = blockDim.x / 32;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    v = lane < nw ? sh[lane] : 0.f;
    v = warp_sum(v);
    __syncthreads();
    return v;
}
__device__ __forceinline__ float block_max(float v, float *sh) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nw = blockDim.x / 32;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    v = lane < nw ? sh[lane] : 0.f;
    v = warp_max(v);
    __syncthreads();
    return v;
}
// 8 consecutive values of a K or V cache row as f16. f16 cache (sc == nullptr): row at element offset off.
// int8 cache (--kv8): 256 int8 per (cell, head) row at byte offset off, times the row's scale sc[si].
__device__ __forceinline__ uint4 kv_load8(const __half *base, size_t off, int c8, const float *sc, size_t si) {
    if (!sc) return ((const uint4 *)(base + off))[c8];
    const uint2 raw = ((const uint2 *)((const int8_t *)base + off))[c8];
    const float s = sc[si];
    const int8_t *b = (const int8_t *)&raw;
    uint4 o; __half2 *h = (__half2 *)&o;
#pragma unroll
    for (int i = 0; i < 4; i++) h[i] = __floats2half2_rn(b[2 * i] * s, b[2 * i + 1] * s);
    return o;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float softplusf_(float x) { return x > 20.f ? x : log1pf(expf(x)); }

// F32 weights (converted from F32/F16/BF16 at load) use the pseudo-type T_F32 with 32-float "blocks".
template <int T> struct QT { static constexpr int BYTES = Q<T>::BYTES, SUBS = Q<T>::SUBS; };
template <> struct QT<T_F32> { static constexpr int BYTES = 128, SUBS = 1; };
template <int T> __device__ __forceinline__ void dec32(const uint8_t *b, int s, float *o) {
    if constexpr (T == T_F32) {
#pragma unroll
        for (int i = 0; i < 8; i++) { const float4 v = ((const float4 *)b)[i]; o[4*i] = v.x; o[4*i+1] = v.y; o[4*i+2] = v.z; o[4*i+3] = v.w; }
    } else decode32<T>(b, s, o);
}
#define FOR_EACH_WTYPE(F) F(T_Q4_K) F(T_Q5_K) F(T_Q6_K) F(T_Q8_0) F(T_IQ4_XS) F(T_F32)

// ---------------- matvec ----------------
// y[b][r] = sum_c W[r][c] x[b][c] (+ y if acc), scaled by `scale`. One warp per row; lanes stride over
// the row's 32-wide sub-blocks; x is read from global (L1/L2 resident: it is at most 8 KB per token).
constexpr int MVW = 8;
template <int T, int BM>
__global__ void __launch_bounds__(MVW * 32)
mv_kernel(const uint8_t *__restrict__ W, size_t row_bytes, int rows, int cols, const float *__restrict__ x,
          int ldx, float *__restrict__ y, int ldy, int nb, float scale, int acc) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = blockIdx.x * MVW + warp;
    if (r >= rows) return;
    constexpr int SUBS = QT<T>::SUBS, BYTES = QT<T>::BYTES;
    const uint8_t *wr = W + (size_t)r * row_bytes;
    float a[BM];
#pragma unroll
    for (int b = 0; b < BM; b++) a[b] = 0.f;
    const int nsub = cols / 32;
    for (int j = lane; j < nsub; j += 32) {
        float w[32];
        dec32<T>(wr + (size_t)(j / SUBS) * BYTES, j % SUBS, w);
#pragma unroll
        for (int b = 0; b < BM; b++) {
            if (b >= nb) break;
            const float4 *xv = (const float4 *)(x + (size_t)b * ldx + j * 32);
            float s = 0.f;
#pragma unroll
            for (int q = 0; q < 8; q++) { const float4 v = xv[q]; s += w[4*q] * v.x + w[4*q+1] * v.y + w[4*q+2] * v.z + w[4*q+3] * v.w; }
            a[b] += s;
        }
    }
#pragma unroll
    for (int b = 0; b < BM; b++) {
        if (b >= nb) break;
        const float s = warp_sum(a[b]) * scale;
        if (lane == 0) { float *d = y + (size_t)b * ldy + r; *d = acc ? *d + s : s; }
    }
}

struct Wt {                 // a weight matrix on one device: `rows` outputs x `cols` inputs
    const uint8_t *p = nullptr; int type = -1; int rows = 0, cols = 0; size_t row_bytes = 0;
    size_t mat_bytes() const { return row_bytes * rows; }
};

// y = W x for nb tokens (nb <= 8). ldx/ldy default to cols/rows.
inline void matvec(const Wt &w, const float *x, float *y, int nb, cudaStream_t st, float scale = 1.f, int acc = 0,
                   int ldx = -1, int ldy = -1, size_t mat_off = 0) {
    if (ldx < 0) ldx = w.cols;
    if (ldy < 0) ldy = w.rows;
    const dim3 grid((w.rows + MVW - 1) / MVW);
    const uint8_t *p = w.p + mat_off;
#define MV_CASE(T) case T: \
        if (nb == 1) mv_kernel<T, 1><<<grid, MVW * 32, 0, st>>>(p, w.row_bytes, w.rows, w.cols, x, ldx, y, ldy, nb, scale, acc); \
        else mv_kernel<T, 8><<<grid, MVW * 32, 0, st>>>(p, w.row_bytes, w.rows, w.cols, x, ldx, y, ldy, nb, scale, acc); \
        break;
    switch (w.type) { FOR_EACH_WTYPE(MV_CASE) default: fprintf(stderr, "matvec: type %d\n", w.type); exit(1); }
#undef MV_CASE
    CK(cudaGetLastError());
}

// ---------------- MoE ----------------
// Router: softmax over 256 logits, top-8, renormalized. One block (256 threads) per token.
__global__ void router_topk_kernel(const float *logits, int *ids, float *wts) {
    __shared__ float p[NE];
    __shared__ float sh[32];
    const int b = blockIdx.x, t = threadIdx.x;
    const float l = logits[(size_t)b * NE + t];
    __shared__ float mx_s;
    float m = warp_max(l);
    if (t % 32 == 0) sh[t / 32] = m;
    __syncthreads();
    if (t == 0) { float mm = sh[0]; for (int i = 1; i < NE / 32; i++) mm = fmaxf(mm, sh[i]); mx_s = mm; }
    __syncthreads();
    const float e = expf(l - mx_s);
    p[t] = e;
    __syncthreads();
    if (t == 0) {   // 256 x 8 scan; tiny
        float sel[NE_USED]; int id[NE_USED]; float tot = 0.f;
        for (int k = 0; k < NE_USED; k++) {
            int bi = -1; float bv = -1.f;
            for (int i = 0; i < NE; i++) if (p[i] > bv) { bv = p[i]; bi = i; }
            sel[k] = bv; id[k] = bi; p[bi] = -2.f; tot += bv;
        }
        for (int k = 0; k < NE_USED; k++) { ids[b * NE_USED + k] = id[k]; wts[b * NE_USED + k] = sel[k] / tot; }
    }
}

// h[b][e][r] = silu(Wg[id] x_b)[r] * (Wu[id] x_b)[r]   (r < 512). Grid (512/MVW, nb*8).
template <int TG, int TU>
__global__ void __launch_bounds__(MVW * 32)
moe_gateup_kernel(const uint8_t *Wg, const uint8_t *Wu, size_t rbg, size_t rbu, const float *x, const int *ids, float *h) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = blockIdx.x * MVW + warp, slot = blockIdx.y, b = slot / NE_USED;
    const int e = ids[slot];
    const uint8_t *wg = Wg + ((size_t)e * FF + r) * rbg, *wu = Wu + ((size_t)e * FF + r) * rbu;
    const float *xb = x + (size_t)b * D;
    float g = 0.f, u = 0.f;
    for (int j = lane; j < D / 32; j += 32) {
        float w[32];
        const float4 *xv = (const float4 *)(xb + j * 32);
        dec32<TG>(wg + (size_t)(j / QT<TG>::SUBS) * QT<TG>::BYTES, j % QT<TG>::SUBS, w);
#pragma unroll
        for (int q = 0; q < 8; q++) { const float4 v = xv[q]; g += w[4*q] * v.x + w[4*q+1] * v.y + w[4*q+2] * v.z + w[4*q+3] * v.w; }
        dec32<TU>(wu + (size_t)(j / QT<TU>::SUBS) * QT<TU>::BYTES, j % QT<TU>::SUBS, w);
#pragma unroll
        for (int q = 0; q < 8; q++) { const float4 v = xv[q]; u += w[4*q] * v.x + w[4*q+1] * v.y + w[4*q+2] * v.z + w[4*q+3] * v.w; }
    }
    g = warp_sum(g); u = warp_sum(u);
    if (lane == 0) h[(size_t)slot * FF + r] = siluf_(g) * u;
}
// y[b][r] (+)= sum_e wt[b][e] * (Wd[id_e] h[b][e])[r]. Grid (2048/MVW, nb).
template <int TD>
__global__ void __launch_bounds__(MVW * 32)
moe_down_kernel(const uint8_t *Wd, size_t rbd, const float *h, const int *ids, const float *wts, float *y, int acc) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = blockIdx.x * MVW + warp, b = blockIdx.y;
    float tot = 0.f;
    for (int k = 0; k < NE_USED; k++) {
        const int slot = b * NE_USED + k, e = ids[slot];
        const uint8_t *wd = Wd + ((size_t)e * D + r) * rbd;
        const float *hv = h + (size_t)slot * FF;
        float s = 0.f;
        for (int j = lane; j < FF / 32; j += 32) {
            float w[32];
            dec32<TD>(wd + (size_t)(j / QT<TD>::SUBS) * QT<TD>::BYTES, j % QT<TD>::SUBS, w);
            const float4 *xv = (const float4 *)(hv + j * 32);
#pragma unroll
            for (int q = 0; q < 8; q++) { const float4 v = xv[q]; s += w[4*q] * v.x + w[4*q+1] * v.y + w[4*q+2] * v.z + w[4*q+3] * v.w; }
        }
        tot += wts[slot] * warp_sum(s);
    }
    if (lane == 0) { float *d = y + (size_t)b * D + r; *d = acc ? *d + tot : tot; }
}

// shared expert activation: g[b][r] = sigmoid(gs[b]) * silu(g[b][r]) * u[b][r]
__global__ void shexp_act_kernel(float *g, const float *u, const float *gs, int nb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb * FF_SH) return;
    g[i] = sigmoidf_(gs[i / FF_SH]) * siluf_(g[i]) * u[i];
}

// ---------------- elementwise / norms ----------------
// out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i % wn]; one block per row of n (rows = grid).
__global__ void rmsnorm_kernel(const float *x, const float *w, float *out, int n, int wn, float eps) {
    __shared__ float sh[32];
    const float *xr = x + (size_t)blockIdx.x * n;
    float *orow = out + (size_t)blockIdx.x * n;
    const float *wr = w ? w + (size_t)(blockIdx.x % (wn / n)) * n : nullptr;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) orow[i] = xr[i] * r * (wr ? wr[i] : 1.f);
}
__global__ void silu_kernel(float *x, int n, int ld, int nb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * nb) return;
    const int b = i / n, c = i % n;
    x[(size_t)b * ld + c] = siluf_(x[(size_t)b * ld + c]);
}

// ---------------- hyper-connections ----------------
// mixed[b][i] = mean_s xn[b][s][i] * sigmoid(gate[b][s*D+i])
__global__ void hc_mix_kernel(const float *xn, const float *gate, float *mixed, int nb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb * D) return;
    const int b = i / D, c = i % D;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < HC; k++) s += xn[(size_t)b * HCD + k * D + c] * sigmoidf_(gate[(size_t)b * HCD + k * D + c]);
    mixed[i] = s * (1.f / HC);
}
// res[b][s][i] += out[b][i] * 2*sigmoid(inj[b][s]); inj has stride ld (the 260-wide down|inject row)
__global__ void hc_combine_kernel(float *res, const float *out, const float *inj, int ld, int nb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb * HCD) return;
    const int b = i / HCD, s = (i % HCD) / D, c = i % D;
    res[i] += out[(size_t)b * D + c] * 2.f * sigmoidf_(inj[(size_t)b * ld + s]);
}
__global__ void hc_init_kernel(const float *emb, float *res, int nb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb * HCD) return;
    res[i] = emb[(size_t)(i / HCD) * D + i % D];
}

// ---------------- embedding ----------------
template <int T>
__global__ void embed_kernel(const uint8_t *W, size_t row_bytes, const int *tok, float *out) {
    const int b = blockIdx.x, j = threadIdx.x;  // 64 threads x 32 values
    float w[32];
    dec32<T>(W + (size_t)tok[b] * row_bytes + (size_t)(j / QT<T>::SUBS) * QT<T>::BYTES, j % QT<T>::SUBS, w);
#pragma unroll
    for (int i = 0; i < 32; i++) out[(size_t)b * D + j * 32 + i] = w[i];
}

// ---------------- Gated DeltaNet ----------------
// causal depthwise conv (kernel 4) + SiLU over the 8192 qkv channels of the 12288-wide qkvz rows.
__global__ void conv_silu_kernel(const float *qkvz, int ld, const float *w, float *state, float *out, int nb) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= LIN_CONV) return;
    float s0 = state[c], s1 = state[LIN_CONV + c], s2 = state[2 * LIN_CONV + c];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int b = 0; b < nb; b++) {
        const float x = qkvz[(size_t)b * ld + c];
        out[(size_t)b * LIN_CONV + c] = siluf_(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
        s0 = s1; s1 = s2; s2 = x;
    }
    state[c] = s0; state[LIN_CONV + c] = s1; state[2 * LIN_CONV + c] = s2;
}
// The gated delta rule (see qwen38 engine for the derivation). Grid (32 heads, 32 col groups), block (32, 4).
// ba rows: [beta 32 | alpha 32]. State stored st[h][col][row].
__global__ void __launch_bounds__(128)
deltanet_kernel(const float *conv_out, const float *ba, const float *dt_bias, const float *A, float *state, float *out, int nb) {
    const int h = blockIdx.x, kh = h % LIN_KH, lane = threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;
    float *st = state + ((size_t)h * LIN_DV + col) * LIN_DK;
    float S[4];
#pragma unroll
    for (int r = 0; r < 4; r++) S[r] = st[r * 32 + lane];
    const float dtb = dt_bias[h], Ah = A[h];
    for (int b = 0; b < nb; b++) {
        const float *x = conv_out + (size_t)b * LIN_CONV;
        float q[4], k[4];
#pragma unroll
        for (int r = 0; r < 4; r++) { q[r] = x[kh * LIN_DK + r * 32 + lane]; k[r] = x[LIN_QK + kh * LIN_DK + r * 32 + lane]; }
        const float v = x[2 * LIN_QK + h * LIN_DV + col];
        const float be = ba[b * 64 + h], al = ba[b * 64 + 32 + h];
        const float qn = rsqrtf(warp_sum(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]) + EPS);  // ggml: x/sqrt(sum+eps)
        const float kn = rsqrtf(warp_sum(k[0]*k[0] + k[1]*k[1] + k[2]*k[2] + k[3]*k[3]) + EPS);
        const float decay = expf(softplusf_(al + dtb) * Ah);
        const float bt = sigmoidf_(be);
        float kv = 0.f;
#pragma unroll
        for (int r = 0; r < 4; r++) kv += S[r] * k[r] * kn;
        kv = warp_sum(kv);
        const float delta = (v - decay * kv) * bt;
        float o = 0.f;
#pragma unroll
        for (int r = 0; r < 4; r++) { S[r] = decay * S[r] + k[r] * kn * delta; o += S[r] * q[r] * qn; }
        o = warp_sum(o);
        if (lane == 0) out[(size_t)b * LIN_V + h * LIN_DV + col] = o * rsqrtf((float)LIN_DK);
    }
#pragma unroll
    for (int r = 0; r < 4; r++) st[r * 32 + lane] = S[r];
}
// y = rmsnorm(o_head) * w * sigmoid(z). Grid nb*32, 128 threads. z sits at column 8192 of the qkvz row.
__global__ void gated_norm_kernel(const float *o, const float *qkvz, int ldz, const float *w, float *y) {
    __shared__ float sh[32];
    const int b = blockIdx.x / LIN_VH, hh = blockIdx.x % LIN_VH, d = threadIdx.x;
    const size_t base = (size_t)blockIdx.x * LIN_DV;
    const float x = o[base + d];
    const float ss = block_sum(x * x, sh);
    const float z = qkvz[(size_t)b * ldz + LIN_CONV + hh * LIN_DV + d];
    y[base + d] = x * rsqrtf(ss / LIN_DV + EPS) * w[d] * sigmoidf_(z);
}

// ---------------- full attention ----------------
// From q_full [b][16][512] (q | gate per head) and k,v [b][512]: q,k RMS-normed per head, NeoX RoPE on the
// first 64 dims, K/V appended to the f16 cache at row pos+b. q written to qbuf [b][16][256].
__global__ void attn_prep_kernel(const float *qfull, const float *kv_k, const float *kv_v, const float *qn_w,
                                 const float *kn_w, const int *pos, float *qbuf, __half *Kc, __half *Vc, int nb,
                                 float *Ks = nullptr, float *Vs = nullptr) {
    __shared__ float sh[32];
    __shared__ float row[AHD];
    const int b = blockIdx.x / (AH + AKV), hh = blockIdx.x % (AH + AKV), d = threadIdx.x;  // 256 threads
    const bool isq = hh < AH;
    const float x = isq ? qfull[(size_t)b * AH * 2 * AHD + hh * 2 * AHD + d] : kv_k[(size_t)b * AKV * AHD + (hh - AH) * AHD + d];
    const float ss = block_sum(x * x, sh);
    float v = x * rsqrtf(ss / AHD + EPS) * (isq ? qn_w[d] : kn_w[d]);
    row[d] = v;
    __syncthreads();
    const int p = pos[b];
    if (d < ROT) {
        const int i = d % (ROT / 2);
        const float theta = (float)rope_pos(p, i % 3) * powf(ROPE_BASE, -2.f * i / ROT);
        float sn, cs; sincosf(theta, &sn, &cs);
        const float a = row[i], c = row[i + ROT / 2];
        v = d < ROT / 2 ? a * cs - c * sn : c * cs + a * sn;
    }
    if (isq) qbuf[((size_t)b * AH + hh) * AHD + d] = v;
    else {
        const int kh = hh - AH;
        const size_t o = ((size_t)p * AKV + kh) * AHD + d;
        const float vv = kv_v[(size_t)b * AKV * AHD + kh * AHD + d];
        if (Ks) {   // int8 row + scale (absmax / 127)
            const float ak = block_max(fabsf(v), sh), av = block_max(fabsf(vv), sh);
            const float sk = ak > 0.f ? ak / 127.f : 1.f, sv = av > 0.f ? av / 127.f : 1.f;
            ((int8_t *)Kc)[o] = (int8_t)__float2int_rn(v / sk); ((int8_t *)Vc)[o] = (int8_t)__float2int_rn(vv / sv);
            if (d == 0) { Ks[(size_t)p * AKV + kh] = sk; Vs[(size_t)p * AKV + kh] = sv; }
        } else { Kc[o] = __float2half(v); Vc[o] = __float2half(vv); }
    }
}
// Dense causal attention for query b over cache rows [0, pos_b]. One block (256 threads = head dims) per (b, head).
// Plain two-pass softmax with scores staged in global scratch (stage 1; replaced by a split-K kernel later).
__global__ void attn_dense_kernel(const float *q, const __half *Kc, const __half *Vc, const int *pos, const float *qfull,
                                  float *scores, int max_ctx, float *out) {
    __shared__ float sh[32];
    __shared__ float qs[AHD];
    const int b = blockIdx.x / AH, h = blockIdx.x % AH, kh = h / (AH / AKV), d = threadIdx.x;
    qs[d] = q[((size_t)b * AH + h) * AHD + d];
    __syncthreads();
    const int n = pos[b] + 1;
    float *sc = scores + (size_t)blockIdx.x * max_ctx;
    const int lane = d % 32, warp = d / 32;
    float mx = -INFINITY;
    for (int t = warp; t < n; t += 8) {   // one warp per cached row
        const __half *kr = Kc + ((size_t)t * AKV + kh) * AHD;
        float s = 0.f;
        for (int e = lane; e < AHD; e += 32) s += qs[e] * __half2float(kr[e]);
        s = warp_sum(s) * rsqrtf((float)AHD);
        if (lane == 0) sc[t] = s;
        mx = fmaxf(mx, s);
    }
    __syncthreads();
    __shared__ float red[8];
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; i++) mx = fmaxf(mx, red[i]);
    float sum = 0.f;
    for (int t = d; t < n; t += AHD) { const float e = expf(sc[t] - mx); sc[t] = e; sum += e; }
    __syncthreads();
    sum = block_sum(sum, sh);
    float o = 0.f;
    for (int t = 0; t < n; t++) o += sc[t] * __half2float(Vc[((size_t)t * AKV + kh) * AHD + d]);
    const float g = qfull[(size_t)b * AH * 2 * AHD + h * 2 * AHD + AHD + d];
    out[((size_t)b * AH + h) * AHD + d] = o / sum * sigmoidf_(g);
}

// ---------------- PLE ----------------
// s[b][k] = <keyn[b][k], queryn[b][k]> / sqrt(D); gate = sigmoid(sign(s) sqrt(max(|s|,1e-6)));
// gated[b][k][i] = value[b][i] * gate. One block per (b, k), 256 threads.
__global__ void ple_gate_kernel(const float *keyn, const float *queryn, const float *value, float *gated) {
    __shared__ float sh[32];
    const int b = blockIdx.x / HC, k = blockIdx.x % HC;
    const float *kr = keyn + (size_t)b * HCD + k * D, *qr = queryn + (size_t)b * HCD + k * D;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += kr[i] * qr[i];
    s = block_sum(s, sh) * rsqrtf((float)D);
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float g = sigmoidf_(s > 0.f ? mag : (s < 0.f ? -mag : 0.f));
    for (int i = threadIdx.x; i < D; i += blockDim.x) gated[(size_t)b * HCD + k * D + i] = value[(size_t)b * D + i] * g;
}
// Dilated depthwise causal conv (taps t-9, t-6, t-3, t) + SiLU, then hidden += gated + conv.
// hist holds the last 9 normalized inputs per channel, oldest first: [9][8192].
__global__ void ple_conv_kernel(const float *xnorm, const float *w, float *hist, const float *gated, float *res, int nb) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HCD) return;
    float hbuf[PLE_HIST];
#pragma unroll
    for (int i = 0; i < PLE_HIST; i++) hbuf[i] = hist[(size_t)i * HCD + c];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int b = 0; b < nb; b++) {
        const float x = xnorm[(size_t)b * HCD + c];
        const float y = w0 * hbuf[0] + w1 * hbuf[3] + w2 * hbuf[6] + w3 * x;
#pragma unroll
        for (int i = 0; i < PLE_HIST - 1; i++) hbuf[i] = hbuf[i + 1];
        hbuf[PLE_HIST - 1] = x;
        res[(size_t)b * HCD + c] += gated[(size_t)b * HCD + c] + siluf_(y);
    }
#pragma unroll
    for (int i = 0; i < PLE_HIST; i++) hist[(size_t)i * HCD + c] = hbuf[i];
}

// ---------------- output ----------------
__global__ void argmax_kernel(const float *x, int n, int *out) {
    __shared__ float bv[1024]; __shared__ int bi[1024];
    float v = -INFINITY; int id = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (x[i] > v) { v = x[i]; id = i; }
    bv[threadIdx.x] = v; bi[threadIdx.x] = id;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && (bv[threadIdx.x + s] > bv[threadIdx.x] || (bv[threadIdx.x + s] == bv[threadIdx.x] && bi[threadIdx.x + s] < bi[threadIdx.x]))) {
            bv[threadIdx.x] = bv[threadIdx.x + s]; bi[threadIdx.x] = bi[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = bi[0];
}
