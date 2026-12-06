// Quartz prefill path: large token chunks (up to PB tokens) through tensor-core GEMMs.
// Weights are decoded to fp16 tile by tile (128 rows x 64 columns per step) and multiplied with fp16
// activations (int8 records or fp32 rows converted on load) with WMMA, fp32 accumulation.
// MoE: tokens routed on the GPU, (token, slot) pairs sorted by expert (counting sort), one GEMM tile
// per 64 pairs of an expert; per-slot outputs summed in fixed order (deterministic).
#pragma once
#include "fast.cuh"
#include <mma.h>

constexpr int T_F16W = 1002;   // f16 weight matrix (router, PLE, indexer)
constexpr int GBM = 128, GBN = 64, GBK = 64, GLD = GBK + 8, GCLD = GBM + 4;
constexpr int GSMEM_AB = (GBM + GBN) * GLD * 2, GSMEM_C = GBN * GCLD * 4;
constexpr int GSMEM = GSMEM_AB > GSMEM_C ? GSMEM_AB : GSMEM_C;

struct GemmArgs {
    const uint8_t *W; size_t rb, ebytes; int rows, cols;
    const void *x; int ldx;                 // XRec* (ldx in records) or float* (ldx in floats)
    float *y; int ldy; float scale;
    int n;                                  // rows of x (dense mode)
    const int4 *tiles;                      // expert mode: {expert, start, count, -}; null = dense
    const int *gather, *scatter;            // sorted index -> x row / y row (null = identity)
};

// 32 consecutive weights of a row (sub-block `sub`) as fp16
template <int TW>
__device__ __forceinline__ void wtile(const uint8_t *row, int sub, __half *dst) {
    if constexpr (TW == T_F16W) {
        const uint4 *s = (const uint4 *)(row + (size_t)sub * 64);
        uint4 *d = (uint4 *)dst;
#pragma unroll
        for (int i = 0; i < 4; i++) d[i] = s[i];
    } else {
        I32 w;
        decode32i<TW>(row + (size_t)(sub / Q<TW>::SUBS) * Q<TW>::BYTES, sub % Q<TW>::SUBS, w);
        const int8_t *q = (const int8_t *)w.q;
        __half2 *d2 = (__half2 *)dst;
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
            float a = w.d[i >> 4] * q[i], b = w.d[(i + 1) >> 4] * q[i + 1];
            if constexpr (HAS_OFFSET<TW>) { a += w.c[i >> 3]; b += w.c[(i + 1) >> 3]; }
            d2[i / 2] = __floats2half2_rn(a, b);
        }
    }
}

// weight sub-block (decoded, still in registers) -> 32 fp16 in shared memory
template <int TW> struct WReg { I32 w; uint4 h[4]; };
template <int TW>
__device__ __forceinline__ void wfetch(const uint8_t *row, int sub, WReg<TW> &r) {
    if constexpr (TW == T_F16W) {
        const uint4 *s = (const uint4 *)(row + (size_t)sub * 64);
#pragma unroll
        for (int i = 0; i < 4; i++) r.h[i] = s[i];
    } else decode32i<TW>(row + (size_t)(sub / Q<TW>::SUBS) * Q<TW>::BYTES, sub % Q<TW>::SUBS, r.w);
}
template <int TW>
__device__ __forceinline__ void wstore(const WReg<TW> &r, __half *dst) {
    if constexpr (TW == T_F16W) {
        uint4 *d = (uint4 *)dst;
#pragma unroll
        for (int i = 0; i < 4; i++) d[i] = r.h[i];
    } else {
        const int8_t *q = (const int8_t *)r.w.q;
        __half2 *d2 = (__half2 *)dst;
#pragma unroll
        for (int i = 0; i < 32; i += 2) {
            float x0 = r.w.d[i >> 4] * q[i], x1 = r.w.d[(i + 1) >> 4] * q[i + 1];
            if constexpr (HAS_OFFSET<TW>) { x0 += r.w.c[i >> 3]; x1 += r.w.c[(i + 1) >> 3]; }
            d2[i / 2] = __floats2half2_rn(x0, x1);
        }
    }
}

// Y[s][r] = scale * W[r] . X[s]. Block: 128 weight rows x BN tokens, k-steps of 64. 8 warps as 4 (rows) x
// 2 (tokens), each 32 x BN/2. The next k-step's weights and activations are fetched into registers while
// the tensor cores work on the current one (software pipelining, one shared buffer).
template <int TW, int XF, int BN>
__global__ void __launch_bounds__(256) gemm_kernel(GemmArgs a) {
    using namespace nvcuda;
    constexpr int NJ = BN / 32;                       // 16-wide fragments per warp along tokens
    constexpr int SAB = (GBM + BN) * GLD * 2, SC = 64 * GCLD * 4;
    __shared__ __align__(128) unsigned char smem[SAB > SC ? SAB : SC];
    __half *As = (__half *)smem, *Bs = As + GBM * GLD;
    float *Cs = (float *)smem;
    int e = 0, s0, cnt;
    if (a.tiles) { const int4 t = a.tiles[blockIdx.y]; if (t.z <= 0) return; e = t.x; s0 = t.y; cnt = t.z; }
    else { s0 = blockIdx.y * BN; cnt = min(BN, a.n - s0); }
    const int r0 = blockIdx.x * GBM, tid = threadIdx.x, warp = tid / 32, wm = warp % 4, wn = warp / 4;
    const uint8_t *W = a.W + (size_t)e * a.ebytes;
    const int wr = tid >> 1, wsub = tid & 1;
    const uint8_t *wrow = r0 + wr < a.rows ? W + (size_t)(r0 + wr) * a.rb : nullptr;
    // activation assignment: XRec: BN tokens x 2 records (BN*2 threads); float: BN tokens x 64 values
    constexpr int XPT = XF ? (BN * 64) / 256 : 32;   // values per thread
    constexpr int TPT = XF ? 64 / XPT : 2;           // threads per token
    const int xt = tid / TPT, xp = tid % TPT;
    const bool xact = XF ? true : tid < BN * 2;
    int xrow = -1;
    if (xact && xt < cnt) { const int s = s0 + xt; xrow = a.gather ? a.gather[s] : s; }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][NJ];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) wmma::fill_fragment(acc[i][j], 0.f);
    const int nk = a.cols / GBK;
    WReg<TW> wreg;
    XRec xr;
    float4 xf[XF ? XPT / 4 : 1];
    auto fetch = [&](int kb) {
        if (wrow) wfetch<TW>(wrow, kb * 2 + wsub, wreg);
        if (xrow >= 0) {
            if constexpr (!XF) xr = ((const XRec *)a.x)[(size_t)xrow * a.ldx + kb * 2 + xp];
            else {
                const float4 *src = (const float4 *)((const float *)a.x + (size_t)xrow * a.ldx + kb * GBK + xp * XPT);
#pragma unroll
                for (int i = 0; i < XPT / 4; i++) xf[i] = src[i];
            }
        }
    };
    auto stash = [&]() {
        __half *ad = As + wr * GLD + wsub * 32;
        if (wrow) wstore<TW>(wreg, ad);
        else { const uint4 z = {0, 0, 0, 0}; uint4 *d = (uint4 *)ad; d[0] = d[1] = d[2] = d[3] = z; }
        if (xact) {
            if constexpr (!XF) {
                __half2 *bd = (__half2 *)(Bs + xt * GLD + xp * 32);
                if (xrow >= 0) {
                    const int8_t *q = (const int8_t *)xr.q;
#pragma unroll
                    for (int i = 0; i < 16; i++) bd[i] = __floats2half2_rn(xr.d * q[2 * i], xr.d * q[2 * i + 1]);
                } else {
#pragma unroll
                    for (int i = 0; i < 16; i++) bd[i] = __floats2half2_rn(0.f, 0.f);
                }
            } else {
                __half2 *bd = (__half2 *)(Bs + xt * GLD + xp * XPT);
#pragma unroll
                for (int i = 0; i < XPT / 4; i++) {
                    const float4 v = xrow >= 0 ? xf[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                    bd[2 * i] = __floats2half2_rn(v.x, v.y); bd[2 * i + 1] = __floats2half2_rn(v.z, v.w);
                }
            }
        }
    };
    fetch(0);
    stash();
    __syncthreads();
    for (int kb = 0; kb < nk; kb++) {
        if (kb + 1 < nk) fetch(kb + 1);
#pragma unroll
        for (int kk = 0; kk < GBK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
#pragma unroll
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(fa[i], As + (wm * 32 + i * 16) * GLD + kk, GLD);
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                wmma::load_matrix_sync(fb, Bs + (wn * (BN / 2) + j * 16) * GLD + kk, GLD);
#pragma unroll
                for (int i = 0; i < 2; i++) wmma::mma_sync(acc[i][j], fa[i], fb, acc[i][j]);
            }
        }
        __syncthreads();
        if (kb + 1 < nk) { stash(); __syncthreads(); }
    }
    // epilogue in passes of 64 tokens (the staging buffer holds 64 x 128)
#pragma unroll
    for (int pass = 0; pass < BN / 64; pass++) {
        // tokens [pass*64, pass*64+64): warps whose token range lies there store their fragments
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            const int tok0 = wn * (BN / 2) + j * 16;
            if (tok0 / 64 != pass) continue;
#pragma unroll
            for (int i = 0; i < 2; i++)
                wmma::store_matrix_sync(Cs + (tok0 - pass * 64) * GCLD + wm * 32 + i * 16, acc[i][j], GCLD, wmma::mem_col_major);
        }
        __syncthreads();
        for (int idx = tid; idx < 64 * GBM; idx += 256) {
            const int n = pass * 64 + idx / GBM, m = idx % GBM;
            if (n >= cnt || r0 + m >= a.rows) continue;
            const int s = s0 + n, dst = a.scatter ? a.scatter[s] : s;
            a.y[(size_t)dst * a.ldy + r0 + m] = a.scale * Cs[(idx / GBM) * GCLD + m];
        }
        __syncthreads();
    }
}

// ---------------- hyper-connection mixer pieces ----------------
// los[b][i] = silu(lo[b][i]) for the 256 low-rank columns
__global__ void silu_lo_kernel(const float *lo, float *los, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * HC_LR) return;
    los[i] = siluf_(lo[(size_t)(i / HC_LR) * LO_LD + i % HC_LR]);
}
// mixed[b][i] = mean_s xn[b][s][i] * sigmoid(up[b][s*D + i]), also as int8 records. Grid n, 256 threads.
__global__ void mix_kernel(const float *xn, const float *up, float *mixed, XRec *mq) {
    const int b = blockIdx.x;
    for (int i = threadIdx.x; i < D; i += 256) {
        float m = 0.f;
#pragma unroll
        for (int s = 0; s < HC; s++) m += xn[(size_t)b * HCD + s * D + i] * sigmoidf_(up[(size_t)b * HCD + s * D + i]);
        m *= 1.f / HC;
        mixed[(size_t)b * D + i] = m;
        warp_quant(m, mq + ((size_t)b * D + i) / 32);
    }
}

// ---------------- DeltaNet ----------------
// causal conv (kernel 4) + silu over n tokens in order for channels < LIN_CONV, in place; updates the state
__global__ void conv_seq_kernel(float *qkvz, int n, const float *cw, float *cst) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= LIN_CONV) return;
    const float w0 = cw[c * 4], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];
    float s0 = cst[c], s1 = cst[LIN_CONV + c], s2 = cst[2 * LIN_CONV + c];
    for (int b = 0; b < n; b++) {
        const float x = qkvz[(size_t)b * QKVZ + c];
        qkvz[(size_t)b * QKVZ + c] = siluf_(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
        s0 = s1; s1 = s2; s2 = x;
    }
    cst[c] = s0; cst[LIN_CONV + c] = s1; cst[2 * LIN_CONV + c] = s2;
}
// gdn_kernel over n tokens, 8 at a time, state kept in registers throughout
__global__ void __launch_bounds__(1024)
gdn_seq_kernel(const float *qkvz, const float *ba, const float *dt_bias, const float *A,
               float *state, const float *normw, int n, XRec *yq) {
    __shared__ float sq[8][128], sk[8][128], sv[8][128], so[8][128];
    const int h = blockIdx.x, kh = h % LIN_KH, t = threadIdx.x, warp = t / 32, lane = t % 32;
    float S[4][4];
    float *st = state + (size_t)h * LIN_DV * LIN_DK;
#pragma unroll
    for (int cc = 0; cc < 4; cc++)
#pragma unroll
        for (int r = 0; r < 4; r++) S[cc][r] = st[(warp * 4 + cc) * LIN_DK + lane + 32 * r];
    const float dtb = dt_bias[h], Ah = A[h];
    for (int b0 = 0; b0 < n; b0 += 8) {
        const int nb = min(8, n - b0);
        __syncthreads();
        if (t < 384) {
            const int part = t / 128, i = t % 128;
            const int c = part == 0 ? kh * LIN_DK + i : part == 1 ? LIN_QK + kh * LIN_DK + i : 2 * LIN_QK + h * LIN_DV + i;
            float *dst = part == 0 ? &sq[0][0] : part == 1 ? &sk[0][0] : &sv[0][0];
            for (int b = 0; b < nb; b++) dst[b * 128 + i] = qkvz[(size_t)(b0 + b) * QKVZ + c];
        }
        __syncthreads();
        if (warp < 2 * nb) {
            float *v = (warp % 2 == 0 ? &sq[0][0] : &sk[0][0]) + (warp / 2) * 128;
            float ss = 0.f;
#pragma unroll
            for (int r = 0; r < 4; r++) ss += v[lane + 32 * r] * v[lane + 32 * r];
            const float sc = rsqrtf(warp_sum(ss) + EPS);
#pragma unroll
            for (int r = 0; r < 4; r++) v[lane + 32 * r] *= sc;
        }
        __syncthreads();
        for (int b = 0; b < nb; b++) {
            const float *bab = ba + (size_t)(b0 + b) * 64;
            const float decay = expf(softplusf_(bab[32 + h] + dtb) * Ah), beta = sigmoidf_(bab[h]);
            float k[4], q[4];
#pragma unroll
            for (int r = 0; r < 4; r++) { k[r] = sk[b][lane + 32 * r]; q[r] = sq[b][lane + 32 * r]; }
#pragma unroll
            for (int cc = 0; cc < 4; cc++) {
                float kv = 0.f;
#pragma unroll
                for (int r = 0; r < 4; r++) kv += S[cc][r] * k[r];
                kv = warp_sum(kv);
                const float delta = (sv[b][warp * 4 + cc] - decay * kv) * beta;
                float o = 0.f;
#pragma unroll
                for (int r = 0; r < 4; r++) { S[cc][r] = decay * S[cc][r] + k[r] * delta; o += S[cc][r] * q[r]; }
                o = warp_sum(o);
                if (lane == 0) so[b][warp * 4 + cc] = o * rsqrtf((float)LIN_DK);
            }
        }
        __syncthreads();
        if (warp < 4 * nb) {
            const int b = warp / 4, part = warp % 4;
            float ss = 0.f;
#pragma unroll
            for (int r = 0; r < 4; r++) ss += so[b][lane + 32 * r] * so[b][lane + 32 * r];
            const float rn = rsqrtf(warp_sum(ss) / LIN_DV + EPS);
            const int d = part * 32 + lane;
            const float z = qkvz[(size_t)(b0 + b) * QKVZ + LIN_CONV + h * LIN_DV + d];
            warp_quant(so[b][d] * rn * normw[d] * sigmoidf_(z), yq + (size_t)(b0 + b) * (LIN_V / 32) + h * 4 + part);
        }
    }
#pragma unroll
    for (int cc = 0; cc < 4; cc++)
#pragma unroll
        for (int r = 0; r < 4; r++) st[(warp * 4 + cc) * LIN_DK + lane + 32 * r] = S[cc][r];
}

// Faster scan: block = (head, 32 state columns), 4 threads per column each owning k = part + 4i (32 state
// values in registers); reductions are 2 shuffles. Raw outputs (scaled by 1/sqrt(128)) go to `oraw`
// [n][LIN_V]; gdn_out_kernel then applies the per-head rmsnorm, gate and quantization.
constexpr int GS_TB = 16;   // tokens staged per pass
__global__ void __launch_bounds__(128)
gdn_scan_kernel(const float *qkvz, const float *ba, const float *dt_bias, const float *A, float *state, int n, float *oraw) {
    __shared__ float sq[GS_TB][LIN_DK], sk[GS_TB][LIN_DK], sv[GS_TB][32], sdec[GS_TB], sbeta[GS_TB];
    const int h = blockIdx.x, kh = h % LIN_KH, t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int cl = t / 4, part = t % 4, j = blockIdx.y * 32 + cl;
    float S[32];
    float *st = state + (size_t)h * LIN_DV * LIN_DK + (size_t)j * LIN_DK;
#pragma unroll
    for (int i = 0; i < 32; i++) S[i] = st[part + 4 * i];
    const float dtb = dt_bias[h], Ah = A[h];
    for (int b0 = 0; b0 < n; b0 += GS_TB) {
        const int nb = min(GS_TB, n - b0);
        __syncthreads();
        for (int i = t; i < nb * LIN_DK; i += 128) {
            const int b = i / LIN_DK, d = i % LIN_DK;
            const float *r = qkvz + (size_t)(b0 + b) * QKVZ;
            sq[b][d] = r[kh * LIN_DK + d]; sk[b][d] = r[LIN_QK + kh * LIN_DK + d];
        }
        for (int i = t; i < nb * 32; i += 128) {
            const int b = i / 32, c = i % 32;
            sv[b][c] = qkvz[(size_t)(b0 + b) * QKVZ + 2 * LIN_QK + h * LIN_DV + blockIdx.y * 32 + c];
        }
        if (t < nb) {
            const float *bab = ba + (size_t)(b0 + t) * 64;
            sdec[t] = expf(softplusf_(bab[32 + h] + dtb) * Ah); sbeta[t] = sigmoidf_(bab[h]);
        }
        __syncthreads();
        for (int b = warp; b < 2 * nb; b += 4) {   // l2-normalize q and k
            float *v = b % 2 == 0 ? sq[b / 2] : sk[b / 2];
            float ss = 0.f;
#pragma unroll
            for (int r = 0; r < 4; r++) ss += v[lane + 32 * r] * v[lane + 32 * r];
            const float sc = rsqrtf(warp_sum(ss) + EPS);
#pragma unroll
            for (int r = 0; r < 4; r++) v[lane + 32 * r] *= sc;
        }
        __syncthreads();
        for (int b = 0; b < nb; b++) {
            const float decay = sdec[b], beta = sbeta[b];
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
            for (int i = 0; i < 32; i += 4) {
                a0 += S[i] * sk[b][part + 4 * i]; a1 += S[i + 1] * sk[b][part + 4 * (i + 1)];
                a2 += S[i + 2] * sk[b][part + 4 * (i + 2)]; a3 += S[i + 3] * sk[b][part + 4 * (i + 3)];
            }
            float kv = (a0 + a1) + (a2 + a3);
            kv += __shfl_xor_sync(0xffffffff, kv, 1); kv += __shfl_xor_sync(0xffffffff, kv, 2);
            const float delta = (sv[b][cl] - decay * kv) * beta;
            float o0 = 0.f, o1 = 0.f;
#pragma unroll
            for (int i = 0; i < 32; i += 2) {
                S[i] = decay * S[i] + sk[b][part + 4 * i] * delta; o0 += S[i] * sq[b][part + 4 * i];
                S[i + 1] = decay * S[i + 1] + sk[b][part + 4 * (i + 1)] * delta; o1 += S[i + 1] * sq[b][part + 4 * (i + 1)];
            }
            float o = o0 + o1;
            o += __shfl_xor_sync(0xffffffff, o, 1); o += __shfl_xor_sync(0xffffffff, o, 2);
            if (part == 0) oraw[(size_t)(b0 + b) * LIN_V + h * LIN_DV + j] = o * rsqrtf((float)LIN_DK);
        }
    }
#pragma unroll
    for (int i = 0; i < 32; i++) st[part + 4 * i] = S[i];
}
// per (token, head): rmsnorm of the 128 outputs, * norm weight * sigmoid(z), int8 records; 128 threads
__global__ void gdn_out_kernel(const float *oraw, const float *qkvz, const float *normw, XRec *yq) {
    __shared__ float sh[32];
    const int b = blockIdx.x / LIN_VH, h = blockIdx.x % LIN_VH, d = threadIdx.x;
    const float o = oraw[(size_t)b * LIN_V + h * LIN_DV + d];
    const float rn = rsqrtf(block_sum(o * o, sh) / LIN_DV + EPS);
    const float z = qkvz[(size_t)b * QKVZ + LIN_CONV + h * LIN_DV + d];
    warp_quant(o * rn * normw[d] * sigmoidf_(z), yq + (size_t)b * (LIN_V / 32) + h * 4 + d / 32);
}

// ---------------- attention over a list of cells ----------------
// One block per (row, kv head): warp w = query head kh*8 + w. Cells: all of [0, pos] when sel_cnt is null
// or sel_cnt[row] < 0, else the sel_cnt[row] pools in sel[row] (4 cells each) plus the incomplete tail
// block ((pos+1) % 4 cells ending at pos). Online softmax; output gated and written as int8 records.
constexpr int AT_T = 32, AT_LD = AHD + 2;   // keys per tile, padded f16 row (conflict-free word reads)
__global__ void __launch_bounds__(256)
attn_sel_kernel(const float *q, const __half *Kc, const __half *Vc, const int *pos, const float *qfull,
                const int *sel_cnt, const int *sel, int sel_ld, XRec *outq) {
    __shared__ float qs[8][AHD];
    __shared__ __align__(16) __half ks[AT_T][AT_LD];
    __shared__ __align__(16) __half vs[AT_T][AHD];
    __shared__ int cells[AT_T];
    const int row = blockIdx.x / AKV, kh = blockIdx.x % AKV, t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int h = kh * (AH / AKV) + warp;
    const int p = pos[row];
    for (int i = t; i < 8 * AHD; i += 256) qs[i / AHD][i % AHD] = q[((size_t)row * AH + kh * (AH / AKV) + i / AHD) * AHD + i % AHD];
    const int ns = sel_cnt ? sel_cnt[row] : -1;
    const int ntail = (p + 1) % 4;
    const int ncell = ns < 0 ? p + 1 : ns * 4 + ntail;
    const int *sl = sel ? sel + (size_t)row * sel_ld : nullptr;
    float m = -INFINITY, l = 0.f, o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = 0.f;
    const float scale = rsqrtf((float)AHD);
    for (int c0 = 0; c0 < ncell; c0 += AT_T) {
        const int nt = min(AT_T, ncell - c0);
        __syncthreads();
        if (t < AT_T) {
            const int c = c0 + t;
            int cell = -1;
            if (c < ncell) cell = ns < 0 ? c : c < ns * 4 ? sl[c / 4] * 4 + c % 4 : p - (c - ns * 4);
            cells[t] = cell;
        }
        __syncthreads();
        // load K (padded rows, half2 stores) and V rows of the tile
        for (int i = t; i < AT_T * (AHD / 2); i += 256) {
            const int r = i / (AHD / 2), c2 = i % (AHD / 2);
            __half2 kv2 = __floats2half2_rn(0.f, 0.f), vv2 = kv2;
            if (r < nt) {
                const size_t off = ((size_t)cells[r] * AKV + kh) * AHD;
                kv2 = ((const __half2 *)(Kc + off))[c2];
                vv2 = ((const __half2 *)(Vc + off))[c2];
            }
            ((__half2 *)&ks[r][0])[c2] = kv2;
            ((__half2 *)&vs[r][0])[c2] = vv2;
        }
        __syncthreads();
        float s = -INFINITY;
        if (lane < nt) {
            float acc = 0.f;
            const __half2 *kr = (const __half2 *)&ks[lane][0];
#pragma unroll 8
            for (int d2 = 0; d2 < AHD / 2; d2++) { const float2 kk = __half22float2(kr[d2]); acc += qs[warp][2 * d2] * kk.x + qs[warp][2 * d2 + 1] * kk.y; }
            s = acc * scale;
        }
        const float mt = warp_max(s), mn = fmaxf(m, mt);
        const float corr = expf(m - mn);
        const float pk = lane < nt ? expf(s - mn) : 0.f;
        l = l * corr + warp_sum(pk);
#pragma unroll
        for (int i = 0; i < 8; i++) o[i] *= corr;
        for (int k = 0; k < nt; k++) {
            const float pw = __shfl_sync(0xffffffff, pk, k);
            const uint4 vv = *(const uint4 *)&vs[k][lane * 8];
            const __half2 *v2 = (const __half2 *)&vv;
#pragma unroll
            for (int i = 0; i < 4; i++) { const float2 f = __half22float2(v2[i]); o[2 * i] += pw * f.x; o[2 * i + 1] += pw * f.y; }
        }
        m = mn;
    }
    __syncthreads();
    const float inv = 1.f / l;
#pragma unroll
    for (int i = 0; i < 8; i++) qs[warp][lane * 8 + i] = o[i] * inv;
    __syncwarp();
    const float *gate = qfull + (size_t)row * AH * 2 * AHD + h * 2 * AHD + AHD;
#pragma unroll
    for (int g = 0; g < AHD / 32; g++) {
        const int d = g * 32 + lane;
        warp_quant(qs[warp][d] * sigmoidf_(gate[d]), outq + ((size_t)row * AH * AHD + h * AHD + g * 32) / 32);
    }
}

// Tensor-core version of attn_sel_kernel (same contract). Per tile of TC cells, with n = the 8 query heads:
// S^T[cell][head] = K Q^T (m16n8k16, fp32 accumulate; q pre-scaled by 1/sqrt(256) in f16), per-head online
// softmax in shared memory (warp w owns head w), O^T[dim][head] += V^T P^T (V fragments via ldmatrix.trans).
__device__ __forceinline__ void mma_h16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// VRAM cache of selected context blocks for context in RAM (--kv-ram). Decode re-reads mostly the same
// ~512 blocks per row every step, so each block's K/V (4 cells x 2 heads x 256, 4 KB each) is copied into a
// VRAM slot once and attention reads it there; only blocks not cached yet cross PCIe.
// slot_of[block] = slot (-1 none, -2 being added this step), pool_of[slot] = block; replacement is CLOCK
// (ref bit) and a slot used in the current step (stamp) is never taken. ctl: [0] clock hand, [1] step,
// [2] misses this step, [3] misses total, [4] lookups total.
struct KvCache { __half *K = nullptr, *V = nullptr; int *slot_of = nullptr, *pool_of = nullptr, *stamp = nullptr, *miss = nullptr, *ctl = nullptr; unsigned char *ref = nullptr; int C = 0, esz = 2; };
constexpr int KVC_POOL_H = KPOOL * AKV * AHD;   // halves of K (or V) per block
constexpr int ATC = 32, ATC_LD = AHD + 8;   // cells per tile; f16 row stride (16-byte aligned, bank-staggered)
__global__ void __launch_bounds__(256)
attn_tc_kernel(const float *q, const __half *Kc, const __half *Vc, const int *pos, const float *qfull,
               const int *sel_cnt, const int *sel, int sel_ld, XRec *outq,
               int c_lo = 0, int c_hi = 0x7fffffff, float *run_o = nullptr, float *run_ml = nullptr, int phase = 3,
               const float *Ks = nullptr, const float *Vs = nullptr) {
    // Tiled mode (context in RAM): only cells in [c_lo, c_hi) (staged; Kc/Vc offset so absolute cells index
    // them), the online-softmax state carried in run_o / run_ml across tiles. phase bit 0: first tile,
    // bit 1: last tile (normalize, gate, write). phase 3 with the full range = the plain kernel.
    constexpr int MT = ATC / 16, NPART = 8 / MT, KPW = 16 / NPART;   // S: m-tiles, k-partials, k-steps per warp
    __shared__ __align__(16) __half qh[8][ATC_LD], ql[8][ATC_LD];   // q = hi + lo (two f16 terms)
    __shared__ __align__(16) __half ks[ATC][ATC_LD];
    __shared__ __align__(16) __half vs[ATC][ATC_LD];
    __shared__ float ss[NPART][ATC][8];
    __shared__ __align__(16) __half ps[8][ATC + 8], psl[8][ATC + 8];   // p = hi + lo
    __shared__ float corr_s[8], l_s[8];
    __shared__ int cells[ATC];
    float (*os)[AHD] = (float (*)[AHD])&ks[0][0];   // output staging reuses the K tile (8 KB <= 16.9 KB)
    const int row = blockIdx.x / AKV, kh = blockIdx.x % AKV, t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int g = lane >> 2, tig = lane & 3;
    const int p = pos[row];
    const float qscale = rsqrtf((float)AHD);
    for (int i = t; i < 8 * AHD; i += 256) {
        const float qv = q[((size_t)row * AH + kh * 8 + i / AHD) * AHD + i % AHD] * qscale;
        const __half hi = __float2half(qv);
        qh[i / AHD][i % AHD] = hi; ql[i / AHD][i % AHD] = __float2half(qv - __half2float(hi));
    }
    const int ns = sel_cnt ? sel_cnt[row] : -1;
    const int ncell = ns < 0 ? p + 1 : ns * 4 + (p + 1) % 4;
    const int *sl = sel ? sel + (size_t)row * sel_ld : nullptr;
    float m = -INFINITY, l = 0.f;          // head `warp`
    float acc[2][4] = {};                  // O^T: dims (warp*2+i)*16 + g (+8), heads tig*2 (+1)
    // this tile's cells are a contiguous range [t0, t1) of the row's cell list (selected blocks ascending,
    // then the incomplete tail block, which lies in one tile: tile bounds are multiples of 4)
    int t0 = 0, t1 = ncell;
    if (c_lo > 0 || c_hi <= p) {   // (cells reach p; with a selection ncell < p + 1)
        if (ns < 0) { t0 = min(c_lo, ncell); t1 = min(c_hi, ncell); }
        else {
            auto lb = [&](int c) { int lo = 0, hi = ns; while (lo < hi) { const int mid = (lo + hi) / 2; if (sl[mid] * 4 < c) lo = mid + 1; else hi = mid; } return lo; };
            const int tb = (p + 1) / 4 * 4;
            t0 = lb(c_lo) * 4; t1 = lb(c_hi) * 4;
            if ((p + 1) % 4 && tb >= c_lo && tb < c_hi) t1 = ncell;
        }
    }
    const size_t rs = (size_t)row * AKV + kh;
    if (!(phase & 1)) {
        m = run_ml[(rs * 8 + warp) * 2]; l = run_ml[(rs * 8 + warp) * 2 + 1];
#pragma unroll
        for (int i = 0; i < 8; i++) acc[i / 4][i % 4] = run_o[(rs * 256 + t) * 8 + i];
    }
    for (int c0 = t0; c0 < t1; c0 += ATC) {
        const int nt = min(ATC, t1 - c0);
        if (t < ATC) {
            const int c = c0 + t;
            int cell = -1;
            if (c < t1) cell = ns < 0 ? c : c < ns * 4 ? sl[c / 4] * 4 + c % 4 : p - (c - ns * 4);
            cells[t] = cell;
        }
        __syncthreads();
        for (int i = t; i < ATC * (AHD / 8); i += 256) {
            const int r = i / (AHD / 8), c8 = i % (AHD / 8);
            uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
            if (r < nt) {
                const size_t si = (size_t)cells[r] * AKV + kh, off = si * AHD;
                kv = kv_load8(Kc, off, c8, Ks, si); vv = kv_load8(Vc, off, c8, Vs, si);
            }
            *(uint4 *)&ks[r][c8 * 8] = kv; *(uint4 *)&vs[r][c8 * 8] = vv;
        }
        __syncthreads();
        {   // S partials
            const int mt = warp % MT, kp = warp / MT;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < KPW; kk++) {
                const int d0 = (kp * KPW + kk) * 16;
                const __half *k0 = &ks[mt * 16 + g][d0 + tig * 2], *k1 = &ks[mt * 16 + g + 8][d0 + tig * 2];
                const unsigned a0 = *(const unsigned *)k0, a1 = *(const unsigned *)k1, a2 = *(const unsigned *)(k0 + 8), a3 = *(const unsigned *)(k1 + 8);
                mma_h16(c, a0, a1, a2, a3, *(const unsigned *)&qh[g][d0 + tig * 2], *(const unsigned *)&qh[g][d0 + 8 + tig * 2]);
                mma_h16(c, a0, a1, a2, a3, *(const unsigned *)&ql[g][d0 + tig * 2], *(const unsigned *)&ql[g][d0 + 8 + tig * 2]);
            }
            ss[kp][mt * 16 + g][tig * 2] = c[0]; ss[kp][mt * 16 + g][tig * 2 + 1] = c[1];
            ss[kp][mt * 16 + g + 8][tig * 2] = c[2]; ss[kp][mt * 16 + g + 8][tig * 2 + 1] = c[3];
        }
        __syncthreads();
        {   // softmax for head `warp`
            float sv[ATC / 32], mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < ATC / 32; i++) {
                const int c = lane + 32 * i;
                float v = 0.f;
#pragma unroll
                for (int kp = 0; kp < NPART; kp++) v += ss[kp][c][warp];
                sv[i] = c < nt ? v : -INFINITY;
                mx = fmaxf(mx, sv[i]);
            }
            const float mn = fmaxf(m, warp_max(mx)), corr = expf(m - mn);
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < ATC / 32; i++) {
                const float pv = expf(sv[i] - mn);
                const __half hi = __float2half(pv);
                ps[warp][lane + 32 * i] = hi; psl[warp][lane + 32 * i] = __float2half(pv - __half2float(hi)); sum += pv;
            }
            l = l * corr + warp_sum(sum); m = mn;
            if (lane == 0) corr_s[warp] = corr;
        }
        __syncthreads();
        {   // O^T += V^T P^T
            const float cr0 = corr_s[tig * 2], cr1 = corr_s[tig * 2 + 1];
#pragma unroll
            for (int i = 0; i < 2; i++) { acc[i][0] *= cr0; acc[i][1] *= cr1; acc[i][2] *= cr0; acc[i][3] *= cr1; }
#pragma unroll
            for (int kc = 0; kc < ATC / 16; kc++) {
                const unsigned b0 = *(const unsigned *)&ps[g][kc * 16 + tig * 2], b1 = *(const unsigned *)&ps[g][kc * 16 + 8 + tig * 2];
                const unsigned e0 = *(const unsigned *)&psl[g][kc * 16 + tig * 2], e1 = *(const unsigned *)&psl[g][kc * 16 + 8 + tig * 2];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const int d0 = (warp * 2 + i) * 16, mi = lane / 8;
                    const __half *src = &vs[kc * 16 + (mi >= 2 ? 8 : 0) + lane % 8][d0 + (mi & 1 ? 8 : 0)];
                    unsigned a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"((unsigned)__cvta_generic_to_shared(src)));
                    mma_h16(acc[i], a0, a1, a2, a3, b0, b1);
                    mma_h16(acc[i], a0, a1, a2, a3, e0, e1);
                }
            }
        }
        __syncthreads();   // before the next tile overwrites cells / ks / vs / ps
    }
    if (!(phase & 2)) {
        if (lane == 0) { run_ml[(rs * 8 + warp) * 2] = m; run_ml[(rs * 8 + warp) * 2 + 1] = l; }
#pragma unroll
        for (int i = 0; i < 8; i++) run_o[(rs * 256 + t) * 8 + i] = acc[i / 4][i % 4];
        return;
    }
    if (lane == 0) l_s[warp] = l;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int d0 = (warp * 2 + i) * 16;
        os[tig * 2][d0 + g] = acc[i][0]; os[tig * 2 + 1][d0 + g] = acc[i][1];
        os[tig * 2][d0 + g + 8] = acc[i][2]; os[tig * 2 + 1][d0 + g + 8] = acc[i][3];
    }
    __syncthreads();
    const int h = kh * 8 + warp;
    const float inv = 1.f / l_s[warp];
    const float *gate = qfull + (size_t)row * AH * 2 * AHD + h * 2 * AHD + AHD;
#pragma unroll
    for (int gg = 0; gg < AHD / 32; gg++) {
        const int d = gg * 32 + lane;
        warp_quant(os[warp][d] * inv * sigmoidf_(gate[d]), outq + ((size_t)row * AH * AHD + h * AHD + gg * 32) / 32);
    }
}

// Decode attention (few rows): attn_tc_kernel's tensor-core tile loop, split over ASPL cell slices per
// (row, kv head) for parallelism. Each slice writes unnormalized O^T and (m, l) per head; attn_combine_kernel
// merges the slices, normalizes, gates and quantizes.
constexpr int ASPL = 16;
__global__ void __launch_bounds__(256)
attn_split_kernel(const float *q, const __half *Kc, const __half *Vc, const int *pos,
                  const int *sel_cnt, const int *sel, int sel_ld, float *po, float *pml, KvCache kc = KvCache(),
                  const float *Ks = nullptr, const float *Vs = nullptr) {
    constexpr int MT = ATC / 16, NPART = 8 / MT, KPW = 16 / NPART;
    __shared__ __align__(16) __half qh[8][ATC_LD], ql[8][ATC_LD];   // q = hi + lo (two f16 terms)
    __shared__ __align__(16) __half ks[ATC][ATC_LD];
    __shared__ __align__(16) __half vs[ATC][ATC_LD];
    __shared__ float ss[NPART][ATC][8];
    __shared__ __align__(16) __half ps[8][ATC + 8], psl[8][ATC + 8];   // p = hi + lo
    __shared__ float corr_s[8];
    __shared__ int cells[ATC], cabs[ATC];   // where each cell is read (< 0: cache slot cell), its position
    const int row = blockIdx.x / AKV, kh = blockIdx.x % AKV, sp = blockIdx.y, t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int g = lane >> 2, tig = lane & 3;
    const int p = pos[row];
    const int ns = sel_cnt ? sel_cnt[row] : -1;
    const int ncell = ns < 0 ? p + 1 : ns * 4 + (p + 1) % 4;
    const int per = ((ncell + ASPL - 1) / ASPL + ATC - 1) / ATC * ATC;
    const int cb = sp * per, ce = min(ncell, cb + per);
    const size_t ob = ((size_t)(row * AKV + kh) * ASPL + sp) * 8;
    if (cb >= ce) {   // empty slice
        for (int i = t; i < 8 * AHD; i += 256) po[ob * AHD + i] = 0.f;
        if (t < 8) { pml[(ob + t) * 2] = -INFINITY; pml[(ob + t) * 2 + 1] = 0.f; }
        return;
    }
    const float qscale = rsqrtf((float)AHD);
    for (int i = t; i < 8 * AHD; i += 256) {
        const float qv = q[((size_t)row * AH + kh * 8 + i / AHD) * AHD + i % AHD] * qscale;
        const __half hi = __float2half(qv);
        qh[i / AHD][i % AHD] = hi; ql[i / AHD][i % AHD] = __float2half(qv - __half2float(hi));
    }
    const int *sl = sel ? sel + (size_t)row * sel_ld : nullptr;
    float m = -INFINITY, l = 0.f;
    float acc[2][4] = {};
    for (int c0 = cb; c0 < ce; c0 += ATC) {
        const int nt = min(ATC, ce - c0);
        if (t < ATC) {
            const int c = c0 + t;
            int cell = -1, ca = 0;
            if (c < ce) {
                if (ns < 0) cell = ca = c;
                else if (c < ns * 4) {
                    const int j = sl[c / 4];
                    ca = j * 4 + c % 4;
                    cell = kc.slot_of ? -(kc.slot_of[j] * 4 + c % 4) - 1 : ca;   // < 0: VRAM cache cell
                } else cell = ca = p - (c - ns * 4);
            }
            cells[t] = cell; cabs[t] = ca;
        }
        __syncthreads();
        for (int i = t; i < ATC * (AHD / 8); i += 256) {
            const int r = i / (AHD / 8), c8 = i % (AHD / 8);
            uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
            if (r < nt) {
                const int cl = cells[r];
                const bool cached = cl < 0;
                const size_t off = ((size_t)(cached ? -cl - 1 : cl) * AKV + kh) * AHD, si = (size_t)cabs[r] * AKV + kh;
                kv = kv_load8(cached ? kc.K : Kc, off, c8, Ks, si); vv = kv_load8(cached ? kc.V : Vc, off, c8, Vs, si);
            }
            *(uint4 *)&ks[r][c8 * 8] = kv; *(uint4 *)&vs[r][c8 * 8] = vv;
        }
        __syncthreads();
        {
            const int mt = warp % MT, kp = warp / MT;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < KPW; kk++) {
                const int d0 = (kp * KPW + kk) * 16;
                const __half *k0 = &ks[mt * 16 + g][d0 + tig * 2], *k1 = &ks[mt * 16 + g + 8][d0 + tig * 2];
                const unsigned a0 = *(const unsigned *)k0, a1 = *(const unsigned *)k1, a2 = *(const unsigned *)(k0 + 8), a3 = *(const unsigned *)(k1 + 8);
                mma_h16(c, a0, a1, a2, a3, *(const unsigned *)&qh[g][d0 + tig * 2], *(const unsigned *)&qh[g][d0 + 8 + tig * 2]);
                mma_h16(c, a0, a1, a2, a3, *(const unsigned *)&ql[g][d0 + tig * 2], *(const unsigned *)&ql[g][d0 + 8 + tig * 2]);
            }
            ss[kp][mt * 16 + g][tig * 2] = c[0]; ss[kp][mt * 16 + g][tig * 2 + 1] = c[1];
            ss[kp][mt * 16 + g + 8][tig * 2] = c[2]; ss[kp][mt * 16 + g + 8][tig * 2 + 1] = c[3];
        }
        __syncthreads();
        {
            float sv[ATC / 32], mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < ATC / 32; i++) {
                const int c = lane + 32 * i;
                float v = 0.f;
#pragma unroll
                for (int kp = 0; kp < NPART; kp++) v += ss[kp][c][warp];
                sv[i] = c < nt ? v : -INFINITY;
                mx = fmaxf(mx, sv[i]);
            }
            const float mn = fmaxf(m, warp_max(mx)), corr = expf(m - mn);
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < ATC / 32; i++) {
                const float pv = expf(sv[i] - mn);
                const __half hi = __float2half(pv);
                ps[warp][lane + 32 * i] = hi; psl[warp][lane + 32 * i] = __float2half(pv - __half2float(hi)); sum += pv;
            }
            l = l * corr + warp_sum(sum); m = mn;
            if (lane == 0) corr_s[warp] = corr;
        }
        __syncthreads();
        {
            const float cr0 = corr_s[tig * 2], cr1 = corr_s[tig * 2 + 1];
#pragma unroll
            for (int i = 0; i < 2; i++) { acc[i][0] *= cr0; acc[i][1] *= cr1; acc[i][2] *= cr0; acc[i][3] *= cr1; }
#pragma unroll
            for (int kc = 0; kc < ATC / 16; kc++) {
                const unsigned b0 = *(const unsigned *)&ps[g][kc * 16 + tig * 2], b1 = *(const unsigned *)&ps[g][kc * 16 + 8 + tig * 2];
                const unsigned e0 = *(const unsigned *)&psl[g][kc * 16 + tig * 2], e1 = *(const unsigned *)&psl[g][kc * 16 + 8 + tig * 2];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const int d0 = (warp * 2 + i) * 16, mi = lane / 8;
                    const __half *src = &vs[kc * 16 + (mi >= 2 ? 8 : 0) + lane % 8][d0 + (mi & 1 ? 8 : 0)];
                    unsigned a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"((unsigned)__cvta_generic_to_shared(src)));
                    mma_h16(acc[i], a0, a1, a2, a3, b0, b1);
                    mma_h16(acc[i], a0, a1, a2, a3, e0, e1);
                }
            }
        }
        __syncthreads();
    }
    if (lane == 0) { pml[(ob + warp) * 2] = m; pml[(ob + warp) * 2 + 1] = l; }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int d0 = (warp * 2 + i) * 16;
        po[(ob + tig * 2) * AHD + d0 + g] = acc[i][0]; po[(ob + tig * 2 + 1) * AHD + d0 + g] = acc[i][1];
        po[(ob + tig * 2) * AHD + d0 + g + 8] = acc[i][2]; po[(ob + tig * 2 + 1) * AHD + d0 + g + 8] = acc[i][3];
    }
}
// grid nb*AH, 256 threads (one per dim): merge the ASPL slices of head h, normalize, gate, quantize
__global__ void attn_combine_kernel(const float *po, const float *pml, const float *qfull, XRec *outq) {
    const int b = blockIdx.x / AH, h = blockIdx.x % AH, kh = h / 8, hw = h % 8, d = threadIdx.x;
    float M = -INFINITY;
#pragma unroll
    for (int sp = 0; sp < ASPL; sp++) M = fmaxf(M, pml[((((size_t)(b * AKV + kh) * ASPL + sp) * 8) + hw) * 2]);
    float L = 0.f, O = 0.f;
#pragma unroll 4
    for (int sp = 0; sp < ASPL; sp++) {
        const size_t ob = ((size_t)(b * AKV + kh) * ASPL + sp) * 8 + hw;
        const float w = expf(pml[ob * 2] - M);
        L += pml[ob * 2 + 1] * w; O += po[ob * AHD + d] * w;
    }
    const float g = qfull[(size_t)b * AH * 2 * AHD + h * 2 * AHD + AHD + d];
    warp_quant(O / L * sigmoidf_(g), outq + ((size_t)b * AH * AHD + h * AHD + (d / 32) * 32) / 32);
}

// ---------------- MoE ----------------
// warp per token: top-8 of the 256 router logits (renormalized softmax weights), shared gate, expert counts
__global__ void moe_topk_kernel(const float *rlog, int n, int *ids, float *wts, float *shg, int *counts) {
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (b >= n) return;
    const float *lg = rlog + (size_t)b * (NE + 1);
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = lg[lane * 8 + i];
    float sel_v[NE_USED]; int sel_i[NE_USED];
#pragma unroll
    for (int k = 0; k < NE_USED; k++) {
        float bv = -INFINITY; int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 8; i++) if (v[i] > bv) { bv = v[i]; bi = lane * 8 + i; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o); const int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sel_v[k] = bv; sel_i[k] = bi;
        if (bi / 8 == lane) v[bi % 8] = -INFINITY;
    }
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < NE_USED; k++) tot += expf(sel_v[k] - sel_v[0]);
    if (lane < NE_USED) {
        float w = 0.f; int id = 0;
#pragma unroll
        for (int k = 0; k < NE_USED; k++) if (k == lane) { w = expf(sel_v[k] - sel_v[0]) / tot; id = sel_i[k]; }
        ids[b * NE_USED + lane] = id; wts[b * NE_USED + lane] = w;
        atomicAdd(&counts[id], 1);
    }
    if (lane == 0) shg[b] = sigmoidf_(lg[NE]);
}
// one block of 256 threads: expert offsets and the GEMM tile table (GBN pairs per tile), cursor reset
__global__ void moe_scan_kernel(const int *counts, int *offsets, int *cursor, int4 *tiles, int max_tiles) {
    __shared__ int so[NE], st[NE];
    const int e = threadIdx.x;
    const int c = counts[e], nt = (c + GBN - 1) / GBN;
    so[e] = c; st[e] = nt;
    __syncthreads();
    if (e == 0) { int a = 0, b = 0; for (int i = 0; i < NE; i++) { const int ci = so[i], ti = st[i]; so[i] = a; st[i] = b; a += ci; b += ti; } }
    __syncthreads();
    offsets[e] = so[e]; cursor[e] = 0;
    for (int j = 0; j < nt; j++) tiles[st[e] + j] = make_int4(e, so[e] + j * GBN, min(GBN, c - j * GBN), 0);
    __syncthreads();
    int total = 0;
    if (e == NE - 1) total = st[e] + nt;
    // tiles past the last are emptied by the thread that owns the last expert
    if (e == NE - 1) for (int j = total; j < max_tiles; j++) tiles[j] = make_int4(0, 0, 0, 0);
}
__global__ void moe_scatter_kernel(const int *ids, int npairs, const int *offsets, int *cursor, int *sorted_tok, int *sorted_pair) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= npairs) return;
    const int e = ids[p], s = offsets[e] + atomicAdd(&cursor[e], 1);
    sorted_tok[s] = p / NE_USED; sorted_pair[s] = p;
}
// hs[s][i] = silu(h[s][i]) * h[s][FF + i]
__global__ void moe_act_kernel(const float *h, float *hs, int nrows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrows * FF) return;
    const int s = i / FF, c = i % FF;
    hs[i] = siluf_(h[(size_t)s * 2 * FF + c]) * h[(size_t)s * 2 * FF + FF + c];
}
// out[b] = sum_k wts[b][k] * y[b*8+k] + shg[b] * ysh[b]
__global__ void moe_sum_kernel(const float *y, const float *wts, const float *ysh, const float *shg, int n, float *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * D) return;
    const int b = i / D, c = i % D;
    float a = 0.f;
#pragma unroll
    for (int k = 0; k < NE_USED; k++) a += wts[b * NE_USED + k] * y[((size_t)b * NE_USED + k) * D + c];
    out[i] = a + shg[b] * ysh[i];
}

// ---------------- misc ----------------
// tokens -> the n-gram history (image rows as IMG_TOKEN)
__global__ void tokhist_kernel(const int *tok, int *hist, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) hist[i] = hist_tok(tok[i]); }
__global__ void iota_pos_kernel(int *pos, int pos0, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) pos[i] = pos0 + i; }
// MTP input rows for a prefill chunk: row i pairs tok[i] with h_{i-1} (h_pend for i = 0); see mtp_prep_kernel
template <int T>
__global__ void __launch_bounds__(256)
mtp_prep_prefill_kernel(const int *tok, const float *h_pend, const float *trunk_res, const uint8_t *E, size_t erb,
                        const float *enorm, const float *hnorm, XRec *x) {
    __shared__ float sh[32];
    __shared__ float ev[D];
    const int i = blockIdx.x / HC, s = blockIdx.x % HC, t = threadIdx.x, warp = t / 32;
    const int tk = tok[i];
    const float *h = i == 0 ? h_pend : trunk_res + (size_t)(i - 1) * HCD;
    if (t < 64) {
        float w[32];
        if (tk >= IMG_BASE) { const float *e = g_img + (size_t)(tk - IMG_BASE) * D + t * 32; for (int k = 0; k < 32; k++) w[k] = e[k]; }
        else dec32<T>(E + (size_t)tk * erb + (size_t)(t / QT<T>::SUBS) * QT<T>::BYTES, t % QT<T>::SUBS, w);
#pragma unroll
        for (int k = 0; k < 32; k++) ev[t * 32 + k] = w[k];
    }
    __syncthreads();
    float ss = 0.f;
    for (int k = t; k < D; k += 256) ss += ev[k] * ev[k];
    const float re = rsqrtf(block_sum(ss, sh) / D + EPS);
    float hs = 0.f;
    for (int k = t; k < D; k += 256) { const float v = h[s * D + k]; hs += v * v; }
    const float rh = rsqrtf(block_sum(hs, sh) / D + EPS);
    XRec *xo = x + (size_t)(i * HC + s) * (2 * D / 32);
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
        const int c = t + k * 256;
        warp_quant(ev[c] * re * enorm[c], xo + (k * 256 + warp * 32) / 32);
        warp_quant(h[s * D + c] * rh * hnorm[s * D + c], xo + (D + k * 256 + warp * 32) / 32);
    }
}

// ---------------- QSA indexer ----------------
// Blocks of 4 cells; a block's key = rope(rmsnorm(mean of its 4 raw keys)) at its first position. A query
// (4 heads x 128, rmsnorm + rope) scores the blocks that end at or before it: sum_h relu(q_h . k) / sqrt(128),
// keeps the top 512 (2048 cells) plus its incomplete tail block. With <= 512 visible blocks that is
// every cell, so attention is dense (sel_cnt = -1).
constexpr int IDX_POOL = 4, IDX_TOP = 512;   // IDX_H, IDX_D in kernels.cuh
__device__ __forceinline__ void idx_rope(float *row, int d, float &v, int p) {   // NeoX rope on dims < ROT
    if (d < ROT) {
        const int i = d % (ROT / 2);
        const float theta = (float)rope_pos(p, i % 3) * powf(ROPE_BASE, -2.f * i / ROT);
        float sn, cs; sincosf(theta, &sn, &cs);
        const float a = row[i], c = row[i + ROT / 2];
        v = d < ROT / 2 ? a * cs - c * sn : c * cs + a * sn;
    }
}
// raw keys of n rows into the cache at their positions; grid n, 128 threads
__global__ void idx_kstore_kernel(const float *kr, int ldk, const int *pos, float *kraw, bool h16 = false) {
    const int b = blockIdx.x, d = threadIdx.x;
    const size_t o = (size_t)pos[b] * IDX_D + d;
    if (h16) ((__half *)kraw)[o] = __float2half(kr[(size_t)b * ldk + d]); else kraw[o] = kr[(size_t)b * ldk + d];
}
// rows that complete a block pool it; grid n, 128 threads
__global__ void idx_pool_kernel(const float *kraw, const int *pos, const float *nw, __half *pooled, bool h16 = false) {
    __shared__ float sh[32];
    __shared__ float row[IDX_D];
    const int p = pos[blockIdx.x], d = threadIdx.x;
    if ((p + 1) % IDX_POOL) return;
    const int j = p / IDX_POOL;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < IDX_POOL; k++) { const size_t o = (size_t)(j * IDX_POOL + k) * IDX_D + d; v += h16 ? __half2float(((const __half *)kraw)[o]) : kraw[o]; }
    v *= 1.f / IDX_POOL;
    const float ss = block_sum(v * v, sh);
    v = v * rsqrtf(ss / IDX_D + EPS) * nw[d];
    row[d] = v;
    __syncthreads();
    idx_rope(row, d, v, j * IDX_POOL);
    pooled[(size_t)j * IDX_D + d] = __float2half(v);
}
// queries in place: rmsnorm per head, rope at the row's position; grid n*4, 128 threads
__global__ void idx_q_kernel(float *iq, const int *pos, const float *nw) {
    __shared__ float sh[32];
    __shared__ float row[IDX_D];
    const int b = blockIdx.x / IDX_H, h = blockIdx.x % IDX_H, d = threadIdx.x;
    float *x = iq + (size_t)b * IDX_H * IDX_D + h * IDX_D;
    float v = x[d];
    const float ss = block_sum(v * v, sh);
    v = v * rsqrtf(ss / IDX_D + EPS) * nw[d];
    row[d] = v;
    __syncthreads();
    idx_rope(row, d, v, pos[b]);
    x[d] = v;
}
// decode-size scoring (few rows): raw[(b*4+h)][j] = q_bh . k_j for the visible blocks of row b.
// Fixed grid (blocks stride over pools), so it can live in a captured graph.
__global__ void __launch_bounds__(256)
idx_score_small_kernel(const float *iq, const __half *pooled, const int *pos, int nb, float *raw, int ldr) {
    __shared__ float qs[IDX_H * IDX_D];
    const int b = blockIdx.y, t = threadIdx.x;
    const int nvis = (pos[b] + 1) / IDX_POOL;
    if (nvis <= IDX_TOP) return;
    for (int i = t; i < IDX_H * IDX_D; i += 256) qs[i] = iq[(size_t)b * IDX_H * IDX_D + i];
    __syncthreads();
    const int warp = t / 32, lane = t % 32;
    for (int j = blockIdx.x * 8 + warp; j < nvis; j += gridDim.x * 8) {
        const __half2 *kr = (const __half2 *)(pooled + (size_t)j * IDX_D);
        const float2 k0 = __half22float2(kr[lane]), k1 = __half22float2(kr[lane + 32]);
#pragma unroll
        for (int h = 0; h < IDX_H; h++) {
            const float *q = qs + h * IDX_D;
            float s = q[2 * lane] * k0.x + q[2 * lane + 1] * k0.y + q[64 + 2 * lane] * k1.x + q[64 + 2 * lane + 1] * k1.y;
            s = warp_sum(s);
            if (lane == 0) raw[(size_t)(b * IDX_H + h) * ldr + j] = s;
        }
    }
}
// top-512 visible blocks of row b from raw per-head scores (radix select on the float bits of the
// non-negative summed scores; ties at the threshold go to the lowest block ids). Grid n, 256 threads.
constexpr int IDX_MAXP = 8192;   // scores staged in shared memory up to 32768 cells; beyond, in place in raw (head 0's row)
__global__ void __launch_bounds__(256)
idx_select_kernel(float *raw, int ldr, const int *pos, int *sel_cnt, int *sel, int sel_ld) {
    extern __shared__ unsigned sc_s[];   // IDX_MAXP
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_need;
    __shared__ int wgt[8], weq[8];
    const int b = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int nvis = (pos[b] + 1) / IDX_POOL;
    if (nvis <= IDX_TOP) { if (t == 0) sel_cnt[b] = -1; return; }
    const float sc_scale = rsqrtf((float)IDX_D);
    unsigned *sc = nvis <= IDX_MAXP ? sc_s : (unsigned *)(raw + (size_t)(b * IDX_H) * ldr);   // a thread reads all heads of j before writing j
    for (int j = t; j < nvis; j += 256) {
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < IDX_H; h++) s += fmaxf(raw[(size_t)(b * IDX_H + h) * ldr + j], 0.f);
        sc[j] = __float_as_uint(s * sc_scale);   // >= 0: bit order = value order
    }
    if (t == 0) { s_prefix = 0; s_need = IDX_TOP; }
    __syncthreads();
    // radix select of the IDX_TOP-th largest, 8 bits at a time from the top
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const unsigned pre = s_prefix, mask = shift == 24 ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int j = t; j < nvis; j += 256) { const unsigned v = sc[j]; if ((v & mask) == pre) atomicAdd(&hist[(v >> shift) & 255], 1u); }
        __syncthreads();
        if (t == 0) {
            unsigned need = s_need, acc = 0; int bin = 255;
            for (; bin > 0; bin--) { if (acc + hist[bin] >= need) break; acc += hist[bin]; }
            s_need = need - acc; s_prefix = pre | ((unsigned)bin << shift);
        }
        __syncthreads();
    }
    const unsigned thr = s_prefix, need_eq = s_need;   // all > thr, plus need_eq of == thr
    // ordered compaction: thread t owns a contiguous range of blocks; the output is ascending in block id
    // (the tiled attention for context in RAM relies on it): all > thr, plus the first need_eq of == thr
    const int per = (nvis + 255) / 256, j0 = t * per, j1 = min(nvis, j0 + per);
    int ce = 0;
    for (int j = j0; j < j1; j++) ce += sc[j] == thr;
    int ie = ce;   // block exclusive scan of the == thr counts
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int a = __shfl_up_sync(0xffffffff, ie, o); if (lane >= o) ie += a; }
    if (lane == 31) weq[warp] = ie;
    __syncthreads();
    int oe = ie - ce;
    for (int w = 0; w < warp; w++) oe += weq[w];
    const int take_eq = max(0, min(ce, (int)need_eq - oe));   // this thread's == thr blocks that are kept
    int cnt = take_eq;
    for (int j = j0; j < j1; j++) cnt += sc[j] > thr;
    int ic = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int a = __shfl_up_sync(0xffffffff, ic, o); if (lane >= o) ic += a; }
    if (lane == 31) wgt[warp] = ic;
    __syncthreads();
    int og = ic - cnt;
    for (int w = 0; w < warp; w++) og += wgt[w];
    int *out = sel + (size_t)b * sel_ld;
    int eq_left = take_eq;
    for (int j = j0; j < j1; j++) {
        const unsigned v = sc[j];
        if (v > thr) out[og++] = j;
        else if (v == thr && eq_left > 0) { out[og++] = j; eq_left--; }
    }
    if (t == 0) sel_cnt[b] = IDX_TOP;
}

// ---- decode-size indexer: all rows scored in one pass over the pooled keys, top-512 chosen by several
// blocks per row (radix select, 3 passes of 11/11/10 bits, histograms in global memory), same result as
// idx_select_kernel: all blocks above the threshold plus the lowest ids of those equal to it, ascending.
constexpr int IDS_SL = 64, IDS_BINS = 2048;   // slices (blocks) per row; bins of an 11-bit digit
// sc[b][j] (as uint, in raw's row b*IDX_H) = sum_h relu(q_bh . k_j) / sqrt(128); grid fixed, 256 threads
__global__ void __launch_bounds__(256)
ids_score_kernel(const float *iq, const __half *pooled, const int *pos, int nb, float *raw, int ldr, unsigned *st) {
    __shared__ float qs[9][IDX_H * IDX_D];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    int nvmax = 0;
    for (int b = 0; b < nb; b++) nvmax = max(nvmax, (pos[b] + 1) / IDX_POOL);
    if (nvmax <= IDX_TOP) return;
    if (blockIdx.x == 0 && t < nb) { st[t * 2] = 0u; st[t * 2 + 1] = IDX_TOP; }
    for (int i = t; i < nb * IDX_H * IDX_D; i += 256) qs[i / (IDX_H * IDX_D)][i % (IDX_H * IDX_D)] = iq[i];
    __syncthreads();
    const float sc_scale = rsqrtf((float)IDX_D);
    for (int j = blockIdx.x * 8 + warp; j < nvmax; j += gridDim.x * 8) {
        const __half2 *kr = (const __half2 *)(pooled + (size_t)j * IDX_D);
        const float2 k0 = __half22float2(kr[lane]), k1 = __half22float2(kr[lane + 32]);
        for (int b = 0; b < nb; b++) {
            const int nvis = (pos[b] + 1) / IDX_POOL;
            if (nvis <= IDX_TOP || j >= nvis) continue;
            float tot = 0.f;
#pragma unroll
            for (int h = 0; h < IDX_H; h++) {
                const float *q = qs[b] + h * IDX_D;
                float s = q[2 * lane] * k0.x + q[2 * lane + 1] * k0.y + q[64 + 2 * lane] * k1.x + q[64 + 2 * lane + 1] * k1.y;
                tot += fmaxf(warp_sum(s), 0.f);
            }
            if (lane == 0) ((unsigned *)raw)[(size_t)(b * IDX_H) * ldr + j] = __float_as_uint(tot * sc_scale);
        }
    }
}
// histogram of the next digit of row b's scores that match the prefix so far; grid (IDS_SL, nb)
__global__ void __launch_bounds__(256)
ids_hist_kernel(const float *raw, int ldr, const int *pos, const unsigned *st, unsigned *ghist, int shift, int width) {
    __shared__ unsigned h[IDS_BINS];
    const int b = blockIdx.y, t = threadIdx.x, nvis = (pos[b] + 1) / IDX_POOL;
    if (nvis <= IDX_TOP) return;
    for (int i = t; i < IDS_BINS; i += 256) h[i] = 0;
    __syncthreads();
    const unsigned *sc = (const unsigned *)raw + (size_t)(b * IDX_H) * ldr;
    const unsigned pre = st[b * 2], hm = shift + width >= 32 ? 0u : ~0u << (shift + width), dm = (1u << width) - 1;
    const int per = (nvis + IDS_SL - 1) / IDS_SL, j0 = blockIdx.x * per, j1 = min(nvis, j0 + per);
    for (int j = j0 + t; j < j1; j += 256) { const unsigned v = sc[j]; if ((v & hm) == pre) atomicAdd(&h[(v >> shift) & dm], 1u); }
    __syncthreads();
    for (int i = t; i <= (int)dm; i += 256) if (h[i]) atomicAdd(&ghist[b * IDS_BINS + i], h[i]);
}
// pick the digit holding the need-th largest; zero the histogram for the next pass. Grid nb, 1024 threads.
__global__ void __launch_bounds__(1024) ids_pick_kernel(const int *pos, unsigned *st, unsigned *ghist, int shift, int width) {
    __shared__ unsigned ws[32];
    const int b = blockIdx.x, t = threadIdx.x, lane = t % 32, warp = t / 32;
    if ((pos[b] + 1) / IDX_POOL <= IDX_TOP) return;
    const int nb_ = 1 << width;
    // thread t holds bins hi = nb_-1-2t and lo = hi-1 (descending order over threads)
    const int i0 = nb_ - 1 - 2 * t, i1 = i0 - 1;
    const unsigned h0 = i0 >= 0 ? ghist[b * IDS_BINS + i0] : 0u, h1 = i1 >= 0 ? ghist[b * IDS_BINS + i1] : 0u;
    unsigned x = h0 + h1;   // block exclusive scan in thread order
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const unsigned a = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += a; }
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    if (warp == 0) {
        unsigned y = ws[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const unsigned a = __shfl_up_sync(0xffffffff, y, o); if (lane >= o) y += a; }
        ws[lane] = y;
    }
    __syncthreads();
    const unsigned acc = x - (h0 + h1) + (warp ? ws[warp - 1] : 0u), need = st[b * 2 + 1], pre = st[b * 2];
    __syncthreads();
    if (acc < need && acc + h0 >= need) { st[b * 2] = pre | ((unsigned)i0 << shift); st[b * 2 + 1] = need - acc; }
    else if (i1 >= 0 && acc + h0 < need && acc + h0 + h1 >= need) { st[b * 2] = pre | ((unsigned)i1 << shift); st[b * 2 + 1] = need - acc - h0; }
    if (i0 >= 0) ghist[b * IDS_BINS + i0] = 0u;
    if (i1 >= 0) ghist[b * IDS_BINS + i1] = 0u;
}
// per slice: blocks above the threshold and equal to it; grid (IDS_SL, nb)
__global__ void __launch_bounds__(256) ids_count_kernel(const float *raw, int ldr, const int *pos, const unsigned *st, int *cnt) {
    __shared__ int s_gt, s_eq;
    const int b = blockIdx.y, t = threadIdx.x, nvis = (pos[b] + 1) / IDX_POOL;
    if (nvis <= IDX_TOP) return;
    if (t == 0) { s_gt = 0; s_eq = 0; }
    __syncthreads();
    const unsigned *sc = (const unsigned *)raw + (size_t)(b * IDX_H) * ldr, thr = st[b * 2];
    const int per = (nvis + IDS_SL - 1) / IDS_SL, j0 = blockIdx.x * per, j1 = min(nvis, j0 + per);
    int gt = 0, eq = 0;
    for (int j = j0 + t; j < j1; j += 256) { const unsigned v = sc[j]; gt += v > thr; eq += v == thr; }
    gt = (int)warp_sum((float)gt); eq = (int)warp_sum((float)eq);
    if (t % 32 == 0) { atomicAdd(&s_gt, gt); atomicAdd(&s_eq, eq); }
    __syncthreads();
    if (t == 0) { cnt[(b * IDS_SL + blockIdx.x) * 2] = s_gt; cnt[(b * IDS_SL + blockIdx.x) * 2 + 1] = s_eq; }
}
// ordered write: slice offsets from the counts of the slices before it; grid (IDS_SL, nb)
__global__ void __launch_bounds__(256)
ids_write_kernel(const float *raw, int ldr, const int *pos, const unsigned *st, const int *cnt, int *sel_cnt, int *sel, int sel_ld) {
    __shared__ int wgt[8], weq[8];
    const int b = blockIdx.y, sl = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t % 32, nvis = (pos[b] + 1) / IDX_POOL;
    if (nvis <= IDX_TOP) { if (sl == 0 && t == 0) sel_cnt[b] = -1; return; }
    const unsigned *sc = (const unsigned *)raw + (size_t)(b * IDX_H) * ldr, thr = st[b * 2];
    const int need_eq = (int)st[b * 2 + 1];
    int base = 0, eq_before = 0;
    for (int k = 0; k < sl; k++) {
        const int g = cnt[(b * IDS_SL + k) * 2], e = cnt[(b * IDS_SL + k) * 2 + 1];
        base += g + max(0, min(e, need_eq - eq_before)); eq_before += e;
    }
    const int per = (nvis + IDS_SL - 1) / IDS_SL, s0 = sl * per, s1 = min(nvis, s0 + per);
    const int tper = (s1 - s0 + 255) / 256, j0 = min(s1, s0 + t * tper), j1 = min(s1, j0 + tper);
    int ce = 0;
    for (int j = j0; j < j1; j++) ce += sc[j] == thr;
    int ie = ce;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int a = __shfl_up_sync(0xffffffff, ie, o); if (lane >= o) ie += a; }
    if (lane == 31) weq[warp] = ie;
    __syncthreads();
    int oe = ie - ce + eq_before;
    for (int w = 0; w < warp; w++) oe += weq[w];
    const int take_eq = max(0, min(ce, need_eq - oe));
    int c = take_eq;
    for (int j = j0; j < j1; j++) c += sc[j] > thr;
    int ic = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int a = __shfl_up_sync(0xffffffff, ic, o); if (lane >= o) ic += a; }
    if (lane == 31) wgt[warp] = ic;
    __syncthreads();
    int og = ic - c + base;
    for (int w = 0; w < warp; w++) og += wgt[w];
    int *out = sel + (size_t)b * sel_ld;
    int left = take_eq;
    for (int j = j0; j < j1; j++) {
        const unsigned v = sc[j];
        if (v > thr) out[og++] = j;
        else if (v == thr && left > 0) { out[og++] = j; left--; }
    }
    if (sl == 0 && t == 0) sel_cnt[b] = IDX_TOP;
}

// ---- block cache (see KvCache) ----
// step start: blocks holding cells this step may rewrite (rejected drafts of the previous step) are dropped
__global__ void kvc_begin_kernel(KvCache c, const int *pos, int nblk) {
    const int a = pos[0] / KPOOL, t = threadIdx.x;
    if (t < 3 && a + t < nblk) { const int s = c.slot_of[a + t]; if (s >= 0) { c.pool_of[s] = -1; c.slot_of[a + t] = -1; c.ref[s] = 0; } }
    if (t == 0) { c.ctl[1]++; c.ctl[2] = 0; }
}
// before a jump back (new prompt, prefill): drop every cached block from block j0 on. Grid over slots.
__global__ void kvc_drop_kernel(KvCache c, int j0) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= c.C) return;
    const int j = c.pool_of[s];
    if (j >= j0) { c.slot_of[j] = -1; c.pool_of[s] = -1; c.ref[s] = 0; }
}
// hits get the step stamp + ref bit; each missing block is listed once. Grid nb, 256 threads.
__global__ void kvc_mark_kernel(KvCache c, const int *sel_cnt, const int *sel, int sel_ld) {
    const int b = blockIdx.x, ns = sel_cnt[b];
    if (ns < 0) return;
    const int step = c.ctl[1];
    const int *sl = sel + (size_t)b * sel_ld;
    for (int i = threadIdx.x; i < ns; i += blockDim.x) {
        const int j = sl[i], s = c.slot_of[j];
        if (s >= 0) { c.stamp[s] = step; c.ref[s] = 1; }
        else if (s == -1 && atomicCAS(&c.slot_of[j], -1, -2) == -1) c.miss[atomicAdd(&c.ctl[2], 1)] = j;
    }
    if (threadIdx.x == 0) atomicAdd(&c.ctl[4], ns);
}
// slots for the misses (one thread: CLOCK). The cache holds more than one step can use, so it terminates.
__global__ void kvc_alloc_kernel(KvCache c) {
    const int n = c.ctl[2], step = c.ctl[1];
    int hand = c.ctl[0];
    for (int k = 0; k < n; k++) {
        const int j = c.miss[k];
        for (;;) {
            const int s = hand;
            hand = hand + 1 == c.C ? 0 : hand + 1;
            if (c.stamp[s] == step) continue;
            if (c.ref[s]) { c.ref[s] = 0; continue; }
            const int old = c.pool_of[s];
            if (old >= 0) c.slot_of[old] = -1;
            c.pool_of[s] = j; c.slot_of[j] = s; c.stamp[s] = step; c.ref[s] = 0;
            break;
        }
    }
    c.ctl[0] = hand; c.ctl[3] += n;
}
// same, one block of 1024 threads: CLOCK over 1024 slots at a time. Free slots (no ref bit, not used this
// step) are handed out in hand order; ref bits of the slots the hand passes are cleared.
__global__ void __launch_bounds__(1024) kvc_alloc_par_kernel(KvCache c) {
    __shared__ int ws[32], s_done, s_end;
    const int n = c.ctl[2], step = c.ctl[1], t = threadIdx.x, lane = t % 32, warp = t / 32;
    if (n == 0) return;
    int hand = c.ctl[0], got = 0;
    while (got < n) {
        const int s = (hand + t) % c.C;
        const int st = c.stamp[s], rf = c.ref[s];
        const int el = st != step && !rf;
        int x = el;   // inclusive scan of el over the block
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int a = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += a; }
        if (lane == 31) ws[warp] = x;
        if (t == 0) s_end = 1024;
        __syncthreads();
        if (warp == 0) { int y = ws[lane];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int a = __shfl_up_sync(0xffffffff, y, o); if (lane >= o) y += a; }
            ws[lane] = y; }
        __syncthreads();
        const int rank = x - el + (warp ? ws[warp - 1] : 0), need = n - got;
        if (el && rank < need) {
            const int j = c.miss[got + rank], old = c.pool_of[s];
            if (old >= 0) c.slot_of[old] = -1;
            c.pool_of[s] = j; c.slot_of[j] = s; c.stamp[s] = step;
            if (rank == need - 1) s_end = t + 1;   // the hand stops after the last slot handed out
        }
        __syncthreads();
        const int end = s_end;
        if (t < end && st != step && rf) c.ref[s] = 0;
        hand = (hand + end) % c.C;
        got += min(need, ws[31]);
        __syncthreads();
    }
    if (t == 0) { c.ctl[0] = hand; c.ctl[3] += n; }
    (void)s_done;
}
// copy the missing blocks' K and V from RAM into their slots. Fixed grid, 256 threads (one uint4 each).
__global__ void __launch_bounds__(256) kvc_fill_kernel(KvCache c, const __half *Kh, const __half *Vh) {
    const int n = c.ctl[2], t = threadIdx.x;
    for (int k = blockIdx.x; k < n; k += gridDim.x) {
        const int j = c.miss[k], s = c.slot_of[j];
        const size_t pb = (size_t)KVC_POOL_H * c.esz, src = (size_t)j * pb, dst = (size_t)s * pb;
        for (int i = t; i < (int)(pb / 16); i += 256) {
            ((uint4 *)((char *)c.K + dst))[i] = ((const uint4 *)((const char *)Kh + src))[i];
            ((uint4 *)((char *)c.V + dst))[i] = ((const uint4 *)((const char *)Vh + src))[i];
        }
    }
}

// ---------------- int8 tensor-core GEMM (MMQ) ----------------
// Same contract as gemm_kernel with int8-record activations, but weights stay int8 (+ per-sub-block scale /
// offset) and the products run on int8 mma.sync (m16n8k32; Q6_K, with two 16-wide scales per sub-block,
// uses m16n8k16). Each int32 sub-block result is scaled in fp32: y += d_w d_x dot + c_w * d_x * sum(q_x),
// exactly the decode path's arithmetic. Block 128 rows x BN tokens, 8 warps as 4 (rows) x 2 (tokens).
__device__ __forceinline__ void mma_k32(int (&c)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void mma_k16(int (&c)[4], int a0, int a1, int b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}
// exact int -> float for |c| < 2^22 without the quarter-rate I2F: one integer add and one float add
__device__ __forceinline__ float i2f_fast(int c) { return __int_as_float(c + 0x4B400000) - 12582912.f; }
constexpr int MQ_LD = 64 + 16;   // int8 row stride in shared memory (conflict-free fragment loads)
template <int TW, int BN>
__global__ void __launch_bounds__(256) mmq_kernel(GemmArgs a) {
    constexpr int NT = BN / 16;                 // 8-token n-tiles per warp (warp covers BN/2 tokens)
    constexpr bool OFF = HAS_OFFSET<TW>, Q6 = TW == T_Q6_K;
    __shared__ __align__(16) int8_t wq[GBM][MQ_LD];
    __shared__ __align__(16) int8_t xq[BN][MQ_LD];
    __shared__ float wd[GBM][2][2], wc[GBM][2], xd[BN][2], xs[BN][2];
    int e = 0, s0, cnt;
    if (a.tiles) { const int4 t = a.tiles[blockIdx.y]; if (t.z <= 0) return; e = t.x; s0 = t.y; cnt = t.z; }
    else { s0 = blockIdx.y * BN; cnt = min(BN, a.n - s0); }
    const int r0 = blockIdx.x * GBM, tid = threadIdx.x, warp = tid / 32, lane = tid % 32, wm = warp % 4, wn = warp / 4;
    const int g = lane >> 2, tig = lane & 3;
    const uint8_t *W = a.W + (size_t)e * a.ebytes;
    const int wr = tid >> 1, wsub = tid & 1;
    const uint8_t *wrow = r0 + wr < a.rows ? W + (size_t)(r0 + wr) * a.rb : nullptr;
    const int xt = tid >> 1, xsub = tid & 1;
    const bool xact = tid < BN * 2;
    int xrow = -1;
    if (xact && xt < cnt) { const int s = s0 + xt; xrow = a.gather ? a.gather[s] : s; }
    float acc[2][NT][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int k = 0; k < 4; k++) acc[i][j][k] = 0.f;
    I32 wv; XRec xv;
    auto fetch = [&](int kb) {
        if (wrow) decode32i<TW>(wrow + (size_t)((kb * 2 + wsub) / Q<TW>::SUBS) * Q<TW>::BYTES, (kb * 2 + wsub) % Q<TW>::SUBS, wv);
        if (xrow >= 0) xv = ((const XRec *)a.x)[(size_t)xrow * a.ldx + kb * 2 + xsub];
    };
    auto stash = [&]() {
        int4 *wd4 = (int4 *)&wq[wr][wsub * 32];
        if (wrow) {
            wd4[0] = make_int4(wv.q[0], wv.q[1], wv.q[2], wv.q[3]); wd4[1] = make_int4(wv.q[4], wv.q[5], wv.q[6], wv.q[7]);
            wd[wr][wsub][0] = wv.d[0]; wd[wr][wsub][1] = wv.d[1]; wc[wr][wsub] = OFF ? wv.c[0] : 0.f;
        } else { wd4[0] = wd4[1] = make_int4(0, 0, 0, 0); wd[wr][wsub][0] = wd[wr][wsub][1] = 0.f; wc[wr][wsub] = 0.f; }
        if (xact) {
            int4 *xd4 = (int4 *)&xq[xt][xsub * 32];
            if (xrow >= 0) {
                xd4[0] = *(const int4 *)xv.q; xd4[1] = *(const int4 *)(xv.q + 4);
                xd[xt][xsub] = xv.d; xs[xt][xsub] = xv.d * (float)(xv.s8[0] + xv.s8[1] + xv.s8[2] + xv.s8[3]);
            } else { xd4[0] = xd4[1] = make_int4(0, 0, 0, 0); xd[xt][xsub] = 0.f; xs[xt][xsub] = 0.f; }
        }
    };
    fetch(0);
    stash();
    __syncthreads();
    const int nk = a.cols / GBK;
    for (int kb = 0; kb < nk; kb++) {
        if (kb + 1 < nk) fetch(kb + 1);
#pragma unroll
        for (int sb = 0; sb < 2; sb++) {
            int af[2][4];
            float dw[2][2][2], cw[2][2];   // [mtile][row g / g+8][half]
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int ra = wm * 32 + i * 16 + g;
                af[i][0] = *(const int *)&wq[ra][sb * 32 + tig * 4];
                af[i][1] = *(const int *)&wq[ra + 8][sb * 32 + tig * 4];
                af[i][2] = *(const int *)&wq[ra][sb * 32 + 16 + tig * 4];
                af[i][3] = *(const int *)&wq[ra + 8][sb * 32 + 16 + tig * 4];
#pragma unroll
                for (int h = 0; h < 2; h++) { dw[i][0][h] = wd[ra][sb][h]; dw[i][1][h] = wd[ra + 8][sb][h]; }
                cw[i][0] = wc[ra][sb]; cw[i][1] = wc[ra + 8][sb];
            }
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const int tb = wn * (BN / 2) + j * 8;
                const int b0 = *(const int *)&xq[tb + g][sb * 32 + tig * 4], b1 = *(const int *)&xq[tb + g][sb * 32 + 16 + tig * 4];
                const float xd0 = xd[tb + tig * 2][sb], xd1 = xd[tb + tig * 2 + 1][sb];
                float xs0 = 0.f, xs1 = 0.f;
                if (OFF) { xs0 = xs[tb + tig * 2][sb]; xs1 = xs[tb + tig * 2 + 1][sb]; }
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    if constexpr (Q6) {
                        int c0[4], c1[4];
                        mma_k16(c0, af[i][0], af[i][1], b0);
                        mma_k16(c1, af[i][2], af[i][3], b1);
                        acc[i][j][0] += (dw[i][0][0] * i2f_fast(c0[0]) + dw[i][0][1] * i2f_fast(c1[0])) * xd0;
                        acc[i][j][1] += (dw[i][0][0] * i2f_fast(c0[1]) + dw[i][0][1] * i2f_fast(c1[1])) * xd1;
                        acc[i][j][2] += (dw[i][1][0] * i2f_fast(c0[2]) + dw[i][1][1] * i2f_fast(c1[2])) * xd0;
                        acc[i][j][3] += (dw[i][1][0] * i2f_fast(c0[3]) + dw[i][1][1] * i2f_fast(c1[3])) * xd1;
                    } else {
                        int c[4];
                        mma_k32(c, af[i][0], af[i][1], af[i][2], af[i][3], b0, b1);
                        acc[i][j][0] += dw[i][0][0] * xd0 * i2f_fast(c[0]);
                        acc[i][j][1] += dw[i][0][0] * xd1 * i2f_fast(c[1]);
                        acc[i][j][2] += dw[i][1][0] * xd0 * i2f_fast(c[2]);
                        acc[i][j][3] += dw[i][1][0] * xd1 * i2f_fast(c[3]);
                        if (OFF) {
                            acc[i][j][0] += cw[i][0] * xs0; acc[i][j][1] += cw[i][0] * xs1;
                            acc[i][j][2] += cw[i][1] * xs0; acc[i][j][3] += cw[i][1] * xs1;
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (kb + 1 < nk) { stash(); __syncthreads(); }
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int m = wm * 32 + i * 16 + g + (k >= 2 ? 8 : 0), n = wn * (BN / 2) + j * 8 + tig * 2 + (k & 1);
                if (n >= cnt || r0 + m >= a.rows) continue;
                const int s = s0 + n, dst = a.scatter ? a.scatter[s] : s;
                a.y[(size_t)dst * a.ldy + r0 + m] = a.scale * acc[i][j][k];
            }
}
