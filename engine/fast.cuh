// Quartz fast path. Activations that feed a quantized matrix are stored as int8 records (XRec, one per
// 32 values, as in llama.cpp's q8_1) and multiplied with dp4a; producers write those records directly
// so that no separate quantize pass is needed. Kernels are fused per stage of the layer:
//   hc mix   : norm_quant (+ the previous combine) -> down (split-K, atomics) -> up_mix (silu, up, mix, quant)
//   DeltaNet : qkvz, ba matvecs -> gdn (conv, silu, l2 norm, delta rule, gated norm, quant) -> ssm_out
//   MoE      : router (f16, + shared-expert gate row) -> gateup (top-8, 8 experts + shared, quant) -> down (9 slots summed)
#pragma once
#include "kernels.cuh"
#include "quants_int.cuh"

// Deterministic split-K for the mixer down projections: split k writes its partial to lo + k * LO_ST,
// the consumers sum the KSPL partials.
constexpr int KSPL = 8, LO_LD = 260, LO_ST = 8 * LO_LD;   // per split: 8 tokens x 260

struct __align__(16) XRec {
    int q[8];       // 32 x int8
    short s8[4];    // sums of q over each group of 8
    float d;        // x ~= d * q
    int pad;
};
static_assert(sizeof(XRec) == 48, "XRec layout");

// The 32 lanes of a warp hold 32 consecutive values; write their record.
__device__ __forceinline__ void warp_quant(float v, XRec *r) {
    const int lane = threadIdx.x & 31;
    const float amax = warp_max(fabsf(v));
    const float d = amax / 127.f;
    const int q = d > 0.f ? __float2int_rn(v / d) : 0;
    ((int8_t *)r->q)[lane] = (int8_t)q;
    int g = q;
    g += __shfl_xor_sync(0xffffffff, g, 1); g += __shfl_xor_sync(0xffffffff, g, 2); g += __shfl_xor_sync(0xffffffff, g, 4);
    if (lane % 8 == 0) r->s8[lane / 8] = (short)g;
    if (lane == 0) r->d = d;
}
__global__ void quant_kernel(const float *x, XRec *out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32, so whole warps exit together
    warp_quant(x[i], out + i / 32);
}

// dot(decoded weight sub-block, activation record)
template <int T>
__device__ __forceinline__ float wdot(const I32 &w, const XRec *xp) {
    const int4 x0 = *(const int4 *)xp->q, x1 = *(const int4 *)(xp->q + 4), x2 = *(const int4 *)xp->s8;
    int s0 = __dp4a(w.q[0], x0.x, 0); s0 = __dp4a(w.q[1], x0.y, s0); s0 = __dp4a(w.q[2], x0.z, s0); s0 = __dp4a(w.q[3], x0.w, s0);
    int s1 = __dp4a(w.q[4], x1.x, 0); s1 = __dp4a(w.q[5], x1.y, s1); s1 = __dp4a(w.q[6], x1.z, s1); s1 = __dp4a(w.q[7], x1.w, s1);
    float v = w.d[0] * s0 + w.d[1] * s1;
    if constexpr (HAS_OFFSET<T>)
        v += w.c[0] * (short)x2.x + w.c[1] * (x2.x >> 16) + w.c[2] * (short)x2.y + w.c[3] * (x2.y >> 16);
    return __int_as_float(x2.z) * v;
}
template <int T> __device__ __forceinline__ void wdec(const uint8_t *row, int j, I32 &w) {
    decode32i<T>(row + (size_t)(j / Q<T>::SUBS) * Q<T>::BYTES, j % Q<T>::SUBS, w);
}

// ---------------- generic int8 matvec ----------------
// y[b][r] = scale * sum_j W[r] . x[b][j]. LPR lanes share a row (LPR = 32, 16, 8 for >= 1024, 512, 256
// columns), a warp covers RPW passes of 32/LPR rows. blockIdx.y splits the columns (ksub sub-blocks each);
// mode 0 store, 1 accumulate, 2 atomicAdd (split-K, y zeroed by the caller), 3 store + DeltaNet causal
// conv (kernel 4) + silu on rows < LIN_CONV over the nb tokens in order (cw [ch][4], cst [3][LIN_CONV]).
template <int T, int B, int LPR, int RPW>
__global__ void __launch_bounds__(256)
mvq_kernel(const uint8_t *__restrict__ W, size_t rb, int rows, int nsub, int ksub, const XRec *__restrict__ x,
           int nb, float *__restrict__ y, int ldy, float scale, int mode, const float *cw, float *cst, int kstride, float *csnap) {
    constexpr int G = 32 / LPR;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, grp = lane / LPR, sl = lane % LPR;
    const int rbase = (blockIdx.x * 8 + warp) * RPW * G;
    const int k0 = blockIdx.y * ksub, k1 = min(nsub, k0 + ksub);
    float acc[RPW][B];
#pragma unroll
    for (int p = 0; p < RPW; p++)
#pragma unroll
        for (int b = 0; b < B; b++) acc[p][b] = 0.f;
    for (int j = k0 + sl; j < k1; j += LPR) {
#pragma unroll
        for (int p = 0; p < RPW; p++) {
            const int r = rbase + p * G + grp;
            if (r < rows) {
                I32 w;
                wdec<T>(W + (size_t)r * rb, j, w);
#pragma unroll
                for (int b = 0; b < B; b++)
                    if (b < nb) acc[p][b] += wdot<T>(w, x + (size_t)b * nsub + j);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < RPW; p++) {
#pragma unroll
        for (int b = 0; b < B; b++) {
#pragma unroll
            for (int o = LPR / 2; o > 0; o >>= 1) acc[p][b] += __shfl_xor_sync(0xffffffff, acc[p][b], o);
            acc[p][b] *= scale;
        }
        const int r = rbase + p * G + grp;
        if (sl != 0 || r >= rows) continue;
        if (mode == 3 && r < LIN_CONV) {
            float s0 = cst[r], s1 = cst[LIN_CONV + r], s2 = cst[2 * LIN_CONV + r];
            const float w0 = cw[r * 4], w1 = cw[r * 4 + 1], w2 = cw[r * 4 + 2], w3 = cw[r * 4 + 3];
#pragma unroll
            for (int b = 0; b < B; b++) {
                if (b >= nb) break;
                const float xv = acc[p][b];
                y[(size_t)b * ldy + r] = siluf_(w0 * s0 + w1 * s1 + w2 * s2 + w3 * xv);
                s0 = s1; s1 = s2; s2 = xv;
                if (csnap && b < nb - 1) { float *sn = csnap + (size_t)b * 3 * LIN_CONV; sn[r] = s0; sn[LIN_CONV + r] = s1; sn[2 * LIN_CONV + r] = s2; }
            }
            cst[r] = s0; cst[LIN_CONV + r] = s1; cst[2 * LIN_CONV + r] = s2;
            continue;
        }
#pragma unroll
        for (int b = 0; b < B; b++) {
            if (b >= nb) break;
            float *d = y + (size_t)blockIdx.y * kstride + (size_t)b * ldy + r;
            if (mode == 0 || mode == 3) *d = acc[p][b]; else if (mode == 1) *d += acc[p][b]; else atomicAdd(d, acc[p][b]);
        }
    }
}

// ---------------- f16 weights x fp32 activations (router, PLE projections) ----------------
template <int B>
__global__ void __launch_bounds__(256)
mvh_kernel(const __half *__restrict__ W, int rows, int cols, const float *__restrict__ x, int ldx, int nb,
           float *__restrict__ y, int ldy, const int *gate_pos = nullptr) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = blockIdx.x * 8 + warp;
    if (r >= rows) return;
    // QSA query projection: not needed while every row still attends densely (<= 512 visible blocks)
    if (gate_pos && (gate_pos[nb - 1] + 1) / 4 <= 512) return;
    float acc[B];
#pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.f;
    const __half *wr = W + (size_t)r * cols;
    for (int c = lane * 8; c < cols; c += 256) {
        const uint4 wv = *(const uint4 *)(wr + c);
        const __half2 *h2 = (const __half2 *)&wv;
        float w[8];
#pragma unroll
        for (int i = 0; i < 4; i++) { const float2 f = __half22float2(h2[i]); w[2*i] = f.x; w[2*i+1] = f.y; }
#pragma unroll
        for (int b = 0; b < B; b++) {
            if (b >= nb) break;
            const float4 a = *(const float4 *)(x + (size_t)b * ldx + c), e = *(const float4 *)(x + (size_t)b * ldx + c + 4);
            acc[b] += w[0]*a.x + w[1]*a.y + w[2]*a.z + w[3]*a.w + w[4]*e.x + w[5]*e.y + w[6]*e.z + w[7]*e.w;
        }
    }
#pragma unroll
    for (int b = 0; b < B; b++) {
        if (b >= nb) break;
        const float s = warp_sum(acc[b]);
        if (lane == 0) y[(size_t)b * ldy + r] = s;
    }
}

// ---------------- hyper-connection mixer ----------------
// Optional combine (res += out * 2 sigmoid(inj[s])), then per-stream rmsnorm * w -> xn (fp32) and xq (int8).
// Grid nb*4 (token, stream), 1024 threads.
__global__ void __launch_bounds__(1024)
norm_quant_kernel(float *res, const float *out, const float *inj, const float *w, float *xn, XRec *xq, int nsp = KSPL) {
    __shared__ float sh[32];
    const int b = blockIdx.x / HC, s = blockIdx.x % HC, t = threadIdx.x;
    const size_t base = (size_t)b * HCD + s * D;
    float c = 0.f;
    if (out) {
        float iv = 0.f;
        for (int k = 0; k < nsp; k++) iv += inj[k * LO_ST + b * LO_LD + s];
        c = 2.f * sigmoidf_(iv);
    }
    float v[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int idx = t + i * 1024;
        float x = res[base + idx];
        if (out) { x += out[(size_t)b * D + idx] * c; res[base + idx] = x; }
        v[i] = x; ss += x * x;
    }
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / D + EPS);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int idx = t + i * 1024;
        const float y = v[i] * r * w[s * D + idx];
        xn[base + idx] = y;
        warp_quant(y, xq + (base + idx) / 32);
    }
}
// plain combine (used where the next consumer is not a mixer norm: PLE, split hand-off, MTP)
__global__ void combine_kernel(float *res, const float *out, const float *inj, int nb, int nsp = KSPL) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb * HCD) return;
    const int b = i / HCD, s = (i % HCD) / D;
    float iv = 0.f;
    for (int k = 0; k < nsp; k++) iv += inj[k * LO_ST + b * LO_LD + s];
    res[i] += out[(size_t)b * D + i % D] * 2.f * sigmoidf_(iv);
}
// up projection + gated stream mean. Block = 32 output columns i0..i0+31 = 128 rows of W_up (4 streams).
// lo [nb][ldlo] holds the down projection (first 256 = low rank). Writes mixed (fp32) and mq (int8).
template <int T, int B>
__global__ void __launch_bounds__(256)
up_mix_kernel(const uint8_t *__restrict__ W, size_t rb, const float *lo, const float *xn, int nb,
              float *mixed, XRec *mq) {
    __shared__ XRec xs[B][8];
    __shared__ float g[B][HC][32];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32, i0 = blockIdx.x * 32;
    // weights first: they do not depend on the prologue, so their DRAM latency overlaps it
    const int s = warp / 2, grp = lane / 8, sl = lane % 8;
    I32 wv[4];
#pragma unroll
    for (int p = 0; p < 4; p++) wdec<T>(W + (size_t)(s * D + i0 + (warp % 2) * 16 + p * 4 + grp) * rb, sl, wv[p]);
    for (int b = 0; b < nb; b++) {
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < KSPL; k++) v += lo[k * LO_ST + b * LO_LD + t];
        warp_quant(siluf_(v), &xs[b][warp]);
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; p++) {
        const int k = (warp % 2) * 16 + p * 4 + grp;
        const I32 &w = wv[p];
#pragma unroll
        for (int b = 0; b < B; b++) {
            if (b >= nb) break;
            float a = wdot<T>(w, &xs[b][sl]);
            a += __shfl_xor_sync(0xffffffff, a, 4); a += __shfl_xor_sync(0xffffffff, a, 2); a += __shfl_xor_sync(0xffffffff, a, 1);
            if (sl == 0) g[b][s][k] = a;
        }
    }
    __syncthreads();
    const int b = warp, i = i0 + lane;
    if (b < nb) {
        float m = 0.f;
#pragma unroll
        for (int k = 0; k < HC; k++) m += xn[(size_t)b * HCD + k * D + i] * sigmoidf_(g[b][k][lane]);
        m *= 1.f / HC;
        mixed[(size_t)b * D + i] = m;
        warp_quant(m, mq + ((size_t)b * D + i0) / 32);
    }
}

// ---------------- Gated DeltaNet, one block per value head ----------------
// conv (kernel 4) + silu on this head's 384 channels, L2 norm of q/k, the delta rule over nb tokens,
// then rmsnorm(o) * w * sigmoid(z) quantized to yq [nb][128 records]. State st[h][col][row].
// 1024 threads: warp w owns value columns 4w..4w+3, lane holds rows lane + 32 r.
constexpr int QKVZ = LIN_CONV + LIN_V;  // 12288
__global__ void __launch_bounds__(1024)
gdn_kernel(const float *qkvz, const float *ba, const float *dt_bias, const float *A,
           float *state, const float *normw, int nb, XRec *yq, float *snap) {
    __shared__ float sq[8][128], sk[8][128], sv[8][128], so[8][128];
    const int h = blockIdx.x, kh = h % LIN_KH, t = threadIdx.x, warp = t / 32, lane = t % 32;
    if (t < 384) {   // qkvz rows < LIN_CONV already hold conv + silu (mvq mode 3)
        const int part = t / 128, i = t % 128;
        const int c = part == 0 ? kh * LIN_DK + i : part == 1 ? LIN_QK + kh * LIN_DK + i : 2 * LIN_QK + h * LIN_DV + i;
        float *dst = part == 0 ? &sq[0][0] : part == 1 ? &sk[0][0] : &sv[0][0];
        for (int b = 0; b < nb; b++) dst[b * 128 + i] = qkvz[(size_t)b * QKVZ + c];
    }
    __syncthreads();
    if (warp < 2 * nb) {   // l2 norm: x / sqrt(sum x^2 + eps)
        float *v = (warp % 2 == 0 ? &sq[0][0] : &sk[0][0]) + (warp / 2) * 128;
        float ss = 0.f;
#pragma unroll
        for (int r = 0; r < 4; r++) ss += v[lane + 32 * r] * v[lane + 32 * r];
        const float sc = rsqrtf(warp_sum(ss) + EPS);
#pragma unroll
        for (int r = 0; r < 4; r++) v[lane + 32 * r] *= sc;
    }
    __syncthreads();
    float S[4][4];
    float *st = state + (size_t)h * LIN_DV * LIN_DK;
#pragma unroll
    for (int cc = 0; cc < 4; cc++)
#pragma unroll
        for (int r = 0; r < 4; r++) S[cc][r] = st[(warp * 4 + cc) * LIN_DK + lane + 32 * r];
    const float dtb = dt_bias[h], Ah = A[h];
    for (int b = 0; b < nb; b++) {
        const float decay = expf(softplusf_(ba[b * 64 + 32 + h] + dtb) * Ah), beta = sigmoidf_(ba[b * 64 + h]);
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
        if (snap && b < nb - 1) {   // state after row b (speculative rollback; the last row is the live state)
            float *sn = snap + (size_t)b * LIN_VH * LIN_DV * LIN_DK + (size_t)h * LIN_DV * LIN_DK;
#pragma unroll
            for (int cc = 0; cc < 4; cc++)
#pragma unroll
                for (int r = 0; r < 4; r++) sn[(warp * 4 + cc) * LIN_DK + lane + 32 * r] = S[cc][r];
        }
    }
#pragma unroll
    for (int cc = 0; cc < 4; cc++)
#pragma unroll
        for (int r = 0; r < 4; r++) st[(warp * 4 + cc) * LIN_DK + lane + 32 * r] = S[cc][r];
    __syncthreads();
    if (warp < 4 * nb) {
        const int b = warp / 4, part = warp % 4;
        float ss = 0.f;
#pragma unroll
        for (int r = 0; r < 4; r++) ss += so[b][lane + 32 * r] * so[b][lane + 32 * r];
        const float rn = rsqrtf(warp_sum(ss) / LIN_DV + EPS);
        const int d = part * 32 + lane;
        const float z = qkvz[(size_t)b * QKVZ + LIN_CONV + h * LIN_DV + d];
        warp_quant(so[b][d] * rn * normw[d] * sigmoidf_(z), yq + (size_t)b * (LIN_V / 32) + h * 4 + part);
    }
}

// ---------------- attention (dense, short context) ----------------
// As attn_dense_kernel, but the gated output is written as int8 records for wo.
__global__ void attn_dense_q_kernel(const float *q, const __half *Kc, const __half *Vc, const int *pos, const float *qfull,
                                    float *scores, int max_ctx, XRec *outq, const int *sel_cnt = nullptr, const int *sel = nullptr, int sel_ld = 0) {
    __shared__ float sh[32];
    __shared__ float qs[AHD];
    __shared__ float red[8];
    const int b = blockIdx.x / AH, h = blockIdx.x % AH, kh = h / (AH / AKV), d = threadIdx.x;
    qs[d] = q[((size_t)b * AH + h) * AHD + d];
    __syncthreads();
    // cells: [0, pos] (dense) or the selected blocks (4 cells each) plus the incomplete tail
    const int p = pos[b], ns = sel_cnt ? sel_cnt[b] : -1;
    const int n = ns < 0 ? p + 1 : ns * 4 + (p + 1) % 4;
    const int *sl = sel ? sel + (size_t)b * sel_ld : nullptr;
    auto cell_g = [&](int t) { return ns < 0 ? t : t < ns * 4 ? sl[t / 4] * 4 + t % 4 : p - (t - ns * 4); };
    // the cell list staged in shared memory (selection: 2048 + tail; dense rows only reach this with QSA off)
    constexpr int CL_MAX = 2056;
    __shared__ int cl[CL_MAX];
    const bool staged = n <= CL_MAX;
    if (staged) { for (int t = d; t < n; t += AHD) cl[t] = cell_g(t); __syncthreads(); }
    auto cell = [&](int t) { return staged ? cl[t] : cell_g(t); };
    float *sc = scores + (size_t)blockIdx.x * max_ctx;
    const int lane = d % 32, warp = d / 32;
    float mx = -INFINITY;
    for (int t = warp; t < n; t += 8) {
        const __half2 *kr = (const __half2 *)(Kc + ((size_t)cell(t) * AKV + kh) * AHD);
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) { const float2 kk = __half22float2(kr[lane + 32 * e]); s += qs[2 * (lane + 32 * e)] * kk.x + qs[2 * (lane + 32 * e) + 1] * kk.y; }
        s = warp_sum(s) * rsqrtf((float)AHD);
        if (lane == 0) sc[t] = s;
        mx = fmaxf(mx, s);
    }
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; i++) mx = fmaxf(mx, red[i]);
    float sum = 0.f;
    for (int t = d; t < n; t += AHD) { const float e = expf(sc[t] - mx); sc[t] = e; sum += e; }
    __syncthreads();
    sum = block_sum(sum, sh);
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;   // independent chains: 4 V loads in flight
    const __half *vb = Vc + (size_t)kh * AHD + d;
    int t = 0;
    for (; t + 4 <= n; t += 4) {
        const int c0 = cell(t), c1 = cell(t + 1), c2 = cell(t + 2), c3 = cell(t + 3);
        o0 += sc[t] * __half2float(vb[(size_t)c0 * AKV * AHD]); o1 += sc[t + 1] * __half2float(vb[(size_t)c1 * AKV * AHD]);
        o2 += sc[t + 2] * __half2float(vb[(size_t)c2 * AKV * AHD]); o3 += sc[t + 3] * __half2float(vb[(size_t)c3 * AKV * AHD]);
    }
    for (; t < n; t++) o0 += sc[t] * __half2float(vb[(size_t)cell(t) * AKV * AHD]);
    const float o = (o0 + o1) + (o2 + o3);
    const float g = qfull[(size_t)b * AH * 2 * AHD + h * 2 * AHD + AHD + d];
    warp_quant(o / sum * sigmoidf_(g), outq + ((size_t)b * AH * AHD + h * AHD + warp * 32) / 32);
}

// ---------------- MoE ----------------
// Gate/up of the 8 routed experts of each token plus the shared expert. Grid (16 row blocks, nb*8 + 1).
// Routed slot (b, k): the block recomputes token b's top-8 from the 257 router logits (softmax, top-8,
// renormalized = exp(l - lmax) / sum over the 8) and takes the k-th. Row block = 32 rows -> one h record.
// The last slot is the shared expert for all nb tokens, scaled by sigmoid(logit 256).
template <int TE, int TS, int B>
__global__ void __launch_bounds__(256)
moe_gateup_kernel(const uint8_t *Wg, const uint8_t *Wu, size_t rbe, const uint8_t *Sg, const uint8_t *Su, size_t rbs,
                  const float *logits, const XRec *x, int nb, int *ids, float *wts, XRec *hq) {
    __shared__ int s_e;
    __shared__ float hv[B][32];
    const int slot = blockIdx.y, blk = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const bool shared = slot == nb * NE_USED;
    if (!shared && warp == 0) {
        const int b = slot / NE_USED, kk = slot % NE_USED;
        const float *lg = logits + (size_t)b * (NE + 1);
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
        if (lane == 0) {
            s_e = sel_i[kk];
            if (blk == 0) { ids[slot] = sel_i[kk]; wts[slot] = expf(sel_v[kk] - sel_v[0]) / tot; }
        }
    }
    __syncthreads();
    const int nt = shared ? nb : 1, b0 = shared ? 0 : slot / NE_USED;
#pragma unroll
    for (int p = 0; p < 4; p++) {
        const int r = blk * 32 + warp * 4 + p;
        float g[B], u[B];
#pragma unroll
        for (int b = 0; b < B; b++) g[b] = u[b] = 0.f;
        if (shared) {
            const uint8_t *wg = Sg + (size_t)r * rbs, *wu = Su + (size_t)r * rbs;
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                const int j = lane + 32 * jj;
                I32 a, c; wdec<TS>(wg, j, a); wdec<TS>(wu, j, c);
#pragma unroll
                for (int b = 0; b < B; b++) if (b < nb) { g[b] += wdot<TS>(a, x + (size_t)b * 64 + j); u[b] += wdot<TS>(c, x + (size_t)b * 64 + j); }
            }
        } else {
            const size_t eo = ((size_t)s_e * FF + r);
            const uint8_t *wg = Wg + eo * rbe, *wu = Wu + eo * rbe;
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                const int j = lane + 32 * jj;
                I32 a, c; wdec<TE>(wg, j, a); wdec<TE>(wu, j, c);
                g[0] += wdot<TE>(a, x + (size_t)b0 * 64 + j); u[0] += wdot<TE>(c, x + (size_t)b0 * 64 + j);
            }
        }
#pragma unroll
        for (int b = 0; b < B; b++) {
            if (b >= nt) break;
            const float gg = warp_sum(g[b]), uu = warp_sum(u[b]);
            if (lane == 0) {
                float hval = siluf_(gg) * uu;
                if (shared) hval *= sigmoidf_(logits[(size_t)b * (NE + 1) + NE]);
                hv[b][warp * 4 + p] = hval;
            }
        }
    }
    __syncthreads();
    if (warp < nt) {
        const size_t rec = shared ? ((size_t)(nb * NE_USED + warp) * 16 + blk) : ((size_t)slot * 16 + blk);
        warp_quant(hv[warp][lane], hq + rec);
    }
}
// Down projections of the 9 slots of token blockIdx.y, weighted and summed. Warp per output row.
template <int TE, int TS>
__global__ void __launch_bounds__(256)
moe_down_kernel(const uint8_t *Wd, size_t rbd, const uint8_t *Sd, size_t rbs, const int *ids, const float *wts,
                const XRec *hq, int nb, float *out) {
    __shared__ int se[NE_USED];
    __shared__ float sw[NE_USED];
    const int b = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = blockIdx.x * 8 + warp;
    if (threadIdx.x < NE_USED) { se[threadIdx.x] = ids[b * NE_USED + threadIdx.x]; sw[threadIdx.x] = wts[b * NE_USED + threadIdx.x]; }
    __syncthreads();
    float acc = 0.f;
    for (int it = lane; it < (NE_USED + 1) * 16; it += 32) {
        const int s = it / 16, j = it % 16;
        I32 w;
        if (s < NE_USED) {
            wdec<TE>(Wd + ((size_t)se[s] * D + r) * rbd, j, w);
            acc += sw[s] * wdot<TE>(w, hq + (size_t)(b * NE_USED + s) * 16 + j);
        } else {
            wdec<TS>(Sd + (size_t)r * rbs, j, w);
            acc += wdot<TS>(w, hq + (size_t)(nb * NE_USED + b) * 16 + j);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) out[(size_t)b * D + r] = acc;
}

// ---- expert-deduplicated MoE for 2..8 rows (speculative verify): each distinct expert is read once ----
// Unique-expert table written by block (0, 0) of the gate/up kernel for the down kernel.
struct MoeU { int nu; int e[64]; float w[64][8]; unsigned char k[64][8]; };   // k = slot of the expert in token b (255 = unused)
// Grid (16, nb*8 + 1): block y < nu handles distinct expert y for every token that routes to it; the last
// y is the shared expert; blocks in between exit. Each block routes all nb tokens (warp b = token b).
template <int TE, int TS, int B>
__global__ void __launch_bounds__(256)
moe_gateup_u_kernel(const uint8_t *Wg, const uint8_t *Wu, size_t rbe, const uint8_t *Sg, const uint8_t *Su, size_t rbs,
                    const float *logits, const XRec *x, int nb, int *ids, float *wts, XRec *hq, MoeU *mu) {
    __shared__ int s_id[B][NE_USED];
    __shared__ float s_w[B][NE_USED];
    __shared__ unsigned s_bits[NE / 32];
    __shared__ int s_e, s_nu;
    __shared__ float hv[B][32];
    const int slot = blockIdx.y, blk = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const bool shared = slot == nb * NE_USED;
    if (threadIdx.x < NE / 32) s_bits[threadIdx.x] = 0u;
    __syncthreads();
    if (warp < nb) {
        const float *lg = logits + (size_t)warp * (NE + 1);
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
            s_id[warp][lane] = id; s_w[warp][lane] = w;
            atomicOr(&s_bits[id / 32], 1u << (id % 32));
            if (blk == 0 && slot == 0) { ids[warp * NE_USED + lane] = id; wts[warp * NE_USED + lane] = w; }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int c = 0, e = -1;
        for (int i = 0; i < NE / 32; i++) {
            const int pc = __popc(s_bits[i]);
            if (e < 0 && slot < c + pc) { unsigned m = s_bits[i]; for (int q = slot - c; q > 0; q--) m &= m - 1; e = i * 32 + __ffs(m) - 1; }
            c += pc;
        }
        s_nu = c; s_e = e;
    }
    __syncthreads();
    if (blk == 0 && slot == 0) {   // table for the down kernel
        for (int u = threadIdx.x; u < 64; u += blockDim.x) {
            int e = -1, c = 0;
            if (u < s_nu)
                for (int i = 0; i < NE / 32 && e < 0; i++) {
                    const int pc = __popc(s_bits[i]);
                    if (u < c + pc) { unsigned m = s_bits[i]; for (int q = u - c; q > 0; q--) m &= m - 1; e = i * 32 + __ffs(m) - 1; }
                    c += pc;
                }
            mu->e[u] = e;
            for (int b = 0; b < 8; b++) {
                unsigned char kk = 255; float w = 0.f;
                if (e >= 0 && b < nb) for (int k = 0; k < NE_USED; k++) if (s_id[b][k] == e) { kk = k; w = s_w[b][k]; }
                mu->k[u][b] = kk; mu->w[u][b] = w;
            }
        }
        if (threadIdx.x == 0) mu->nu = s_nu;
    }
    if (!shared && slot >= s_nu) return;
    const int e = s_e;
    // token b's slot for this expert (or -1)
    int kb[B];
#pragma unroll
    for (int b = 0; b < B; b++) {
        kb[b] = -1;
        if (!shared && b < nb)
#pragma unroll
            for (int k = 0; k < NE_USED; k++) if (s_id[b][k] == e) kb[b] = k;
    }
#pragma unroll
    for (int p = 0; p < 4; p++) {
        const int r = blk * 32 + warp * 4 + p;
        float g[B], u[B];
#pragma unroll
        for (int b = 0; b < B; b++) g[b] = u[b] = 0.f;
        if (shared) {
            const uint8_t *wg = Sg + (size_t)r * rbs, *wu = Su + (size_t)r * rbs;
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                const int j = lane + 32 * jj;
                I32 a, c; wdec<TS>(wg, j, a); wdec<TS>(wu, j, c);
#pragma unroll
                for (int b = 0; b < B; b++) if (b < nb) { g[b] += wdot<TS>(a, x + (size_t)b * 64 + j); u[b] += wdot<TS>(c, x + (size_t)b * 64 + j); }
            }
        } else {
            const size_t eo = ((size_t)e * FF + r);
            const uint8_t *wg = Wg + eo * rbe, *wu = Wu + eo * rbe;
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                const int j = lane + 32 * jj;
                I32 a, c; wdec<TE>(wg, j, a); wdec<TE>(wu, j, c);
#pragma unroll
                for (int b = 0; b < B; b++) if (kb[b] >= 0) { g[b] += wdot<TE>(a, x + (size_t)b * 64 + j); u[b] += wdot<TE>(c, x + (size_t)b * 64 + j); }
            }
        }
#pragma unroll
        for (int b = 0; b < B; b++) {
            if (shared ? b >= nb : kb[b] < 0) continue;
            const float gg = warp_sum(g[b]), uu = warp_sum(u[b]);
            if (lane == 0) {
                float hval = siluf_(gg) * uu;
                if (shared) hval *= sigmoidf_(logits[(size_t)b * (NE + 1) + NE]);
                hv[b][warp * 4 + p] = hval;
            }
        }
    }
    __syncthreads();
    if (warp < B && warp < nb && (shared || kb[warp] >= 0)) {
        const size_t rec = shared ? ((size_t)(nb * NE_USED + warp) * 16 + blk) : ((size_t)(warp * NE_USED + kb[warp]) * 16 + blk);
        warp_quant(hv[warp][lane], hq + rec);
    }
}
// Down: grid D/8, warp per output row, all nb tokens; each distinct expert's row is decoded once.
template <int TE, int TS, int B>
__global__ void __launch_bounds__(256)
moe_down_u_kernel(const uint8_t *Wd, size_t rbd, const uint8_t *Sd, size_t rbs, const MoeU *mu, const XRec *hq, int nb, float *out) {
    __shared__ int se[64];
    __shared__ float sw[64][B];
    __shared__ unsigned char sk[64][B];
    __shared__ int s_nu;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = blockIdx.x * 8 + warp;
    if (threadIdx.x == 0) s_nu = mu->nu;
    for (int u = threadIdx.x; u < 64; u += blockDim.x) {
        se[u] = mu->e[u];
#pragma unroll
        for (int b = 0; b < B; b++) { sw[u][b] = mu->w[u][b]; sk[u][b] = mu->k[u][b]; }
    }
    __syncthreads();
    const int nu = s_nu;
    float acc[B];
#pragma unroll
    for (int b = 0; b < B; b++) acc[b] = 0.f;
    for (int it = lane; it < (nu + 1) * 16; it += 32) {
        const int u = it / 16, j = it % 16;
        I32 w;
        if (u < nu) {
            wdec<TE>(Wd + ((size_t)se[u] * D + r) * rbd, j, w);
#pragma unroll
            for (int b = 0; b < B; b++) { const int k = sk[u][b]; if (k != 255) acc[b] += sw[u][b] * wdot<TE>(w, hq + (size_t)(b * NE_USED + k) * 16 + j); }
        } else {
            wdec<TS>(Sd + (size_t)r * rbs, j, w);
#pragma unroll
            for (int b = 0; b < B; b++) if (b < nb) acc[b] += wdot<TS>(w, hq + (size_t)(nb * NE_USED + b) * 16 + j);
        }
    }
#pragma unroll
    for (int b = 0; b < B; b++) {
        if (b >= nb) break;
        const float a = warp_sum(acc[b]);
        if (lane == 0) out[(size_t)b * D + r] = a;
    }
}

// ---------------- step bookkeeping, embedding, PLE ----------------
// pos[b] = pos0 + b; on the first card also record the tokens for the n-gram hash and embed them into
// the 4 residual streams. Grid nb, 256 threads.
template <int T>
__global__ void embed_res_kernel(const uint8_t *W, size_t rb, const int *tok, float *res) {
    const int b = blockIdx.x, t = threadIdx.x;
    const int tk = tok[b];
    if (t < 64) {
        float w[32];
        if (tk >= IMG_BASE) {
            const float4 *e = (const float4 *)(g_img + (size_t)(tk - IMG_BASE) * D + t * 32);
#pragma unroll
            for (int i = 0; i < 8; i++) { const float4 f = e[i]; w[4 * i] = f.x; w[4 * i + 1] = f.y; w[4 * i + 2] = f.z; w[4 * i + 3] = f.w; }
        } else
        dec32<T>(W + (size_t)tk * rb + (size_t)(t / QT<T>::SUBS) * QT<T>::BYTES, t % QT<T>::SUBS, w);
#pragma unroll
        for (int i = 0; i < 32; i++)
#pragma unroll
            for (int s = 0; s < HC; s++) res[(size_t)b * HCD + s * D + t * 32 + i] = w[i];
    }
}
__global__ void set_pos_kernel(const int *pos0, int *pos, int nb, unsigned long long *amax) {
    const int b = threadIdx.x;
    if (b < nb) { pos[b] = *pos0 + b; if (amax) amax[b] = 0ull; }
}
__global__ void advance_pos_kernel(int *pos0, int nb) { *pos0 += nb; }

struct PleHash { unsigned long long mult[3]; unsigned int off[PLE_HEADS], voc[PLE_HEADS]; int eos; };
// Grid nb*16 (token, head), 128 threads. table = mapped host memory (IQ4_NL rows of 128).
__global__ void ple_gather_kernel(const int *tokhist, const int *pos, const uint8_t *table, PleHash P, float *emb) {
    const int b = blockIdx.x / PLE_HEADS, h = blockIdx.x % PLE_HEADS, t = threadIdx.x;
    __shared__ unsigned long long row_s;
    if (t == 0) {
        const int p = pos[b];
        long long ctx[3]; ctx[0] = tokhist[p];
        bool cut = false;
        for (int s = 1; s < 3; s++) {
            const long long tk = (cut || p - s < 0) ? -1 : tokhist[p - s];
            cut = cut || tk < 0 || tk == P.eos;
            ctx[s] = cut ? P.eos : tk;
        }
        const int n = h < 8 ? 2 : 3;
        unsigned long long mixed = (unsigned long long)ctx[0] * P.mult[0];
        for (int j = 1; j < n; j++) mixed ^= (unsigned long long)ctx[j] * P.mult[j];
        row_s = mixed % P.voc[h] + P.off[h];
    }
    __syncthreads();
    const uint8_t *q = table + row_s * 72 + (t / 32) * 18;
    const float d = __half2float(__ushort_as_half((unsigned short)(q[0] | (q[1] << 8))));
    const int i = t % 32;
    const uint8_t byte = q[2 + (i % 16)];
    emb[(size_t)b * PLE_DIM + h * PLE_HD + t] = d * kvalues_iq4nl[i < 16 ? (byte & 15) : (byte >> 4)];
}

// ---------------- output ----------------
// Row-wise argmax over logits [nb][VOCAB] via a packed atomicMax (value bits ordered, lowest index wins ties).
__device__ __forceinline__ unsigned long long amax_key(float v, int i) {
    unsigned int u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned int)(0xFFFFFFFFu - (unsigned int)i);
}
__global__ void argmax_rows_kernel(const float *logits, int n, unsigned long long *amax) {
    const int b = blockIdx.y;
    unsigned long long best = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const unsigned long long k = amax_key(logits[(size_t)b * n + i], i);
        best = k > best ? k : best;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { const unsigned long long ok = __shfl_xor_sync(0xffffffff, best, o); best = ok > best ? ok : best; }
    if ((threadIdx.x & 31) == 0) atomicMax(amax + b, best);
}
// tok_out[b] = argmax; also appended to a mapped host ring (ring[step % ring_n]) for the host to read.
__global__ void finish_kernel(const unsigned long long *amax, int nb, int *tok_out, int *ring, int ring_n, int *step) {
    const int b = threadIdx.x;
    if (b < nb) {
        const int t = (int)(0xFFFFFFFFu - (unsigned int)(amax[b] & 0xFFFFFFFFull));
        tok_out[b] = t;
        if (ring) ring[(*step + b) % ring_n] = t;
    }
    __syncthreads();
    if (b == 0 && step) *step += nb;
}

// PLE dilated conv + silu with history snapshots after each row (as ple_conv_kernel in kernels.cuh)
__global__ void ple_conv_snap_kernel(const float *xnorm, const float *w, float *hist, const float *gated, float *res, int nb, float *snap) {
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
        if (snap && b < nb - 1)
#pragma unroll
            for (int i = 0; i < PLE_HIST; i++) snap[(size_t)b * PLE_HIST * HCD + (size_t)i * HCD + c] = hbuf[i];
    }
#pragma unroll
    for (int i = 0; i < PLE_HIST; i++) hist[(size_t)i * HCD + c] = hbuf[i];
}
