// Speculative decoding with the model's MTP block, all on the GPU.
// A step verifies [t, d1..dK] at positions P..P+K: every row is sampled from the target distribution and
// draft d_{i+1} is accepted while it equals the sample of row i (sample-and-match keeps the output
// distribution exact). Recurrent states are snapshotted after each row and rolled back to row n.
// The MTP block then catches up on the accepted rows (pairs (token_p, h_{p-1}) at position p) and its
// last real row (the new token, h of the last accepted row) yields draft 1; K-1 more single-row MTP steps
// give the rest. Drafts are greedy over the first `draft_vocab` token ids.
#pragma once
#include "fast.cuh"

constexpr int K_MAX = 3;

struct SampleParams { float temp, top_p, min_p; int top_k; unsigned long long seed; float presence; };
constexpr int SAMPLE_CAND = 1024;

__device__ __forceinline__ float rng_uniform(unsigned long long seed, unsigned long long ctr) {
    unsigned long long z = seed + ctr * 0x9E3779B97F4A7C15ull;  // splitmix64
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (z >> 40) * (1.0f / 16777216.0f);
}

// llama.cpp's default chain: top-k -> top-p (at temperature 1) -> min-p -> temperature -> draw.
// One block of 1024 threads per row; `amax` (from argmax_rows_kernel) gives the max and the greedy pick.
// Presence penalty (OpenAI/vLLM semantics, sp.presence >= 0): every token already generated in this reply
// (`seen`, marked by accept_kernel) loses sp.presence from its logit; in verify mode (mode 0) row r also
// counts the drafts before it (vtok[1..r]), which are part of its context.
__global__ void __launch_bounds__(1024)
sample_rows_kernel(const float *logits, int n, const unsigned long long *amax, const SampleParams *spp, const int *step_ctr, int *out,
                   const unsigned char *seen, const int *vtok, int mode) {
    const SampleParams sp = *spp;
    const float pp = sp.presence;
    __shared__ float cv[SAMPLE_CAND];
    __shared__ int ci[SAMPLE_CAND];
    __shared__ float shf[32];
    __shared__ int cnt;
    const int row = blockIdx.x, tid = threadIdx.x;
    const float *xr = logits + (size_t)row * n;
    const int nd = (pp > 0.f && mode == 0) ? row : 0;   // drafts preceding this row
    int dr[K_MAX]; for (int j = 0; j < K_MAX; j++) dr[j] = j < nd ? vtok[1 + j] : -1;
    auto X = [&](int i) -> float {
        if (pp <= 0.f) return xr[i];
        bool p = seen[i];
        for (int j = 0; j < nd; j++) p |= dr[j] == i;
        return p ? xr[i] - pp : xr[i];
    };
    const int greedy = (int)(0xFFFFFFFFu - (unsigned int)(amax[row] & 0xFFFFFFFFull));
    if (sp.temp <= 0.f && pp <= 0.f) { if (tid == 0) out[row] = greedy; return; }
    const float M = xr[greedy];   // unpenalized max: an upper bound of every penalized logit
    float lo = M - 30.f, hi = M, t = M - 30.f;
    for (int it = 0; it < 24; it++) {
        int c = 0;
        for (int i = tid; i < n; i += blockDim.x) c += X(i) >= t;
        c = (int)block_sum((float)c, shf);
        if (c <= SAMPLE_CAND && c >= sp.top_k) break;
        if (c > SAMPLE_CAND) lo = t; else hi = t;
        t = 0.5f * (lo + hi);
        if (it == 23 && c > SAMPLE_CAND) t = hi;
    }
    if (tid == 0) cnt = 0;
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x)
        { const float v = X(i); if (v >= t) { const int k = atomicAdd(&cnt, 1); if (k < SAMPLE_CAND) { cv[k] = v; ci[k] = i; } } }
    __syncthreads();
    const int m = min(cnt, SAMPLE_CAND);
    for (int k = m + tid; k < SAMPLE_CAND; k += blockDim.x) { cv[k] = -INFINITY; ci[k] = 0x7fffffff; }
    __syncthreads();
    for (int size = 2; size <= SAMPLE_CAND; size <<= 1)
        for (int stride = size / 2; stride > 0; stride >>= 1) {
            const int j = tid ^ stride;
            if (j > tid) {
                const bool desc = (tid & size) == 0;
                const bool after = cv[tid] < cv[j] || (cv[tid] == cv[j] && ci[tid] > ci[j]);
                if (after == desc) { const float tv = cv[tid]; cv[tid] = cv[j]; cv[j] = tv; const int ti = ci[tid]; ci[tid] = ci[j]; ci[j] = ti; }
            }
            __syncthreads();
        }
    if (tid == 0 && sp.temp <= 0.f) { out[row] = ci[0]; return; }   // greedy with a presence penalty
    if (tid == 0) {
        int k = min(sp.top_k > 0 ? sp.top_k : m, m);
        double se = 0; for (int i = 0; i < k; i++) se += exp((double)cv[i] - M);
        double cum = 0; int kp = k;
        for (int i = 0; i < k; i++) { cum += exp((double)cv[i] - M) / se; if (cum >= sp.top_p) { kp = i + 1; break; } }
        k = max(1, kp);
        if (sp.min_p > 0.f) { int km = 1; while (km < k && exp((double)cv[km] - M) >= sp.min_p) km++; k = km; }
        double z = 0; for (int i = 0; i < k; i++) z += exp(((double)cv[i] - M) / sp.temp);
        const double u = rng_uniform(sp.seed, (unsigned long long)(*step_ctr) * 64 + row) * z;
        double acc = 0; int pick = k - 1;
        for (int i = 0; i < k; i++) { acc += exp(((double)cv[i] - M) / sp.temp); if (u < acc) { pick = i; break; } }
        out[row] = ci[pick];
    }
}

// Step bookkeeping, written by the main card at the end of a step and read by both cards at the start of
// the next one (through pinned host memory: these cards have no P2P).
struct StepIO {
    int tok[8];           // next rows: [new token, d1..dK] (prefill: the chunk's tokens)
    int pos;              // position of tok[0]
    int rb;               // recurrent-state rollback: snapshot index to restore, -1 = none
};
// mode: 0 verify (nb = K + 1 rows, drafts d1..dK = vtok[1..K]), 1 last prefill chunk (all nb rows real,
// emit the sample of the last row), 2 mid prefill chunk (no head).
// Writes n (last accepted row), the new token, the ring, the next StepIO (except the drafts).
__global__ void accept_kernel(int mode, int nb, const int *samp, const int *vtok, int *nacc, int *newtok,
                              int *ring, int ring_n, int *emit_cnt, int *step_ctr, StepIO *io_next, const StepIO *io_cur, int *stats,
                              unsigned char *seen) {
    if (threadIdx.x != 0) return;
    int n = nb - 1;
    if (mode == 0) { n = 0; while (n < nb - 1 && vtok[n + 1] == samp[n]) n++; }
    *nacc = n;
    const int P = io_cur->pos;
    if (mode == 2) { io_next->pos = P + nb; io_next->rb = -1; *newtok = -1; return; }
    const int nt = samp[n];
    *newtok = nt;
    int c = *emit_cnt;
    if (mode == 0 && stats) {   // acceptance counters: [j] = steps that drafted >= j+1 tokens and reached draft j+1, [4+j] = accepted
        for (int j = 0; j < nb - 1 && j <= n; j++) { stats[j] += 1; if (j < n) stats[4 + j] += 1; }
        stats[8] += 1;
    }
    if (mode == 0) for (int i = 0; i <= n; i++) { ring[(c++) % ring_n] = samp[i]; seen[samp[i]] = 1; }
    else { ring[(c++) % ring_n] = nt; seen[nt] = 1; }
    *emit_cnt = c;
    *step_ctr += 1;
    io_next->tok[0] = nt;
    io_next->pos = P + n + 1;
    io_next->rb = (mode == 0 && n < nb - 1) ? n : -1;
}

// dst = snap[rb] if rb >= 0 (float4 copy)
__global__ void rollback_kernel(float4 *dst, const float4 *snap, size_t n4, const StepIO *io) {
    const int rb = io->rb;
    if (rb < 0) return;
    const float4 *src = snap + (size_t)rb * n4;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) dst[i] = src[i];
}

// MTP input rows. Row i (< nrows) pairs token tok_i with the trunk residual h_i (4 x 2048):
//   catch-up (single = 0): tok_i = vtok[i] for i <= n, the new token for i = n + 1 (and the padding rows
//   above), h_0 = h_pend, h_i = trunk row i - 1; position P + i.
//   single draft step (single = 1): one row, tok = *tok1, h = h1, position P + n + 1 + off.
// Out: per (row, stream) the 4096-wide [rmsnorm(e) * enorm ; rmsnorm(h_s) * hnorm] as int8 records,
// and pos[i]. Grid nrows * 4, 256 threads.
template <int T>
__global__ void __launch_bounds__(256)
mtp_prep_kernel(int single, const int *vtok, const int *newtok, const int *nacc, const StepIO *io, int off,
                const int *tok1, const float *h_pend, const float *trunk_res, const float *h1,
                const uint8_t *E, size_t erb, const float *enorm, const float *hnorm, XRec *x, int *pos) {
    __shared__ float sh[32];
    __shared__ float ev[D];
    const int i = blockIdx.x / HC, s = blockIdx.x % HC, t = threadIdx.x, warp = t / 32;
    const int n = *nacc;
    int tk; const float *h;
    if (single) { tk = *tok1; h = h1; }
    else {
        tk = i <= n ? vtok[i] : *newtok;
        h = i == 0 ? h_pend : trunk_res + (size_t)(i - 1) * HCD;
    }
    if (t == 0 && s == 0) pos[i] = single ? io->pos + n + 1 + off : io->pos + i;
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
// copy row r (= *nacc + 1, or 0 if `first`) of the MTP outputs into the single-row slots
__global__ void mtp_select_kernel(const int *nacc, int first, const XRec *mq, const float *res, XRec *mq1, float *h1) {
    const int r = first ? 0 : *nacc + 1;
    for (int k = threadIdx.x; k < D / 32 * 12; k += blockDim.x) ((int *)mq1)[k] = ((const int *)(mq + (size_t)r * (D / 32)))[k];
    for (int k = threadIdx.x; k < HCD; k += blockDim.x) h1[k] = res[(size_t)r * HCD + k];
}
// h_pend = trunk row n (the h paired with the next step's first token)
__global__ void save_hpend_kernel(const int *nacc, const float *trunk_res, float *h_pend) {
    const int n = *nacc;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < HCD; k += gridDim.x * blockDim.x) h_pend[k] = trunk_res[(size_t)n * HCD + k];
}
// draft token j (1-based) = argmax of the draft logits; also into the next verify rows
__global__ void store_draft_kernel(const unsigned long long *amax, int j, int *dtok, StepIO *io_next) {
    const int t = (int)(0xFFFFFFFFu - (unsigned int)(amax[0] & 0xFFFFFFFFull));
    dtok[0] = t;
    io_next->tok[j] = t;
}
__global__ void reset_amax_kernel(unsigned long long *amax, int n) { if (threadIdx.x < n) amax[threadIdx.x] = 0ull; }
// pos[b] = io->pos + b; tok[b] = io->tok[b] (helper card also records them for the n-gram hash)
__global__ void step_begin_kernel(const StepIO *io, int nb, int *pos, int *tok, int *tokhist) {
    const int b = threadIdx.x;
    if (b < nb) { pos[b] = io->pos + b; if (tok) tok[b] = io->tok[b]; if (tokhist) tokhist[io->pos + b] = hist_tok(io->tok[b]); }
}
