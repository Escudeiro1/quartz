// Vision encoder for Qwen4 (mmproj "qwen3vl_merger": a SigLIP-style ViT + 2x2 patch merger), the llama.cpp
// graph (tools/mtmd/models/qwen3vl.cpp) in CUDA, adapted from the qwen38 engine's encoder:
//   image (W x H, multiples of 32) -> 16x16 patches, ordered so that each 2x2 group is contiguous
//   patch embedding: a 16x16 conv for each of the 2 temporal frames (the image repeated) + bias
//   + learned 48x48 position table, bilinearly resized (align corners) to the patch grid
//   27 blocks: x += attn(LN1(x)), x += FFN(LN2(x)); 16 heads of 72 dims, 2-D rotary positions
//   (pairs p < 18 use the patch row, the rest the column), full attention, GELU (tanh) FFN
//   post LN, 4 neighbouring patches -> one 4608 vector -> mm.0 + GELU -> mm.2 -> 2048 (the LLM width)
// Memory: every weight stays in VRAM on the main card: blocks 0-8 fp16, the rest int8 (Q8R: the BF16 file
// quantized at load to Q8_0 blocks), inputs padded to multiples of 256, ~0.63 GB; GEMMs on the prefill
// fp16 tensor-core kernel with float activations (int8 weights dequantized in the kernel).
// The workspace has no memory of its own: images are encoded before a prompt's prefill, while the main
// card's prefill scratch is idle, and the buffers are placed inside those allocations. The largest
// image (merged tokens) is whatever fits there, up to llama.cpp's 4096.
#pragma once
#include "model.cuh"
#include <algorithm>

constexpr int VD = 1152, VHEADS = 16, VHD = 72, VHDP = 80, VFF = 4304, VLAYERS = 27, VPATCH = 16;
constexpr int VPOS_SIDE = 48, VMERGE = 4 * VD, VK = 3 * VPATCH * VPATCH;  // 4608, 768
constexpr int VDP = 1280, VFFP = 4352, VPK = 2 * VK;                       // padded GEMM inputs (multiples of 256)
constexpr int V_MAX_TOK = 4096;
constexpr int V_ROWS = 2048;                                               // GEMM rows per chunk

// patch n of the merged order -> (patch row, patch column)
__device__ __forceinline__ void v_patch_yx(int n, int npx, int &py, int &px) {
    const int g = n / 4, q = n % 4, gw = npx / 2;
    py = 2 * (g / gw) + q / 2; px = 2 * (g % gw) + q % 2;
}
// row of w floats (from f(c)) -> int8 records, zero-padded to wp (multiple of 32). 256 threads.
// (or, with outf, the floats themselves)
template <class F> __device__ __forceinline__ void v_quant_row(F f, int w, int wp, XRec *out, float *outf = nullptr) {
    const int warp = threadIdx.x / 32;
    if (outf) { for (int c = threadIdx.x; c < wp; c += blockDim.x) outf[c] = c < w ? f(c) : 0.f; return; }
    for (int base = 0; base < wp; base += 256) {
        if (base + warp * 32 >= wp) continue;   // warp-uniform
        const int c = base + threadIdx.x;
        warp_quant(c < w ? f(c) : 0.f, out + c / 32);
    }
}

// patches [n0, n0 + rows) -> int8 records of [patch | patch] (2 x 768: both temporal kernels see the same
// pixels). Element k: channel k / 256, kernel row (k / 16) % 16, column k % 16 (the conv weight layout).
__global__ void v_patchify_kernel(const uint8_t *img, int W, int npx, int n0, XRec *out, float *outf) {
    const int r = blockIdx.x, n = n0 + r;
    int py, px; v_patch_yx(n, npx, py, px);
    v_quant_row([&](int k) {
        k %= VK;
        const int c = k / 256, ky = (k / 16) % 16, kx = k % 16;
        const size_t i = ((size_t)(py * VPATCH + ky) * W + px * VPATCH + kx) * 3 + c;
        return ((float)img[i] / 255.f - 0.5f) / 0.5f;
    }, VPK, VPK, out + (size_t)r * (VPK / 32), outf ? outf + (size_t)r * VPK : nullptr);
}
// x[n] = conv[r] + bias + position table resized to (nph x npx), bilinear with aligned corners
__global__ void v_embed_kernel(const float *conv, const float *bias, const float *table, int nph, int npx, int n0, float *x) {
    const int r = blockIdx.x, n = n0 + r;
    int py, px; v_patch_yx(n, npx, py, px);
    const float sfy = nph > 1 ? (float)(nph - 1) / (VPOS_SIDE - 1) : (float)nph / VPOS_SIDE;
    const float sfx = npx > 1 ? (float)(npx - 1) / (VPOS_SIDE - 1) : (float)npx / VPOS_SIDE;
    const float yf = (float)py / sfy, xf = (float)px / sfx;
    int y0 = (int)floorf(yf), x0 = (int)floorf(xf);
    const int y1 = max(0, min(y0 + 1, VPOS_SIDE - 1)), x1 = max(0, min(x0 + 1, VPOS_SIDE - 1));
    y0 = max(0, min(y0, VPOS_SIDE - 1)); x0 = max(0, min(x0, VPOS_SIDE - 1));
    const float dy = fmaxf(0.f, fminf(yf - y0, 1.f)), dx = fmaxf(0.f, fminf(xf - x0, 1.f));
    const float *a = table + (size_t)(y0 * VPOS_SIDE + x0) * VD, *b = table + (size_t)(y0 * VPOS_SIDE + x1) * VD;
    const float *c = table + (size_t)(y1 * VPOS_SIDE + x0) * VD, *d = table + (size_t)(y1 * VPOS_SIDE + x1) * VD;
    for (int i = threadIdx.x; i < VD; i += blockDim.x) {
        const float p = a[i] * (1 - dx) * (1 - dy) + b[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy + d[i] * dx * dy;
        x[(size_t)n * VD + i] = conv[(size_t)r * VD + i] + bias[i] + p;
    }
}
// LayerNorm (eps 1e-6) of rows of VD floats -> int8 records padded to wp, ldo records per row. 256 threads.
__global__ void v_ln_quant_kernel(const float *x, const float *g, const float *b, XRec *out, float *outf, int wp, int ldo) {
    __shared__ float sh[32];
    const float *xr = x + (size_t)blockIdx.x * VD;
    float s = 0.f;
    for (int i = threadIdx.x; i < VD; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, sh) / VD;
    float v = 0.f;
    for (int i = threadIdx.x; i < VD; i += blockDim.x) { const float d = xr[i] - mean; v += d * d; }
    const float rstd = rsqrtf(block_sum(v, sh) / VD + 1e-6f);
    v_quant_row([&](int c) { return (xr[c] - mean) * rstd * g[c] + b[c]; }, VD, wp, out + (size_t)blockIdx.x * ldo, outf ? outf + (size_t)blockIdx.x * ldo * 32 : nullptr);
}
// fp16 rows of VD -> records padded to VDP
__global__ void v_quant_h_kernel(const __half *x, XRec *out, float *outf) {
    const __half *xr = x + (size_t)blockIdx.x * VD;
    v_quant_row([&](int c) { return __half2float(xr[c]); }, VD, VDP, out + (size_t)blockIdx.x * (VDP / 32), outf ? outf + (size_t)blockIdx.x * VDP : nullptr);
}
__device__ __forceinline__ float v_gelu(float x) {  // tanh approximation, as ggml_gelu
    return 0.5f * x * (1.f + tanhf(0.7978845608028654f * x * (1.f + 0.044715f * x * x)));
}
// records(GELU(y + bias)): y rows of w, records padded to wp
__global__ void v_gelu_quant_kernel(const float *y, const float *bias, int w, int wp, XRec *out, float *outf) {
    const float *yr = y + (size_t)blockIdx.x * w;
    v_quant_row([&](int c) { return v_gelu(yr[c] + bias[c]); }, w, wp, out + (size_t)blockIdx.x * (wp / 32), outf ? outf + (size_t)blockIdx.x * wp : nullptr);
}
// qkv rows [n0, n0 + rows) (fp32, + bias) -> per head [h][n][80] fp16 (dims 72..79 zero), 2-D rotary on q, k
// (pairs (p, p + 36); theta = row or column * 10000^(-2p'/36)); q pre-scaled by 1/sqrt(72) * log2(e).
__global__ void v_qkv_kernel(const float *y, const float *bias, int npx, int n0, int N, __half *q, __half *k, __half *v) {
    const int r = blockIdx.x, n = n0 + r;
    int py, px; v_patch_yx(n, npx, py, px);
    const float *yr = y + (size_t)r * 3 * VD;
    const float qs = rsqrtf((float)VHD) * 1.4426950408889634f;
    const float ts = powf(10000.f, -2.f / 36.f);
    for (int i = threadIdx.x; i < VHEADS * 36; i += blockDim.x) {
        const int h = i / 36, p = i % 36;
        const float theta = (p < 18 ? (float)py * powf(ts, (float)p) : (float)px * powf(ts, (float)(p - 18)));
        float s, c; sincosf(theta, &s, &c);
        const size_t o = ((size_t)h * N + n) * VHDP;
#pragma unroll
        for (int t = 0; t < 2; t++) {
            const int base = t * VD + h * VHD;
            const float x0 = yr[base + p] + bias[base + p], x1 = yr[base + p + 36] + bias[base + p + 36];
            const float r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
            __half *dst = t ? k : q;
            const float m = t ? 1.f : qs;
            dst[o + p] = __float2half(r0 * m); dst[o + p + 36] = __float2half(r1 * m);
        }
    }
    for (int i = threadIdx.x; i < VHEADS * 8; i += blockDim.x) {   // the padding dims
        const size_t o = ((size_t)(i / 8) * N + n) * VHDP + VHD + i % 8;
        q[o] = k[o] = v[o] = __float2half(0.f);
    }
    for (int i = threadIdx.x; i < VD; i += blockDim.x)
        v[((size_t)(i / VHD) * N + n) * VHDP + i % VHD] = __float2half(yr[2 * VD + i] + bias[2 * VD + i]);
}
// x[n0 + r] += y[r] + bias
__global__ void v_residual_kernel(float *x, const float *y, const float *bias, int n0, int w) {
    const size_t r = blockIdx.x;
    for (int i = threadIdx.x; i < w; i += blockDim.x) x[(n0 + r) * w + i] += y[r * w + i] + bias[i];
}
__global__ void v_bias_kernel(float *y, const float *bias, int w) {
    const size_t r = blockIdx.x;
    for (int i = threadIdx.x; i < w; i += blockDim.x) y[r * w + i] += bias[i];
}

__device__ __forceinline__ void v_ldsm(uint32_t (&r)[4], const __half *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void v_ldsm_t(uint32_t (&r)[4], const __half *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void v_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t v_pack(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *(const uint32_t *)&h;
}
// Full attention over N patches, one head per blockIdx.y, 64 queries per block (16 per warp), key/value
// tiles of 64 in shared memory, online base-2 softmax. Output fp16 [N][VD].
constexpr int VA_Q = 64, VA_KT = 64, VA_STR = VHDP + 8;
__global__ void __launch_bounds__(128) v_attn_kernel(const __half *q, const __half *k, const __half *v, __half *out, int N) {
    __shared__ __align__(16) __half Qs[VA_Q * VA_STR], Ks[VA_KT * VA_STR], Vs[VA_KT * VA_STR];
    const int h = blockIdx.y, q0 = blockIdx.x * VA_Q, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const __half *qh = q + (size_t)h * N * VHDP, *kh = k + (size_t)h * N * VHDP, *vh = v + (size_t)h * N * VHDP;
    constexpr int CH = VHDP / 8;
    for (int i = threadIdx.x; i < VA_Q * CH; i += blockDim.x) {
        const int r = i / CH, c = i % CH;
        *(uint4 *)(Qs + r * VA_STR + c * 8) = q0 + r < N ? *(const uint4 *)(qh + (size_t)(q0 + r) * VHDP + c * 8) : make_uint4(0, 0, 0, 0);
    }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    float o[VHDP / 8][4];
#pragma unroll
    for (int j = 0; j < VHDP / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    const __half *Qw = Qs + warp * 16 * VA_STR;
    for (int k0 = 0; k0 < N; k0 += VA_KT) {
        __syncthreads();
        for (int i = threadIdx.x; i < VA_KT * CH; i += blockDim.x) {
            const int r = i / CH, c = i % CH;
            const bool ok = k0 + r < N;
            *(uint4 *)(Ks + r * VA_STR + c * 8) = ok ? *(const uint4 *)(kh + (size_t)(k0 + r) * VHDP + c * 8) : make_uint4(0, 0, 0, 0);
            *(uint4 *)(Vs + r * VA_STR + c * 8) = ok ? *(const uint4 *)(vh + (size_t)(k0 + r) * VHDP + c * 8) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        float s[VA_KT / 8][4];
#pragma unroll
        for (int j = 0; j < VA_KT / 8; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < VHDP / 16; kk++) {
            uint32_t a[4];
            v_ldsm(a, Qw + (lane % 16) * VA_STR + kk * 16 + (lane / 16) * 8);
#pragma unroll
            for (int np = 0; np < VA_KT / 16; np++) {
                uint32_t bf[4];
                v_ldsm(bf, Ks + (np * 16 + (lane / 16) * 8 + lane % 8) * VA_STR + kk * 16 + ((lane / 8) & 1) * 8);
                v_mma(s[2 * np], a, bf[0], bf[1]);
                v_mma(s[2 * np + 1], a, bf[2], bf[3]);
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < VA_KT / 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                if (k0 + j * 8 + (lane % 4) * 2 + (e & 1) >= N) s[j][e] = -INFINITY;
                if (e < 2) mx0 = fmaxf(mx0, s[j][e]); else mx1 = fmaxf(mx1, s[j][e]);
            }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float c0 = exp2f(m0 - mn0), c1 = exp2f(m1 - mn1);
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int j = 0; j < VA_KT / 8; j++) {
            s[j][0] = exp2f(s[j][0] - mn0); s[j][1] = exp2f(s[j][1] - mn0);
            s[j][2] = exp2f(s[j][2] - mn1); s[j][3] = exp2f(s[j][3] - mn1);
            sum0 += s[j][0] + s[j][1]; sum1 += s[j][2] + s[j][3];
        }
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 1); sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 1); sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
        l0 = l0 * c0 + sum0; l1 = l1 * c1 + sum1;
        m0 = mn0; m1 = mn1;
#pragma unroll
        for (int j = 0; j < VHDP / 8; j++) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
#pragma unroll
        for (int ks = 0; ks < VA_KT / 16; ks++) {
            const uint32_t a[4] = {v_pack(s[2 * ks][0], s[2 * ks][1]), v_pack(s[2 * ks][2], s[2 * ks][3]),
                                   v_pack(s[2 * ks + 1][0], s[2 * ks + 1][1]), v_pack(s[2 * ks + 1][2], s[2 * ks + 1][3])};
#pragma unroll
            for (int dp = 0; dp < VHDP / 16; dp++) {
                uint32_t bf[4];
                v_ldsm_t(bf, Vs + (ks * 16 + ((lane / 8) & 1) * 8 + lane % 8) * VA_STR + dp * 16 + (lane / 16) * 8);
                v_mma(o[2 * dp], a, bf[0], bf[1]);
                v_mma(o[2 * dp + 1], a, bf[2], bf[3]);
            }
        }
    }
    const int r0 = q0 + warp * 16 + lane / 4, r1 = r0 + 8, dc = (lane % 4) * 2;
    const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
    for (int j = 0; j < VHDP / 8; j++) {
        const int d = j * 8 + dc;
        if (d >= VHD) continue;
        if (r0 < N) *(__half2 *)(out + (size_t)r0 * VD + h * VHD + d) = __floats2half2_rn(o[j][0] * i0, o[j][1] * i0);
        if (r1 < N) *(__half2 *)(out + (size_t)r1 * VD + h * VHD + d) = __floats2half2_rn(o[j][2] * i1, o[j][3] * i1);
    }
}

struct Vision {
    struct Blk { Wt qkv, o, up, down; float *qkv_b, *o_b, *up_b, *down_b, *ln1_g, *ln1_b, *ln2_g, *ln2_b; };
    Model &m;
    Blk blk[VLAYERS];
    Wt patch, mm0, mm2;
    float *patch_b, *pos, *post_g, *post_b, *mm0_b, *mm2_b;
    // workspace, inside the main card's prefill scratch (see place())
    float *x = nullptr, *y = nullptr, *embd = nullptr;   // residual [N][VD], GEMM out [V_ROWS][VMERGE], result [T][D]
    __half *ao = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;   // attention out [N][VD], heads [16][N][80]
    XRec *xa = nullptr, *hq = nullptr;                   // GEMM inputs: [N][VDP/32], [V_ROWS][VMERGE/32]
    uint8_t *img = nullptr;
    size_t weight_bytes = 0;
    int max_tok = 0;
    bool vf = getenv("QVI") == nullptr;   // float activations, fp16 GEMM (QVI: int8 records, mmq: ~4x the error)
    size_t rec() const { return vf ? 128 : sizeof(XRec); }   // bytes per 32 activations
    XRec *R(XRec *b, size_t r) const { return (XRec *)((char *)b + r * rec()); }
    float *F(XRec *b, size_t r) const { return vf ? (float *)((char *)b + r * rec()) : nullptr; }
    void G(const Wt &w, XRec *xb, size_t r, int n, float *y, int ldy, cudaStream_t st) {
        if (vf) m.gfh(w, F(xb, r), w.cols, n, y, ldy, st); else m.gq(w, R(xb, r), n, y, ldy, st);
    }
    explicit Vision(Model &m_) : m(m_) {}
    static bool fp16_wanted(const std::string &name) {
        // blocks 0-8 in fp16 (the rest int8): their weights are the ones int8 hurts (measured against
        // llama.cpp: 3.3% relative error vs 2.8% all-fp16 and 10% all-int8; llama.cpp GPU vs CPU: 3.1%)
        const char *e = getenv("QVH");
        std::string pat = e ? e : "blk.0.,blk.1.,blk.2.,blk.3.,blk.4.,blk.5.,blk.6.,blk.7.,blk.8.";
        for (size_t a = 0; a <= pat.size();) {
            size_t b = pat.find(',', a); if (b == std::string::npos) b = pat.size();
            const std::string t = pat.substr(a, b - a);
            if (!t.empty() && (t == "all" || name.find(t) != std::string::npos)) return true;
            a = b + 1;
        }
        return false;
    }

    // BF16/F16/F32 matrix (rows x cols) -> Q8R on the main card, inputs zero-padded to cp
    Wt q8(const Gguf &g, const std::vector<std::string> &names, int rows, int cols, int cp) {
        std::vector<float> f;
        for (auto &n : names) { auto a = to_f32(g.get(n)); f.insert(f.end(), a.begin(), a.end()); }
        if (f.size() != (size_t)rows * cols * names.size()) { fprintf(stderr, "vision: %s size\n", names[0].c_str()); exit(1); }
        return q8f(f, rows, cols, cp, names.size(), names[0]);
    }
    // parts: the row of each source tensor is placed side by side (patch kernels: 2 x 768 -> 1536)
    Wt q8f(const std::vector<float> &f, int rows, int cols, int cp, size_t parts, const std::string &name) {
        if (fp16_wanted(name)) {   // fp16 weights
            std::vector<__half> h((size_t)rows * cp, __float2half(0.f));
            for (int r = 0; r < rows; r++) for (size_t p = 0; p < parts; p++) for (int c = 0; c < cols; c++)
                h[(size_t)r * cp + p * cols + c] = __float2half(f[(p * rows + r) * (size_t)cols + c]);
            Wt w; w.type = T_F16W; w.rows = rows; w.cols = cp; w.row_bytes = (size_t)cp * 2;
            __half *d = m.dev[1].alloc<__half>(h.size()); CK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
            w.p = (const uint8_t *)d; weight_bytes += h.size() * 2;
            return w;
        }
        const size_t rb = (size_t)cp / 32 * 34;
        std::vector<uint8_t> out(rb * rows);
        std::vector<float> row(cp);
        for (int r = 0; r < rows; r++) {
            std::fill(row.begin(), row.end(), 0.f);
            for (size_t p = 0; p < parts; p++)
                memcpy(&row[p * cols], &f[(p * rows + r) * (size_t)cols], cols * 4);
            uint8_t *dst = out.data() + rb * r;
            for (int gi = 0; gi < cp / 256; gi++) {
                uint8_t *G = dst + gi * 272;
                for (int s = 0; s < 8; s++) {
                    const float *x = &row[gi * 256 + s * 32];
                    float amax = 0.f; for (int i = 0; i < 32; i++) amax = std::max(amax, fabsf(x[i]));
                    const float d = amax / 127.f, id = d > 0 ? 1.f / d : 0.f;
                    const __half hd = __float2half(d); memcpy(G + 2 * s, &hd, 2);
                    for (int i = 0; i < 32; i++) G[16 + 32 * s + i] = (uint8_t)(int8_t)lrintf(x[i] * id);
                }
            }
        }
        Wt w; w.type = T_Q8R; w.rows = rows; w.cols = cp; w.row_bytes = rb;
        uint8_t *p = m.dev[1].alloc<uint8_t>(out.size());
        CK(cudaMemcpy(p, out.data(), out.size(), cudaMemcpyHostToDevice));
        w.p = p; weight_bytes += out.size();
        return w;
    }
    static std::vector<float> to_f32(const GgufTensor &t) {
        std::vector<float> f(t.ne());
        for (uint64_t i = 0; i < t.ne(); i++) {
            if (t.type == T_F32) memcpy(&f[i], t.data + 4 * i, 4);
            else { uint16_t h; memcpy(&h, t.data + 2 * i, 2); f[i] = t.type == T_F16 ? h2f_host(h) : bf2f_host(h); }
        }
        return f;
    }
    float *upf(const Gguf &g, const std::string &name, size_t want) {
        const GgufTensor &t = g.get(name);
        if (t.ne() != want) { fprintf(stderr, "vision: %s has %lu elements, expected %zu\n", name.c_str(), (unsigned long)t.ne(), want); exit(1); }
        auto f = to_f32(t);
        float *p = m.dev[1].alloc<float>(f.size());
        CK(cudaMemcpy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
        weight_bytes += f.size() * 4;
        return p;
    }

    // weights onto the main card (call before the prefill scratch is sized)
    void load(const std::string &path) {
        Gguf g(path.c_str());
        auto num = [&](const char *k) { return (int)g.num(k); };
        if (g.kv.at("clip.projector_type").str != "qwen3vl_merger" || num("clip.vision.embedding_length") != VD ||
            num("clip.vision.block_count") != VLAYERS || num("clip.vision.attention.head_count") != VHEADS ||
            num("clip.vision.feed_forward_length") != VFF || num("clip.vision.patch_size") != VPATCH ||
            num("clip.vision.projection_dim") != D || num("clip.vision.spatial_merge_size") != 2) {
            fprintf(stderr, "vision: %s is not the expected Qwen4 mmproj\n", path.c_str()); exit(1);
        }
        m.dev[1].use();
        for (int l = 0; l < VLAYERS; l++) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            Blk &b = blk[l];
            b.qkv = q8(g, {p + "attn_qkv.weight"}, 3 * VD, VD, VDP); b.qkv_b = upf(g, p + "attn_qkv.bias", 3 * VD);
            b.o = q8(g, {p + "attn_out.weight"}, VD, VD, VDP);       b.o_b = upf(g, p + "attn_out.bias", VD);
            b.up = q8(g, {p + "ffn_up.weight"}, VFF, VD, VDP);       b.up_b = upf(g, p + "ffn_up.bias", VFF);
            b.down = q8(g, {p + "ffn_down.weight"}, VD, VFF, VFFP);  b.down_b = upf(g, p + "ffn_down.bias", VD);
            b.ln1_g = upf(g, p + "ln1.weight", VD); b.ln1_b = upf(g, p + "ln1.bias", VD);
            b.ln2_g = upf(g, p + "ln2.weight", VD); b.ln2_b = upf(g, p + "ln2.bias", VD);
            fprintf(stderr, "\rvision: block %d/%d", l + 1, VLAYERS);
        }
        fprintf(stderr, "\n");
        patch = q8(g, {"v.patch_embd.weight", "v.patch_embd.weight.1"}, VD, VK, VPK);
        patch_b = upf(g, "v.patch_embd.bias", VD);
        pos = upf(g, "v.position_embd.weight", (size_t)VPOS_SIDE * VPOS_SIDE * VD);
        post_g = upf(g, "v.post_ln.weight", VD); post_b = upf(g, "v.post_ln.bias", VD);
        mm0 = q8(g, {"mm.0.weight"}, VMERGE, VMERGE, VMERGE); mm0_b = upf(g, "mm.0.bias", VMERGE);
        mm2 = q8(g, {"mm.2.weight"}, D, VMERGE, VMERGE);      mm2_b = upf(g, "mm.2.bias", D);
        fprintf(stderr, "vision: %.0f MB of weights on the main card (int8)\n", weight_bytes / 1048576.0);
    }

    // workspace for images of up to `tok` merged tokens, best fit into the prefill scratch buffers
    bool place(int tok, bool commit) {
        const size_t N = 4 * (size_t)tok;
        struct B { void **p; size_t bytes; };
        std::vector<B> bufs = {
            {(void **)&x, N * VD * 4}, {(void **)&ao, N * VD * 2}, {(void **)&xa, N * (VDP / 32) * rec()},
            {(void **)&q, (size_t)VHEADS * N * VHDP * 2}, {(void **)&k, (size_t)VHEADS * N * VHDP * 2}, {(void **)&v, (size_t)VHEADS * N * VHDP * 2},
            {(void **)&y, (size_t)V_ROWS * VMERGE * 4}, {(void **)&hq, (size_t)V_ROWS * (VMERGE / 32) * rec()},
            {(void **)&embd, (size_t)tok * D * 4}, {(void **)&img, N * VPATCH * VPATCH * 3}};
        std::sort(bufs.begin(), bufs.end(), [](const B &a, const B &b) { return a.bytes > b.bytes; });
        std::vector<size_t> left; for (auto &r : m.p1_regions) left.push_back(r.second);
        for (auto &b : bufs) {
            const size_t need = (b.bytes + 255) & ~size_t(255);
            int best = -1;
            for (int i = 0; i < (int)left.size(); i++) if (left[i] >= need && (best < 0 || left[i] < left[best])) best = i;
            if (best < 0) return false;
            if (commit) *b.p = m.p1_regions[best].first + (m.p1_regions[best].second - left[best]);
            left[best] -= need;
        }
        return true;
    }
    void plan() {
        for (int t = V_MAX_TOK; t >= 64; t -= 64) if (place(t, false)) { place(t, true); max_tok = t; break; }
        if (!max_tok) { fprintf(stderr, "vision: no room for a workspace in the prefill scratch\n"); exit(1); }
        fprintf(stderr, "vision: images up to %d tokens (%d patches), workspace in the prefill scratch\n", max_tok, 4 * max_tok);
    }

    // Encodes a W x H RGB image (multiples of 32) on the main card; the (W/32)*(H/32) rows of D floats go to
    // host rows dst (mapped image buffer). Must not overlap a prefill (shares its scratch).
    void encode(const uint8_t *pix, int W, int H, float *dst) {
        m.kvc_drop_from(0);   // the block caches share the prefill scratch with this workspace
        if (W % 32 || H % 32 || W <= 0 || H <= 0 || (size_t)(W / 32) * (H / 32) > (size_t)max_tok) {
            fprintf(stderr, "vision: bad image size %dx%d\n", W, H); exit(1);
        }
        m.sync();
        m.dev[1].use(); cudaStream_t st = m.dev[1].st;
        const int npx = W / VPATCH, nph = H / VPATCH, N = npx * nph, T_ = N / 4;
        CK(cudaMemcpyAsync(img, pix, (size_t)W * H * 3, cudaMemcpyHostToDevice, st));
        for (int n0 = 0; n0 < N; n0 += V_ROWS) {
            const int rows = std::min(V_ROWS, N - n0);
            v_patchify_kernel<<<rows, 256, 0, st>>>(img, W, npx, n0, hq, F(hq, 0));
            G(patch, hq, 0, rows, y, VD, st);
            v_embed_kernel<<<rows, 256, 0, st>>>(y, patch_b, pos, nph, npx, n0, x);
        }
        const dim3 agrid((N + VA_Q - 1) / VA_Q, VHEADS);
        for (int l = 0; l < VLAYERS; l++) {
            const Blk &b = blk[l];
            v_ln_quant_kernel<<<N, 256, 0, st>>>(x, b.ln1_g, b.ln1_b, xa, F(xa, 0), VDP, VDP / 32);
            for (int n0 = 0; n0 < N; n0 += V_ROWS) {
                const int rows = std::min(V_ROWS, N - n0);
                G(b.qkv, xa, (size_t)n0 * (VDP / 32), rows, y, 3 * VD, st);
                v_qkv_kernel<<<rows, 256, 0, st>>>(y, b.qkv_b, npx, n0, N, q, k, v);
            }
            v_attn_kernel<<<agrid, 128, 0, st>>>(q, k, v, ao, N);
            v_quant_h_kernel<<<N, 256, 0, st>>>(ao, xa, F(xa, 0));
            for (int n0 = 0; n0 < N; n0 += V_ROWS) {
                const int rows = std::min(V_ROWS, N - n0);
                G(b.o, xa, (size_t)n0 * (VDP / 32), rows, y, VD, st);
                v_residual_kernel<<<rows, 256, 0, st>>>(x, y, b.o_b, n0, VD);
            }
            v_ln_quant_kernel<<<N, 256, 0, st>>>(x, b.ln2_g, b.ln2_b, xa, F(xa, 0), VDP, VDP / 32);
            for (int n0 = 0; n0 < N; n0 += V_ROWS) {
                const int rows = std::min(V_ROWS, N - n0);
                G(b.up, xa, (size_t)n0 * (VDP / 32), rows, y, VFF, st);
                v_gelu_quant_kernel<<<rows, 256, 0, st>>>(y, b.up_b, VFF, VFFP, hq, F(hq, 0));
                G(b.down, hq, 0, rows, y, VD, st);
                v_residual_kernel<<<rows, 256, 0, st>>>(x, y, b.down_b, n0, VD);
            }
        }
        // merger: post LN (4 patches = one 4608 row of records), mm.0 + GELU, mm.2 + bias
        v_ln_quant_kernel<<<N, 256, 0, st>>>(x, post_g, post_b, xa, F(xa, 0), VD, VD / 32);
        for (int t0 = 0; t0 < T_; t0 += V_ROWS) {
            const int rows = std::min(V_ROWS, T_ - t0);
            G(mm0, xa, (size_t)t0 * (VMERGE / 32), rows, y, VMERGE, st);
            v_gelu_quant_kernel<<<rows, 256, 0, st>>>(y, mm0_b, VMERGE, VMERGE, hq, F(hq, 0));
            G(mm2, hq, 0, rows, embd + (size_t)t0 * D, D, st);
            v_bias_kernel<<<rows, 256, 0, st>>>(embd + (size_t)t0 * D, mm2_b, D);
        }
        CK(cudaMemcpyAsync(dst, embd, (size_t)T_ * D * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
    }
};
