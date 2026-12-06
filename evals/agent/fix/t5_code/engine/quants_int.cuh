// Integer decoders for the dp4a matvec.
//
// The fp32 decoders in quants.cuh produce 32 floats. For integer dot products every format is
// rewritten as   w[i] = d[i/16] * q[i] + c[i/8]
// with q[i] an exact int8, packed four per int (q[0..7], little-endian = element order), a scale
// per half and an additive constant per group of 8. Then, with x ~= dx * xq quantized to int8:
//   sum_i w[i] x[i] ~= dx * (d[0] dot(q,xq)_0..15 + d[1] dot(q,xq)_16..31 + sum_g c[g] * S8[g])
// where S8[g] = sum of xq over group g is computed once per activation (quantize_x_kernel), not per
// weight row. The weights stay exact; only the activation rounding (rel. ~0.4%) is new.
// c[] is used by the formats with minimums (Q2_K, Q4_K) and by IQ1, whose weights are
// dl * (g + delta) with g in {-1,0,1}: the raw codebook bytes go straight into dp4a and the +-1/8
// offset becomes dl * delta * S8[g].
#pragma once
#include "quants.cuh"

template <int T> constexpr bool HAS_OFFSET = T == T_Q2_K || T == T_Q4_K || T == T_Q5_K || T == T_IQ1_S || T == T_IQ1_M;

// Blocks of every format are 2-byte aligned (even block sizes, 32-aligned tensors), so 32-bit
// reads are assembled from two aligned 16-bit loads.
__device__ __forceinline__ uint32_t ld32(const uint8_t *p) {
    const uint16_t *h = (const uint16_t *)p;
    return (uint32_t)h[0] | ((uint32_t)h[1] << 16);
}
// 4 sign bits -> per-byte mask 0x00/0xff, and apply: (g ^ m) - m negates the masked bytes.
__device__ __forceinline__ uint32_t sign_mask4(uint32_t s4) { return ((s4 * 0x00204081u) & 0x01010101u) * 0xffu; }
__device__ __forceinline__ int apply_signs(uint32_t g, uint32_t s4) {
    const uint32_t m = sign_mask4(s4 & 15);
    return (int)__vsub4(g ^ m, m);
}

struct I32 { int q[8]; float d[2], c[4]; };

template <int T> __device__ __forceinline__ void decode32i(const uint8_t *b, int s, I32 &o);

template <> __device__ __forceinline__ void decode32i<T_Q8_0>(const uint8_t *b, int, I32 &o) {
    o.d[0] = o.d[1] = h2f(b);
#pragma unroll
    for (int i = 0; i < 8; i++) o.q[i] = (int)ld32(b + 2 + 4 * i);
}
template <> __device__ __forceinline__ void decode32i<T_Q4_0>(const uint8_t *b, int, I32 &o) {
    o.d[0] = o.d[1] = h2f(b);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t v = ld32(b + 2 + 4 * i);
        o.q[i] = (int)__vsub4(v & 0x0f0f0f0f, 0x08080808);
        o.q[i + 4] = (int)__vsub4((v >> 4) & 0x0f0f0f0f, 0x08080808);
    }
}
template <> __device__ __forceinline__ void decode32i<T_Q2_K>(const uint8_t *b, int s, I32 &o) {
    const uint8_t *qs = b + 16 + (s / 4) * 32;
    const float d = h2f(b + 80), dmin = h2f(b + 82);
    const int shift = 2 * (s % 4);
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const uint8_t sc = b[s * 2 + h];
        o.d[h] = d * (sc & 15); o.c[2 * h] = o.c[2 * h + 1] = -dmin * (sc >> 4);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) o.q[i] = (int)((ld32(qs + 4 * i) >> shift) & 0x03030303);
}
template <> __device__ __forceinline__ void decode32i<T_Q3_K>(const uint8_t *b, int s, I32 &o) {
    const uint8_t *hm = b, *qs = b + 32 + (s / 4) * 32, *sc = b + 96;
    const float d = h2f(b + 108);
    const int shift = 2 * (s % 4);
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int is = s * 2 + h;
        const int lo = is < 8 ? (sc[is] & 15) : (sc[is - 8] >> 4);
        const int hi = (sc[8 + is % 4] >> (2 * (is / 4))) & 3;
        o.d[h] = d * ((lo | (hi << 4)) - 32);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint32_t low = (ld32(qs + 4 * i) >> shift) & 0x03030303;
        const uint32_t hb = (ld32(hm + 4 * i) >> s) & 0x01010101;
        o.q[i] = (int)__vsub4(low | (hb << 2), 0x04040404);  // q - (hbit ? 0 : 4)
    }
}
template <> __device__ __forceinline__ void decode32i<T_Q4_K>(const uint8_t *b, int s, I32 &o) {
    const float d = h2f(b), dmin = h2f(b + 2);
    const uint8_t *sc = b + 4, *qs = b + 16 + 32 * (s / 2);
    int scale, mn;
    if (s < 4) { scale = sc[s] & 63; mn = sc[s + 4] & 63; }
    else { scale = (sc[s + 4] & 15) | ((sc[s - 4] >> 6) << 4); mn = (sc[s + 4] >> 4) | ((sc[s] >> 6) << 4); }
    o.d[0] = o.d[1] = d * scale; o.c[0] = o.c[1] = o.c[2] = o.c[3] = -dmin * mn;
    const int shift = 4 * (s % 2);
#pragma unroll
    for (int i = 0; i < 8; i++) o.q[i] = (int)((ld32(qs + 4 * i) >> shift) & 0x0f0f0f0f);
}
template <> __device__ __forceinline__ void decode32i<T_Q5_K>(const uint8_t *b, int s, I32 &o) {
    const float d = h2f(b), dmin = h2f(b + 2);
    const uint8_t *qh = b + 16, *qs = b + 48 + 32 * (s / 2);
    int scale, mn; q45k_scale_min(b + 4, s, scale, mn);
    o.d[0] = o.d[1] = d * scale; o.c[0] = o.c[1] = o.c[2] = o.c[3] = -dmin * mn;
    const int shift = 4 * (s % 2);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint32_t lo = (ld32(qs + 4 * i) >> shift) & 0x0f0f0f0f;
        const uint32_t hi = (ld32(qh + 4 * i) >> s) & 0x01010101;
        o.q[i] = (int)(lo | (hi << 4));
    }
}
// 4 packed nibble indices per byte of v -> int8 table values (low nibbles, high nibbles), via byte permutes
// on the IQ4 table held as 4 immediate words (no memory lookups)
__device__ __forceinline__ void iq4_lut(uint32_t v, int &lo, int &hi) {
    constexpr uint32_t T0 = 0xbfad9881u, T1 = 0xf6eaddcfu, T2 = 0x26190d01u, T3 = 0x71594535u;
    const uint32_t selhl = 0x32103210u | ((v & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const uint32_t q = v >> (16 * i);
        const uint32_t l = __byte_perm(T0, T1, q), h = __byte_perm(T2, T3, q);
        tmp[i] = __byte_perm(l, h, selhl >> (16 * i));
    }
    lo = (int)__byte_perm(tmp[0], tmp[1], 0x6420); hi = (int)__byte_perm(tmp[0], tmp[1], 0x7531);
}
template <> __device__ __forceinline__ void decode32i<T_IQ4_NL>(const uint8_t *b, int, I32 &o) {
    o.d[0] = o.d[1] = h2f(b);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        iq4_lut(ld32(b + 2 + 4 * i), o.q[i], o.q[i + 4]);
    }
}
template <> __device__ __forceinline__ void decode32i<T_Q6_K>(const uint8_t *b, int s, I32 &o) {
    const int n = s / 4, g = s % 4;
    const uint8_t *ql = b + 64 * n + (g & 1) * 32, *qh = b + 128 + 32 * n;
    const int8_t *sc = (const int8_t *)(b + 192) + 8 * n + 2 * g;
    const float d = h2f(b + 208);
    o.d[0] = d * sc[0]; o.d[1] = d * sc[1];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint32_t lo = (ld32(ql + 4 * i) >> (4 * (g / 2))) & 0x0f0f0f0f;
        const uint32_t hi = (ld32(qh + 4 * i) >> (2 * g)) & 0x03030303;
        o.q[i] = (int)__vsub4(lo | (hi << 4), 0x20202020);
    }
}
template <> __device__ __forceinline__ void decode32i<T_IQ2_XXS>(const uint8_t *b, int s, I32 &o) {
    const float d = h2f(b);
    const uint8_t *q = b + 2 + 8 * s;
    const uint32_t aux = ld32(q + 4);
    o.d[0] = o.d[1] = d * (0.5f + (aux >> 28)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint64_t g = iq2xxs_grid[q[l]];
        const uint32_t sg = ksigns_iq2xs[(aux >> 7 * l) & 127];
        o.q[2 * l] = apply_signs((uint32_t)g, sg);
        o.q[2 * l + 1] = apply_signs((uint32_t)(g >> 32), sg >> 4);
    }
}
template <> __device__ __forceinline__ void decode32i<T_IQ2_XS>(const uint8_t *b, int s, I32 &o) {
    const float d = h2f(b);
    const uint8_t *qs = b + 2 + 8 * s;
    const uint8_t sc = b[66 + s];
    o.d[0] = d * (0.5f + (sc & 15)) * 0.25f; o.d[1] = d * (0.5f + (sc >> 4)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint16_t v = u16(qs + 2 * l);
        const uint64_t g = iq2xs_grid[v & 511];
        const uint32_t sg = ksigns_iq2xs[v >> 9];
        o.q[2 * l] = apply_signs((uint32_t)g, sg);
        o.q[2 * l + 1] = apply_signs((uint32_t)(g >> 32), sg >> 4);
    }
}
template <> __device__ __forceinline__ void decode32i<T_IQ2_S>(const uint8_t *b, int s, I32 &o) {
    const float d = h2f(b);
    const uint8_t *qs = b + 2 + 4 * s, *signs = b + 2 + 32 + 4 * s;
    const uint8_t qh = b[66 + s], sc = b[74 + s];
    o.d[0] = d * (0.5f + (sc & 15)) * 0.25f; o.d[1] = d * (0.5f + (sc >> 4)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint64_t g = iq2s_grid[qs[l] | ((qh << (8 - 2 * l)) & 0x300)];
        o.q[2 * l] = apply_signs((uint32_t)g, signs[l]);
        o.q[2 * l + 1] = apply_signs((uint32_t)(g >> 32), signs[l] >> 4);
    }
}
template <> __device__ __forceinline__ void decode32i<T_IQ3_XXS>(const uint8_t *b, int s, I32 &o) {
    const float d = h2f(b);
    const uint8_t *qs = b + 2 + 8 * s;
    const uint32_t aux = ld32(b + 2 + 64 + 4 * s);
    o.d[0] = o.d[1] = d * (0.5f + (aux >> 28)) * 0.5f;
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint32_t sg = ksigns_iq2xs[(aux >> 7 * l) & 127];
        o.q[2 * l] = apply_signs(iq3xxs_grid[qs[2 * l]], sg);
        o.q[2 * l + 1] = apply_signs(iq3xxs_grid[qs[2 * l + 1]], sg >> 4);
    }
}
template <> __device__ __forceinline__ void decode32i<T_IQ3_S>(const uint8_t *b, int s, I32 &o) {
    const float d = h2f(b);
    const uint8_t *qs = b + 2 + 8 * s, *signs = b + 2 + 64 + 8 + 4 * s;
    const uint8_t qh = b[66 + s];
    o.d[0] = o.d[1] = d * (1 + 2 * ((b[106 + s / 2] >> 4 * (s % 2)) & 15));
#pragma unroll
    for (int l = 0; l < 4; l++) {
        o.q[2 * l] = apply_signs(iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)], signs[l]);
        o.q[2 * l + 1] = apply_signs(iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)], signs[l] >> 4);
    }
}
// IQ1: grid bytes are already int8 -1/0/+1, used as-is; w = dl * g + dl * delta (delta = +-1/8).
template <> __device__ __forceinline__ void decode32i<T_IQ1_S>(const uint8_t *b, int s, I32 &o) {
    const float d = h2f(b);
    const uint8_t *qs = b + 2 + 4 * s;
    const uint16_t qh = u16(b + 34 + 2 * s);
    const float dl = d * (2 * ((qh >> 12) & 7) + 1);
    o.d[0] = o.d[1] = dl;
    o.c[0] = o.c[1] = o.c[2] = o.c[3] = qh & 0x8000 ? -IQ1S_DELTA * dl : IQ1S_DELTA * dl;
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint64_t g = iq1s_grid[qs[l] | (((qh >> 3 * l) & 7) << 8)];
        o.q[2 * l] = (int)(uint32_t)g;
        o.q[2 * l + 1] = (int)(uint32_t)(g >> 32);
    }
}
template <> __device__ __forceinline__ void decode32i<T_IQ1_M>(const uint8_t *b, int s, I32 &o) {
    const uint8_t *qs = b + 4 * s, *qh = b + 32 + 2 * s;
    uint16_t sc[4];
#pragma unroll
    for (int i = 0; i < 4; i++) sc[i] = u16(b + 48 + 2 * i);
    const uint16_t dbits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    __half dh; memcpy(&dh, &dbits, 2);
    const float d = __half2float(dh);
    o.d[0] = d * (2 * ((sc[s / 2] >> (6 * (s % 2) + 0)) & 7) + 1);
    o.d[1] = d * (2 * ((sc[s / 2] >> (6 * (s % 2) + 3)) & 7) + 1);
    const int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700),
                        qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
    const bool neg[4] = {(qh[0] & 0x08) != 0, (qh[0] & 0x80) != 0, (qh[1] & 0x08) != 0, (qh[1] & 0x80) != 0};
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint64_t g = iq1s_grid[idx[l]];
        o.q[2 * l] = (int)(uint32_t)g;
        o.q[2 * l + 1] = (int)(uint32_t)(g >> 32);
        o.c[l] = (neg[l] ? -IQ1M_DELTA : IQ1M_DELTA) * o.d[l / 2];
    }
}
template <> __device__ __forceinline__ void decode32i<T_IQ4_XS>(const uint8_t *b, int s, I32 &o) {
    const float d = h2f(b);
    const uint16_t sh = u16(b + 2);
    const int ls = ((b[4 + s / 2] >> 4 * (s % 2)) & 15) | (((sh >> 2 * s) & 3) << 4);
    o.d[0] = o.d[1] = d * (ls - 32);
    const uint8_t *qs = b + 8 + 16 * s;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        iq4_lut(ld32(qs + 4 * i), o.q[i], o.q[i + 4]);
    }
}

// ---- IQ1_S repacked at load time (structure of arrays). GGUF stores 50-byte blocks, which are
// only 2-byte aligned, so a lane needed four narrow loads for 6.25 bytes. Repacked, a tensor is
//   qs: u32[rows * nsub]   (the 4 grid-index bytes of each sub-block)
//   qh: u16[rows * nsub]   (high index bits, scale, delta sign of each sub-block)
//   d : f16[rows * nsub/8] (super-block scale)
// so lane j reads one aligned u32 + one u16, coalesced across the warp. Same bytes, new order.
constexpr int T_IQ1_S_R = 1000;
__device__ __forceinline__ void decode32i_iq1s_r(const uint8_t *W, int rows, int nsub, int row, int j, I32 &o) {
    const size_t i = (size_t)row * nsub + j;
    const uint32_t qs = ((const uint32_t *)W)[i];
    const uint16_t qh = ((const uint16_t *)(W + (size_t)rows * nsub * 4))[i];
    const float d = __half2float(((const __half *)(W + (size_t)rows * nsub * 6))[i / 8]);
    const float dl = d * (2 * ((qh >> 12) & 7) + 1);
    o.d[0] = o.d[1] = dl;
    o.c[0] = o.c[1] = o.c[2] = o.c[3] = qh & 0x8000 ? -IQ1S_DELTA * dl : IQ1S_DELTA * dl;
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint64_t g = iq1s_grid[((qs >> 8 * l) & 255) | (((qh >> 3 * l) & 7) << 8)];
        o.q[2 * l] = (int)(uint32_t)g;
        o.q[2 * l + 1] = (int)(uint32_t)(g >> 32);
    }
}
template <> constexpr bool HAS_OFFSET<T_IQ1_S_R> = true;

// Q8R: Q8_0 repacked at load for aligned loads. Groups of 8 sub-blocks: 8 fp16 scales (16 B), then
// 8 x 32 int8 (256 B). Same bits as Q8_0, 272 B per 256 weights.
constexpr int T_Q8R = 1001;
template <> struct Q<1001> { static constexpr int BYTES = 272, SUBS = 8; };
template <> __device__ __forceinline__ void decode32i<T_Q8R>(const uint8_t *b, int s, I32 &o) {
    o.d[0] = o.d[1] = __half2float(((const __half *)b)[s]);
    const int4 a = *(const int4 *)(b + 16 + s * 32), c = *(const int4 *)(b + 32 + s * 32);
    o.q[0] = a.x; o.q[1] = a.y; o.q[2] = a.z; o.q[3] = a.w; o.q[4] = c.x; o.q[5] = c.y; o.q[6] = c.z; o.q[7] = c.w;
}
