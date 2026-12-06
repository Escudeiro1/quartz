// Dequantization for exactly the formats present in Qwen3.8-27B-UD-IQ1_S and its MTP head file.
//
// Every format stores weights in blocks. "K" and "IQ" formats use 256-weight super-blocks with
// one fp16 scale plus small per-sub-block scales; Q8_0/Q4_0 use 32-weight blocks. To keep one
// matmul kernel for all of them, each format exposes the same primitive:
//
//     decode32<T>(const uint8_t *superblock, int sub, float out[32])
//
// which writes the 32 real-valued weights of sub-block `sub` (0..7 for 256-blocks, 0 for
// 32-blocks). The matmul then only needs to know BLOCK_BYTES and SUBS_PER_BLOCK.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include "gguf.h"
#include "quant_tables.h"

__device__ __forceinline__ float h2f(const uint8_t *p) {
    __half h; memcpy(&h, p, 2); return __half2float(h);
}
__device__ __forceinline__ uint16_t u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
__device__ __forceinline__ uint32_t u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

template <int T> struct Q;  // traits: BYTES per block, SUBS sub-blocks of 32 per block

// ---- Q8_0: d(f16) + 32 x int8. w = d * q
template <> struct Q<T_Q8_0> { static constexpr int BYTES = 34, SUBS = 1; };
__device__ __forceinline__ void decode32_q8_0(const uint8_t *b, int, float *o) {
    const float d = h2f(b);
    const int8_t *q = (const int8_t *)(b + 2);
#pragma unroll
    for (int j = 0; j < 32; j++) o[j] = d * q[j];
}

// ---- Q4_0: d(f16) + 16 bytes of nibbles. low nibbles = w[0..15], high = w[16..31]; w = d*(q-8)
template <> struct Q<T_Q4_0> { static constexpr int BYTES = 18, SUBS = 1; };
__device__ __forceinline__ void decode32_q4_0(const uint8_t *b, int, float *o) {
    const float d = h2f(b);
    const uint8_t *q = b + 2;
#pragma unroll
    for (int j = 0; j < 16; j++) { o[j] = d * ((q[j] & 15) - 8); o[j + 16] = d * ((q[j] >> 4) - 8); }
}

// ---- Q2_K: scales[16] | qs[64] | d | dmin.  2-bit q, 16 groups of 16 with 4-bit scale & 4-bit min.
// Layout: 128-weight halves; within a half, byte l of qs[32] holds 4 weights at shifts 0,2,4,6,
// each shift being a different 32-weight sub-block. So sub-block s uses qs[(s/4)*32 + l], shift 2*(s%4).
template <> struct Q<T_Q2_K> { static constexpr int BYTES = 84, SUBS = 8; };
__device__ __forceinline__ void decode32_q2_k(const uint8_t *b, int s, float *o) {
    const uint8_t *sc = b, *qs = b + 16 + (s / 4) * 32;
    const float d = h2f(b + 80), dmin = h2f(b + 82);
    const int shift = 2 * (s % 4);
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const uint8_t scale = sc[s * 2 + h];
        const float dl = d * (scale & 15), ml = dmin * (scale >> 4);
#pragma unroll
        for (int l = 0; l < 16; l++) o[h * 16 + l] = dl * ((qs[h * 16 + l] >> shift) & 3) - ml;
    }
}

// ---- Q3_K: hmask[32] | qs[64] | scales[12] | d. Like Q2_K plus a high bit from hmask
// (bit s of hmask[l]); 16 signed 6-bit scales packed into 12 bytes.
template <> struct Q<T_Q3_K> { static constexpr int BYTES = 110, SUBS = 8; };
__device__ __forceinline__ void decode32_q3_k(const uint8_t *b, int s, float *o) {
    const uint8_t *hm = b, *qs = b + 32 + (s / 4) * 32, *sc = b + 96;
    const float d = h2f(b + 108);
    const int shift = 2 * (s % 4);
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int is = s * 2 + h;
        const int lo = is < 8 ? (sc[is] & 15) : (sc[is - 8] >> 4);
        const int hi = (sc[8 + is % 4] >> (2 * (is / 4))) & 3;
        const float dl = d * ((lo | (hi << 4)) - 32);
#pragma unroll
        for (int l = 0; l < 16; l++) {
            const int i = h * 16 + l;
            const int q = ((qs[i] >> shift) & 3) - ((hm[i] >> s) & 1 ? 0 : 4);
            o[i] = dl * q;
        }
    }
}

// ---- Q4_K: d | dmin | scales[12] (8 x 6-bit scale + 6-bit min) | qs[128]. (MTP head only)
// Sub-blocks pair up: 2k uses the low nibbles of qs[32k..32k+31], 2k+1 the high nibbles.
template <> struct Q<T_Q4_K> { static constexpr int BYTES = 144, SUBS = 8; };
__device__ __forceinline__ void decode32_q4_k(const uint8_t *b, int s, float *o) {
    const float d = h2f(b), dmin = h2f(b + 2);
    const uint8_t *sc = b + 4, *qs = b + 16 + 32 * (s / 2);
    int scale, mn;
    if (s < 4) { scale = sc[s] & 63; mn = sc[s + 4] & 63; }
    else { scale = (sc[s + 4] & 15) | ((sc[s - 4] >> 6) << 4); mn = (sc[s + 4] >> 4) | ((sc[s] >> 6) << 4); }
    const float dl = d * scale, ml = dmin * mn;
    const int shift = 4 * (s % 2);
#pragma unroll
    for (int l = 0; l < 32; l++) o[l] = dl * ((qs[l] >> shift) & 15) - ml;
}

// ---- Q5_K: d | dmin | scales[12] | qh[32] | qs[128]. Q4_K plus a 5th bit: bit s of qh[l]. (Q3_K_XL)
template <> struct Q<T_Q5_K> { static constexpr int BYTES = 176, SUBS = 8; };
__device__ __forceinline__ void q45k_scale_min(const uint8_t *sc, int s, int &scale, int &mn) {
    if (s < 4) { scale = sc[s] & 63; mn = sc[s + 4] & 63; }
    else { scale = (sc[s + 4] & 15) | ((sc[s - 4] >> 6) << 4); mn = (sc[s + 4] >> 4) | ((sc[s] >> 6) << 4); }
}
__device__ __forceinline__ void decode32_q5_k(const uint8_t *b, int s, float *o) {
    const float d = h2f(b), dmin = h2f(b + 2);
    const uint8_t *qh = b + 16, *qs = b + 48 + 32 * (s / 2);
    int scale, mn; q45k_scale_min(b + 4, s, scale, mn);
    const float dl = d * scale, ml = dmin * mn;
    const int shift = 4 * (s % 2);
#pragma unroll
    for (int l = 0; l < 32; l++) o[l] = dl * (((qs[l] >> shift) & 15) | (((qh[l] >> s) & 1) << 4)) - ml;
}

// ---- IQ4_NL: d | 16 bytes of 4-bit indices into the same non-linear table as IQ4_XS. (Q3_K_XL)
template <> struct Q<T_IQ4_NL> { static constexpr int BYTES = 18, SUBS = 1; };
__device__ __forceinline__ void decode32_iq4_nl(const uint8_t *b, int, float *o) {
    const float d = h2f(b);
    const uint8_t *q = b + 2;
#pragma unroll
    for (int j = 0; j < 16; j++) { o[j] = d * kvalues_iq4nl[q[j] & 15]; o[j + 16] = d * kvalues_iq4nl[q[j] >> 4]; }
}

// ---- Q6_K: ql[128] low 4 bits | qh[64] high 2 bits | scales[16] int8 | d. (MTP head only)
// Within each 128-weight half, sub-block g (0..3) takes ql[l] or ql[l+32] (low/high nibble) and
// bits 2g..2g+1 of qh[l].
template <> struct Q<T_Q6_K> { static constexpr int BYTES = 210, SUBS = 8; };
__device__ __forceinline__ void decode32_q6_k(const uint8_t *b, int s, float *o) {
    const int n = s / 4, g = s % 4;
    const uint8_t *ql = b + 64 * n + (g & 1) * 32, *qh = b + 128 + 32 * n;
    const int8_t *sc = (const int8_t *)(b + 192) + 8 * n + 2 * g;
    const float d = h2f(b + 208);
#pragma unroll
    for (int l = 0; l < 32; l++) {
        const int q = (((ql[l] >> 4 * (g / 2)) & 15) | (((qh[l] >> 2 * g) & 3) << 4)) - 32;
        o[l] = d * sc[l / 16] * q;
    }
}

// The IQ2/IQ3 formats store unsigned magnitudes from a lattice codebook (grid) and signs
// separately. Signs come as 7 bits per 8 weights; the 8th is implied by even parity, which
// ksigns_iq2xs[] expands to a full 8-bit mask.
__device__ __forceinline__ void put8_signed(float *o, float dl, const uint8_t *grid, uint8_t signs) {
#pragma unroll
    for (int j = 0; j < 8; j++) o[j] = dl * grid[j] * ((signs >> j) & 1 ? -1.f : 1.f);
}

// ---- IQ2_XXS: d | 8 x (4 grid bytes, u32 of 4x7 sign bits + 4-bit scale). 2.06 bpw
template <> struct Q<T_IQ2_XXS> { static constexpr int BYTES = 66, SUBS = 8; };
__device__ __forceinline__ void decode32_iq2_xxs(const uint8_t *b, int s, float *o) {
    const float d = h2f(b);
    const uint8_t *q = b + 2 + 8 * s;
    const uint32_t aux = u32(q + 4);
    const float dl = d * (0.5f + (aux >> 28)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; l++)
        put8_signed(o + 8 * l, dl, (const uint8_t *)(iq2xxs_grid + q[l]), ksigns_iq2xs[(aux >> 7 * l) & 127]);
}

// ---- IQ2_XS: d | qs u16[32] (9-bit grid idx + 7-bit signs) | scales[8] (two 4-bit per sub-block)
template <> struct Q<T_IQ2_XS> { static constexpr int BYTES = 74, SUBS = 8; };
__device__ __forceinline__ void decode32_iq2_xs(const uint8_t *b, int s, float *o) {
    const float d = h2f(b);
    const uint8_t *qs = b + 2 + 8 * s;
    const uint8_t sc = b[66 + s];
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint16_t v = u16(qs + 2 * l);
        const float dl = d * (0.5f + ((l < 2 ? sc : sc >> 4) & 15)) * 0.25f;
        put8_signed(o + 8 * l, dl, (const uint8_t *)(iq2xs_grid + (v & 511)), ksigns_iq2xs[v >> 9]);
    }
}

// ---- IQ2_S: d | qs[32] grid low bits | signs[32] | qh[8] grid high bits | scales[8]
template <> struct Q<T_IQ2_S> { static constexpr int BYTES = 82, SUBS = 8; };
__device__ __forceinline__ void decode32_iq2_s(const uint8_t *b, int s, float *o) {
    const float d = h2f(b);
    const uint8_t *qs = b + 2 + 4 * s, *signs = b + 2 + 32 + 4 * s;
    const uint8_t qh = b[66 + s], sc = b[74 + s];
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const float dl = d * (0.5f + ((l < 2 ? sc : sc >> 4) & 15)) * 0.25f;
        const int idx = qs[l] | ((qh << (8 - 2 * l)) & 0x300);
        put8_signed(o + 8 * l, dl, (const uint8_t *)(iq2s_grid + idx), signs[l]);
    }
}

// ---- IQ3_XXS: d | 64 grid bytes (4 weights each) | 8 x u32 (4x7 sign bits + 4-bit scale)
template <> struct Q<T_IQ3_XXS> { static constexpr int BYTES = 98, SUBS = 8; };
__device__ __forceinline__ void decode32_iq3_xxs(const uint8_t *b, int s, float *o) {
    const float d = h2f(b);
    const uint8_t *qs = b + 2 + 8 * s;
    const uint32_t aux = u32(b + 2 + 64 + 4 * s);
    const float dl = d * (0.5f + (aux >> 28)) * 0.5f;
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint8_t signs = ksigns_iq2xs[(aux >> 7 * l) & 127];
        const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l]);
        const uint8_t *g2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            o[8 * l + j]     = dl * g1[j] * ((signs >> j) & 1 ? -1.f : 1.f);
            o[8 * l + j + 4] = dl * g2[j] * ((signs >> (j + 4)) & 1 ? -1.f : 1.f);
        }
    }
}

// ---- IQ3_S: d | qs[64] | qh[8] (9th grid bit) | signs[32] | scales[4] (4-bit, odd values)
template <> struct Q<T_IQ3_S> { static constexpr int BYTES = 110, SUBS = 8; };
__device__ __forceinline__ void decode32_iq3_s(const uint8_t *b, int s, float *o) {
    const float d = h2f(b);
    const uint8_t *qs = b + 2 + 8 * s, *signs = b + 2 + 64 + 8 + 4 * s;
    const uint8_t qh = b[66 + s];
    const float dl = d * (1 + 2 * ((b[106 + s / 2] >> 4 * (s % 2)) & 15));
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const uint8_t *g1 = (const uint8_t *)(iq3s_grid + (qs[2 * l] | ((qh << (8 - 2 * l)) & 256)));
        const uint8_t *g2 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)));
#pragma unroll
        for (int j = 0; j < 4; j++) {
            o[8 * l + j]     = dl * g1[j] * ((signs[l] >> j) & 1 ? -1.f : 1.f);
            o[8 * l + j + 4] = dl * g2[j] * ((signs[l] >> (j + 4)) & 1 ? -1.f : 1.f);
        }
    }
}

// ---- IQ1_S: d | qs[32] grid low 8 bits | qh u16[8]: per sub-block 4x3 grid high bits,
// 3-bit scale, sign of a shared +-1/8 offset. Grid entries are ternary {-1,0,1}. 1.56 bpw
template <> struct Q<T_IQ1_S> { static constexpr int BYTES = 50, SUBS = 8; };
__device__ __forceinline__ void decode32_iq1_s(const uint8_t *b, int s, float *o) {
    const float d = h2f(b);
    const uint8_t *qs = b + 2 + 4 * s;
    const uint16_t qh = u16(b + 34 + 2 * s);
    const float dl = d * (2 * ((qh >> 12) & 7) + 1);
    const float delta = qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const int8_t *g = (const int8_t *)(iq1s_grid + (qs[l] | (((qh >> 3 * l) & 7) << 8)));
#pragma unroll
        for (int j = 0; j < 8; j++) o[8 * l + j] = dl * (g[j] + delta);
    }
}

// ---- IQ1_M: qs[32] | qh[16] | scales[8]. No explicit d: the fp16 super-scale is scattered over
// the top nibbles of the four u16 scale words. Each half (16 weights) has its own 3-bit scale and
// each group of 8 its own offset sign. 1.75 bpw
template <> struct Q<T_IQ1_M> { static constexpr int BYTES = 56, SUBS = 8; };
__device__ __forceinline__ void decode32_iq1_m(const uint8_t *b, int s, float *o) {
    const uint8_t *qs = b + 4 * s, *qh = b + 32 + 2 * s;
    const uint8_t *scb = b + 48;
    uint16_t sc[4];
#pragma unroll
    for (int i = 0; i < 4; i++) sc[i] = u16(scb + 2 * i);
    const uint16_t dbits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    __half dh; memcpy(&dh, &dbits, 2);
    const float d = __half2float(dh);
    const float dl1 = d * (2 * ((sc[s / 2] >> (6 * (s % 2) + 0)) & 7) + 1);
    const float dl2 = d * (2 * ((sc[s / 2] >> (6 * (s % 2) + 3)) & 7) + 1);
    const int idx[4] = {qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700),
                        qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700)};
    const float delta[4] = {qh[0] & 0x08 ? -IQ1M_DELTA : IQ1M_DELTA, qh[0] & 0x80 ? -IQ1M_DELTA : IQ1M_DELTA,
                            qh[1] & 0x08 ? -IQ1M_DELTA : IQ1M_DELTA, qh[1] & 0x80 ? -IQ1M_DELTA : IQ1M_DELTA};
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const int8_t *g = (const int8_t *)(iq1s_grid + idx[l]);
        const float dl = l < 2 ? dl1 : dl2;
#pragma unroll
        for (int j = 0; j < 8; j++) o[8 * l + j] = dl * (g[j] + delta[l]);
    }
}

// ---- IQ4_XS: d | scales_h u16 | scales_l[4] | qs[128]. 4-bit indices into a non-linear table.
template <> struct Q<T_IQ4_XS> { static constexpr int BYTES = 136, SUBS = 8; };
__device__ __forceinline__ void decode32_iq4_xs(const uint8_t *b, int s, float *o) {
    const float d = h2f(b);
    const uint16_t sh = u16(b + 2);
    const int ls = ((b[4 + s / 2] >> 4 * (s % 2)) & 15) | (((sh >> 2 * s) & 3) << 4);
    const float dl = d * (ls - 32);
    const uint8_t *qs = b + 8 + 16 * s;
#pragma unroll
    for (int j = 0; j < 16; j++) { o[j] = dl * kvalues_iq4nl[qs[j] & 15]; o[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4]; }
}

template <> struct Q<1000> { static constexpr int BYTES = 50, SUBS = 8; };  // T_IQ1_S_R (quants_int.cuh)

// Dispatch on the compile-time type.
template <int T> __device__ __forceinline__ void decode32(const uint8_t *b, int s, float *o) {
    if constexpr (T == T_Q8_0) decode32_q8_0(b, s, o);
    else if constexpr (T == T_Q4_0) decode32_q4_0(b, s, o);
    else if constexpr (T == T_Q2_K) decode32_q2_k(b, s, o);
    else if constexpr (T == T_Q3_K) decode32_q3_k(b, s, o);
    else if constexpr (T == T_Q4_K) decode32_q4_k(b, s, o);
    else if constexpr (T == T_Q6_K) decode32_q6_k(b, s, o);
    else if constexpr (T == T_Q5_K) decode32_q5_k(b, s, o);
    else if constexpr (T == T_IQ4_NL) decode32_iq4_nl(b, s, o);
    else if constexpr (T == T_IQ2_XXS) decode32_iq2_xxs(b, s, o);
    else if constexpr (T == T_IQ2_XS) decode32_iq2_xs(b, s, o);
    else if constexpr (T == T_IQ2_S) decode32_iq2_s(b, s, o);
    else if constexpr (T == T_IQ3_XXS) decode32_iq3_xxs(b, s, o);
    else if constexpr (T == T_IQ3_S) decode32_iq3_s(b, s, o);
    else if constexpr (T == T_IQ1_S) decode32_iq1_s(b, s, o);
    else if constexpr (T == T_IQ1_M) decode32_iq1_m(b, s, o);
    else if constexpr (T == T_IQ4_XS) decode32_iq4_xs(b, s, o);
    else static_assert(T < 0, "format not used by this model");
}

// Expand a list of the supported types into a switch. F(T) is invoked with a constexpr int.
#define FOR_EACH_QTYPE(F) \
    F(T_Q8_0) F(T_Q4_0) F(T_Q2_K) F(T_Q3_K) F(T_Q4_K) F(T_Q6_K) F(T_IQ2_XXS) F(T_IQ2_XS) F(T_IQ2_S) \
    F(T_IQ3_XXS) F(T_IQ3_S) F(T_IQ1_S) F(T_IQ1_M) F(T_IQ4_XS) F(T_Q5_K) F(T_IQ4_NL)
