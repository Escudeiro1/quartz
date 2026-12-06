// Quartz model: Qwen4-35B-A3B weights on two GPUs, recurrent + KV state, and the forward pass.
// Layout: layers [0, split) on the helper card (RTX 3070), layers [split, 40) + output head on the main
// card (RTX 5060 Ti). The token embedding lives with layer 0. The PLE n-gram table stays in the
// mmap'd shard-2 file (page cache / RAM): the 16 rows a token needs are hashed and decoded on the CPU.
#pragma once
#include "gguf.h"
#include "kernels.cuh"
#include <string>
#include <vector>
#include <cmath>

static inline float h2f_host(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t f;
    if (e == 0) { if (!m) f = s << 31; else { int ee = -1; uint32_t mm = m; do { ee++; mm <<= 1; } while (!(mm & 1024)); f = (s << 31) | ((127 - 15 - ee) << 23) | ((mm & 1023) << 13); } }
    else if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13);
    else f = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
}
static inline float bf2f_host(uint16_t h) { uint32_t f = (uint32_t)h << 16; float o; memcpy(&o, &f, 4); return o; }
static const int8_t kvalues_iq4nl_host[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

struct Dev {
    int id = -1;
    cudaStream_t st = nullptr;
    size_t used = 0;
    void use() const { CK(cudaSetDevice(id)); }
    template <class T> T *alloc(size_t n) { use(); T *p; CK(cudaMalloc(&p, n * sizeof(T))); used += n * sizeof(T); return p; }
};

struct Layer {
    int dev = 0;  // 0 = helper, 1 = main
    bool attn = false, ple = false;
    // hyper-connection mixers
    float *hca_norm, *hcf_norm;   // [8192]
    Wt hca_down, hca_up, hcf_down, hcf_up;   // down: 260 x 8192 (256 low-rank + 4 inject), up: 8192 x 256
    // DeltaNet
    Wt qkvz, ba, ssm_out;
    float *conv_w, *dt_bias, *ssm_a, *ssm_norm;
    // attention
    Wt wq, wk, wv, wo, idx_q, idx_k;
    float *q_norm, *k_norm, *idx_qn, *idx_kn;
    // PLE (layer 1)
    Wt ple_key, ple_value;
    float *ple_nk, *ple_nq, *ple_nc, *ple_conv;
    // MoE
    Wt router;    // 256 x 2048 F32
    Wt gate_e, up_e, down_e;   // per-expert matrices: gate/up 512 x 2048, down 2048 x 512 (x 256 experts)
    Wt sh_gate, sh_up, sh_down;
    float *sh_gate_inp;        // [2048]
    // state
    float *conv_state = nullptr, *ssm_state = nullptr, *ple_hist = nullptr;
    __half *Kc = nullptr, *Vc = nullptr;
};

struct Scratch {   // per device, sized for B_MAX tokens
    float *res, *xn, *lo, *gate, *mixed, *out, *big, *conv_out, *lin_o, *lin_y, *qfull, *k, *v, *q, *att, *scores;
    float *rlog, *wts, *h, *shg, *shu, *shy, *gsh;
    int *ids, *pos;
    float *ple_emb, *ple_key, *ple_val, *ple_kn, *ple_qn, *ple_gated, *ple_norm;
    float *logits;
};

struct Model {
    static constexpr int B_MAX = 8;
    Gguf g1, g2;
    Dev dev[2];
    int split = 13, max_ctx = 4096;
    Layer L[NL];
    Wt tok_embd, output, head_down, head_up;
    float *head_norm = nullptr;
    Scratch S[2];
    // PLE hash
    uint64_t ple_mult[3]; uint32_t ple_off[PLE_HEADS], ple_voc[PLE_HEADS];
    int ple_eos = 248044, ple_img = 248056;
    const uint8_t *ple_table = nullptr; size_t ple_row_bytes = 0;
    std::vector<int> history;   // every token fed so far (for the n-gram hash)
    float *h_ple = nullptr;     // pinned host staging [B_MAX][2048]

    Model(const char *shard1, const char *shard2, int split_, int ctx) : g1(shard1), g2(shard2), split(split_), max_ctx(ctx) {}

    // ---------- loading ----------
    Wt upload(int d, const std::string &name, int rows_per_mat = -1) {
        const GgufTensor &t = g1.find(name) ? g1.get(name) : g2.get(name);
        Wt w; w.cols = (int)t.dims[0];
        w.rows = rows_per_mat > 0 ? rows_per_mat : (int)(t.ne() / t.dims[0]);
        Dev &dv = dev[d];
        if (t.type == T_F32 || t.type == T_F16 || t.type == T_BF16) {
            std::vector<float> f(t.ne());
            for (uint64_t i = 0; i < t.ne(); i++) {
                if (t.type == T_F32) memcpy(&f[i], t.data + 4 * i, 4);
                else { uint16_t h; memcpy(&h, t.data + 2 * i, 2); f[i] = t.type == T_F16 ? h2f_host(h) : bf2f_host(h); }
            }
            float *p = dv.alloc<float>(t.ne());
            CK(cudaMemcpy(p, f.data(), t.ne() * 4, cudaMemcpyHostToDevice));
            w.p = (const uint8_t *)p; w.type = T_F32; w.row_bytes = (size_t)w.cols * 4;
        } else {
            uint8_t *p = dv.alloc<uint8_t>(t.nbytes);
            CK(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice));
            w.p = p; w.type = (int)t.type; w.row_bytes = t.row_bytes();
        }
        return w;
    }
    float *upf(int d, const std::string &name) { return (float *)upload(d, name).p; }

    static int pick_device(int major) {
        int n = 0; CK(cudaGetDeviceCount(&n));
        for (int i = 0; i < n; i++) { cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, i)); if (p.major == major) return i; }
        fprintf(stderr, "no GPU with compute capability %d.x\n", major); exit(1);
    }

    void load() {
        dev[0].id = pick_device(8); dev[1].id = pick_device(12);
        for (auto &d : dev) { d.use(); CK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)); CK(cudaStreamCreateWithFlags(&d.st, cudaStreamNonBlocking)); }
        const std::string b = "blk.";
        tok_embd = upload(0, "token_embd.weight");
        for (int il = 0; il < NL; il++) {
            Layer &l = L[il];
            l.dev = il < split ? 0 : 1;
            const int d = l.dev;
            const std::string p = b + std::to_string(il) + ".";
            l.attn = (il + 1) % 4 == 0;
            l.ple = il == 1;
            l.hca_norm = upf(d, p + "hc_attn_norm.weight"); l.hcf_norm = upf(d, p + "hc_ffn_norm.weight");
            l.hca_down = upload(d, p + "hc_attn_down_inject.weight"); l.hca_up = upload(d, p + "hc_attn_up.weight");
            l.hcf_down = upload(d, p + "hc_ffn_down_inject.weight"); l.hcf_up = upload(d, p + "hc_ffn_up.weight");
            if (l.attn) {
                l.wq = upload(d, p + "attn_q.weight"); l.wk = upload(d, p + "attn_k.weight"); l.wv = upload(d, p + "attn_v.weight");
                l.wo = upload(d, p + "attn_output.weight");
                l.q_norm = upf(d, p + "attn_q_norm.weight"); l.k_norm = upf(d, p + "attn_k_norm.weight");
                l.idx_q = upload(d, p + "indexer.q_proj.weight"); l.idx_k = upload(d, p + "indexer.k_proj.weight");
                l.idx_qn = upf(d, p + "indexer.q_norm.weight"); l.idx_kn = upf(d, p + "indexer.k_norm.weight");
                l.Kc = dev[d].alloc<__half>((size_t)max_ctx * AKV * AHD); l.Vc = dev[d].alloc<__half>((size_t)max_ctx * AKV * AHD);
            } else {
                l.qkvz = upload(d, p + "attn_qkv_gate.weight"); l.ba = upload(d, p + "ssm_beta_alpha.weight");
                l.ssm_out = upload(d, p + "ssm_out.weight");
                l.conv_w = upf(d, p + "ssm_conv1d.weight"); l.dt_bias = upf(d, p + "ssm_dt.bias"); l.ssm_a = upf(d, p + "ssm_a");
                l.ssm_norm = upf(d, p + "ssm_norm.weight");
                l.conv_state = dev[d].alloc<float>(3 * LIN_CONV);
                l.ssm_state = dev[d].alloc<float>((size_t)LIN_VH * LIN_DV * LIN_DK);
            }
            if (l.ple) {
                l.ple_key = upload(d, p + "ple_key.weight"); l.ple_value = upload(d, p + "ple_value.weight");
                l.ple_nk = upf(d, p + "ple_norm_key.weight"); l.ple_nq = upf(d, p + "ple_norm_query.weight");
                l.ple_nc = upf(d, p + "ple_norm_conv.weight"); l.ple_conv = upf(d, p + "ple_conv1d.weight");
                l.ple_hist = dev[d].alloc<float>((size_t)PLE_HIST * HCD);
            }
            l.router = upload(d, p + "ffn_gate_inp.weight");
            l.gate_e = upload(d, p + "ffn_gate_exps.weight", FF); l.up_e = upload(d, p + "ffn_up_exps.weight", FF);
            l.down_e = upload(d, p + "ffn_down_exps.weight", D);
            l.sh_gate = upload(d, p + "ffn_gate_shexp.weight"); l.sh_up = upload(d, p + "ffn_up_shexp.weight");
            l.sh_down = upload(d, p + "ffn_down_shexp.weight"); l.sh_gate_inp = upf(d, p + "ffn_gate_inp_shexp.weight");
            fprintf(stderr, "\rloaded layer %d/%d", il + 1, NL);
        }
        fprintf(stderr, "\n");
        head_norm = upf(1, "output_hc_norm.weight");
        head_down = upload(1, "output_hc_down.weight"); head_up = upload(1, "output_hc_up.weight");
        output = upload(1, "output.weight");
        // PLE hash constants and table
        auto mult = g1.u64_array("qwen4exp.ple.layer_multipliers");
        auto off = g1.u64_array("qwen4exp.ple.head_offsets"), voc = g1.u64_array("qwen4exp.ple.head_vocab_sizes");
        for (int i = 0; i < 3; i++) ple_mult[i] = mult[i];
        for (int h = 0; h < PLE_HEADS; h++) { ple_off[h] = (uint32_t)off[h]; ple_voc[h] = (uint32_t)voc[h]; }
        ple_eos = (int)g1.num("qwen4exp.ple.eos_token_id"); ple_img = (int)g1.num("qwen4exp.ple.image_token_id");
        const GgufTensor &pt = g2.get("per_layer_token_embd.weight");
        if (pt.type != T_IQ4_NL || pt.dims[0] != PLE_HD) { fprintf(stderr, "unexpected PLE table type %u\n", pt.type); exit(1); }
        ple_table = pt.data; ple_row_bytes = pt.row_bytes();
        CK(cudaMallocHost(&h_ple, (size_t)B_MAX * PLE_DIM * 4));
        for (int d = 0; d < 2; d++) alloc_scratch(d);
        reset();
        fprintf(stderr, "VRAM used: helper %.2f GiB, main %.2f GiB\n", dev[0].used / 1073741824.0, dev[1].used / 1073741824.0);
    }

    void alloc_scratch(int d) {
        Scratch &s = S[d]; Dev &v = dev[d]; const int B = B_MAX;
        s.res = v.alloc<float>(B * HCD); s.xn = v.alloc<float>(B * HCD); s.lo = v.alloc<float>(B * 260);
        s.gate = v.alloc<float>(B * HCD); s.mixed = v.alloc<float>(B * D); s.out = v.alloc<float>(B * D);
        s.big = v.alloc<float>(B * 12288); s.conv_out = v.alloc<float>(B * LIN_CONV); s.lin_o = v.alloc<float>(B * LIN_V);
        s.lin_y = v.alloc<float>(B * LIN_V); s.qfull = v.alloc<float>(B * AH * 2 * AHD); s.k = v.alloc<float>(B * AKV * AHD);
        s.v = v.alloc<float>(B * AKV * AHD); s.q = v.alloc<float>(B * AH * AHD); s.att = v.alloc<float>(B * AH * AHD);
        s.scores = v.alloc<float>((size_t)B * AH * max_ctx);
        s.rlog = v.alloc<float>(B * NE); s.wts = v.alloc<float>(B * NE_USED); s.ids = v.alloc<int>(B * NE_USED);
        s.h = v.alloc<float>(B * NE_USED * FF); s.shg = v.alloc<float>(B * FF_SH); s.shu = v.alloc<float>(B * FF_SH);
        s.shy = v.alloc<float>(B * D); s.gsh = v.alloc<float>(B); s.pos = v.alloc<int>(B);
        s.ple_emb = v.alloc<float>(B * PLE_DIM); s.ple_key = v.alloc<float>(B * HCD); s.ple_val = v.alloc<float>(B * D);
        s.ple_kn = v.alloc<float>(B * HCD); s.ple_qn = v.alloc<float>(B * HCD); s.ple_gated = v.alloc<float>(B * HCD);
        s.ple_norm = v.alloc<float>(B * HCD);
        s.logits = d == 1 ? v.alloc<float>((size_t)B * VOCAB) : nullptr;
    }

    void reset() {
        for (int il = 0; il < NL; il++) {
            Layer &l = L[il]; dev[l.dev].use();
            if (l.conv_state) CK(cudaMemset(l.conv_state, 0, 3 * LIN_CONV * 4));
            if (l.ssm_state) CK(cudaMemset(l.ssm_state, 0, (size_t)LIN_VH * LIN_DV * LIN_DK * 4));
            if (l.ple_hist) CK(cudaMemset(l.ple_hist, 0, (size_t)PLE_HIST * HCD * 4));
        }
        history.clear();
    }

    // ---------- PLE n-gram rows (CPU) ----------
    void ple_rows(int nb, const int *tok) {
        // history already contains the tokens before this batch
        const size_t base = history.size();
        for (int i = 0; i < nb; i++) {
            auto at = [&](long k) -> long { return k < (long)base ? history[k] : tok[k - base]; };
            const long p = (long)base + i;
            int64_t ctx[3]; ctx[0] = at(p);
            bool cut = false;
            for (int s = 1; s < 3; s++) {
                const long k = p - s;
                const long t = (cut || k < 0) ? -1 : at(k);
                cut = cut || t < 0 || t == ple_eos;
                ctx[s] = cut ? ple_eos : t;
            }
            float *dst = h_ple + (size_t)i * PLE_DIM;
            for (int n = 2; n <= 3; n++) {
                uint64_t mixed = (uint64_t)ctx[0] * ple_mult[0];
                for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * ple_mult[j];
                for (int gi = 0; gi < 8; gi++) {
                    const int h = (n - 2) * 8 + gi;
                    const uint64_t row = mixed % ple_voc[h] + ple_off[h];
                    const uint8_t *r = ple_table + row * ple_row_bytes;
                    float *o = dst + h * PLE_HD;
                    for (int blk = 0; blk < PLE_HD / 32; blk++) {   // IQ4_NL: fp16 d + 16 bytes of nibbles
                        const uint8_t *q = r + blk * 18;
                        uint16_t hd; memcpy(&hd, q, 2); const float dd = h2f_host(hd);
                        for (int j = 0; j < 16; j++) {
                            o[blk * 32 + j] = dd * kvalues_iq4nl_host[q[2 + j] & 15];
                            o[blk * 32 + j + 16] = dd * kvalues_iq4nl_host[q[2 + j] >> 4];
                        }
                    }
                }
            }
        }
    }

    // ---------- debug dumps (QDUMP=1): sum and edge values per token row, named like llama.cpp's eval-callback ----------
    bool dump_on = getenv("QDUMP") != nullptr;
    void dump(int d, const std::string &name, const float *p, int n, int nb, int ld = -1) {
        if (!dump_on) return;
        if (ld < 0) ld = n;
        dev[d].use(); CK(cudaStreamSynchronize(dev[d].st));
        std::vector<float> h((size_t)nb * ld);
        CK(cudaMemcpy(h.data(), p, h.size() * 4, cudaMemcpyDeviceToHost));
        double sum = 0;
        for (int b = 0; b < nb; b++) for (int i = 0; i < n; i++) sum += h[(size_t)b * ld + i];
        printf("DUMP %s sum=%.6f", name.c_str(), sum);
        for (int b = 0; b < nb; b++) { const float *r = h.data() + (size_t)b * ld; printf(" | %.4f %.4f %.4f .. %.4f %.4f %.4f", r[0], r[1], r[2], r[n-3], r[n-2], r[n-1]); }
        printf("\n");
    }

    // ---------- blocks ----------
    // Hyper-connection mixer: res [nb][4][2048] -> mixed [nb][2048]; s.lo keeps the 4 inject logits at col 256.
    void hc_mix(int d, const float *norm, const Wt &down, const Wt &up, int nb, bool has_inject) {
        Scratch &s = S[d]; cudaStream_t st = dev[d].st;
        rmsnorm_kernel<<<nb * HC, 256, 0, st>>>(s.res, norm, s.xn, D, HCD, EPS);
        matvec(down, s.xn, s.lo, nb, st, 1.f / HC);
        const int ld = has_inject ? 260 : 256;
        silu_kernel<<<(nb * HC_LR + 255) / 256, 256, 0, st>>>(s.lo, HC_LR, ld, nb);
        matvec(up, s.lo, s.gate, nb, st, 1.f, 0, ld);
        hc_mix_kernel<<<(nb * D + 255) / 256, 256, 0, st>>>(s.xn, s.gate, s.mixed, nb);
    }
    void hc_combine(int d, int nb) {
        Scratch &s = S[d];
        hc_combine_kernel<<<(nb * HCD + 255) / 256, 256, 0, dev[d].st>>>(s.res, s.out, s.lo + HC_LR, 260, nb);
    }

    void deltanet(Layer &l, int nb) {
        const int d = l.dev; Scratch &s = S[d]; cudaStream_t st = dev[d].st;
        matvec(l.qkvz, s.mixed, s.big, nb, st);                 // [nb][12288] = qkv 8192 | z 4096
        float *ba = s.gate;                                     // reuse: [nb][64]
        matvec(l.ba, s.mixed, ba, nb, st);
        conv_silu_kernel<<<LIN_CONV / 256, 256, 0, st>>>(s.big, 12288, l.conv_w, l.conv_state, s.conv_out, nb);
        deltanet_kernel<<<dim3(LIN_VH, LIN_DV / 4), dim3(32, 4), 0, st>>>(s.conv_out, ba, l.dt_bias, l.ssm_a, l.ssm_state, s.lin_o, nb);
        gated_norm_kernel<<<nb * LIN_VH, LIN_DV, 0, st>>>(s.lin_o, s.big, 12288, l.ssm_norm, s.lin_y);
        matvec(l.ssm_out, s.lin_y, s.out, nb, st);
    }

    void attention(Layer &l, int nb) {
        const int d = l.dev; Scratch &s = S[d]; cudaStream_t st = dev[d].st;
        matvec(l.wq, s.mixed, s.qfull, nb, st);
        matvec(l.wk, s.mixed, s.k, nb, st);
        matvec(l.wv, s.mixed, s.v, nb, st);
        attn_prep_kernel<<<nb * (AH + AKV), AHD, 0, st>>>(s.qfull, s.k, s.v, l.q_norm, l.k_norm, s.pos, s.q, l.Kc, l.Vc, nb);
        attn_dense_kernel<<<nb * AH, AHD, 0, st>>>(s.q, l.Kc, l.Vc, s.pos, s.qfull, s.scores, max_ctx, s.att);
        matvec(l.wo, s.att, s.out, nb, st);
    }

    void moe(Layer &l, int nb) {
        const int d = l.dev; Scratch &s = S[d]; cudaStream_t st = dev[d].st;
        matvec(l.router, s.mixed, s.rlog, nb, st);
        router_topk_kernel<<<nb, NE, 0, st>>>(s.rlog, s.ids, s.wts);
        const dim3 g1d(FF / MVW, nb * NE_USED);
#define GU(TG, TU) if (l.gate_e.type == TG && l.up_e.type == TU) { moe_gateup_kernel<TG, TU><<<g1d, MVW * 32, 0, st>>>(l.gate_e.p, l.up_e.p, l.gate_e.row_bytes, l.up_e.row_bytes, s.mixed, s.ids, s.h); done = true; }
        bool done = false;
        GU(T_IQ4_XS, T_IQ4_XS) else GU(T_Q5_K, T_Q5_K) else GU(T_Q4_K, T_Q4_K) else GU(T_Q6_K, T_Q6_K)
        if (!done) { fprintf(stderr, "gate/up expert types %d/%d\n", l.gate_e.type, l.up_e.type); exit(1); }
#undef GU
        const dim3 g2d(D / MVW, nb);
        switch (l.down_e.type) {
            case T_Q4_K: moe_down_kernel<T_Q4_K><<<g2d, MVW * 32, 0, st>>>(l.down_e.p, l.down_e.row_bytes, s.h, s.ids, s.wts, s.out, 0); break;
            case T_Q5_K: moe_down_kernel<T_Q5_K><<<g2d, MVW * 32, 0, st>>>(l.down_e.p, l.down_e.row_bytes, s.h, s.ids, s.wts, s.out, 0); break;
            case T_Q6_K: moe_down_kernel<T_Q6_K><<<g2d, MVW * 32, 0, st>>>(l.down_e.p, l.down_e.row_bytes, s.h, s.ids, s.wts, s.out, 0); break;
            default: fprintf(stderr, "down expert type %d\n", l.down_e.type); exit(1);
        }
        CK(cudaGetLastError());
        // shared expert, gated by sigmoid(w . x)
        matvec(l.sh_gate, s.mixed, s.shg, nb, st);
        matvec(l.sh_up, s.mixed, s.shu, nb, st);
        Wt gi; gi.p = (const uint8_t *)l.sh_gate_inp; gi.type = T_F32; gi.rows = 1; gi.cols = D; gi.row_bytes = D * 4;
        matvec(gi, s.mixed, s.gsh, nb, st);
        shexp_act_kernel<<<(nb * FF_SH + 255) / 256, 256, 0, st>>>(s.shg, s.shu, s.gsh, nb);
        matvec(l.sh_down, s.shg, s.out, nb, st, 1.f, 1);   // out += sigmoid(g) * down(silu(gate) * up)
    }

    void ple(Layer &l, int nb) {
        const int d = l.dev; Scratch &s = S[d]; cudaStream_t st = dev[d].st;
        CK(cudaMemcpyAsync(s.ple_emb, h_ple, (size_t)nb * PLE_DIM * 4, cudaMemcpyHostToDevice, st));
        dump(d, "ple_embd", s.ple_emb, PLE_DIM, nb);
        matvec(l.ple_key, s.ple_emb, s.ple_key, nb, st);       // [nb][8192]
        matvec(l.ple_value, s.ple_emb, s.ple_val, nb, st);     // [nb][2048]
        rmsnorm_kernel<<<nb * HC, 256, 0, st>>>(s.ple_key, l.ple_nk, s.ple_kn, D, HCD, EPS);
        rmsnorm_kernel<<<nb * HC, 256, 0, st>>>(s.res, l.ple_nq, s.ple_qn, D, HCD, EPS);
        ple_gate_kernel<<<nb * HC, 256, 0, st>>>(s.ple_kn, s.ple_qn, s.ple_val, s.ple_gated);
        rmsnorm_kernel<<<nb * HC, 256, 0, st>>>(s.ple_gated, l.ple_nc, s.ple_norm, D, HCD, EPS);
        ple_conv_kernel<<<HCD / 256, 256, 0, st>>>(s.ple_norm, l.ple_conv, l.ple_hist, s.ple_gated, s.res, nb);
    }

    // ---------- forward ----------
    // Feeds nb tokens at positions pos0.. and leaves logits for all of them in S[1].logits (if want_logits).
    void forward(const int *tok, int nb, int pos0, bool want_logits = true) {
        if (pos0 + nb > max_ctx) { fprintf(stderr, "context full (%d)\n", max_ctx); exit(1); }
        ple_rows(nb, tok);
        int hpos[B_MAX]; for (int i = 0; i < nb; i++) hpos[i] = pos0 + i;
        for (int d = 0; d < 2; d++) { dev[d].use(); CK(cudaMemcpyAsync(S[d].pos, hpos, nb * 4, cudaMemcpyHostToDevice, dev[d].st)); }
        // embedding on the helper card
        {
            dev[0].use(); Scratch &s = S[0]; cudaStream_t st = dev[0].st;
            int *dtok = S[0].ids;  // scratch for the token ids
            CK(cudaMemcpyAsync(dtok, tok, nb * 4, cudaMemcpyHostToDevice, st));
            switch (tok_embd.type) {
                case T_Q5_K: embed_kernel<T_Q5_K><<<nb, 64, 0, st>>>(tok_embd.p, tok_embd.row_bytes, dtok, s.mixed); break;
                case T_Q6_K: embed_kernel<T_Q6_K><<<nb, 64, 0, st>>>(tok_embd.p, tok_embd.row_bytes, dtok, s.mixed); break;
                case T_Q8_0: embed_kernel<T_Q8_0><<<nb, 64, 0, st>>>(tok_embd.p, tok_embd.row_bytes, dtok, s.mixed); break;
                default: fprintf(stderr, "token_embd type %d\n", tok_embd.type); exit(1);
            }
            hc_init_kernel<<<(nb * HCD + 255) / 256, 256, 0, st>>>(s.mixed, s.res, nb);
        }
        for (int il = 0; il < NL; il++) {
            Layer &l = L[il];
            const int d = l.dev;
            if (il == split) {   // hand the wide residual to the main card
                CK(cudaStreamSynchronize(dev[0].st));
                // on the main card's stream: the legacy default stream does not order with non-blocking streams
                CK(cudaMemcpyPeerAsync(S[1].res, dev[1].id, S[0].res, dev[0].id, (size_t)nb * HCD * 4, dev[1].st));
            }
            dev[d].use();
            const std::string sfx = "-" + std::to_string(il);
            if (l.ple) { ple(l, nb); dump(d, "ple_out" + sfx, S[d].res, HCD, nb); }
            hc_mix(d, l.hca_norm, l.hca_down, l.hca_up, nb, true);
            dump(d, "hc_mixed" + sfx, S[d].mixed, D, nb);
            if (l.attn) attention(l, nb); else deltanet(l, nb);
            dump(d, (l.attn ? "attn_output" : "linear_attn_out") + sfx, S[d].out, D, nb);
            hc_combine(d, nb);
            dump(d, "hc_combine" + sfx, S[d].res, HCD, nb);
            hc_mix(d, l.hcf_norm, l.hcf_down, l.hcf_up, nb, true);
            moe(l, nb);
            dump(d, "ffn_out" + sfx, S[d].out, D, nb);
            hc_combine(d, nb);
            dump(d, "l_last" + sfx, S[d].res, HCD, nb);
        }
        history.insert(history.end(), tok, tok + nb);
        if (want_logits) {
            dev[1].use(); Scratch &s = S[1];
            hc_mix(1, head_norm, head_down, head_up, nb, false);
            dump(1, "result_norm", s.mixed, D, nb);
            matvec(output, s.mixed, s.logits, nb, dev[1].st);
            dump(1, "result_output", s.logits, VOCAB, nb);
        }
        CK(cudaStreamSynchronize(dev[1].st));
    }
};
