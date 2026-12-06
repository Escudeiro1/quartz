// Quartz model: Qwen4-35B-A3B on two GPUs. Layers [0, split) + embedding on the helper card (RTX 3070),
// [split, 40) + head + MTP block on the main card (RTX 5060 Ti). Every step is device-driven (tokens,
// positions, n-gram hash, sampling, draft acceptance, rollback, drafting all on the GPU), so a step is two
// CUDA graphs, one per card, linked through a small pinned StepIO record (these cards have no P2P).
// The PLE n-gram table stays in host RAM (pinned, mapped); the helper card reads the rows it needs.
#pragma once
#include <functional>
#include <vector>
#include "gguf.h"
#include "mtp.cuh"
#include "prefill.cuh"
#include <map>
#include <string>
#include <vector>
#include <cmath>
#include <chrono>
#include <thread>
#include <fcntl.h>
#include <unistd.h>

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static inline float h2f_host(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t f;
    if (e == 0) { if (!m) f = s << 31; else { int ee = -1; uint32_t mm = m; do { ee++; mm <<= 1; } while (!(mm & 1024)); f = (s << 31) | ((127 - 15 - ee) << 23) | ((mm & 1023) << 13); } }
    else if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13);
    else f = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
}
static inline float bf2f_host(uint16_t h) { uint32_t f = (uint32_t)h << 16; float o; memcpy(&o, &f, 4); return o; }

struct Dev {
    int id = -1;
    cudaStream_t st = nullptr;
    size_t used = 0;
    bool dry = false;   // count only (sizing)
    std::vector<std::pair<char *, size_t>> *track = nullptr;   // record allocations (prefill scratch: the vision workspace borrows it)
    void use() const { CK(cudaSetDevice(id)); }
    template <class T> T *alloc(size_t n) { if (dry) { const size_t b = n * sizeof(T); used += b < (1u << 20) ? b : (b + (2u << 20) - 1) & ~size_t((2u << 20) - 1); return nullptr; }   /* dry: big ones rounded to 2 MB pages */ use(); T *p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); used += n * sizeof(T); if (track) track->push_back({(char *)p, n * sizeof(T)}); return p; }
};

struct Hw { const __half *p = nullptr; int rows = 0, cols = 0; };   // f16 matrix

struct Layer {
    int dev = 0, scr = 0;   // device, scratch set
    bool attn = false, ple = false;
    float *hca_norm, *hcf_norm;
    Wt hca_down, hca_up, hcf_down, hcf_up;
    Wt qkvz, ba, ssm_out;
    float *conv_w, *dt_bias, *ssm_a, *ssm_norm;
    Wt wq, wk, wv, wo;
    Hw idx_q, idx_k;
    float *q_norm, *k_norm, *idx_qn, *idx_kn;
    Hw ple_key, ple_value;
    float *ple_nk, *ple_nq, *ple_nc, *ple_conv;
    Hw router;   // 257 x 2048: the 256 expert logits + the shared-expert gate
    Wt gate_e, up_e, down_e, sh_gate, sh_up, sh_down;
    float *conv_state = nullptr, *ssm_state = nullptr, *ple_hist = nullptr;
    float *conv_snap = nullptr, *ssm_snap = nullptr, *ple_snap = nullptr;   // K_MAX states each
    __half *Kc = nullptr, *Vc = nullptr;   // f16, or int8 rows (--kv8: Kc/Vc point at int8 data)
    float *Ks = nullptr, *Vs = nullptr;    // --kv8: per (cell, head) row scales, in VRAM
    float *kraw = nullptr; __half *pooled = nullptr;   // QSA indexer: raw keys per cell, pooled keys per block
    KvCache kc;   // context in RAM: VRAM cache of selected blocks
};
constexpr size_t SSM_N = (size_t)LIN_VH * LIN_DV * LIN_DK, CONV_N = 3 * LIN_CONV, PLEH_N = (size_t)PLE_HIST * HCD;

struct Scratch {
    float *res, *xn, *loA, *loF, *mixed, *out, *qkvz, *ba, *qfull, *k, *v, *q, *scores, *rlog;
    XRec *xq, *mq, *yq, *attq, *hq;
    int *ids, *pos;
    float *wts;
    MoeU *mu;
    float *ple_emb, *ple_key, *ple_val, *ple_kn, *ple_qn, *ple_gated, *ple_norm;
    float *ikr, *iq, *raw; int *sel_cnt, *sel;
    unsigned *ihist = nullptr, *ist = nullptr; int *icnt = nullptr;   // decode indexer select
    float *po, *pml;   // split attention partials
};

constexpr int IDX_SB_MAX = 256;   // prefill rows scored per indexer pass (fewer at long contexts: the score buffer is rows x cells x 4 B)
struct PScratch {   // prefill scratch (PB rows) on one device
    float *res, *xn, *lo, *los, *upv, *mixed, *out, *qkvz, *ba, *qfull, *k, *v, *q, *rlog;
    XRec *xq, *mq, *yq, *attq;
    int *pos, *tok;
    // MoE
    int *ids, *counts, *offsets, *cursor, *stok, *spair; int4 *tiles; float *wts, *shg, *H, *Hs, *Y, *shH, *shHs, *ysh;
    // PLE (helper)
    float *ple_emb, *ple_key, *ple_val, *ple_kn, *ple_qn, *ple_gated, *ple_norm;
    // MTP rows (main)
    float *mres; XRec *x_eh;
    float *ikr, *iq, *raw; int *sel_cnt, *sel;
    // context in RAM: staging tiles of K / V, the attention state carried across tiles
    __half *kst = nullptr, *vst = nullptr; float *run_o = nullptr, *run_ml = nullptr;
};
constexpr int KV_TILE_MAX = 16384;   // cells per staged tile (32 MB of K + V)

struct Model {
    static constexpr int B_MAX = 8, RING = 1 << 16, NS = 3;
    Gguf g1, g2;
    Dev dev[2];
    int sdev[NS] = {0, 1, 1};   // scratch set -> device (set 2: the MTP block on the main card)
    int split = 13, max_ctx = 4096;
    int K = 0;                  // drafts per step (0 = no MTP)
    int draft_vocab = getenv("QDVOCAB") ? atoi(getenv("QDVOCAB")) : 65536;
    Layer L[NL + 1];            // L[40] = MTP block
    Wt tok_embd, tok_embd_m, output, output_draft, head_down, head_up, eh_proj, mhead_down, mhead_up;
    float *head_norm = nullptr, *enorm = nullptr, *hnorm = nullptr, *mhead_norm = nullptr;
    Scratch S[NS];
    int PB = getenv("QPB") ? atoi(getenv("QPB")) : 1536;
    int PBH = getenv("QPBH") ? atoi(getenv("QPBH")) : 768;   // helper sub-batch (its scratch rows; 8 GB card)
    int PBd(int d) const { return d == 0 ? std::min(PBH, PB) : PB; }
    PScratch P[2];
    float *h_resP[2] = {nullptr, nullptr};   // pinned hand-off, double-buffered
    int *h_tokP[2] = {nullptr, nullptr};
    cudaEvent_t ev_hdone[2], ev_mused[2];
    bool p_used[2] = {false, false};
    PleHash ple_hash;
    const uint8_t *ple_table_dev = nullptr;
    // helper card
    int *tok = nullptr, *tokhist = nullptr;
    // main card
    float *logits = nullptr, *dlogits = nullptr, *h_pend = nullptr, *h1 = nullptr;
    unsigned long long *amax = nullptr;
    int *samp = nullptr, *nacc = nullptr, *newtok = nullptr, *step_ctr = nullptr, *dtok = nullptr;
    XRec *x_eh = nullptr, *mq1 = nullptr;
    SampleParams *sp_dev = nullptr;
    unsigned char *seen = nullptr;              // tokens generated so far in this reply (presence penalty)
    StepIO *io_dev[2] = {nullptr, nullptr}, *io_next = nullptr;
    // host
    StepIO *h_io = nullptr;                      // pinned
    float *h_res = nullptr;                      // pinned, the residual hand-off
    int *ring = nullptr, *ring_dev = nullptr;    // mapped: emitted tokens
    int *emit = nullptr, *emit_dev = nullptr;    // mapped: number of emitted tokens
    int *stats = nullptr, *stats_dev = nullptr;  // mapped: speculative acceptance counters (accept_kernel)
    int launched = 0;                            // decode steps launched (stats[8] counts finished ones)
    int k_cur = 0;                               // adaptive draft count
    int st_prev[9] = {0};
    double acc_ema[K_MAX] = {0.8, 0.6, 0.5};
    cudaEvent_t e0, e1;
    struct Graphs { cudaGraphExec_t g[2] = {nullptr, nullptr}; };
    std::map<int, Graphs> graphs;
    std::function<void()> before_scratch;                    // runs before the prefill scratch is sized (vision weights)
    std::vector<std::pair<char *, size_t>> p1_regions;       // the main card's prefill scratch buffers
    std::vector<std::pair<char *, size_t>> p0_regions;       // the helper's
    float *img_host = nullptr; int img_slots = 0;            // image embeddings (mapped host memory)
    bool dump_on = getenv("QDUMP") != nullptr;
    bool dedup = getenv("QDEDUP") != nullptr;

    Model(const char *shard1, const char *shard2, int split_, int ctx) : g1(shard1), g2(shard2), split(split_), max_ctx(ctx) {}

    // ---------- loading ----------
    const GgufTensor &tensor(const std::string &name) { return g1.find(name) ? g1.get(name) : g2.get(name); }
    static std::vector<float> to_f32(const GgufTensor &t) {
        std::vector<float> f(t.ne());
        for (uint64_t i = 0; i < t.ne(); i++) {
            if (t.type == T_F32) memcpy(&f[i], t.data + 4 * i, 4);
            else { uint16_t h; memcpy(&h, t.data + 2 * i, 2); f[i] = t.type == T_F16 ? h2f_host(h) : bf2f_host(h); }
        }
        return f;
    }
    Wt upload(int d, const std::string &name, int rows_per_mat = -1) {
        const GgufTensor &t = tensor(name);
        if (t.type == T_F32 || t.type == T_F16 || t.type == T_BF16) { fprintf(stderr, "%s: float matrix on the quantized path\n", name.c_str()); exit(1); }
        Wt w; w.cols = (int)t.dims[0];
        w.rows = rows_per_mat > 0 ? rows_per_mat : (int)(t.ne() / t.dims[0]);
        uint8_t *p = dev[d].alloc<uint8_t>(t.nbytes);
        w.p = p; w.type = (int)t.type; w.row_bytes = t.row_bytes();
        if (t.type == T_Q8_0 && w.cols % 256 == 0) {   // repack to Q8R (aligned loads)
            std::vector<uint8_t> r(t.nbytes);
            const size_t ngrp = t.nbytes / 272;
            for (size_t g = 0; g < ngrp; g++) {
                const uint8_t *src = t.data + g * 272;
                uint8_t *dst = r.data() + g * 272;
                for (int k = 0; k < 8; k++) { memcpy(dst + 2 * k, src + 34 * k, 2); memcpy(dst + 16 + 32 * k, src + 34 * k + 2, 32); }
            }
            CK(cudaMemcpy(p, r.data(), t.nbytes, cudaMemcpyHostToDevice));
            w.type = T_Q8R;
        } else CK(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice));
        return w;
    }
    float *upf(int d, const std::string &name) {
        auto f = to_f32(tensor(name));
        float *p = dev[d].alloc<float>(f.size());
        CK(cudaMemcpy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
        return p;
    }
    Hw uph(int d, const std::vector<std::string> &names) {   // f16 matrix from one or more float tensors (rows appended)
        std::vector<__half> h; Hw w;
        for (auto &n : names) {
            const GgufTensor &t = tensor(n);
            auto f = to_f32(t);
            w.cols = (int)t.dims[0]; w.rows += (int)(t.ne() / t.dims[0]);
            for (float v : f) h.push_back(__float2half(v));
        }
        __half *p = dev[d].alloc<__half>(h.size());
        CK(cudaMemcpy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        w.p = p;
        return w;
    }
    static int pick_device(int major) {
        int n = 0; CK(cudaGetDeviceCount(&n));
        for (int i = 0; i < n; i++) { cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, i)); if (p.major == major) return i; }
        fprintf(stderr, "no GPU with compute capability %d.x\n", major); exit(1);
    }

    void load_layer(int il, int d, int scr) {
        Layer &l = L[il];
        l.dev = d; l.scr = scr;
        const std::string p = "blk." + std::to_string(il) + ".";
        l.attn = (il + 1) % 4 == 0 || il == NL;
        l.ple = il == 1;
        l.hca_norm = upf(d, p + "hc_attn_norm.weight"); l.hcf_norm = upf(d, p + "hc_ffn_norm.weight");
        l.hca_down = upload(d, p + "hc_attn_down_inject.weight"); l.hca_up = upload(d, p + "hc_attn_up.weight");
        l.hcf_down = upload(d, p + "hc_ffn_down_inject.weight"); l.hcf_up = upload(d, p + "hc_ffn_up.weight");
        if (l.attn) {
            l.wq = upload(d, p + "attn_q.weight"); l.wk = upload(d, p + "attn_k.weight"); l.wv = upload(d, p + "attn_v.weight");
            l.wo = upload(d, p + "attn_output.weight");
            l.q_norm = upf(d, p + "attn_q_norm.weight"); l.k_norm = upf(d, p + "attn_k_norm.weight");
            l.idx_q = uph(d, {p + "indexer.q_proj.weight"}); l.idx_k = uph(d, {p + "indexer.k_proj.weight"});
            l.idx_qn = upf(d, p + "indexer.q_norm.weight"); l.idx_kn = upf(d, p + "indexer.k_norm.weight");
            if (kv8) {
                l.Kc = (__half *)kv_alloc<int8_t>(d, (size_t)max_ctx * AKV * AHD); l.Vc = (__half *)kv_alloc<int8_t>(d, (size_t)max_ctx * AKV * AHD);
                l.Ks = dev[d].alloc<float>((size_t)max_ctx * AKV); l.Vs = dev[d].alloc<float>((size_t)max_ctx * AKV);
                l.kraw = (float *)kv_alloc<__half>(d, (size_t)max_ctx * IDX_D);
            } else {
                l.Kc = kv_alloc<__half>(d, (size_t)max_ctx * AKV * AHD); l.Vc = kv_alloc<__half>(d, (size_t)max_ctx * AKV * AHD);
                l.kraw = kv_alloc<float>(d, (size_t)max_ctx * IDX_D);
            }
            l.pooled = dev[d].alloc<__half>((size_t)max_ctx / IDX_POOL * IDX_D);
            if (kv_ram && kvc_pools > 0) {
                KvCache &c = l.kc; Dev &v = dev[d]; c.C = kvc_pools; c.esz = kv8 ? 1 : 2;
                c.slot_of = v.alloc<int>(max_ctx / IDX_POOL); c.pool_of = v.alloc<int>(c.C); c.stamp = v.alloc<int>(c.C);
                c.miss = v.alloc<int>(B_MAX * IDX_TOP); c.ctl = v.alloc<int>(8); c.ref = v.alloc<unsigned char>(c.C);
                CK(cudaMemset(c.slot_of, 0xff, (size_t)(max_ctx / IDX_POOL) * 4)); CK(cudaMemset(c.pool_of, 0xff, (size_t)c.C * 4));
                CK(cudaMemset(c.stamp, 0xff, (size_t)c.C * 4));
            }
        } else {
            l.qkvz = upload(d, p + "attn_qkv_gate.weight"); l.ba = upload(d, p + "ssm_beta_alpha.weight");
            l.ssm_out = upload(d, p + "ssm_out.weight");
            l.conv_w = upf(d, p + "ssm_conv1d.weight"); l.dt_bias = upf(d, p + "ssm_dt.bias"); l.ssm_a = upf(d, p + "ssm_a");
            l.ssm_norm = upf(d, p + "ssm_norm.weight");
            l.conv_state = dev[d].alloc<float>(CONV_N);
            l.ssm_state = dev[d].alloc<float>(SSM_N);
            if (K > 0) { l.conv_snap = dev[d].alloc<float>(K * CONV_N); l.ssm_snap = dev[d].alloc<float>(K * SSM_N); }
        }
        if (l.ple) {
            l.ple_key = uph(d, {p + "ple_key.weight"}); l.ple_value = uph(d, {p + "ple_value.weight"});
            l.ple_nk = upf(d, p + "ple_norm_key.weight"); l.ple_nq = upf(d, p + "ple_norm_query.weight");
            l.ple_nc = upf(d, p + "ple_norm_conv.weight"); l.ple_conv = upf(d, p + "ple_conv1d.weight");
            l.ple_hist = dev[d].alloc<float>(PLEH_N);
            if (K > 0) l.ple_snap = dev[d].alloc<float>(K * PLEH_N);
        }
        l.router = uph(d, {p + "ffn_gate_inp.weight", p + "ffn_gate_inp_shexp.weight"});
        l.gate_e = upload(d, p + "ffn_gate_exps.weight", FF); l.up_e = upload(d, p + "ffn_up_exps.weight", FF);
        l.down_e = upload(d, p + "ffn_down_exps.weight", D);
        l.sh_gate = upload(d, p + "ffn_gate_shexp.weight"); l.sh_up = upload(d, p + "ffn_up_shexp.weight");
        l.sh_down = upload(d, p + "ffn_down_shexp.weight");
    }

    // Context in system RAM (--kv-ram): the attention K/V and the indexer's raw keys of every attention layer
    // live in pinned, mapped host memory and the kernels read them over PCIe; only the small pooled keys stay
    // in VRAM. Bytes per context token in RAM: attention layers x (K + V + raw key).
    int idx_sb() const { return std::max(16, std::min(IDX_SB_MAX, (int)((32u << 20) / (4ull * max_ctx)) / 16 * 16)); }   // <= 32 MB
    bool kv_ram = getenv("QKVRAM") != nullptr;
    bool kv8 = getenv("QKV8") != nullptr;
    bool idx_old = getenv("QIDXOLD") != nullptr;   
    bool kvc_serial = getenv("QKVCSER") != nullptr;   // block cache slots chosen by one thread   // decode indexer: the one-block-per-row select   // K/V as int8 rows + scales, indexer raw keys as f16
    int kv_tile = getenv("QKVT") ? atoi(getenv("QKVT")) / 4 * 4 : KV_TILE_MAX;
    // blocks in each layer's VRAM cache (8 KB each); must exceed what one step can select (B_MAX rows x 512)
    int kvc_pools = getenv("QKVC") ? (atoi(getenv("QKVC")) > 0 ? std::max(atoi(getenv("QKVC")), B_MAX * IDX_TOP + 64) : 0) : 8192;
    // The block caches' K/V live in the prefill scratch (decode and prefill never run at once): a prefill
    // drops every cached block. Whatever does not fit there gets its own VRAM.
    void kvc_place() {
        std::vector<size_t> left[2];
        for (auto &r : p0_regions) left[0].push_back(r.second);
        for (auto &r : p1_regions) left[1].push_back(r.second);
        int own = 0;
        for (int il = 0; il <= NL; il++) {
            Layer &l = L[il];
            if (!l.attn || !l.kc.C || (il == NL && K == 0)) continue;
            auto &reg = l.dev == 1 ? p1_regions : p0_regions; auto &lf = left[l.dev];
            for (__half **pp : {&l.kc.K, &l.kc.V}) {
                const size_t bytes = (size_t)l.kc.C * KVC_POOL_H * l.kc.esz, need = (bytes + 255) & ~size_t(255);
                int best = -1;
                for (int i = 0; i < (int)lf.size(); i++) if (lf[i] >= need && (best < 0 || lf[i] < lf[best])) best = i;
                if (best >= 0) { *pp = (__half *)(reg[best].first + (reg[best].second - lf[best])); lf[best] -= need; }
                else { *pp = (__half *)dev[l.dev].alloc<char>(bytes); own++; }
            }
        }
        if (kv_ram && kvc_pools) fprintf(stderr, "block cache: %d blocks per layer, %d of its buffers outside the prefill scratch\n", kvc_pools, own);
    }
    void kvc_drop_from(int pos0) {   // cached blocks at or after pos0 are about to be rewritten
        for (int il = 0; il <= NL; il++) {
            Layer &l = L[il];
            if (!l.attn || !l.kc.C || (il == NL && K == 0)) continue;
            dev[l.dev].use();
            kvc_drop_kernel<<<(l.kc.C + 255) / 256, 256, 0, dev[l.dev].st>>>(l.kc, pos0 / IDX_POOL);
        }
    }
    void kvc_stats() {
        long miss = 0, look = 0;
        for (int il = 0; il <= NL; il++) {
            Layer &l = L[il];
            if (!l.attn || !l.kc.C || (il == NL && K == 0)) continue;
            int h[8]; dev[l.dev].use(); CK(cudaMemcpy(h, l.kc.ctl, 32, cudaMemcpyDeviceToHost));
            miss += h[3]; look += h[4];
        }
        if (look) fprintf(stderr, "block cache: %ld of %ld block reads missed (%.1f%%), %d blocks per layer\n", miss, look, 100.0 * miss / look, kvc_pools);
    }
    size_t kv_host_bytes = 0;
    static size_t mem_available() {
        FILE *f = fopen("/proc/meminfo", "r"); char k[64]; unsigned long long v; size_t a = 0;
        while (f && fscanf(f, "%63s %llu kB\n", k, &v) == 2) if (!strcmp(k, "MemAvailable:")) { a = v * 1024; break; }
        if (f) fclose(f);
        return a;
    }
    size_t kv_token_bytes() const { return kv8 ? (size_t)AKV * AHD * 2 + IDX_D * 2 : (size_t)AKV * AHD * 2 * 2 + IDX_D * 4; }   // per attention layer, in RAM
    template <class T> T *kv_alloc(int d, size_t n) {
        if (!kv_ram) return dev[d].alloc<T>(n);
        T *p; CK(cudaHostAlloc((void **)&p, n * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable));
        memset((void *)p, 0, n * sizeof(T)); kv_host_bytes += n * sizeof(T);
        return p;
    }
    // RAM guard: what this process will pin (context, n-gram table, checkpoints, images) must leave >= 2 GB available
    void ram_guard() {
        int nattn = 0; for (int il = 0; il <= NL; il++) if ((il + 1) % 4 == 0 || il == NL) nattn++;
        const size_t floor = 2ull << 30, extra = 1ull << 30;   // checkpoints, image buffer, staging
        const size_t ple = g2.get("per_layer_token_embd.weight").nbytes;
        const size_t kv = kv_ram ? (size_t)max_ctx * nattn * kv_token_bytes() : 0;
        if (kv8 && (!attn_tc || !attn_split || getenv("QNOIDXD"))) { fprintf(stderr, "--kv8 needs the tensor-core and split attention kernels\n"); exit(1); }
        const size_t avail = mem_available();
        fprintf(stderr, "RAM: %.1f GiB available; will pin %.1f GiB (n-gram %.1f + context %.1f + ~1 other)\n",
                avail / 1073741824.0, (ple + kv + extra) / 1073741824.0, ple / 1073741824.0, kv / 1073741824.0);
        if (avail < ple + kv + extra + floor) {
            const long room = (long)avail - (long)(ple + extra + floor);
            fprintf(stderr, "not enough RAM: would leave less than 2 GiB available. Largest context%s: %ld tokens\n",
                    kv_ram ? " in RAM" : "", kv_ram && room > 0 ? (long)(room / (nattn * kv_token_bytes())) / 4096 * 4096 : 0L);
            exit(1);
        }
    }

    void load(int k_drafts) {
        K = std::max(0, std::min(k_drafts, K_MAX));
        ram_guard();
        dev[0].id = pick_device(8); dev[1].id = pick_device(12);
        for (auto &d : dev) { d.use(); CK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync | cudaDeviceMapHost)); CK(cudaStreamCreateWithFlags(&d.st, cudaStreamNonBlocking)); }
        dev[0].use(); CK(cudaEventCreateWithFlags(&e0, cudaEventDisableTiming));
        dev[1].use(); CK(cudaEventCreateWithFlags(&e1, cudaEventDisableTiming));
        tok_embd = upload(0, "token_embd.weight");
        for (int il = 0; il < NL; il++) {
            load_layer(il, il < split ? 0 : 1, il < split ? 0 : 1);
            fprintf(stderr, "\rloaded layer %d/%d", il + 1, NL);
        }
        fprintf(stderr, "\n");
        head_norm = upf(1, "output_hc_norm.weight");
        head_down = upload(1, "output_hc_down.weight"); head_up = upload(1, "output_hc_up.weight");
        output = upload(1, "output.weight");
        if (K > 0) {
            load_layer(NL, 1, 2);
            tok_embd_m = upload(1, "token_embd.weight");
            const std::string p = "blk.40.nextn.";
            eh_proj = upload(1, p + "eh_proj.weight");
            enorm = upf(1, p + "enorm.weight"); hnorm = upf(1, p + "hnorm.weight");
            mhead_norm = upf(1, p + "hc_head_norm.weight");
            mhead_down = upload(1, p + "hc_head_down.weight"); mhead_up = upload(1, p + "hc_head_up.weight");
            output_draft = output; output_draft.rows = std::min(draft_vocab, output.rows);
        }
        // PLE hash constants and the table (pinned, mapped host copy read in parallel from the page cache)
        auto mult = g1.u64_array("qwen4exp.ple.layer_multipliers");
        auto off = g1.u64_array("qwen4exp.ple.head_offsets"), voc = g1.u64_array("qwen4exp.ple.head_vocab_sizes");
        for (int i = 0; i < 3; i++) ple_hash.mult[i] = mult[i];
        for (int h = 0; h < PLE_HEADS; h++) { ple_hash.off[h] = (unsigned)off[h]; ple_hash.voc[h] = (unsigned)voc[h]; }
        ple_hash.eos = (int)g1.num("qwen4exp.ple.eos_token_id");
        const GgufTensor &pt = g2.get("per_layer_token_embd.weight");
        if (pt.type != T_IQ4_NL || pt.dims[0] != PLE_HD) { fprintf(stderr, "unexpected PLE table type %u\n", pt.type); exit(1); }
        dev[0].use();
        {
            const double t0 = now_s();
            uint8_t *h = nullptr;
            CK(cudaHostAlloc((void **)&h, pt.nbytes, cudaHostAllocMapped | cudaHostAllocPortable));
            const size_t off0 = pt.data - g2.map_base();
            const int nt = 12;
            std::vector<std::thread> th;
            for (int i = 0; i < nt; i++) th.emplace_back([&, i]() {
                const int fd = open(g2.path.c_str(), O_RDONLY);
                const size_t per = (pt.nbytes + nt - 1) / nt, a = i * per, e = std::min(pt.nbytes, a + per);
                for (size_t o = a; o < e;) {
                    const ssize_t r = pread(fd, h + o, std::min<size_t>(e - o, 64 << 20), off0 + o);
                    if (r <= 0) { perror("pread"); exit(1); }
                    o += r;
                }
                close(fd);
            });
            for (auto &t : th) t.join();
            CK(cudaHostGetDevicePointer((void **)&ple_table_dev, h, 0));
            fprintf(stderr, "n-gram table: %.1f GiB pinned in RAM in %.1fs\n", pt.nbytes / 1073741824.0, now_s() - t0);
        }
        for (int s = 0; s < NS; s++) alloc_scratch(s);
        tok = dev[0].alloc<int>(B_MAX); tokhist = dev[0].alloc<int>(max_ctx);
        io_dev[0] = dev[0].alloc<StepIO>(1); io_dev[1] = dev[1].alloc<StepIO>(1); io_next = dev[1].alloc<StepIO>(1);
        logits = dev[1].alloc<float>((size_t)B_MAX * VOCAB); dlogits = dev[1].alloc<float>(VOCAB); amax = dev[1].alloc<unsigned long long>(B_MAX);
        samp = dev[1].alloc<int>(B_MAX); nacc = dev[1].alloc<int>(1); newtok = dev[1].alloc<int>(1);
        step_ctr = dev[1].alloc<int>(1); dtok = dev[1].alloc<int>(K_MAX + 1);
        h_pend = dev[1].alloc<float>(HCD); h1 = dev[1].alloc<float>(HCD);
        x_eh = dev[1].alloc<XRec>((size_t)(B_MAX + 1) * HC * (2 * D / 32)); mq1 = dev[1].alloc<XRec>(D / 32);
        sp_dev = dev[1].alloc<SampleParams>(1); seen = dev[1].alloc<unsigned char>(VOCAB);
        CK(cudaHostAlloc(&h_io, sizeof(StepIO), cudaHostAllocPortable));
        CK(cudaHostAlloc(&h_res, (size_t)B_MAX * HCD * 4, cudaHostAllocPortable));
        CK(cudaHostAlloc(&ring, RING * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc(&emit, sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostAlloc(&stats, 16 * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable));
        dev[1].use();
        CK(cudaHostGetDevicePointer((void **)&ring_dev, ring, 0));
        CK(cudaHostGetDevicePointer((void **)&emit_dev, emit, 0));
        CK(cudaHostGetDevicePointer((void **)&stats_dev, stats, 0));
        if (before_scratch) before_scratch();
        size_pscratch();
        for (int d = 0; d < 2; d++) {
            dev[d].track = d == 1 ? &p1_regions : &p0_regions;
            alloc_pscratch(d); fq_buf[d] = dev[d].alloc<XRec>((size_t)PBd(d) * NE_USED * FF / 32);
            dev[d].track = nullptr;
        }
        kvc_place();
        for (int i = 0; i < 2; i++) {
            CK(cudaHostAlloc(&h_resP[i], (size_t)PB * HCD * 4, cudaHostAllocPortable));
            CK(cudaHostAlloc(&h_tokP[i], (size_t)PB * 4, cudaHostAllocPortable));
            dev[0].use(); CK(cudaEventCreateWithFlags(&ev_hdone[i], cudaEventDisableTiming));
            dev[1].use(); CK(cudaEventCreateWithFlags(&ev_mused[i], cudaEventDisableTiming));
        }
        set_sampling(1.0f, 0.95f, 20, 0.0f, 1234);
        reset();
        fprintf(stderr, "VRAM used: helper %.2f GiB, main %.2f GiB (K = %d drafts, draft vocab %d; prefill batch %d, helper %d)\n",
                dev[0].used / 1073741824.0, dev[1].used / 1073741824.0, K, output_draft.rows, PB, PBd(0));
    }

    void alloc_scratch(int si) {
        Scratch &s = S[si]; Dev &v = dev[sdev[si]]; const int B = B_MAX + 1;
        s.res = v.alloc<float>(B * HCD); s.xn = v.alloc<float>(B * HCD);
        s.loA = v.alloc<float>(KSPL * LO_ST); s.loF = v.alloc<float>(KSPL * LO_ST);
        s.mixed = v.alloc<float>(B * D); s.out = v.alloc<float>(B * D);
        s.qkvz = v.alloc<float>(B * QKVZ); s.ba = v.alloc<float>(B * 64);
        s.qfull = v.alloc<float>(B * AH * 2 * AHD); s.k = v.alloc<float>(B * AKV * AHD); s.v = v.alloc<float>(B * AKV * AHD);
        s.q = v.alloc<float>(B * AH * AHD); s.scores = v.alloc<float>(attn_split ? 1 : (size_t)B * AH * max_ctx);   // only the scalar fallback uses it
        s.po = v.alloc<float>((size_t)B * AKV * ASPL * 8 * AHD); s.pml = v.alloc<float>((size_t)B * AKV * ASPL * 8 * 2);
        s.rlog = v.alloc<float>(B * (NE + 1));
        s.xq = v.alloc<XRec>(B * HCD / 32); s.mq = v.alloc<XRec>(B * D / 32); s.yq = v.alloc<XRec>(B * LIN_V / 32);
        s.attq = v.alloc<XRec>(B * AH * AHD / 32); s.hq = v.alloc<XRec>((size_t)(B * NE_USED + B) * 16);
        s.ids = v.alloc<int>(B * NE_USED); s.wts = v.alloc<float>(B * NE_USED); s.mu = v.alloc<MoeU>(1);
        s.pos = v.alloc<int>(B);
        s.ikr = v.alloc<float>(B * IDX_D); s.iq = v.alloc<float>(B * IDX_H * IDX_D);
        s.raw = v.alloc<float>((size_t)B * IDX_H * (max_ctx / IDX_POOL)); s.sel_cnt = v.alloc<int>(B); s.sel = v.alloc<int>(B * IDX_TOP);
        s.ihist = v.alloc<unsigned>((size_t)B * IDS_BINS); s.ist = v.alloc<unsigned>(B * 2); s.icnt = v.alloc<int>((size_t)B * IDS_SL * 2);
        if (si == 0) {
            s.ple_emb = v.alloc<float>(B * PLE_DIM); s.ple_key = v.alloc<float>(B * HCD); s.ple_val = v.alloc<float>(B * D);
            s.ple_kn = v.alloc<float>(B * HCD); s.ple_qn = v.alloc<float>(B * HCD); s.ple_gated = v.alloc<float>(B * HCD);
            s.ple_norm = v.alloc<float>(B * HCD);
        }
    }

    // prefill batch sizes from free VRAM (kernels are loaded eagerly, so free memory is real), unless QPB /
    // QPBH are set: main up to 3072 rows, helper sub-batch up to 1024, multiples of 256, leaving a reserve
    // for CUDA graphs and the decode path
    size_t pscratch_bytes(int d, int rows) {
        const int pb = PB, pbh = PBH; Dev &v = dev[d];
        const size_t u0 = v.used; v.dry = true;
        if (d == 0) PBH = rows; else PB = rows;
        alloc_pscratch(d); v.alloc<XRec>((size_t)rows * NE_USED * FF / 32);
        const size_t b = v.used - u0;
        v.used = u0; v.dry = false; PB = pb; PBH = pbh;
        return b;
    }
    void size_pscratch() {
        const size_t reserve[2] = {size_t(getenv("QRSV0") ? atoi(getenv("QRSV0")) : 96) << 20, size_t(getenv("QRSV1") ? atoi(getenv("QRSV1")) : 96) << 20};   // measured: ~100+ MB stays free after a 30k run
        for (int d = 0; d < 2; d++) {
            if (d == 1 && getenv("QPB")) continue;
            if (d == 0 && getenv("QPBH")) continue;
            dev[d].use(); size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
            if (getenv("QMEMDBG")) fprintf(stderr, "dev %d: free %.0f MiB before prefill scratch\n", d, fr / 1048576.0);
            int rows = d == 0 ? 1024 : 3072;
            while (rows > 256 && pscratch_bytes(d, rows) + reserve[d] > fr) rows -= 256;
            if (d == 0) PBH = rows; else PB = rows;
        }
        if (PBH > PB) PBH = PB;
    }
    void alloc_pscratch(int d) {
        PScratch &s = P[d]; Dev &v = dev[d]; const size_t N = PBd(d);
        s.res = v.alloc<float>(N * HCD); s.xn = v.alloc<float>(N * HCD); s.lo = v.alloc<float>(2 * N * LO_LD + KSPL * LO_ST);
        s.los = v.alloc<float>(N * HC_LR); s.upv = v.alloc<float>(N * HCD); s.mixed = v.alloc<float>(N * D); s.out = v.alloc<float>(N * D);
        s.qkvz = v.alloc<float>(N * QKVZ); s.ba = v.alloc<float>(N * 64);
        s.qfull = v.alloc<float>(N * AH * 2 * AHD); s.k = v.alloc<float>(N * AKV * AHD); s.v = v.alloc<float>(N * AKV * AHD);
        s.q = v.alloc<float>(N * AH * AHD); s.rlog = v.alloc<float>(N * (NE + 1));
        s.xq = v.alloc<XRec>(N * HCD / 32); s.mq = v.alloc<XRec>(N * D / 32); s.yq = v.alloc<XRec>(N * LIN_V / 32); s.attq = v.alloc<XRec>(N * AH * AHD / 32);
        s.pos = v.alloc<int>(N); s.tok = v.alloc<int>(N);
        s.ikr = v.alloc<float>(N * IDX_D); s.iq = v.alloc<float>(N * IDX_H * IDX_D);
        s.raw = v.alloc<float>(idx_sb() * IDX_H * (size_t)(max_ctx / IDX_POOL)); s.sel_cnt = v.alloc<int>(N); s.sel = v.alloc<int>(N * IDX_TOP);
        if (kv_ram) {
            s.kst = v.alloc<__half>((size_t)kv_tile * AKV * AHD); s.vst = v.alloc<__half>((size_t)kv_tile * AKV * AHD);
            s.run_o = v.alloc<float>(N * AKV * 256 * 8); s.run_ml = v.alloc<float>(N * AKV * 16);
        }
        const size_t NP = N * NE_USED, MT = NP / GBN + NE;
        s.ids = v.alloc<int>(NP); s.wts = v.alloc<float>(NP); s.shg = v.alloc<float>(N); s.counts = v.alloc<int>(NE);
        s.offsets = v.alloc<int>(NE); s.cursor = v.alloc<int>(NE); s.stok = v.alloc<int>(NP); s.spair = v.alloc<int>(NP); s.tiles = v.alloc<int4>(MT);
        s.H = v.alloc<float>(NP * 2 * FF); s.Hs = v.alloc<float>(NP * FF); s.Y = v.alloc<float>(NP * D);
        s.shH = v.alloc<float>(N * 2 * FF); s.shHs = v.alloc<float>(N * FF); s.ysh = v.alloc<float>(N * D);
        if (d == 0) {
            // PLE runs between layers, when the MoE (Y, H) and mixer (upv, xn) buffers are dead: alias them
            s.ple_emb = v.alloc<float>(N * PLE_DIM); s.ple_val = v.alloc<float>(N * D);
            s.ple_key = s.Y; s.ple_kn = s.Y + N * HCD; s.ple_qn = s.H; s.ple_gated = s.upv; s.ple_norm = s.xn;
        } else if (K > 0) {
            s.mres = v.alloc<float>(N * HCD); s.x_eh = v.alloc<XRec>(N * HC * (2 * D / 32));
        }
    }

    // ---------- prefill GEMMs ----------
    // bn: 128 for dense GEMMs, 64 for expert tiles (grid_y counts tiles of that width)
    template <int TW> void gemm_t(GemmArgs &a, bool xf, int grid_y, cudaStream_t st) {
        const bool wide = a.tiles == nullptr && gemm_wide;
        if constexpr (TW != T_F16W) if (!xf && use_mmq) {
            const dim3 grid((a.rows + GBM - 1) / GBM, wide ? (a.n + 127) / 128 : grid_y);
            if (wide) mmq_kernel<TW, 128><<<grid, 256, 0, st>>>(a); else mmq_kernel<TW, 64><<<grid, 256, 0, st>>>(a);
            CK(cudaGetLastError());
            return;
        }
        const dim3 grid((a.rows + GBM - 1) / GBM, wide ? (a.n + 127) / 128 : grid_y);
        if (wide) { if (xf) gemm_kernel<TW, 1, 128><<<grid, 256, 0, st>>>(a); else gemm_kernel<TW, 0, 128><<<grid, 256, 0, st>>>(a); }
        else { if (xf) gemm_kernel<TW, 1, 64><<<grid, 256, 0, st>>>(a); else gemm_kernel<TW, 0, 64><<<grid, 256, 0, st>>>(a); }
        CK(cudaGetLastError());
    }
    bool gemm_wide = getenv("QNARROW") == nullptr;
    bool use_mmq = getenv("QNOMMQ") == nullptr, mmq_f = getenv("QNOMMQF") == nullptr, mmq_down = getenv("QMMQD") != nullptr;   // int8 down: no gain
    void gemm_any(int type, GemmArgs &a, bool xf, int grid_y, cudaStream_t st) {
        if (a.cols % GBK) { fprintf(stderr, "gemm: cols %d\n", a.cols); exit(1); }
        switch (type) {
            case T_Q8R: gemm_t<T_Q8R>(a, xf, grid_y, st); break;
            case T_Q4_K: gemm_t<T_Q4_K>(a, xf, grid_y, st); break;
            case T_Q5_K: gemm_t<T_Q5_K>(a, xf, grid_y, st); break;
            case T_Q6_K: gemm_t<T_Q6_K>(a, xf, grid_y, st); break;
            case T_IQ4_XS: gemm_t<T_IQ4_XS>(a, xf, grid_y, st); break;
            case T_F16W: gemm_t<T_F16W>(a, xf, grid_y, st); break;
            default: fprintf(stderr, "gemm: type %d\n", type); exit(1);
        }
    }
    // y[n][ldy] = scale * W x (x: XRec rows of cols/32 records)
    void gq(const Wt &w, const XRec *x, int n, float *y, int ldy, cudaStream_t st, float scale = 1.f) {
        GemmArgs a{w.p, w.row_bytes, 0, w.rows, w.cols, x, w.cols / 32, y, ldy, scale, n, nullptr, nullptr, nullptr};
        gemm_any(w.type, a, false, (n + GBN - 1) / GBN, st);
    }
    // float activations, fp16 tensor-core GEMM (weights dequantized in the kernel)
    void gfh(const Wt &w, const float *x, int ldx, int n, float *y, int ldy, cudaStream_t st) {
        GemmArgs a{w.p, w.row_bytes, 0, w.rows, w.cols, x, ldx, y, ldy, 1.f, n, nullptr, nullptr, nullptr};
        gemm_any(w.type, a, true, (n + GBN - 1) / GBN, st);
    }
    XRec *fq_buf[2] = {nullptr, nullptr};   // per device: float activations quantized for mmq
    void gf(const Wt &w, const float *x, int ldx, int n, float *y, int ldy, cudaStream_t st) {
        if (use_mmq && mmq_f && ldx == w.cols) {
            const int d = st == dev[0].st ? 0 : 1;
            quant_kernel<<<(n * w.cols + 255) / 256, 256, 0, st>>>(x, fq_buf[d], n * w.cols);
            gq(w, fq_buf[d], n, y, ldy, st);
            return;
        }
        GemmArgs a{w.p, w.row_bytes, 0, w.rows, w.cols, x, ldx, y, ldy, 1.f, n, nullptr, nullptr, nullptr};
        gemm_any(w.type, a, true, (n + GBN - 1) / GBN, st);
    }
    void gh(const Hw &w, const float *x, int ldx, int n, float *y, int ldy, cudaStream_t st) {
        GemmArgs a{(const uint8_t *)w.p, (size_t)w.cols * 2, 0, w.rows, w.cols, x, ldx, y, ldy, 1.f, n, nullptr, nullptr, nullptr};
        gemm_any(T_F16W, a, true, (n + GBN - 1) / GBN, st);
    }

    // ---------- prefill blocks ----------
    void p_hc_mix(int d, float *res, const float *norm, const Wt &down, const Wt &up, float *lo, const float *comb_out, const float *comb_inj, int n) {
        PScratch &s = P[d]; cudaStream_t st = dev[d].st;
        norm_quant_kernel<<<n * HC, 1024, 0, st>>>(res, comb_out, comb_inj, norm, s.xn, s.xq, 1);
        gq(down, s.xq, n, lo, LO_LD, st, 1.f / HC);
        silu_lo_kernel<<<(n * HC_LR + 255) / 256, 256, 0, st>>>(lo, s.los, n);
        gf(up, s.los, HC_LR, n, s.upv, HCD, st);
        mix_kernel<<<n, 256, 0, st>>>(s.xn, s.upv, s.mixed, s.mq);
        CK(cudaGetLastError());
    }
    void p_deltanet(int d, Layer &l, int n) {
        PScratch &s = P[d]; cudaStream_t st = dev[d].st;
        gq(l.qkvz, s.mq, n, s.qkvz, QKVZ, st);
        conv_seq_kernel<<<LIN_CONV / 256, 256, 0, st>>>(s.qkvz, n, l.conv_w, l.conv_state);
        gq(l.ba, s.mq, n, s.ba, 64, st);
        if (gdn_fast) {
            gdn_scan_kernel<<<dim3(LIN_VH, LIN_DV / 32), 128, 0, st>>>(s.qkvz, s.ba, l.dt_bias, l.ssm_a, l.ssm_state, n, s.Hs);
            gdn_out_kernel<<<n * LIN_VH, LIN_DV, 0, st>>>(s.Hs, s.qkvz, l.ssm_norm, s.yq);
        } else gdn_seq_kernel<<<LIN_VH, 1024, 0, st>>>(s.qkvz, s.ba, l.dt_bias, l.ssm_a, l.ssm_state, l.ssm_norm, n, s.yq);
        CK(cudaGetLastError());
        gq(l.ssm_out, s.yq, n, s.out, D, st);
    }
    void p_attention(int d, Layer &l, int n) {
        PScratch &s = P[d]; cudaStream_t st = dev[d].st;
        gq(l.wq, s.mq, n, s.qfull, AH * 2 * AHD, st);
        gq(l.wk, s.mq, n, s.k, AKV * AHD, st);
        gq(l.wv, s.mq, n, s.v, AKV * AHD, st);
        attn_prep_kernel<<<n * (AH + AKV), AHD, 0, st>>>(s.qfull, s.k, s.v, l.q_norm, l.k_norm, s.pos, s.q, l.Kc, l.Vc, n, l.Ks, l.Vs);
        const int ldr = max_ctx / IDX_POOL;
        gh(l.idx_k, s.mixed, D, n, s.ikr, IDX_D, st);
        idx_kstore_kernel<<<n, IDX_D, 0, st>>>(s.ikr, IDX_D, s.pos, l.kraw, kv8);
        idx_pool_kernel<<<n, IDX_D, 0, st>>>(l.kraw, s.pos, l.idx_kn, l.pooled, kv8);
        const int npool = (p_pos0 + n) / IDX_POOL;   // blocks visible to the last row
        const bool qsa = npool > IDX_TOP && !no_qsa;
        if (qsa) {
            gh(l.idx_q, s.mixed, D, n, s.iq, IDX_H * IDX_D, st);
            idx_q_kernel<<<n * IDX_H, IDX_D, 0, st>>>(s.iq, s.pos, l.idx_qn);
            Hw pk{l.pooled, npool, IDX_D};   // pooled keys as an f16 "weight" matrix: raw[row*4+h][j]
            for (int r = 0; r < n; r += idx_sb()) {   // scores for idx_sb() rows at a time
                const int m = std::min(idx_sb(), n - r);
                gh(pk, s.iq + (size_t)r * IDX_H * IDX_D, IDX_D, m * IDX_H, s.raw, ldr, st);
                idx_select_kernel<<<m, 256, IDX_MAXP * 4, st>>>(s.raw, ldr, s.pos + r, s.sel_cnt + r, s.sel + (size_t)r * IDX_TOP, IDX_TOP);
            }
        }
        if (kv_ram) {   // context in RAM: stream it through VRAM in tiles, each cell crosses PCIe once per chunk
            const int ncells = p_pos0 + n, esz = kv8 ? 1 : 2, tile = kv_tile * 2 / esz;   // a tile is the same bytes either way
            for (int c_lo = 0; c_lo < ncells; c_lo += tile) {
                const int c_hi = std::min(ncells, c_lo + tile);
                const size_t o = (size_t)c_lo * AKV * AHD * esz, b = (size_t)(c_hi - c_lo) * AKV * AHD * esz;   // bytes
                CK(cudaMemcpyAsync(s.kst, (const char *)l.Kc + o, b, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(s.vst, (const char *)l.Vc + o, b, cudaMemcpyHostToDevice, st));
                const int ph = (c_lo == 0 ? 1 : 0) | (c_hi >= ncells ? 2 : 0);
                attn_tc_kernel<<<n * AKV, 256, 0, st>>>(s.q, (const __half *)((const char *)s.kst - o), (const __half *)((const char *)s.vst - o), s.pos, s.qfull,
                                                        qsa ? s.sel_cnt : nullptr, qsa ? s.sel : nullptr, IDX_TOP, s.attq, c_lo, c_hi, s.run_o, s.run_ml, ph, l.Ks, l.Vs);
            }
        } else if (attn_tc) attn_tc_kernel<<<n * AKV, 256, 0, st>>>(s.q, l.Kc, l.Vc, s.pos, s.qfull, qsa ? s.sel_cnt : nullptr, qsa ? s.sel : nullptr, IDX_TOP, s.attq,
                                                                    0, 0x7fffffff, nullptr, nullptr, 3, l.Ks, l.Vs);
        else attn_sel_kernel<<<n * AKV, 256, 0, st>>>(s.q, l.Kc, l.Vc, s.pos, s.qfull, qsa ? s.sel_cnt : nullptr, qsa ? s.sel : nullptr, IDX_TOP, s.attq);
        CK(cudaGetLastError());
        gq(l.wo, s.attq, n, s.out, D, st);
    }
    void p_moe(int d, Layer &l, int n) {
        PScratch &s = P[d]; cudaStream_t st = dev[d].st;
        const int NP = n * NE_USED, MT = NP / GBN + NE;
        gh(l.router, s.mixed, D, n, s.rlog, NE + 1, st);
        CK(cudaMemsetAsync(s.counts, 0, NE * 4, st));
        moe_topk_kernel<<<(n + 7) / 8, 256, 0, st>>>(s.rlog, n, s.ids, s.wts, s.shg, s.counts);
        moe_scan_kernel<<<1, NE, 0, st>>>(s.counts, s.offsets, s.cursor, s.tiles, MT);
        moe_scatter_kernel<<<(NP + 255) / 256, 256, 0, st>>>(s.ids, NP, s.offsets, s.cursor, s.stok, s.spair);
        CK(cudaGetLastError());
        // routed experts: gate/up (rows FF each) on the sorted pairs, act, down scattered to [pair][D]
        {
            GemmArgs a{l.gate_e.p, l.gate_e.row_bytes, (size_t)FF * l.gate_e.row_bytes, FF, D, s.mq, D / 32, s.H, 2 * FF, 1.f, NP, s.tiles, s.stok, nullptr};
            gemm_any(l.gate_e.type, a, false, MT, st);
            a.W = l.up_e.p; a.y = s.H + FF;
            gemm_any(l.up_e.type, a, false, MT, st);
            moe_act_kernel<<<(NP * FF + 255) / 256, 256, 0, st>>>(s.H, s.Hs, NP);
            if (use_mmq && mmq_down) {
                quant_kernel<<<(NP * FF + 255) / 256, 256, 0, st>>>(s.Hs, fq_buf[d], NP * FF);
                GemmArgs b{l.down_e.p, l.down_e.row_bytes, (size_t)D * l.down_e.row_bytes, D, FF, fq_buf[d], FF / 32, s.Y, D, 1.f, NP, s.tiles, nullptr, s.spair};
                gemm_any(l.down_e.type, b, false, MT, st);
            } else {
                GemmArgs b{l.down_e.p, l.down_e.row_bytes, (size_t)D * l.down_e.row_bytes, D, FF, s.Hs, FF, s.Y, D, 1.f, NP, s.tiles, nullptr, s.spair};
                gemm_any(l.down_e.type, b, true, MT, st);
            }
        }
        // shared expert
        gq(l.sh_gate, s.mq, n, s.shH, 2 * FF, st);
        gq(l.sh_up, s.mq, n, s.shH + FF, 2 * FF, st);
        moe_act_kernel<<<(n * FF + 255) / 256, 256, 0, st>>>(s.shH, s.shHs, n);
        gf(l.sh_down, s.shHs, FF, n, s.ysh, D, st);
        moe_sum_kernel<<<(n * D + 255) / 256, 256, 0, st>>>(s.Y, s.wts, s.ysh, s.shg, n, s.out);
        CK(cudaGetLastError());
    }
    void p_ple(int d, Layer &l, float *res, int n) {
        PScratch &s = P[d]; cudaStream_t st = dev[d].st;
        ple_gather_kernel<<<n * PLE_HEADS, PLE_HD, 0, st>>>(tokhist, s.pos, ple_table_dev, ple_hash, s.ple_emb);
        gh(l.ple_key, s.ple_emb, PLE_DIM, n, s.ple_key, HCD, st);
        gh(l.ple_value, s.ple_emb, PLE_DIM, n, s.ple_val, D, st);
        rmsnorm_kernel<<<n * HC, 256, 0, st>>>(s.ple_key, l.ple_nk, s.ple_kn, D, HCD, EPS);
        rmsnorm_kernel<<<n * HC, 256, 0, st>>>(res, l.ple_nq, s.ple_qn, D, HCD, EPS);
        ple_gate_kernel<<<n * HC, 256, 0, st>>>(s.ple_kn, s.ple_qn, s.ple_val, s.ple_gated);
        rmsnorm_kernel<<<n * HC, 256, 0, st>>>(s.ple_gated, l.ple_nc, s.ple_norm, D, HCD, EPS);
        ple_conv_snap_kernel<<<HCD / 256, 256, 0, st>>>(s.ple_norm, l.ple_conv, l.ple_hist, s.ple_gated, res, n, nullptr);
        CK(cudaGetLastError());
    }
    // layers [l0, l1) of a prefill chunk on device d, residual `res`; ends combined
    bool no_qsa = getenv("QNOQSA") != nullptr, attn_tc = getenv("QNOTC") == nullptr, gdn_fast = getenv("QNOGDNF") == nullptr, attn_split = getenv("QNOASPL") == nullptr;
    int p_pos0 = 0;   // position of row 0 of the chunk being enqueued
    void p_layers(int d, float *res, int l0, int l1, int n) {
        PScratch &s = P[d]; cudaStream_t st = dev[d].st;
        float *loA = s.lo, *loF = s.lo + (size_t)PBd(d) * LO_LD;   // two regions (see alloc: lo has N*LO_LD + KSPL*LO_ST)
        bool pending = false;
        for (int il = l0; il < l1; il++) {
            Layer &l = L[il];
            if (l.ple) {
                if (pending) { combine_kernel<<<(n * HCD + 255) / 256, 256, 0, st>>>(res, s.out, loF + HC_LR, n, 1); pending = false; }
                p_ple(d, l, res, n);
            }
            p_hc_mix(d, res, l.hca_norm, l.hca_down, l.hca_up, loA, pending ? s.out : nullptr, loF + HC_LR, n);
            if (l.attn) p_attention(d, l, n); else p_deltanet(d, l, n);
            p_hc_mix(d, res, l.hcf_norm, l.hcf_down, l.hcf_up, loF, s.out, loA + HC_LR, n);
            p_moe(d, l, n);
            pending = true;
        }
        if (pending) combine_kernel<<<(n * HCD + 255) / 256, 256, 0, st>>>(res, s.out, loF + HC_LR, n, 1);
        CK(cudaGetLastError());
    }
    // Prefill tokens t[0..n) at positions pos0.. in chunks of PB, both cards pipelined. No logits; the MTP
    // block catches up on every row. Returns after enqueueing.
    void prefill_big(const int *t, int n, int pos0) {
        kvc_drop_from(0);   // the caches share the prefill scratch
        for (int i0 = 0, c = 0; i0 < n; i0 += PB, c++) {
            const int nb = std::min(PB, n - i0), bi = c & 1;
            if (p_used[bi]) { dev[0].use(); CK(cudaEventSynchronize(ev_hdone[bi])); }
            memcpy(h_tokP[bi], t + i0, nb * 4);
            // helper card
            {
                dev[0].use(); PScratch &s = P[0]; cudaStream_t st = dev[0].st;
                if (p_used[bi]) CK(cudaStreamWaitEvent(st, ev_mused[bi], 0));
                // in sub-batches of PBd(0) rows (causal, so layer-major per sub-batch is exact)
                for (int j0 = 0; j0 < nb; j0 += PBd(0)) {
                    const int mb = std::min(PBd(0), nb - j0);
                    CK(cudaMemcpyAsync(s.tok, h_tokP[bi] + j0, mb * 4, cudaMemcpyHostToDevice, st));
                    tokhist_kernel<<<(mb + 255) / 256, 256, 0, st>>>(s.tok, tokhist + pos0 + i0 + j0, mb);
                    iota_pos_kernel<<<(mb + 255) / 256, 256, 0, st>>>(s.pos, pos0 + i0 + j0, mb);
                    switch (tok_embd.type) {
                        case T_Q5_K: embed_res_kernel<T_Q5_K><<<mb, 256, 0, st>>>(tok_embd.p, tok_embd.row_bytes, s.tok, s.res); break;
                        case T_Q6_K: embed_res_kernel<T_Q6_K><<<mb, 256, 0, st>>>(tok_embd.p, tok_embd.row_bytes, s.tok, s.res); break;
                        default: fprintf(stderr, "token_embd type %d\n", tok_embd.type); exit(1);
                    }
                    p_pos0 = pos0 + i0 + j0;
                    p_layers(0, s.res, 0, split, mb);
                    CK(cudaMemcpyAsync(h_resP[bi] + (size_t)j0 * HCD, s.res, (size_t)mb * HCD * 4, cudaMemcpyDeviceToHost, st));
                }
                CK(cudaEventRecord(ev_hdone[bi], st));
            }
            // main card
            {
                dev[1].use(); PScratch &s = P[1]; cudaStream_t st = dev[1].st;
                CK(cudaStreamWaitEvent(st, ev_hdone[bi], 0));
                CK(cudaMemcpyAsync(s.res, h_resP[bi], (size_t)nb * HCD * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(s.tok, h_tokP[bi], nb * 4, cudaMemcpyHostToDevice, st));
                CK(cudaEventRecord(ev_mused[bi], st));
                iota_pos_kernel<<<(nb + 255) / 256, 256, 0, st>>>(s.pos, pos0 + i0, nb);
                p_pos0 = pos0 + i0;
                p_layers(1, s.res, split, NL, nb);
                if (K > 0) {   // MTP catch-up: rows (tok_i, h_{i-1}), then h_pend = last trunk row
                    mtp_prep_prefill_kernel<T_Q5_K><<<nb * HC, 256, 0, st>>>(s.tok, h_pend, s.res, tok_embd_m.p, tok_embd_m.row_bytes, enorm, hnorm, s.x_eh);
                    CK(cudaMemcpyAsync(h_pend, s.res + (size_t)(nb - 1) * HCD, HCD * 4, cudaMemcpyDeviceToDevice, st));
                    gq(eh_proj, s.x_eh, nb * HC, s.mres, D, st);
                    p_layers(1, s.mres, NL, NL + 1, nb);
                }
                CK(cudaEventRecord(e1, st));
            }
            p_used[bi] = true;
        }
    }
    // logits of prefill rows [r0, r0+nr) from the last main-card chunk (residual in P[1].res), to dst
    void prefill_logits(int r0, int nr, float *dst) {
        dev[1].use(); PScratch &s = P[1]; cudaStream_t st = dev[1].st;
        float *lo = s.lo;
        for (int b = 0; b < nr; b += B_MAX) {
            const int m = std::min(B_MAX, nr - b);
            float *res = s.res + (size_t)(r0 + b) * HCD;
            norm_quant_kernel<<<m * HC, 1024, 0, st>>>(res, nullptr, nullptr, head_norm, s.xn, s.xq, 1);
            gq(head_down, s.xq, m, lo, LO_LD, st, 1.f / HC);
            silu_lo_kernel<<<(m * HC_LR + 255) / 256, 256, 0, st>>>(lo, s.los, m);
            gf(head_up, s.los, HC_LR, m, s.upv, HCD, st);
            mix_kernel<<<m, 256, 0, st>>>(s.xn, s.upv, s.mixed, s.mq);
            mvq(output, s.mq, m, logits, st, VOCAB);
            CK(cudaMemcpyAsync(dst + (size_t)b * VOCAB, logits, (size_t)m * VOCAB * 4, cudaMemcpyDeviceToHost, st));
        }
        CK(cudaStreamSynchronize(st));
    }

    // also starts a new reply for the presence penalty (clears the generated-token set)
    void set_sampling(float temp, float top_p, int top_k, float min_p, unsigned long long seed, float presence = 0.f) {
        SampleParams sp{temp, top_p, min_p, top_k, seed, presence > 0.f ? presence : 0.f};
        sync();
        dev[1].use(); CK(cudaMemcpy(sp_dev, &sp, sizeof sp, cudaMemcpyHostToDevice));
        CK(cudaMemset(seen, 0, VOCAB));
    }
    // ---------- serving: images, state checkpoints ----------
    void init_images(int slots) {
        CK(cudaHostAlloc(&img_host, (size_t)slots * D * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        img_slots = slots;
        for (int d = 0; d < 2; d++) {
            dev[d].use(); float *dp; CK(cudaHostGetDevicePointer((void **)&dp, img_host, 0));
            const float *cp = dp; CK(cudaMemcpyToSymbol(g_img, &cp, sizeof cp));
        }
    }
    void set_spans(const std::vector<ImgSpan> &sp) {
        if (sp.size() > (size_t)MAX_SPANS) { fprintf(stderr, "too many images\n"); exit(1); }
        sync();
        const int n = (int)sp.size();
        for (int d = 0; d < 2; d++) {
            dev[d].use();
            if (n) CK(cudaMemcpyToSymbol(g_spans, sp.data(), n * sizeof(ImgSpan)));
            CK(cudaMemcpyToSymbol(g_nspans, &n, sizeof n));
        }
    }
    // recurrent state (DeltaNet conv + ssm, PLE history, both cards, MTP block too) + h_pend, in floats
    template <class F> void state_each(F f) {
        for (int il = 0; il <= NL; il++) {
            Layer &l = L[il];
            if (il == NL && K == 0) break;
            if (l.conv_state) f(l.dev, l.conv_state, CONV_N);
            if (l.ssm_state) f(l.dev, l.ssm_state, SSM_N);
            if (l.ple_hist) f(l.dev, l.ple_hist, PLEH_N);
        }
        if (K > 0) f(1, h_pend, (size_t)HCD);
    }
    size_t state_floats() { size_t n = 0; state_each([&](int, float *, size_t c) { n += c; }); return n; }
    void state_copy(float *host, bool save) {
        sync();
        size_t o = 0;
        state_each([&](int d, float *p, size_t c) {
            dev[d].use();
            if (save) CK(cudaMemcpyAsync(host + o, p, c * 4, cudaMemcpyDeviceToHost, dev[d].st));
            else CK(cudaMemcpyAsync(p, host + o, c * 4, cudaMemcpyHostToDevice, dev[d].st));
            o += c;
        });
        sync();
    }
    void reset_counters() {
        sync();
        dev[1].use(); CK(cudaMemset(step_ctr, 0, 4));
        *emit = 0;
        memset(stats, 0, 16 * sizeof(int)); memset(st_prev, 0, sizeof st_prev); launched = 0; memset(last_upd, 0, sizeof last_upd);
        k_cur = K;
        sync();
    }
    void reset() {
        sync();
        for (int il = 0; il <= NL; il++) {
            Layer &l = L[il];
            if (il == NL && K == 0) break;
            dev[l.dev].use();
            if (l.conv_state) CK(cudaMemset(l.conv_state, 0, CONV_N * 4));
            if (l.ssm_state) CK(cudaMemset(l.ssm_state, 0, SSM_N * 4));
            if (l.ple_hist) CK(cudaMemset(l.ple_hist, 0, PLEH_N * 4));
        }
        dev[1].use(); CK(cudaMemset(step_ctr, 0, 4)); CK(cudaMemset(h_pend, 0, HCD * 4));
        *emit = 0;
        memset(stats, 0, 16 * sizeof(int)); memset(st_prev, 0, sizeof st_prev); launched = 0; memset(last_upd, 0, sizeof last_upd);
        k_cur = K;
        sync();
    }

    // ---------- launch helpers ----------
    const float *cw_ = nullptr; float *cst_ = nullptr, *csnap_ = nullptr;   // conv weights/state/snapshots for mvq mode 3
    template <int T, int B> void mvq_t(const Wt &w, const XRec *x, int nb, float *y, int ldy, float scale, int mode, int ksplit, cudaStream_t st) {
        const int nsub = w.cols / 32, lpr = nsub >= 32 ? 32 : nsub >= 16 ? 16 : 8, G = 32 / lpr;
        const int blocks1 = (w.rows + 8 * G - 1) / (8 * G);
        const int rpw = lpr < 32 || ksplit > 1 ? 1 : blocks1 >= 4096 ? 4 : blocks1 >= 576 ? 2 : 1;
        const int ksub = (nsub + ksplit - 1) / ksplit;
        const dim3 grid((w.rows + 8 * G * rpw - 1) / (8 * G * rpw), ksplit);
#define MVQ_L(LPR, RPW) mvq_kernel<T, B, LPR, RPW><<<grid, 256, 0, st>>>(w.p, w.row_bytes, w.rows, nsub, ksub, x, nb, y, ldy, scale, mode, cw_, cst_, LO_ST, csnap_)
        if (lpr == 32) { if (rpw == 4) MVQ_L(32, 4); else if (rpw == 2) MVQ_L(32, 2); else MVQ_L(32, 1); }
        else if (lpr == 16) MVQ_L(16, 1); else MVQ_L(8, 1);
#undef MVQ_L
    }
    template <int T> void mvq_b(const Wt &w, const XRec *x, int nb, float *y, int ldy, float scale, int mode, int ksplit, cudaStream_t st) {
        if (nb == 1) mvq_t<T, 1>(w, x, nb, y, ldy, scale, mode, ksplit, st);
        else if (nb == 2) mvq_t<T, 2>(w, x, nb, y, ldy, scale, mode, ksplit, st);
        else if (nb <= 4) mvq_t<T, 4>(w, x, nb, y, ldy, scale, mode, ksplit, st);
        else mvq_t<T, 8>(w, x, nb, y, ldy, scale, mode, ksplit, st);
    }
    void mvq(const Wt &w, const XRec *x, int nb, float *y, cudaStream_t st, int ldy = -1, float scale = 1.f, int mode = 0, int ksplit = 1) {
        if (ldy < 0) ldy = w.rows;
        for (int b0 = 0; b0 < nb; b0 += 8) {   // more than 8 vectors: in chunks
            const int n = std::min(8, nb - b0);
            const XRec *xb = x + (size_t)b0 * (w.cols / 32); float *yb = y + (size_t)b0 * ldy;
            switch (w.type) {
                case T_Q8R: mvq_b<T_Q8R>(w, xb, n, yb, ldy, scale, mode, ksplit, st); break;
                case T_Q4_K: mvq_b<T_Q4_K>(w, xb, n, yb, ldy, scale, mode, ksplit, st); break;
                case T_Q5_K: mvq_b<T_Q5_K>(w, xb, n, yb, ldy, scale, mode, ksplit, st); break;
                case T_Q6_K: mvq_b<T_Q6_K>(w, xb, n, yb, ldy, scale, mode, ksplit, st); break;
                case T_IQ4_XS: mvq_b<T_IQ4_XS>(w, xb, n, yb, ldy, scale, mode, ksplit, st); break;
                default: fprintf(stderr, "mvq: type %d\n", w.type); exit(1);
            }
            CK(cudaGetLastError());
        }
    }
    void mvh(const Hw &w, const float *x, int ldx, int nb, float *y, int ldy, cudaStream_t st, const int *gate_pos = nullptr) {
        const dim3 grid((w.rows + 7) / 8);
        if (nb == 1) mvh_kernel<1><<<grid, 256, 0, st>>>(w.p, w.rows, w.cols, x, ldx, nb, y, ldy, gate_pos);
        else if (nb == 2) mvh_kernel<2><<<grid, 256, 0, st>>>(w.p, w.rows, w.cols, x, ldx, nb, y, ldy, gate_pos);
        else if (nb <= 4) mvh_kernel<4><<<grid, 256, 0, st>>>(w.p, w.rows, w.cols, x, ldx, nb, y, ldy, gate_pos);
        else if (nb <= 8) mvh_kernel<8><<<grid, 256, 0, st>>>(w.p, w.rows, w.cols, x, ldx, nb, y, ldy, gate_pos);
        else { mvh(w, x, ldx, 8, y, ldy, st, gate_pos); mvh(w, x + (size_t)8 * ldx, ldx, nb - 8, y + (size_t)8 * ldy, ldy, st, gate_pos ? gate_pos + 8 : nullptr); return; }
        CK(cudaGetLastError());
    }
    template <int T> void up_mix_t(const Wt &w, const float *lo, int nb, Scratch &s, cudaStream_t st) {
        const dim3 grid(D / 32);
        if (nb == 1) up_mix_kernel<T, 1><<<grid, 256, 0, st>>>(w.p, w.row_bytes, lo, s.xn, nb, s.mixed, s.mq);
        else if (nb == 2) up_mix_kernel<T, 2><<<grid, 256, 0, st>>>(w.p, w.row_bytes, lo, s.xn, nb, s.mixed, s.mq);
        else if (nb <= 4) up_mix_kernel<T, 4><<<grid, 256, 0, st>>>(w.p, w.row_bytes, lo, s.xn, nb, s.mixed, s.mq);
        else up_mix_kernel<T, 8><<<grid, 256, 0, st>>>(w.p, w.row_bytes, lo, s.xn, nb, s.mixed, s.mq);
    }
    void up_mix(const Wt &w, const float *lo, int nb, Scratch &s, cudaStream_t st) {
        if (w.cols != HC_LR) { fprintf(stderr, "hc up cols %d\n", w.cols); exit(1); }
        switch (w.type) {
            case T_Q6_K: up_mix_t<T_Q6_K>(w, lo, nb, s, st); break;
            case T_Q5_K: up_mix_t<T_Q5_K>(w, lo, nb, s, st); break;
            case T_Q8R: up_mix_t<T_Q8R>(w, lo, nb, s, st); break;
            default: fprintf(stderr, "hc up type %d\n", w.type); exit(1);
        }
        CK(cudaGetLastError());
    }

    // ---------- debug dumps (QDUMP=1, eager mode only) ----------
    void dump(int si, const std::string &name, const float *p, int n, int nb, int ld = -1) {
        if (!dump_on) return;
        if (ld < 0) ld = n;
        dev[sdev[si]].use(); CK(cudaStreamSynchronize(dev[sdev[si]].st));
        std::vector<float> h((size_t)nb * ld);
        CK(cudaMemcpy(h.data(), p, h.size() * 4, cudaMemcpyDeviceToHost));
        double sum = 0;
        for (int b = 0; b < nb; b++) for (int i = 0; i < n; i++) sum += h[(size_t)b * ld + i];
        printf("DUMP %s sum=%.6f", name.c_str(), sum);
        for (int b = 0; b < nb; b++) { const float *r = h.data() + (size_t)b * ld; printf(" | %.4f %.4f %.4f .. %.4f %.4f %.4f", r[0], r[1], r[2], r[n-3], r[n-2], r[n-1]); }
        printf("\n");
    }

    // ---------- blocks (si = scratch set) ----------
    cudaStream_t stm(int si) { return dev[sdev[si]].st; }
    void hc_mix(int si, const float *norm, const Wt &down, const Wt &up, float *lo, const float *comb_out, const float *comb_inj, int nb) {
        Scratch &s = S[si]; cudaStream_t st = stm(si);
        norm_quant_kernel<<<nb * HC, 1024, 0, st>>>(s.res, comb_out, comb_inj, norm, s.xn, s.xq);
        mvq(down, s.xq, nb, lo, st, LO_LD, 1.f / HC, 0, KSPL);
        up_mix(up, lo, nb, s, st);
    }
    void deltanet(Layer &l, int nb, bool snap) {
        Scratch &s = S[l.scr]; cudaStream_t st = stm(l.scr);
        cw_ = l.conv_w; cst_ = l.conv_state; csnap_ = snap ? l.conv_snap : nullptr;
        mvq(l.qkvz, s.mq, nb, s.qkvz, st, -1, 1.f, 3);
        csnap_ = nullptr;
        mvq(l.ba, s.mq, nb, s.ba, st);
        gdn_kernel<<<LIN_VH, 1024, 0, st>>>(s.qkvz, s.ba, l.dt_bias, l.ssm_a, l.ssm_state, l.ssm_norm, nb, s.yq, snap ? l.ssm_snap : nullptr);
        CK(cudaGetLastError());
        mvq(l.ssm_out, s.yq, nb, s.out, st);
    }
    void attention(Layer &l, int nb) {
        Scratch &s = S[l.scr]; cudaStream_t st = stm(l.scr);
        mvq(l.wq, s.mq, nb, s.qfull, st);
        mvq(l.wk, s.mq, nb, s.k, st);
        mvq(l.wv, s.mq, nb, s.v, st);
        attn_prep_kernel<<<nb * (AH + AKV), AHD, 0, st>>>(s.qfull, s.k, s.v, l.q_norm, l.k_norm, s.pos, s.q, l.Kc, l.Vc, nb, l.Ks, l.Vs);
        // QSA indexer (selection only kicks in past 2048 + 3 cells)
        const int ldr = max_ctx / IDX_POOL;
        if (getenv("QNOIDXD")) { attn_dense_q_kernel<<<nb * AH, AHD, 0, st>>>(s.q, l.Kc, l.Vc, s.pos, s.qfull, s.scores, max_ctx, s.attq); } else {
        if (l.kc.C) kvc_begin_kernel<<<1, 32, 0, st>>>(l.kc, s.pos, max_ctx / IDX_POOL);
        mvh(l.idx_k, s.mixed, D, nb, s.ikr, IDX_D, st);
        idx_kstore_kernel<<<nb, IDX_D, 0, st>>>(s.ikr, IDX_D, s.pos, l.kraw, kv8);
        idx_pool_kernel<<<nb, IDX_D, 0, st>>>(l.kraw, s.pos, l.idx_kn, l.pooled, kv8);
        mvh(l.idx_q, s.mixed, D, nb, s.iq, IDX_H * IDX_D, st, s.pos);   // skipped on device while context <= 2051
        idx_q_kernel<<<nb * IDX_H, IDX_D, 0, st>>>(s.iq, s.pos, l.idx_qn);
        if (idx_old) {
            idx_score_small_kernel<<<dim3(64, nb), 256, 0, st>>>(s.iq, l.pooled, s.pos, nb, s.raw, ldr);
            idx_select_kernel<<<nb, 256, IDX_MAXP * 4, st>>>(s.raw, ldr, s.pos, s.sel_cnt, s.sel, IDX_TOP);
        } else {
            ids_score_kernel<<<128, 256, 0, st>>>(s.iq, l.pooled, s.pos, nb, s.raw, ldr, s.ist);
            for (int pass = 0; pass < 3; pass++) {
                const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0, width = pass == 2 ? 10 : 11;
                ids_hist_kernel<<<dim3(IDS_SL, nb), 256, 0, st>>>(s.raw, ldr, s.pos, s.ist, s.ihist, shift, width);
                ids_pick_kernel<<<nb, 1024, 0, st>>>(s.pos, s.ist, s.ihist, shift, width);
            }
            ids_count_kernel<<<dim3(IDS_SL, nb), 256, 0, st>>>(s.raw, ldr, s.pos, s.ist, s.icnt);
            ids_write_kernel<<<dim3(IDS_SL, nb), 256, 0, st>>>(s.raw, ldr, s.pos, s.ist, s.icnt, s.sel_cnt, s.sel, IDX_TOP);
        }
        if (l.kc.C) {
            kvc_mark_kernel<<<nb, 256, 0, st>>>(l.kc, s.sel_cnt, s.sel, IDX_TOP);
            if (kvc_serial) kvc_alloc_kernel<<<1, 1, 0, st>>>(l.kc); else kvc_alloc_par_kernel<<<1, 1024, 0, st>>>(l.kc);
            kvc_fill_kernel<<<64, 256, 0, st>>>(l.kc, l.Kc, l.Vc);
        }
        if (attn_split) {
            attn_split_kernel<<<dim3(nb * AKV, ASPL), 256, 0, st>>>(s.q, l.Kc, l.Vc, s.pos, s.sel_cnt, s.sel, IDX_TOP, s.po, s.pml, l.kc, l.Ks, l.Vs);
            attn_combine_kernel<<<nb * AH, AHD, 0, st>>>(s.po, s.pml, s.qfull, s.attq);
        } else attn_dense_q_kernel<<<nb * AH, AHD, 0, st>>>(s.q, l.Kc, l.Vc, s.pos, s.qfull, s.scores, max_ctx, s.attq, s.sel_cnt, s.sel, IDX_TOP); }
        CK(cudaGetLastError());
        mvq(l.wo, s.attq, nb, s.out, st);
    }
    void moe(Layer &l, int nb) {
        Scratch &s = S[l.scr]; cudaStream_t st = stm(l.scr);
        mvh(l.router, s.mixed, D, nb, s.rlog, NE + 1, st);
        const dim3 g1d(FF / 32, nb * NE_USED + 1), g2d(D / 8, nb);
        const bool trunk = l.gate_e.type == T_IQ4_XS && l.up_e.type == T_IQ4_XS && l.sh_gate.type == T_Q8R && l.sh_up.type == T_Q8R &&
                           l.down_e.type == T_Q4_K && l.sh_down.type == T_Q8R;
        const bool allq5 = l.gate_e.type == T_Q5_K && l.up_e.type == T_Q5_K && l.sh_gate.type == T_Q5_K && l.sh_up.type == T_Q5_K &&
                           l.down_e.type == T_Q5_K && l.sh_down.type == T_Q5_K;
#define GU(TE, TS, B) moe_gateup_kernel<TE, TS, B><<<g1d, 256, 0, st>>>(l.gate_e.p, l.up_e.p, l.gate_e.row_bytes, l.sh_gate.p, l.sh_up.p, l.sh_gate.row_bytes, s.rlog, s.mq, nb, s.ids, s.wts, s.hq)
#define GUB(TE, TS) if (nb == 1) GU(TE, TS, 1); else if (nb == 2) GU(TE, TS, 2); else if (nb <= 4) GU(TE, TS, 4); else if (nb <= 8) GU(TE, TS, 8); else GU(TE, TS, 9)
#define DN(TE, TS) moe_down_kernel<TE, TS><<<g2d, 256, 0, st>>>(l.down_e.p, l.down_e.row_bytes, l.sh_down.p, l.sh_down.row_bytes, s.ids, s.wts, s.hq, nb, s.out)
#define GUU(TE, TS, B) moe_gateup_u_kernel<TE, TS, B><<<g1d, 256, 0, st>>>(l.gate_e.p, l.up_e.p, l.gate_e.row_bytes, l.sh_gate.p, l.sh_up.p, l.sh_gate.row_bytes, s.rlog, s.mq, nb, s.ids, s.wts, s.hq, s.mu)
#define DNU(TE, TS, B) moe_down_u_kernel<TE, TS, B><<<D / 8, 256, 0, st>>>(l.down_e.p, l.down_e.row_bytes, l.sh_down.p, l.sh_down.row_bytes, s.mu, s.hq, nb, s.out)
#define UB(TE, TS, TD) if (nb == 2) { GUU(TE, TS, 2); DNU(TD, TS, 2); } else if (nb <= 4) { GUU(TE, TS, 4); DNU(TD, TS, 4); } else { GUU(TE, TS, 8); DNU(TD, TS, 8); }
        if (dedup && nb >= 2 && nb <= 8) {
            if (trunk) { UB(T_IQ4_XS, T_Q8R, T_Q4_K); }
            else if (allq5) { UB(T_Q5_K, T_Q5_K, T_Q5_K); }
            else { fprintf(stderr, "unsupported expert type combination\n"); exit(1); }
        }
        else if (trunk) { GUB(T_IQ4_XS, T_Q8R); DN(T_Q4_K, T_Q8R); }
        else if (allq5) { GUB(T_Q5_K, T_Q5_K); DN(T_Q5_K, T_Q5_K); }
        else { fprintf(stderr, "unsupported expert type combination\n"); exit(1); }
#undef GU
#undef GUB
#undef DN
#undef GUU
#undef DNU
#undef UB
        CK(cudaGetLastError());
    }
    void ple(Layer &l, int nb, bool snap) {
        Scratch &s = S[l.scr]; cudaStream_t st = stm(l.scr);
        ple_gather_kernel<<<nb * PLE_HEADS, PLE_HD, 0, st>>>(tokhist, s.pos, ple_table_dev, ple_hash, s.ple_emb);
        mvh(l.ple_key, s.ple_emb, PLE_DIM, nb, s.ple_key, HCD, st);
        mvh(l.ple_value, s.ple_emb, PLE_DIM, nb, s.ple_val, D, st);
        rmsnorm_kernel<<<nb * HC, 256, 0, st>>>(s.ple_key, l.ple_nk, s.ple_kn, D, HCD, EPS);
        rmsnorm_kernel<<<nb * HC, 256, 0, st>>>(s.res, l.ple_nq, s.ple_qn, D, HCD, EPS);
        ple_gate_kernel<<<nb * HC, 256, 0, st>>>(s.ple_kn, s.ple_qn, s.ple_val, s.ple_gated);
        rmsnorm_kernel<<<nb * HC, 256, 0, st>>>(s.ple_gated, l.ple_nc, s.ple_norm, D, HCD, EPS);
        ple_conv_snap_kernel<<<HCD / 256, 256, 0, st>>>(s.ple_norm, l.ple_conv, l.ple_hist, s.ple_gated, s.res, nb, snap ? l.ple_snap : nullptr);
        CK(cudaGetLastError());
    }
    // Layers [l0, l1) on scratch set si; ends with the residual combined.
    void layers(int si, int l0, int l1, int nb, bool snap) {
        Scratch &s = S[si]; cudaStream_t st = stm(si);
        bool pending = false;
        for (int il = l0; il < l1; il++) {
            Layer &l = L[il];
            const std::string sfx = "-" + std::to_string(il);
            if (l.ple) {
                if (pending) { combine_kernel<<<(nb * HCD + 255) / 256, 256, 0, st>>>(s.res, s.out, s.loF + HC_LR, nb); pending = false; }
                ple(l, nb, snap);
            }
            hc_mix(si, l.hca_norm, l.hca_down, l.hca_up, s.loA, pending ? s.out : nullptr, s.loF + HC_LR, nb);
            dump(si, "hc_mixed" + sfx, s.mixed, D, nb);
            if (l.attn) attention(l, nb); else deltanet(l, nb, snap);
            hc_mix(si, l.hcf_norm, l.hcf_down, l.hcf_up, s.loF, s.out, s.loA + HC_LR, nb);
            moe(l, nb);
            dump(si, "ffn_out" + sfx, s.out, D, nb);
            pending = true;
        }
        if (pending) combine_kernel<<<(nb * HCD + 255) / 256, 256, 0, st>>>(s.res, s.out, s.loF + HC_LR, nb);
    }
    void rollback(int d, const StepIO *io) {
        cudaStream_t st = dev[d].st;
        for (int il = 0; il < NL; il++) {
            Layer &l = L[il];
            if (l.dev != d) continue;
            if (l.ssm_snap) rollback_kernel<<<256, 256, 0, st>>>((float4 *)l.ssm_state, (const float4 *)l.ssm_snap, SSM_N / 4, io);
            if (l.conv_snap) rollback_kernel<<<24, 256, 0, st>>>((float4 *)l.conv_state, (const float4 *)l.conv_snap, CONV_N / 4, io);
            if (l.ple_snap) rollback_kernel<<<72, 256, 0, st>>>((float4 *)l.ple_hist, (const float4 *)l.ple_snap, PLEH_N / 4, io);
        }
        CK(cudaGetLastError());
    }
    // MTP block over nrows rows already prepared in x_eh; leaves the block's residual in S[2].res.
    void mtp_block(int nrows) {
        Scratch &s = S[2]; cudaStream_t st = stm(2);
        mvq(eh_proj, x_eh, nrows * HC, s.res, st, D);   // [row][stream][2048]
        layers(2, NL, NL + 1, nrows, false);
    }
    void mtp_head_draft(int nrows, bool first_row, int j) {
        Scratch &s = S[2]; cudaStream_t st = stm(2);
        norm_quant_kernel<<<nrows * HC, 1024, 0, st>>>(s.res, nullptr, nullptr, mhead_norm, s.xn, s.xq);
        mvq(mhead_down, s.xq, nrows, s.loA, st, LO_LD, 1.f / HC, 0, KSPL);
        up_mix(mhead_up, s.loA, nrows, s, st);
        mtp_select_kernel<<<1, 256, 0, st>>>(nacc, first_row ? 1 : 0, s.mq, s.res, mq1, h1);
        reset_amax_kernel<<<1, 32, 0, st>>>(amax, 1);
        mvq(output_draft, mq1, 1, dlogits, st, output_draft.rows);
        argmax_rows_kernel<<<dim3(32, 1), 256, 0, st>>>(dlogits, output_draft.rows, amax);
        store_draft_kernel<<<1, 1, 0, st>>>(amax, j, dtok + j - 1, io_next);
        CK(cudaGetLastError());
    }

    // Helper card: roll back, embed, layers [0, split), residual to the host staging.
    void enqueue0(int nb, bool snap) {
        dev[0].use(); Scratch &s = S[0]; cudaStream_t st = dev[0].st;
        CK(cudaMemcpyAsync(io_dev[0], h_io, sizeof(StepIO), cudaMemcpyHostToDevice, st));
        if (K > 0) rollback(0, io_dev[0]);
        step_begin_kernel<<<1, 32, 0, st>>>(io_dev[0], nb, s.pos, tok, tokhist);
        switch (tok_embd.type) {
            case T_Q5_K: embed_res_kernel<T_Q5_K><<<nb, 256, 0, st>>>(tok_embd.p, tok_embd.row_bytes, tok, s.res); break;
            case T_Q6_K: embed_res_kernel<T_Q6_K><<<nb, 256, 0, st>>>(tok_embd.p, tok_embd.row_bytes, tok, s.res); break;
            default: fprintf(stderr, "token_embd type %d\n", tok_embd.type); exit(1);
        }
        layers(0, 0, split, nb, snap);
        CK(cudaMemcpyAsync(h_res, s.res, (size_t)nb * HCD * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaGetLastError());
    }
    // Main card. mode 0 verify, 1 last prefill chunk, 2 mid prefill chunk (see accept_kernel).
    void enqueue1(int nb, int mode, bool snap, int kd) {
        dev[1].use(); Scratch &s = S[1]; cudaStream_t st = dev[1].st;
        CK(cudaMemcpyAsync(io_dev[1], h_io, sizeof(StepIO), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(s.res, h_res, (size_t)nb * HCD * 4, cudaMemcpyHostToDevice, st));
        step_begin_kernel<<<1, 32, 0, st>>>(io_dev[1], nb, s.pos, nullptr, nullptr);
        reset_amax_kernel<<<1, 32, 0, st>>>(amax, B_MAX);
        layers(1, split, NL, nb, snap);
        if (mode != 2) {   // head: the trunk residual stays in s.res (the MTP block's h input)
            norm_quant_kernel<<<nb * HC, 1024, 0, st>>>(s.res, nullptr, nullptr, head_norm, s.xn, s.xq);
            mvq(head_down, s.xq, nb, s.loA, st, LO_LD, 1.f / HC, 0, KSPL);
            up_mix(head_up, s.loA, nb, s, st);
            dump(1, "result_norm", s.mixed, D, nb);
            mvq(output, s.mq, nb, logits, st, VOCAB);
            argmax_rows_kernel<<<dim3(64, nb), 256, 0, st>>>(logits, VOCAB, amax);
            sample_rows_kernel<<<nb, 1024, 0, st>>>(logits, VOCAB, amax, sp_dev, step_ctr, samp, seen, (const int *)io_dev[1], mode);
        }
        accept_kernel<<<1, 32, 0, st>>>(mode, nb, samp, (const int *)io_dev[1], nacc, newtok, ring_dev, RING, emit_dev, step_ctr, io_next, io_dev[1], stats_dev, seen);
        if (snap) rollback(1, io_next);
        if (K > 0) {
            const int nrows = mode == 2 ? nb : nb + 1;
            mtp_prep_kernel<T_Q5_K><<<nrows * HC, 256, 0, st>>>(0, (const int *)io_dev[1], newtok, nacc, io_dev[1], 0, nullptr, h_pend, s.res, nullptr,
                                                                  tok_embd_m.p, tok_embd_m.row_bytes, enorm, hnorm, x_eh, S[2].pos);
            save_hpend_kernel<<<32, 256, 0, st>>>(nacc, s.res, h_pend);
            mtp_block(nrows);
            if (mode != 2) {
                mtp_head_draft(nrows, false, 1);
                for (int j = 2; j <= kd; j++) {
                    mtp_prep_kernel<T_Q5_K><<<HC, 256, 0, st>>>(1, nullptr, nullptr, nacc, io_dev[1], j - 1, dtok + j - 2, nullptr, nullptr, h1,
                                                                tok_embd_m.p, tok_embd_m.row_bytes, enorm, hnorm, x_eh, S[2].pos);
                    mtp_block(1);
                    mtp_head_draft(1, true, j);
                }
            }
        }
        CK(cudaMemcpyAsync(h_io, io_next, sizeof(StepIO), cudaMemcpyDeviceToHost, st));
        CK(cudaGetLastError());
    }

    void step(int nb, int mode, int kd = -1) {
        if (kd < 0) kd = K;
        const bool snap = K > 0 && mode == 0;
        if (dump_on) {
            dev[0].use(); CK(cudaStreamWaitEvent(dev[0].st, e1, 0));
            enqueue0(nb, snap); CK(cudaEventRecord(e0, dev[0].st));
            dev[1].use(); CK(cudaStreamWaitEvent(dev[1].st, e0, 0));
            enqueue1(nb, mode, snap, kd); CK(cudaEventRecord(e1, dev[1].st));
            return;
        }
        Graphs &G = graph(nb, mode, kd);
        dev[0].use(); CK(cudaStreamWaitEvent(dev[0].st, e1, 0)); CK(cudaGraphLaunch(G.g[0], dev[0].st)); CK(cudaEventRecord(e0, dev[0].st));
        dev[1].use(); CK(cudaStreamWaitEvent(dev[1].st, e0, 0)); CK(cudaGraphLaunch(G.g[1], dev[1].st)); CK(cudaEventRecord(e1, dev[1].st));
    }
    // all decode graphs (verify rows x drafts), so none is captured mid-generation
    void warm_graphs() {
        sync();
        if (K == 0) { graph(1, 0, 0); return; }
        for (int v = 1; v <= K; v++) for (int k = 1; k <= K; k++) graph(v + 1, 0, k);
    }
    Graphs &graph(int nb, int mode, int kd) {
        const bool snap = K > 0 && mode == 0;
        Graphs &G = graphs[(nb * 4 + mode) * 8 + kd];
        if (!G.g[0]) {
            for (int d = 0; d < 2; d++) {
                dev[d].use();
                CK(cudaStreamBeginCapture(dev[d].st, cudaStreamCaptureModeThreadLocal));
                if (d == 0) enqueue0(nb, snap); else enqueue1(nb, mode, snap, kd);
                cudaGraph_t g; dev[d].use(); CK(cudaStreamEndCapture(dev[d].st, &g));
                CK(cudaGraphInstantiate(&G.g[d], g, 0));
                CK(cudaGraphDestroy(g));
            }
        }
        return G;
    }
    // Prefill: the prompt in chunks of up to 8 at positions pos0.., the last chunk samples the first token
    // (and, with MTP, drafts the next K). Returns after enqueueing.
    bool use_big = getenv("QNOBIG") == nullptr;
    void prefill(const int *t, int n, int pos0) {
        kvc_drop_from(pos0);
        if (use_big && n > B_MAX) {
            const int last = n % B_MAX == 0 ? B_MAX : n % B_MAX;
            prefill_big(t, n - last, pos0);
            t += n - last; pos0 += n - last; n = last;
        }
        for (int i = 0; i < n; i += B_MAX) {
            const int nb = std::min(B_MAX, n - i);
            dev[1].use(); CK(cudaEventSynchronize(e1));
            memcpy(h_io->tok, t + i, nb * 4); h_io->pos = pos0 + i; h_io->rb = -1;
            step(nb, i + nb == n ? 1 : 2);
        }
        k_prev = K;
    }
    // One speculative step. The step verifies the drafts made by the previous one (k_prev of them; a
    // missing draft slot is just rejected) and drafts k for the next. k is chosen from running acceptance
    // rates and measured step costs (ms for 1 + k rows): at most 2 steps are kept in flight so the
    // counters are fresh.
    double step_cost[K_MAX + 1] = {8.2, 11.5, 14.2, 16.5};
    int k_fixed = getenv("QK") ? atoi(getenv("QK")) : -1;
    int k_prev = -1;
    int last_upd[K_MAX] = {0, 0, 0};
    void decode_step() {
        if (K == 0) { step(1, 0, 0); return; }
        while (launched - *(volatile int *)&stats[8] > 2) {}
        volatile int *vs = stats;
        int cur[9]; for (int i = 0; i < 9; i++) cur[i] = vs[i];
        for (int j = 0; j < K; j++) {
            const int n = cur[j] - st_prev[j], a = cur[4 + j] - st_prev[4 + j];
            if (n >= 4) { acc_ema[j] = 0.85 * acc_ema[j] + 0.15 * (double)a / n; st_prev[j] = cur[j]; st_prev[4 + j] = cur[4 + j]; last_upd[j] = launched; }
        }
        int kbest = 1; double best = 0, e = 1, p = 1;
        for (int k = 1; k <= K; k++) {
            p *= acc_ema[std::min(k - 1, K - 1)]; e += p;
            const double r = e / step_cost[k];
            if (r > best) { best = r; kbest = k; }
        }
        // explore: a draft depth whose acceptance estimate has gone stale gets a step now and then
        for (int j = kbest; j < K; j++) if (launched - last_upd[j] > 32) { kbest = j + 1; last_upd[j] = launched - 24; break; }
        if (k_fixed >= 1) kbest = std::min(k_fixed, K);
        const int nb = (k_prev < 0 ? K : k_prev) + 1;   // verify rows = drafts made by the previous step
        step(nb, 0, kbest);
        k_prev = kbest;
        launched++;
    }
    void chunk_logits(const int *t, int nb, int pos0) {   // (no MTP use) logits for all nb rows
        dev[1].use(); CK(cudaEventSynchronize(e1));
        memcpy(h_io->tok, t, nb * 4); h_io->pos = pos0; h_io->rb = -1;
        kvc_drop_from(pos0);
        step(nb, 1);
    }
    void sync() { for (int d = 1; d >= 0; d--) { if (dev[d].st) { dev[d].use(); CK(cudaStreamSynchronize(dev[d].st)); } } }
    int emitted() const { return *(volatile int *)emit; }
    void get_logits(int b, float *dst) { dev[1].use(); CK(cudaMemcpy(dst, logits + (size_t)b * VOCAB, VOCAB * 4, cudaMemcpyDeviceToHost)); }
};
