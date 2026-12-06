// quartz: Qwen4-35B-A3B engine. Test driver: prompt -> top next-token probabilities + greedy continuation,
// or perplexity over a text file (llama-perplexity convention).
//   quartz [-m SHARD1.gguf] [-p text | -t id,id,...] [-n tokens] [-b batch] [--split L] [--ctx N] [--ppl FILE --ppl-ctx N --chunks N]
// The model is the two-shard Unsloth UD-IQ4_XS GGUF: -m names shard 1 (...-00001-of-00002.gguf); shard 2 is found next to it.
// Default: $QUARTZ_MODEL, else QUARTZ_DEFAULT_MODEL (set at build time, see local.mk.example).
#include "model.cuh"
#include "tokenizer.h"
#include "server.h"
#include <algorithm>
#include <chrono>
#include <sstream>

#ifndef QUARTZ_DEFAULT_MODEL
#define QUARTZ_DEFAULT_MODEL ""
#endif

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char **argv) {
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);   // load every kernel now: free VRAM is then real (prefill batch sizing)
    std::string text = "The capital of France is", ids_arg, ppl_file;
    std::string model1 = getenv("QUARTZ_MODEL") ? getenv("QUARTZ_MODEL") : QUARTZ_DEFAULT_MODEL;
    int n_gen = 16, batch = 8, split = 14, ctx = 4096, ppl_ctx = 512, ppl_chunks = 4, mtp = 3, reps = 1, show = 200, top_k = 20;
    float temp = 0.f, top_p = 0.95f, min_p = 0.f, presence = 0.f;
    unsigned long long seed = 1234;
    bool chat = false, serve = false;
    std::string mmproj, vis_test;
    int ckpt_slots = 8, ctx_set = 0;
    int max_prompt = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); } return std::string(argv[++i]); };
        if (a == "-m" || a == "--model") model1 = next();
        else if (a == "-p") text = next();
        else if (a == "-t") ids_arg = next();
        else if (a == "-n") n_gen = std::stoi(next());
        else if (a == "-b") batch = std::stoi(next());
        else if (a == "--split") split = std::stoi(next());
        else if (a == "--ctx") { ctx = std::stoi(next()); ctx_set = 1; }
        else if (a == "--serve") serve = true;
        else if (a == "--kv-ram") setenv("QKVRAM", "1", 1);
        else if (a == "--kv8") setenv("QKV8", "1", 1);
        else if (a == "--mmproj") mmproj = next();
        else if (a == "--ckpt-slots") ckpt_slots = std::stoi(next());
        else if (a == "--vis-test") vis_test = next();   // FILE.rgb:W:H:OUT.bin
        else if (a == "--ppl") ppl_file = next();
        else if (a == "--ppl-ctx") ppl_ctx = std::stoi(next());
        else if (a == "--chunks") ppl_chunks = std::stoi(next());
        else if (a == "--mtp") mtp = std::stoi(next());
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--show") show = std::stoi(next());
        else if (a == "--temp") temp = std::stof(next());
        else if (a == "--top-p") top_p = std::stof(next());
        else if (a == "--top-k") top_k = std::stoi(next());
        else if (a == "--presence-penalty") presence = std::stof(next());
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--chat") chat = true;
        else if (a == "-f") { FILE *pf = fopen(next().c_str(), "rb"); if (!pf) { perror("-f"); return 1; } text.clear(); char b[65536]; size_t r; while ((r = fread(b, 1, sizeof b, pf)) > 0) text.append(b, r); fclose(pf); }
        else if (a == "--max-prompt") max_prompt = std::stoi(next());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    batch = std::max(1, std::min(batch, Model::B_MAX));
    if (serve && !ctx_set) ctx = 32768;
    if (model1.empty()) { fprintf(stderr, "no model: pass -m .../Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf or set QUARTZ_MODEL\n"); return 1; }
    std::string model2 = model1;
    { const size_t k = model2.rfind("00001-of-00002"); if (k == std::string::npos) { fprintf(stderr, "-m must name shard 1 (...-00001-of-00002.gguf)\n"); return 1; }
      model2.replace(k, 5, "00002"); }
    for (const std::string &f : {model1, model2}) if (FILE *t = fopen(f.c_str(), "rb")) fclose(t); else { fprintf(stderr, "cannot open %s\n", f.c_str()); return 1; }
    Model m(model1.c_str(), model2.c_str(), split, ctx);
    Tokenizer tk(m.g1);
    double t0 = now();
    Vision *vis = nullptr;
    if (!mmproj.empty()) { vis = new Vision(m); m.before_scratch = [&]() { vis->load(mmproj); }; }
    m.load(ppl_file.empty() ? mtp : 0);
    if (vis) vis->plan();
    if (m.kv_ram) fprintf(stderr, "context in RAM: %.1f GiB pinned for %d tokens\n", m.kv_host_bytes / 1073741824.0, ctx);
    fprintf(stderr, "load %.1fs\n", now() - t0);
    if (!vis_test.empty()) {   // encode one raw RGB image, write [int32 T][int32 D][T x D floats] (llama.cpp's MTMD_DEBUG_EMBEDDINGS format)
        if (!vis) { fprintf(stderr, "--vis-test needs --mmproj\n"); return 1; }
        char f[512], o[512]; int W, H;
        if (sscanf(vis_test.c_str(), "%511[^:]:%d:%d:%511s", f, &W, &H, o) != 4) { fprintf(stderr, "--vis-test FILE:W:H:OUT\n"); return 1; }
        std::vector<uint8_t> pix((size_t)W * H * 3);
        FILE *fp = fopen(f, "rb"); if (!fp || fread(pix.data(), 1, pix.size(), fp) != pix.size()) { fprintf(stderr, "cannot read %s\n", f); return 1; } fclose(fp);
        const int T = (W / 32) * (H / 32);
        std::vector<float> e((size_t)T * D);
        m.init_images(T);
        for (int rep = 0; rep < 3; rep++) { t0 = now(); vis->encode(pix.data(), W, H, m.img_host); fprintf(stderr, "encode %dx%d (%d tokens): %.1f ms\n", W, H, T, (now() - t0) * 1e3); }
        memcpy(e.data(), m.img_host, e.size() * 4);
        FILE *fo = fopen(o, "wb"); const int32_t hdr[2] = {T, D}; fwrite(hdr, 4, 2, fo); fwrite(e.data(), 4, e.size(), fo); fclose(fo);
        return 0;
    }
    if (serve) {
        m.init_images(16384);
        m.warm_graphs();
        Server srv(m, tk, vis, ckpt_slots);
        srv.temp = temp > 0 ? temp : 1.0f; srv.top_p = top_p; srv.top_k = top_k; srv.min_p = min_p; srv.presence = presence; srv.seed = seed;
        t0 = now();
        srv.warmup();
        fprintf(stderr, "server ready (warm-up %.1f s): context %d\n", now() - t0, ctx);
        const GgufValue &tv = m.g1.kv.at("tokenizer.chat_template");
        std::cout << json{{"ready", true}, {"n_ctx", ctx}, {"chat_template", tv.str}, {"vision", vis != nullptr},
                          {"image_max_tokens", vis ? vis->max_tok : 0}, {"specials", tk.special_strings()}}.dump() << '\n' << std::flush;
        srv.run();
        return 0;
    }
    std::vector<float> logits(VOCAB);

    if (!ppl_file.empty()) {
        FILE *f = fopen(ppl_file.c_str(), "rb");
        if (!f) { perror(ppl_file.c_str()); return 1; }
        std::string body; char buf[65536]; size_t r;
        while ((r = fread(buf, 1, sizeof buf, f)) > 0) body.append(buf, r);
        fclose(f);
        std::vector<int> all = tk.encode(body);
        const int nchunk = std::min<int>(ppl_chunks, (int)(all.size() / ppl_ctx));
        double nll = 0; long cnt = 0; t0 = now();
        const bool big = getenv("QPPLBIG") != nullptr;
        if (big) {   // whole chunk through the prefill path, logits of the second half from its residuals
            std::vector<float> lg((size_t)Model::B_MAX * VOCAB);
            for (int c = 0; c < nchunk; c++) {
                m.reset();
                const int *tok = all.data() + (size_t)c * ppl_ctx;
                m.prefill_big(tok, ppl_ctx, 0); m.sync();
                if (((ppl_ctx - 1) / m.PB) * m.PB > ppl_ctx / 2) { fprintf(stderr, "QPB must cover the scored half\n"); return 1; }
                for (int r0 = ppl_ctx / 2; r0 < ppl_ctx - 1; r0 += Model::B_MAX) {
                    const int nr = std::min(Model::B_MAX, ppl_ctx - 1 - r0);
                    m.prefill_logits(r0 - ((ppl_ctx - 1) / m.PB) * m.PB, nr, lg.data());
                    for (int b = 0; b < nr; b++) {
                        const float *L = lg.data() + (size_t)b * VOCAB;
                        double mx = L[0]; for (int v = 1; v < VOCAB; v++) mx = std::max(mx, (double)L[v]);
                        double z = 0; for (int v = 0; v < VOCAB; v++) z += exp(L[v] - mx);
                        nll += -(L[tok[r0 + b + 1]] - mx - log(z)); cnt++;
                    }
                }
                printf("[%d] ppl %.4f\n", c + 1, exp(nll / cnt)); fflush(stdout);
            }
            printf("final ppl %.4f over %ld tokens (%d chunks of %d), %.1fs\n", exp(nll / cnt), cnt, nchunk, ppl_ctx, now() - t0);
            return 0;
        }
        for (int c = 0; c < nchunk; c++) {
            m.reset();
            const int *tok = all.data() + (size_t)c * ppl_ctx;
            for (int i = 0; i < ppl_ctx; i += batch) {
                const int nb = std::min(batch, ppl_ctx - i);
                m.chunk_logits(tok + i, nb, i);
                if (i + nb <= ppl_ctx / 2) continue;
                m.sync();
                for (int b = 0; b < nb; b++) {
                    const int p = i + b;
                    if (p < ppl_ctx / 2 || p + 1 >= ppl_ctx) continue;
                    m.get_logits(b, logits.data());
                    double mx = logits[0]; for (int v = 1; v < VOCAB; v++) mx = std::max(mx, (double)logits[v]);
                    double z = 0; for (int v = 0; v < VOCAB; v++) z += exp(logits[v] - mx);
                    nll += -(logits[tok[p + 1]] - mx - log(z)); cnt++;
                }
            }
            printf("[%d] ppl %.4f\n", c + 1, exp(nll / cnt)); fflush(stdout);
        }
        printf("final ppl %.4f over %ld tokens (%d chunks of %d), %.1fs\n", exp(nll / cnt), cnt, nchunk, ppl_ctx, now() - t0);
        return 0;
    }

    std::vector<int> prompt;
    if (!ids_arg.empty()) { std::stringstream ss(ids_arg); std::string x; while (std::getline(ss, x, ',')) prompt.push_back(std::stoi(x)); }
    else if (chat) prompt = tk.encode("<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think></think>");
    else prompt = tk.encode(text);
    if (max_prompt > 0 && (int)prompt.size() > max_prompt) prompt.resize(max_prompt);
    printf("prompt: %zu tokens\n", prompt.size());
    m.set_sampling(temp, top_p, top_k, min_p, seed, presence);

    double tot_tok = 0, tot_t = 0;
    // QREPKEEP=1: reps after the first reuse the prompt (restored state) instead of reading it again
    const bool keep = getenv("QREPKEEP") && reps > 1 && prompt.size() > 16;
    const int P1 = (int)prompt.size() - 1;
    std::vector<float> kept(keep ? m.state_floats() : 0);
    for (int rep = 0; rep < reps; rep++) {
        m.reset();
        if (rep > 0) m.set_sampling(temp, top_p, top_k, min_p, seed + rep, presence);
        t0 = now();
        if (keep && rep > 0) {   // like the server's checkpoint: state after all but the last token, then that token
            m.state_copy(kept.data(), false); m.reset_counters();
            m.prefill(prompt.data() + P1, 1, P1);
        } else if (keep) {
            m.prefill_big(prompt.data(), P1, 0); m.sync();
            m.state_copy(kept.data(), true);
            m.prefill(prompt.data() + P1, 1, P1);
        } else m.prefill(prompt.data(), (int)prompt.size(), 0);
        m.sync();
        const double tp = now() - t0;
        printf("[%d] prefill %zu tokens in %.3fs (%.1f tok/s)\n", rep, prompt.size(), tp, prompt.size() / tp);
        if (rep == 0) {
            m.get_logits(((int)prompt.size() - 1) % Model::B_MAX, logits.data());
            std::vector<int> idx(VOCAB);
            for (int i = 0; i < VOCAB; i++) idx[i] = i;
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
            double mx = logits[idx[0]], z = 0;
            for (int i = 0; i < VOCAB; i++) z += exp(logits[i] - mx);
            for (int k = 0; k < 5; k++)
                printf("  top%-2d %7d p=%.5f %s\n", k, idx[k], exp(logits[idx[k]] - mx) / z, tk.vocab[idx[k]].c_str());
        }
        if (n_gen <= 1) continue;
        if (rep == 0) m.warm_graphs();
        m.decode_step(); m.sync();
        const int e0 = m.emitted();
        int steps = 1;
        t0 = now();
        // launch rounds of steps without host syncs; each round aims at the remaining tokens
        while (m.emitted() < n_gen) {
            const int left = n_gen - m.emitted();
            const int ns = std::max(1, left / (m.K + 1));
            for (int i = 0; i < ns; i++) m.decode_step();
            steps += ns;
            m.sync();
        }
        const double tg = now() - t0;
        const int ne = m.emitted();
        tot_tok += ne - e0; tot_t += tg;
        printf("[%d] decode %d tokens in %.3fs = %.1f tok/s, %.2f tokens/step (%d steps)\n",
               rep, ne - e0, tg, (ne - e0) / tg, (double)ne / steps, steps);
        if (rep == 0 && show) {
            printf("text: ");
            for (int i = 0; i < std::min(ne, show); i++) { const int t = m.ring[i]; if (t == 248046 || t == 248044) { printf("<EOS>"); break; } printf("%s", tk.vocab[t].c_str()); }
            printf("\n");
        }
    }
    m.kvc_stats();
    if (reps > 1 && tot_t > 0) printf("mean decode %.1f tok/s over %d reps\n", tot_tok / tot_t, reps);
    if (getenv("QMEMDBG")) for (int d = 0; d < 2; d++) { cudaSetDevice(d); size_t f, t; cudaMemGetInfo(&f, &t); fprintf(stderr, "dev %d: free %.0f MiB at exit\n", d, f / 1048576.0); }
    return 0;
}
