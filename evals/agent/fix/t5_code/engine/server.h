// Server mode (--serve): requests arrive as JSON lines on stdin, answers leave as JSON lines on stdout
// (server/quartz_server.py puts the OpenAI-compatible HTTP API in front and renders the chat template).
// Adapted from the qwen38 engine's server.
//
//   request:  {"id", "prompt" (templated text), "max_tokens", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "seed",
//              "images": [{"file" (raw RGB), "w", "h"}], "image_marker"}
//   answers:  {"id", "text"} ... then {"id", "done": true, "finish": "stop" | "length" | "cancelled" | "error",
//              "prompt_tokens", "cached_tokens", "completion_tokens", "prompt_ms", "predicted_ms"}
//   commands: {"cmd": "cancel"} (while generating), {"cmd": "status"}
//
// Prefix reuse. KV rows (and the QSA keys, the n-gram token history, the MTP block's rows) are indexed by
// cell, so rows below a point stay valid for any prompt with the same tokens before it. The recurrent
// state (DeltaNet conv + ssm on both cards, PLE history, the MTP h input) exists only for the end of what
// was processed, so resuming needs a checkpoint of it. Checkpoints live in pinned host RAM (state, not
// weights) and are taken at the end of every prompt and just before its final "<|im_start|>assistant"
// header, so the next turn of a conversation resumes from one of them. A request resumes from the
// latest checkpoint at or before its first token that differs from the cached sequence.
#pragma once
#include <poll.h>
#include <unistd.h>
#include <iostream>
#include <chrono>
#include "vendor/nlohmann/json.hpp"
#include "tokenizer.h"
#include "vision.cuh"

using json = nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;
static inline double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// Lines from stdin through one buffer, so a blocking read and a "is there a line yet?" check agree.
struct LineReader {
    std::string buf;
    bool fill(int timeout_ms) {  // false on EOF
        pollfd p{0, POLLIN, 0};
        if (poll(&p, 1, timeout_ms) <= 0) return true;
        char tmp[65536];
        const ssize_t n = read(0, tmp, sizeof tmp);
        if (n <= 0) return false;
        buf.append(tmp, n);
        return true;
    }
    bool get(std::string &line) {
        size_t nl;
        while ((nl = buf.find('\n')) == std::string::npos) if (!fill(-1)) return false;
        line = buf.substr(0, nl); buf.erase(0, nl + 1);
        return true;
    }
    bool ready() {
        if (buf.find('\n') == std::string::npos) fill(0);
        return buf.find('\n') != std::string::npos;
    }
};

class Server {
public:
    Server(Model &m_, const Tokenizer &tk_, Vision *vis_, int slots_) : m(m_), tk(tk_), vis(vis_), slots(slots_) {
        nstate = m.state_floats();
        if (slots > 0) CK(cudaHostAlloc(&pool, (size_t)slots * nstate * 4, cudaHostAllocPortable));
        fprintf(stderr, "checkpoints: %d slots of %.1f MB (pinned RAM)\n", slots, nstate * 4 / 1048576.0);
        vision_start = tk.encode("<|vision_start|>").at(0);
        vision_end = tk.encode("<|vision_end|>").at(0);
    }
    float temp = 1.0f, top_p = 0.95f, min_p = 0.f, presence = 0.f; int top_k = 20; unsigned long long seed = 1234;

    void run() {
        std::string line;
        while (in.get(line)) {
            if (line.empty()) continue;
            json req;
            try { req = json::parse(line); } catch (...) { out({{"error", "bad json"}}); continue; }
            if (req.contains("cmd")) {
                if (req["cmd"] == "status") out(status());
                continue;
            }
            try { handle(req); }
            catch (std::exception &e) { out({{"id", req.value("id", "")}, {"done", true}, {"finish", "error"}, {"error", e.what()}}); }
        }
    }
    void warmup() {
        std::string longp;
        for (int i = 0; i < 60; i++) longp += "The quick brown fox jumps over the lazy dog near the river bank. ";
        for (const std::string &p : {std::string("Hi"), longp}) {
            json r = {{"id", "warmup"}, {"prompt", "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n<think></think>"},
                      {"max_tokens", 16}, {"quiet", true}};
            handle(r);
        }
        seq.clear(); ckpts.clear();
    }

private:
    struct Ckpt { int pos, slot; long stamp; };
    Model &m;
    const Tokenizer &tk;
    Vision *vis;
    int slots;
    size_t nstate = 0;
    float *pool = nullptr;
    std::vector<int> seq;        // what cache rows [0, seq.size()) hold (image rows: placeholder ids < 0)
    std::vector<Ckpt> ckpts;
    long clock_ = 0;
    int vision_start = -1, vision_end = -1;
    LineReader in;

    void out(const json &j) { std::cout << j.dump(-1, ' ', false, json::error_handler_t::replace) << '\n' << std::flush; }
    json status() {
        json c = json::array();
        for (auto &k : ckpts) c.push_back(k.pos);
        return {{"tokens", seq.size()}, {"checkpoints", c}, {"slots", slots}};
    }
    void save_ckpt(int pos) {
        if (slots == 0) return;
        for (auto &k : ckpts) if (k.pos == pos) { k.stamp = ++clock_; m.state_copy(pool + (size_t)k.slot * nstate, true); return; }
        int slot;
        if ((int)ckpts.size() < slots) {
            std::vector<bool> used(slots, false);
            for (auto &k : ckpts) used[k.slot] = true;
            slot = (int)(std::find(used.begin(), used.end(), false) - used.begin());
        } else {
            auto it = std::min_element(ckpts.begin(), ckpts.end(), [](const Ckpt &a, const Ckpt &b) { return a.stamp < b.stamp; });
            slot = it->slot; ckpts.erase(it);
        }
        m.state_copy(pool + (size_t)slot * nstate, true);
        ckpts.push_back({pos, slot, ++clock_});
    }
    static int common(const std::vector<int> &a, const std::vector<int> &b) {
        const size_t n = std::min(a.size(), b.size());
        size_t i = 0; while (i < n && a[i] == b[i]) i++;
        return (int)i;
    }

    // Images: the prompt holds req["image_marker"] where each image goes; req["images"][i] = {file, w, h}
    // (RGB bytes, resized by the HTTP server as llama.cpp does). As llama.cpp's mtmd: text between images is
    // tokenized piece by piece, each image becomes <|vision_start|>, nx * ny rows (nx = w / 32,
    // ny = h / 32), <|vision_end|>. Image rows get placeholder ids from a hash of the pixels, so prefix
    // reuse works across requests and never confuses two images.
    struct ImgIn { std::vector<uint8_t> pix; int w, h, row0, n; };
    std::vector<int> build_prompt(const json &req, const std::string &prompt, std::vector<ImgSpan> &spans, std::vector<ImgIn> &ins) {
        const json imgs = req.value("images", json::array());
        if (imgs.empty()) return tk.encode(prompt);
        if (!vis) throw std::runtime_error("image input needs --mmproj");
        const std::string marker = req.value("image_marker", "");
        std::vector<std::string> segs;
        for (size_t a = 0;;) {
            const size_t b = marker.empty() ? std::string::npos : prompt.find(marker, a);
            segs.push_back(prompt.substr(a, b == std::string::npos ? std::string::npos : b - a));
            if (b == std::string::npos) break;
            a = b + marker.size();
        }
        if (segs.size() != imgs.size() + 1) throw std::runtime_error("image markers and images do not match");
        if (imgs.size() > (size_t)MAX_SPANS) throw std::runtime_error("too many images");
        std::vector<int> toks;
        int delta = 0;
        for (size_t i = 0; i < segs.size(); i++) {
            const std::vector<int> t = tk.encode((i ? "<|vision_end|>" : "") + segs[i] + (i < imgs.size() ? "<|vision_start|>" : ""));
            toks.insert(toks.end(), t.begin(), t.end());
            if (i == imgs.size()) break;
            ImgIn in{{}, imgs[i].at("w").get<int>(), imgs[i].at("h").get<int>(), 0, 0};
            const int nx = in.w / 32, ny = in.h / 32;
            if (in.w % 32 || in.h % 32 || nx < 1 || ny < 1 || nx * ny > vis->max_tok) throw std::runtime_error("bad image size");
            const std::string f = imgs[i].at("file").get<std::string>();
            FILE *fp = fopen(f.c_str(), "rb");
            if (!fp) throw std::runtime_error("cannot open image " + f);
            in.pix.resize((size_t)in.w * in.h * 3);
            const size_t got = fread(in.pix.data(), 1, in.pix.size(), fp); fclose(fp);
            if (got != in.pix.size()) throw std::runtime_error("short image file " + f);
            uint64_t hsh = 1469598103934665603ull ^ ((uint64_t)in.w << 32 | (uint32_t)in.h);
            for (uint8_t c : in.pix) hsh = (hsh ^ c) * 1099511628211ull;
            in.row0 = (int)toks.size(); in.n = nx * ny;
            for (int j = 0; j < nx * ny; j++) toks.push_back(-1 - (int)((hsh + (uint64_t)j) & 0x3fffffff));
            const int pos0 = in.row0 + delta;
            delta += std::max(nx, ny) - nx * ny;
            spans.push_back({in.row0, nx * ny, nx, pos0, delta});
            ins.push_back(std::move(in));
        }
        return toks;
    }

    void handle(const json &req) {
        const std::string id = req.value("id", "");
        const bool quiet = req.value("quiet", false);
        const std::string prompt = req.at("prompt").get<std::string>();
        auto t0 = Clock::now();
        std::vector<ImgSpan> spans;
        std::vector<ImgIn> ins;
        const std::vector<int> toks = build_prompt(req, prompt, spans, ins);
        const int P = (int)toks.size();
        auto num = [&](const char *k, double d) { return req.contains(k) && !req[k].is_null() ? req[k].get<double>() : d; };
        const float temp_ = (float)num("temperature", temp), top_p_ = (float)num("top_p", top_p), min_p_ = (float)num("min_p", min_p);
        const float pres_ = (float)num("presence_penalty", presence);
        const int top_k_ = (int)num("top_k", top_k);
        const unsigned long long seed_ = req.contains("seed") && !req["seed"].is_null() ? req["seed"].get<unsigned long long>() : seed + (unsigned long long)clock_;
        const int margin = 8 * (Model::B_MAX + 1);   // in-flight steps may run past the stop
        if (P < 1 || P + margin + 1 > m.max_ctx) {
            out({{"id", id}, {"done", true}, {"finish", "error"}, {"error", "prompt of " + std::to_string(P) + " tokens does not fit the context of " + std::to_string(m.max_ctx)}});
            return;
        }
        const int want = std::max(1, std::min(req.value("max_tokens", 20000), m.max_ctx - P - margin));

        // ---- resume point: the latest checkpoint at or before the first differing token (and before the end)
        const int L = common(seq, toks);
        int best = -1;
        for (int i = 0; i < (int)ckpts.size(); i++)
            if (ckpts[i].pos <= std::min(L, P - 1) && (best < 0 || ckpts[i].pos > ckpts[best].pos)) best = i;
        int r = 0;
        if (best >= 0) {
            r = ckpts[best].pos; ckpts[best].stamp = ++clock_;
            m.state_copy(pool + (size_t)ckpts[best].slot * nstate, false);
        } else m.reset();
        ckpts.erase(std::remove_if(ckpts.begin(), ckpts.end(), [&](const Ckpt &k) { return k.pos > L; }), ckpts.end());
        seq.assign(toks.begin(), toks.begin() + r);
        m.reset_counters();

        // ---- images whose rows still have to be read: encode them into the image buffer
        std::vector<int> et(toks);   // engine ids
        int enc_tok = 0; double enc_s = 0; int slot = 0;
        for (auto &im : ins) {
            if (im.row0 + im.n <= r) continue;
            if (slot + im.n > m.img_slots) throw std::runtime_error("images exceed the image buffer");
            auto te = Clock::now();
            vis->encode(im.pix.data(), im.w, im.h, m.img_host + (size_t)slot * D);
            enc_s += secs(te); enc_tok += im.n;
            for (int j = 0; j < im.n; j++) et[im.row0 + j] = IMG_BASE + slot + j;
            slot += im.n;
        }
        for (int i = r; i < P; i++) if (et[i] < 0) throw std::runtime_error("internal: image row without embedding");
        m.set_spans(spans);
        m.set_sampling(temp_, top_p_, top_k_, min_p_, seed_, pres_);

        // ---- prompt: up to the last "<|im_start|>" header (checkpoint), then the rest (samples the first token)
        auto tp = Clock::now();
        int head = -1;
        for (int i = P - 1; i > r && i >= P - 64; i--) if (toks[i] == tk.im_start) { head = i; break; }
        if (head > r) {
            m.prefill_big(et.data() + r, head - r, r);
            m.sync();
            save_ckpt(head);
            m.prefill(et.data() + head, P - head, head);
        } else m.prefill(et.data() + r, P - r, r);
        m.sync();
        seq.assign(toks.begin(), toks.end());
        save_ckpt(P);
        const double prompt_s = secs(tp);

        // ---- reply
        auto tg = Clock::now();
        std::string pending, why;
        int seen = 0, gen = 0;
        while (why.empty()) {
            const int e = m.emitted();
            for (; seen < e && why.empty(); seen++) {
                const int t = m.ring[seen % Model::RING];
                if (t == tk.im_end || t == tk.eos || t == 248044) { why = "stop"; break; }
                gen++;
                if (!quiet) {
                    pending += tk.decode(t);
                    size_t cut = pending.size();   // up to the last complete UTF-8 character
                    for (size_t back = 1; back <= std::min<size_t>(3, pending.size()); back++) {
                        const uint8_t c = pending[pending.size() - back];
                        if ((c & 0xC0) == 0x80) continue;
                        const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
                        if (need > back) cut = pending.size() - back;
                        break;
                    }
                    if (cut > 0) { out({{"id", id}, {"text", pending.substr(0, cut)}}); pending.erase(0, cut); }
                }
                if (gen >= want) why = "length";
            }
            if (why.empty() && cancel_requested()) why = "cancelled";
            if (why.empty()) m.decode_step();
        }
        m.sync();
        if (!pending.empty() && !quiet) out({{"id", id}, {"text", pending}});
        const double gen_s = secs(tg);
        char imgs[96] = "";
        if (!ins.empty()) snprintf(imgs, sizeof imgs, ", %zu images (encoded %d tok in %.2f s)", ins.size(), enc_tok, enc_s);
        fprintf(stderr, "[%s] prompt %d tok%s, reused %d, read %d in %.2f s (%.0f tok/s) | reply %d tok in %.2f s (%.1f tok/s), %s | total %.2f s\n",
                id.c_str(), P, imgs, r, P - r, prompt_s, (P - r) / std::max(prompt_s, 1e-9), gen, gen_s, gen / std::max(gen_s, 1e-9),
                why.c_str(), secs(t0));
        if (!quiet)
            out({{"id", id}, {"done", true}, {"finish", why}, {"prompt_tokens", P}, {"cached_tokens", r},
                 {"completion_tokens", gen}, {"prompt_ms", prompt_s * 1e3}, {"predicted_ms", gen_s * 1e3}});
    }
    bool cancel_requested() {
        if (!in.ready()) return false;
        std::string line;
        if (!in.get(line)) return true;
        try { return json::parse(line).value("cmd", "") == "cancel"; } catch (...) { return false; }
    }
};
