# Quartz 💎

**A hand-built CUDA inference engine for exactly one model on exactly one weird pair of GPUs.**

> Are you one of the roughly three people on Earth running an **RTX 5060 Ti 16 GB** *and* an **RTX 3070 8 GB** in the same box,
> because you refused to sell the old card? Do you also want to run **Qwen4-35B-A3B** with *every single expert in VRAM*,
> a **half-million-token context**, and decode speeds that make your electricity bill nervous?
>
> Congratulations. This repository was written for you, specifically. Possibly *only* for you.
> Everyone else: pull up a chair anyway, the kernels are pretty.

Quartz runs **Qwen4-35B-A3B (Unsloth `UD-IQ4_XS` GGUF)** split across two consumer NVIDIA GPUs with no NVLink and no P2P,
and serves it through an **OpenAI-compatible API** (streaming, tool calls, reasoning, images) that coding agents such as
[opencode](https://opencode.ai) can use directly.

| | llama.cpp | Strata 0.2.26 | **Quartz** |
|---|---:|---:|---:|
| Decode, code prompt (tok/s) | 132.8 | 150.9 | **172.6** |
| Decode, prose prompt (tok/s) | 105.7 | 115.7 | **140.9** |
| Decode, JSON prompt (tok/s) | 139.7 | 172.7 | **186.7** |
| Prefill, 30k-token prompt (tok/s) | 3144 | 3832 | **3996** (no MTP) / 3425 (server, vision loaded) |
| Context it ran with | 64k | 64k | **512k** by default, 612k tested |
| Decode after a 225k-token prompt (tok/s) | – | – | **125.6** |

*Best result of any configuration per row, all measured on the same machine with the same model file and sampling
(temperature 1.0, top-p 0.95, top-k 20), all weights in VRAM. The other engines were run at 64k context. Every single
run is below and in [`results/`](results/).*

---

## Table of contents

1. [Why does this exist?](#why-does-this-exist)
2. [Is this for me? (probably not, and that's OK)](#is-this-for-me)
3. [Quick start](#quick-start)
4. [How it works](#how-it-works)
5. [Benchmarks: speed](#benchmarks-speed)
6. [Benchmarks: long context](#benchmarks-long-context)
7. [Benchmarks: real agent work](#benchmarks-real-agent-work)
8. [Benchmarks: creative work, low vs high thinking](#benchmarks-creative-work)
9. [Reproducing everything](#reproducing-everything)
10. [Knobs and environment variables](#knobs-and-environment-variables)
11. [Limitations and known issues](#limitations-and-known-issues)
12. [FAQ](#faq)
13. [Credits and licenses](#credits-and-licenses)

---

## Why does this exist?

Because the general-purpose engines are *general-purpose*, and this machine is anything but.

The setup: an RTX 5060 Ti (16 GB, Blackwell, `sm_120`) and an RTX 3070 (8 GB, Ampere, `sm_86`) on a Ryzen 5 7600X with 30 GB
of RAM. 24 GB of VRAM in two mismatched halves that can't talk to each other directly (no P2P on these consumer cards, so
every hand-off between them goes through host memory).

Then **Qwen4-35B-A3B** came out: 35B parameters, only ~3B active per token, a hybrid of Gated DeltaNet (linear attention)
and sparse full attention, 256 experts, hyper-connections, a per-layer n-gram embedding table and a built-in MTP head for
speculative decoding. A fantastic model for this hardware, *if* the engine is good at all of those things at once.

There was one house rule: **every expert stays in VRAM.** Only the context (the K/V cache) and the n-gram embedding table
are allowed in system RAM, and the system must always keep at least 2 GB of RAM free.

What the existing options managed under that rule (see [Benchmarks: speed](#benchmarks-speed)):

- **llama.cpp** ran it at ~90 tok/s without MTP and up to ~133 with it, but the combination of f16 K/V + MTP + vision did
  not fit, and the MTP runs returned nothing on a 30k-token prompt.
- **Strata** was faster (up to 151/116/173 tok/s), but to fit its MTP drafter it pushed 800 of the 5060 Ti's experts into
  RAM, which breaks the house rule, and context was limited to 64k.

So the question became: *what if an engine knew, at compile time, exactly which model and exactly which two GPUs it would
ever see?* No generality tax. Every kernel fused for this architecture. Every buffer sized for these cards. The answer is
Quartz, and it is now the daily-driver model server on the machine it was written for.

**Goals, and where they ended up:**

| Goal | Result |
|---|---|
| Beat every other engine on this machine at decode | ✅ 172.6 / 140.9 / 186.7 tok/s (code / prose / JSON) through the API |
| Keep all experts in VRAM | ✅ helper card 7.2 GB, main card 14.8 GB in production |
| ≥ 200k context at ≥ 120 tok/s | ✅ 125.6 tok/s after a 225k-token prompt, 116 tok/s at 387k |
| Images | ✅ the vision encoder runs on the GPU, within 3.3% of llama.cpp's embeddings |
| Same output quality as the reference | ✅ perplexity within noise of llama.cpp; greedy output byte-identical with and without MTP |
| Good enough to do real work | ✅ 100% of hidden tests on six agent coding tasks in opencode ([details](#benchmarks-real-agent-work)) |

> **About the authorship.** Quartz was built in about three days (2026-12-04 to 2026-12-06) by its owner together with
> Claude (Anthropic's model, via Claude Code), which wrote most of the code, ran all the experiments, and wrote this README.
> Every number in here comes from a real run on the machine described above; the raw rows are in [`results/`](results/).

---

## Is this for me?

<a id="is-this-for-me"></a>

Quartz is **deliberately not portable.** Please read this list before downloading 32 GB of weights.

**You need, exactly:**

| What | Why |
|---|---|
| **One NVIDIA GPU with compute capability 12.x** (RTX 50 series) and **≥ 16 GB** | the "main" card: layers 14-39, output head, MTP block, vision encoder (14.8 GB used) |
| **One NVIDIA GPU with compute capability 8.x** (RTX 30 series) and **≥ 8 GB** | the "helper" card: embedding + layers 0-13 (7.2 GB used) |
| **The model `unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ4_XS`** (both shards) | the layer shapes, tensor names and quant formats are compiled in |
| **≥ 24 GB of system RAM**, 32 GB recommended | the n-gram embedding table (10.7 GB) and the context are pinned in RAM |
| **Linux**, CUDA 13.x toolkit, a recent driver | developed on Fedora 44, CUDA 13.3, driver 620.70 |

The engine picks its cards by **compute capability**, not by index: the first `8.x` GPU becomes the helper and the first
`12.x` GPU becomes the main card. An RTX 4090 alone? Not supported. Two 5090s? Not supported (and also, why are you here,
you are rich). A 3090 + 5080? The helper would probably work; nobody has tried. Different quant of the model? No. A
different model? **Absolutely not**: the architecture is hard-coded down to the number of experts.

**What Quartz is not:**

- not a library, not a framework, not a general GGUF runner
- not multi-user: one request at a time (it has one model and one cache)
- not a training or fine-tuning tool
- not tested on Windows, WSL, or anything other than the exact machine above

If you have a different setup, Quartz may still be interesting to read: most of the ideas (device-driven decode steps
in CUDA graphs, exact speculative sampling on the GPU, int8 dot products straight from IQ formats, a VRAM block cache in
front of a RAM-resident K/V cache) carry over to other models and engines.

---

## Quick start

### 1. Get the model (~32 GB + 0.9 GB for vision)

```bash
pip install -U huggingface_hub
hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "UD-IQ4_XS/*" "mmproj-BF16.gguf" \
    --local-dir ~/models/Qwen4-35B-A3B-GGUF
```

You should end up with:

```
~/models/Qwen4-35B-A3B-GGUF/
├── mmproj-BF16.gguf                                    (903 MB, vision encoder, optional)
└── UD-IQ4_XS/
    ├── Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf     (20.5 GB)
    └── Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf     (11.5 GB, mostly the n-gram table)
```

The MTP head used for speculative decoding is inside the main GGUF; no separate drafter file is needed.

### 2. Build

```bash
git clone https://github.com/Escudeiro1/quartz.git && cd quartz
cp local.mk.example local.mk      # set CUDA_HOME, the host compiler, and optionally the default model path
make                               # -> build/quartz  (one nvcc call, a few minutes)
```

Requirements: CUDA toolkit 13.x with `sm_120` support, a host C++20 compiler nvcc accepts (GCC 15 needed
`-allow-unsupported-compiler`, see `local.mk.example`). No CMake, no Python bindings, no dependencies beyond the CUDA
runtime. The only third-party code is vendored (see [Credits](#credits-and-licenses)).

### 3. Say hello (command line)

```bash
export QUARTZ_MODEL=~/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# chat-formatted prompt, 1024 tokens, MTP on, Qwen's thinking-mode sampling
build/quartz --chat -p "Write a haiku about two GPUs that cannot talk to each other." \
    -n 1024 --mtp 3 --temp 1 --top-p 0.95 --top-k 20
```

Loading takes a while the first time (32 GB off disk); with the files in the page cache the server is ready in about 30 s.

### 4. Run the OpenAI-compatible server

```bash
pip install jinja2 pillow
export QUARTZ_MMPROJ=~/models/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf     # optional: image input
python3 server/quartz_server.py --host 127.0.0.1 --port 8090 --max-tokens 65536 -- --presence-penalty 1.0
```

- API: `http://127.0.0.1:8090/v1` (`/v1/chat/completions`, `/v1/models`), streaming or not, tools, images
- a small chat page at `http://127.0.0.1:8090/` (streaming, reasoning view, markdown, image upload, chats kept in your browser)
- defaults: 512k context with 8-bit K/V in RAM, adaptive MTP with up to 3 drafts
- `--kv-vram` keeps the context in VRAM instead (faster prefill, but only ~128k fits), `--kv16` stores fp16 K/V

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B-UD-IQ4_XS",
  "messages": [{"role": "user", "content": "Explain MoE routing in two sentences."}],
  "reasoning_effort": "low"
}'
```

**Thinking effort.** Qwen4's chat template understands `off`, `low`, `high` (its default) and `xhigh`. The server maps the
OpenAI names: `none` → `off`, `minimal` → `low`, `medium` → `high`, `max` → `xhigh` (the template throws on "medium"
otherwise). Requests without a `presence_penalty` get the server default you pass after `--` (1.0 above), which stops the
occasional "Actually, let me think about X one more time" loop.

### 5. Use it from a coding agent

An opencode provider config is in [`evals/opencode.json`](evals/opencode.json). The important bits:

- `limit.output: 131072` and `OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX=131072`: Qwen4 can think for a *long* time, and opencode's
  default 32k cap cuts it off mid-thought
- sampling set in the model's `options` (temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.0)
- variants `off` / `low` / `high` / `xhigh` mapped to `reasoningEffort` (cycle with ctrl+t)

---

## How it works

### The model, as Quartz sees it

| | |
|---|---|
| Trunk | 40 layers, hidden size 2048, vocabulary 248,320 |
| Residual | **hyper-connections**: 4 parallel streams (an 8192-wide residual), mixed in and out of each block through a 256-wide bottleneck |
| Token mixing | 30 **Gated DeltaNet** layers (16 key heads, 32 value heads of 128, short conv of 4) + 10 **full attention** layers (every 4th; 16 query heads, 2 K/V heads of 256, partial RoPE on 64 dims, base 10⁷) |
| Sparse attention (QSA) | the full-attention layers attend only to the **top 2048 past tokens** (512 pools of 4) picked by a small 4-head indexer |
| Feed-forward | **MoE**: 256 experts, 8 routed + 1 shared per token, each 512 wide |
| PLE | a **per-layer n-gram embedding**: the last tokens are hashed (4 taps, dilation 3) into a 10.7 GB table, 16 heads of 128 per layer |
| MTP | one extra block (layer 40, attention) that predicts the next token from the last hidden state; used for speculative decoding |
| Vision | a SigLIP-style ViT (27 blocks) + 2×2 patch merger in `mmproj-BF16.gguf`; images go in as M-RoPE spans |

### Where everything lives

```
            RTX 3070 (helper, 8 GB)                      RTX 5060 Ti (main, 16 GB)
   ┌──────────────────────────────────┐        ┌──────────────────────────────────────────┐
   │ token embedding                  │        │ layers 14-39 (DeltaNet + attention + MoE) │
   │ layers 0-13 (all experts)        │ pinned │ output head (hyper-connection merge)      │
   │ PLE rows: read from RAM ─────────┼─ host ─┤ MTP block + drafting                      │
   │ prefill scratch                  │ StepIO │ sampler, acceptance, rollback             │
   └──────────────────────────────────┘        │ vision encoder (0.63 GB)                  │
                    ▲                          └──────────────────────────────────────────┘
                    │ zero-copy reads                          ▲ zero-copy reads / block cache
   ┌────────────────┴────────────────────────────────────────────┴───────────────────────┐
   │ system RAM (pinned, mapped): n-gram table 10.7 GB · K/V cache (14 KB/token at int8)  │
   │                              · prefix checkpoints (8 × 63 MB) · image rows           │
   └──────────────────────────────────────────────────────────────────────────────────────┘
```

The split point is configurable (`--split`, default 14); 13-15 all run at the same speed, 16 runs the 3070 out of memory.

### Decode: one token step, zero CPU decisions

A decode step is **two CUDA graphs**, one per card, and the CPU does nothing but launch them. Everything that would
normally bounce back to the host happens on the GPU: the token id, its position, the n-gram hash, sampling, accepting or
rejecting drafts, rolling back recurrent state, and producing the next drafts. The two graphs hand off through a tiny pinned
`StepIO` record in host memory, because these cards can't do peer-to-peer copies (and `cudaMemcpyPeerAsync` isn't allowed
inside graph capture without P2P anyway).

Inside a layer, kernels are fused per stage (`engine/fast.cuh`):

- **hyper-connection mix**: norm + quantize → down projection (split-K) → up + SiLU + mix + quantize, in three kernels
- **DeltaNet**: the qkvz and ba matvecs, then one kernel for conv + SiLU + L2 norm + the delta-rule state update + gated norm + quantize, then the output projection
- **MoE**: router (fp16) → gate/up for the 8 routed experts and the shared one at once → down with the 9 slots summed

Weights stay in their GGUF formats. Activations that feed a quantized matrix are written as **int8 records** (one scale per
32 values, like llama.cpp's q8_1) directly by the kernel that produces them, so there is no separate quantize pass. The
matvecs then use **dp4a** integer dot products straight on the IQ4_XS / Q-K / IQ codebook data: each format is rewritten as
`w = d · q + c` with `q` an exact int8 (`engine/quants_int.cuh`), so only the activation rounding (~0.4% relative) is new.

**Determinism:** split-K reductions write per-split partial slices and sum them in a fixed order instead of using atomics.
Same seed, same text, every time.

### Speculative decoding with the built-in MTP head

`engine/mtp.cuh`. Each step verifies `[t, d1 … dK]` in one batched forward pass. Every row is **sampled from the target
distribution** and draft `d(i+1)` is accepted while it equals the sample of row `i`. This "sample-and-match" scheme keeps
the output distribution **exactly** that of the model; MTP only changes speed, never text. (Greedy runs are byte-identical
with MTP 0 and MTP 3, and that's checked.)

- recurrent state (DeltaNet conv + SSM state, PLE history) is snapshotted after each verified row and rolled back to the
  last accepted one, on the GPU
- the MTP block then catches up on the accepted rows and drafts again: one draft from the catch-up, `K-1` more from
  single-row MTP steps
- drafts are greedy over the 65,536 most frequent token ids (smaller head, faster drafting; `QDVOCAB` to change)
- **adaptive K**: the number of drafts per step (1 to 3) follows recent acceptance rates, because prose accepts fewer
  drafts than JSON. Adaptive beats every fixed K on every prompt type
- the sampler is llama.cpp's default chain (top-k → top-p → min-p → temperature → draw) in one 1024-thread block per row,
  plus an OpenAI-style **presence penalty** with a GPU bitmap of tokens already generated (drafts count for the rows after them)

### Prefill: tensor cores everywhere

`engine/prefill.cuh`. Prompts go through in chunks of up to 3072 tokens (sized automatically from free VRAM at startup):

- **int8 MMQ GEMMs** with `mma` tensor-core instructions for the quantized weights
- **MoE prefill**: tokens are routed on the GPU, `(token, slot)` pairs are counting-sorted by expert, and each expert runs
  one GEMM tile per 64 pairs; per-slot outputs are summed in a fixed order (deterministic again)
- **tensor-core attention** with Q and P split into fp16 **hi/lo pairs**. Plain fp16 rounding cost 0.4% perplexity; hi/lo
  recovers fp32-level accuracy at tensor-core speed
- **parallel DeltaNet scan**: the recurrence runs chunk-parallel instead of token by token
- the **QSA indexer** scores and selects the top pools for every prompt row, exactly as in decode

### Long context: 612k tokens on 24 GB of VRAM

The context-in-VRAM limit is ~64k tokens (fp16) or ~128k (int8): the 3070 runs out first. Getting past that without
touching the "all experts in VRAM" rule took four steps, each measured before the next
(numbers in [Benchmarks: long context](#benchmarks-long-context)):

1. **K/V in RAM** (`--kv-ram`). Keys, values and the indexer's raw keys move to pinned, mapped host memory. Prefill
   streams the context through VRAM in 16k-token tiles; decode reads it zero-copy over PCIe. That works but decode drops
   to ~53 tok/s at 387k, because every step drags the selected K/V across the bus.
2. **A VRAM block cache.** Consecutive tokens mostly pick the same ~512 blocks per layer. Each picked block is now
   copied once into a VRAM cache (8,192 blocks per attention layer, CLOCK replacement), and **aliased into the prefill
   scratch buffers**, so it costs zero extra VRAM. Only misses cross PCIe: 1–15% of block reads.
3. **8-bit K/V** (`--kv8`). int8 keys and values with one float scale per row of 256 values (per cell and head); indexer
   keys in fp16. Half the RAM and half the PCIe traffic. Perplexity rises 0.1–0.4%, inside the 0.4% that separates the
   engine's own two fp16 attention kernels.
4. **A faster indexer.** Picking the top 512 of thousands of pools took 1.6 ms of a 14.6 ms step at 108k. Now all draft
   rows are scored in one pass, and selection is a 64-block, 3-pass radix select (11/11/10 bits). Same picks, same text,
   +11% decode at 108k, +18% at 180k.

A **RAM guard** refuses to start if what Quartz would pin (n-gram table + context + checkpoints + images) would leave less
than 2 GiB available, and tells you the largest context that would fit.

### The n-gram table (PLE)

The per-layer n-gram embedding table is 10.7 GB, too big for VRAM next to the experts. It stays in RAM, read zero-copy by the
helper card (only the 16 rows a token needs). `cudaHostRegister` on the GGUF mmap fails on this system ("operation not
supported"), so at load the table is copied into `cudaHostAlloc`'d mapped memory with parallel `pread`s.

### Vision

`engine/vision.cuh` ports llama.cpp's `qwen3vl` graph to CUDA. Blocks 0-8 stay fp16; the rest are quantized at load to
int8 (Q8_0-style) because all-int8 gave 10–13% relative error against llama.cpp. Current error: **3.3%**, against 3.1%
between llama.cpp's own GPU and CPU backends. The encoder's workspace borrows the main card's idle prefill scratch (images
are encoded before the prompt's prefill), so vision costs only its 0.63 GB of weights. The trade-off: the smaller prefill
batch makes 30k-token prefill ~7% slower with vision loaded (3456 vs 3731 tok/s).

### The server

`server/quartz_server.py` (Python, stdlib + jinja2 + Pillow) runs the engine as a child process (`quartz --serve`) that
speaks JSON lines over stdin/stdout (`engine/server.h`). The Python side:

- renders **the chat template stored in the GGUF** with jinja2 (including Hugging Face's `{% generation %}` tag), so earlier
  turns come back as exactly the same tokens
- splits the output into `reasoning_content`, `content` and `tool_calls` (Qwen's XML tool-call format), streamed as SSE
- decodes and resizes images the way llama.cpp's mtmd does for Qwen3-VL (aspect kept, sides multiples of 32, 8–4096 tokens)
- reports llama.cpp-style `timings` (`prompt_per_second`, `predicted_per_second`) so existing bench scripts just work
- `QS_DUMP=dir` dumps every request and reply for debugging

**Prefix reuse.** K/V rows are indexed by cell, so they stay valid for any prompt that shares the tokens before them. The
recurrent state only exists for *the end* of what was processed, so resuming needs a checkpoint of it: DeltaNet state on
both cards, PLE history, the MTP input. Quartz keeps **8 checkpoints of 63 MB in pinned RAM**, taken at the end of every prompt
and right before its final `<|im_start|>assistant`. The next turn of a conversation resumes from one of them; an agent's
100k-token session doesn't re-read its history on every tool call.

**The special-token bug (fixed).** The tokenizer used to turn text like `<|im_start|>` *inside file contents or tool
results* into real control tokens. Quartz's own source contains those strings, so when an agent read the source, the model
could no longer write them back: it wrote a tool call into a file, or stopped mid-answer. The server now prefixes
special-token strings in message text with `U+E000`, and the tokenizer encodes a special string that follows `U+E000` as
plain text.

### Validation (how we know it's right)

| Check | Result |
|---|---|
| Perplexity, 20 × 512 tokens of a docs corpus, prefill and decode paths | 5.85–5.87 (both paths agree) |
| Perplexity vs llama.cpp, 4 × 512 docs | 5.93 vs 5.78 *(4 chunks is ±0.04 noise; use 20)* |
| Perplexity vs llama.cpp, 3 × 4096 of the needle text | 3.69 vs 3.66 |
| Greedy text, MTP 0 vs MTP 3 | byte-identical (md5) |
| Quant decoders | bit-exact against gguf-py |
| Vision embeddings vs llama.cpp | 3.3% relative error (llama.cpp GPU vs CPU: 3.1%) |
| Needle in a haystack | found at 30k, 108k, 180k, 225k, 387k and 612k tokens |

`engine/model_ref.cuh` keeps the original plain fp32 implementation, the reference every fast kernel was checked against.

### Source map

| File | Lines | What |
|---|---:|---|
| `engine/main.cu` | 224 | CLI driver: generation, perplexity, benchmarks, `--serve` |
| `engine/model.cuh` | 1190 | weights on two cards, buffers, CUDA graphs, decode step, long-context machinery |
| `engine/fast.cuh` | 746 | fused int8/dp4a decode kernels |
| `engine/prefill.cuh` | 1374 | tensor-core prefill: MMQ GEMMs, MoE sort, attention, DeltaNet scan, indexer |
| `engine/mtp.cuh` | 197 | speculative decoding, sampler, presence penalty |
| `engine/kernels.cuh` | 478 | model constants, M-RoPE, plain reference kernels |
| `engine/model_ref.cuh` | 364 | the original fp32 forward pass (the reference) |
| `engine/quants.cuh`, `quants_int.cuh` | 558 | GGUF block decoders (float and int8 forms) |
| `engine/vision.cuh` | 445 | the vision encoder |
| `engine/tokenizer.h` | 217 | byte-level BPE from the GGUF vocab |
| `engine/server.h` | 278 | JSON-lines server mode, prefix checkpoints |
| `engine/gguf.h` | 189 | minimal GGUF reader |
| `engine/quant_tables.h` | 1092 | IQ codebooks, copied from ggml (data, not logic) |
| `server/quartz_server.py` | 590 | OpenAI-compatible HTTP server |
| `server/webui/index.html` | 1 file | the chat page |

Some comments still say "Qwen3.8": Quartz grew out of an earlier engine for Qwen3.8-27B, and a few files (tokenizer,
quant decoders, server) came along for the ride.

---

## Benchmarks: speed

**Setup:** RTX 5060 Ti 16 GB + RTX 3070 8 GB, Ryzen 5 7600X, 30 GB RAM, Fedora 44. Model `Qwen4-35B-A3B-UD-IQ4_XS`.
All weights in VRAM in every row. 1024 generated tokens, thinking off, temperature 1.0, top-p 0.95, top-k 20.
API rows: [`bench/bench_api.py`](bench/bench_api.py) against each engine's server, streaming, measured on the client, 2 runs.
CLI rows: `build/quartz`, 4 sampling seeds.

| Engine | Configuration | Code | Prose | JSON | Prefill (short) | Prefill 30k | Decode @30k |
|---|---|---:|---:|---:|---:|---:|---:|
| llama.cpp | f16 KV, no MTP | 90.5 | 90.5 | 90.6 | 435 | 3144 | 99.7 |
| llama.cpp | f16 KV, MTP 2 | 126.8 | 97.3 | 139.7 | 402 | – ¹ | – ¹ |
| llama.cpp | q8 KV, MTP 2 (its best) | 132.8 | 94.2 | 137.5 | 401 | 2560 | 97.7 |
| Strata 0.2.26 | 2 GPUs, no MTP ² | 118.5 | 108.7 | 142.1 | 257 | 3832 | 151.2 |
| Strata 0.2.26 | 2 GPUs, MTP 3 ³ | 150.9 | 115.7 | 172.7 | 267 | 3561 | 158.3 |
| **Quartz** | CLI, no MTP | 118.6 | 118.6 | 118.4 | 444 | **3996** | 111.7 |
| **Quartz** | CLI, adaptive MTP | 166.9 | 145.8 | 187.3 | 405 | 3731 | 150.1 |
| **Quartz** | **server, adaptive MTP, vision loaded** | **172.6** | **140.9** | **186.7** | **464** | 3425 | 153.2 |

¹ returned no tokens on the 30k needle prompt. ² Strata's "no MTP" still uses suffix (n-gram) drafts.
³ to fit its MTP drafter, Strata moved 800 of 6,912 experts on the 5060 Ti into RAM (breaking the house rule).
All 30k runs found the needle (13817). Quartz's 30k decode is a 400-token summary of the document; the others decoded the
needle answer. All rows: [`results/qwen4_benchmarks.csv`](results/qwen4_benchmarks.csv).

---

## Benchmarks: long context

Quartz CLI, MTP up to 3 drafts, temperature 1.0 / top-p 0.95 / top-k 20, other model servers stopped. Prompts are needle
documents (llama.cpp docs with a hidden number, [`bench/make_needle.py`](bench/make_needle.py)). Decode = mean of 4 seeds,
each writing a 400-token summary after one shared prompt read (how the server reuses a prompt), unless noted.

**Decode tok/s by context length:**

| Configuration | 30k | 52k | 108k | 180k | 225k | 387k | 612k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context in VRAM (fp16) | 149.5 | 138.5 | ✗ | ✗ | ✗ | ✗ | ✗ |
| Context in RAM (fp16) | 95.5 | 89.2 | 82.7 | 61.9 | | 52.7 | |
| RAM + block cache | 149.7 | 131.8 | 118.9 | 103.3 | | | |
| RAM + block cache + 8-bit K/V | 149.1 | 132.6 | 121.7 | 105.8 | | | |
| **All of it + fast indexer (final, default)** | **151.0** | **142.1** | **138.7** | **129.5** | **125.6** | **116.4** | **100.9** |

**Prefill tok/s:**

| Configuration | 30k | 52k | 108k | 180k | 225k | 387k | 612k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Context in VRAM (fp16) | 3718 | 3188 | ✗ | ✗ | ✗ | ✗ | ✗ |
| Context in RAM (fp16) | 3675 | 3636 | 2865 | 2129 | | 1248 | |
| **Final** | 3558 | 3569 | 3065 | 2340 | 2207 | 1351 | 1021 |

The 612k prompt (two needle documents joined) takes **10 minutes** to read, then decodes at ~101 tok/s and finds the needle.
Block-cache miss rate: 0.7% at 30k, 7% at 108k, 11% at 225k, 15% at 387k. Lowest free RAM seen: 3.8 GB (at 387k, fp16).
The model is trained for 1M tokens; with 8-bit K/V, RAM caps it here at ~900k. All rows:
[`results/context_experiments.csv`](results/context_experiments.csv).

---

## Benchmarks: real agent work

Speed is nice. Doing actual work is nicer. Six coding tasks in **opencode 1.18**, each run **twice per setup**, scored
by **hidden tests the agent never saw** plus differential fuzzing.

| Task | What the agent had to do | Checked by |
|---|---|---|
| Bug fix | find planted bugs in a small Python ledger package, one not covered by its tests | 7 hidden tests, original tests must be untouched |
| Cron parser | implement a cron-expression module from a spec | 57 hidden tests + 1,000 random expressions vs a reference |
| C++ | header-only LRU cache + expression evaluator, must build with `-Wall -Wextra -Werror` | 59 hidden checks |
| Feature | priorities, due dates, sorting, overdue filter, CSV/JSON export in a todo CLI | 7 hidden tests + its existing suite |
| Codebase questions | answer questions about *Quartz's own source* with file:line citations | graded by hand against an answer key |
| SQL engine | SELECT with joins, GROUP BY/HAVING, NULL logic, LIKE, ORDER BY/LIMIT, **without** sqlite3 | 48 hidden tests + 3,200 random queries vs **SQLite** |

| Setup | Hidden-test score | Fuzz cases | Total time | Generated tokens | Decode tok/s | Own tests written |
|---|---:|---:|---:|---:|---:|---:|
| **Quartz, low effort** | **100%** | 4200 / 4200 | **35.2 min** | 271,291 | 151.0 | 179 |
| Quartz, high effort | 100% | 4200 / 4200 | 75.3 min | 583,049 | 148.1 | 299 |
| qwen38 (Qwen3.8-27B, previous daily driver) | 99.9% | 4200 / 4200 | 127.3 min | 448,084 | 66.9 | 337 |

Mean minutes per task (low / high / qwen38): bug fix 0.5 / 0.6 / 1.6 · C++ 2.6 / 7.1 / 11.7 · codebase 2.3 / 4.5 / 6.7 ·
cron 3.0 / 4.6 / 8.6 · feature 0.8 / 2.3 / 4.8 · SQL 8.3 / 18.6 / 30.3.

**Findings.** Correctness was saturated: every implementation from every setup passed every hidden test and every fuzz
case. (A deliberately broken SQL engine failed many fuzz queries, so the fuzzers do bite.) Every C++ solution compiled
warning-free under `-Werror`; no SQL engine cheated with sqlite3. High effort thought about twice as much and wrote more
defensive, better-documented code, but was *not more correct*. **Low effort is the everyday setting for well-specified
coding.** Rows: [`results/agent_runs.csv`](results/agent_runs.csv) (runs marked `superseded` were redone after the special-token fix).

---

## Benchmarks: creative work

<a id="benchmarks-creative-work"></a>

Does thinking harder make the model more *creative*? Four open-ended tasks with no right answer, each run twice at low
and twice at high effort in **opencode 1.19.6**, and **scored blind** out of 10: the 16 results were copied under random
letters, every game screenshotted, every adventure played through its walkthrough, every notes tool run, and each score
written down before the key was opened. (The judge was Claude; one judge, so taste is involved.)

| Task | The prompt, roughly |
|---|---|
| Game | an original single-file browser game about a lighthouse keeper in a storm, "not a reskin of a classic" |
| Poster | a stdlib-only Python script drawing a generative SVG poster series on "memory of a city" |
| Text adventure | an abandoned mountain observatory, with a puzzle that is not a key for a door, plus a walkthrough test |
| Notes tool | a CLI for a folder of 16 sample notes: "decide yourself what would be most useful" |

| Setting | Mean score | Best | Worst | Total time (8 runs) | Generated tokens |
|---|---:|---:|---:|---:|---:|
| Low effort | 7.06 | 8.5 | 6.0 | 36.6 min | 287,883 |
| **High effort** | **7.88** | **9.0** | 6.5 | 47.9 min | 372,617 |

| Task | Low r1 | Low r2 | High r1 | High r2 |
|---|---:|---:|---:|---:|
| Game | 7.5 | **8.5** | 7.5 | 8.0 |
| Poster | 6.0 | 7.5 | **8.5** | 7.0 |
| Text adventure | 6.0 | 7.0 | **9.0** | 6.5 |
| Notes tool | 7.5 | 6.5 | **8.5** | 8.0 |

**Effort did not change the idea.** All four games became "sweep the beam, guide the ships, keep the oil burning until
dawn", and all four posters became a city skyline. What high effort added was **depth inside the idea**: its best text
adventure has a real deduction puzzle (logbook entries and a poem point to the telescope settings, with red herrings)
where the others spell the answer out; its best poster shows "memory" with drifting photo scraps and faded plates; its
notes tools found more in the notes. Two runs at the same setting often differed as much as low vs high, so: **high for
creative work, and run it twice.**

| | |
|---|---|
| ![The Keeper (low effort, run 2): beam sweeping across rocks, clock and oil gauge](docs/img/game-low-r2.jpg) **The Keeper**, low r2, 8.5: focus the beam (longer reach, hungrier lamp), pump oil while the light dims | ![The Longest Night (high effort, run 2)](docs/img/game-high-r2.jpg) **The Longest Night**, high r2, 8.0: a lit ship holds course for a few seconds, so you sweep and triage; gusts knock the beam off aim |
| ![Harrow Light (high effort, run 1)](docs/img/game-high-r1.jpg) **Harrow Light**, high r1, 7.5: ships lose their nerve in the dark; lightning shows everything but dazzles the lamp | ![Keeper's Vigil (low effort, run 1)](docs/img/game-low-r1.jpg) **Keeper's Vigil**, low r1, 7.5: flares, a foghorn that slows ships, a new rock layout each night |
| ![Posters, high effort run 1: pale paper, photo scraps, faded plate numbers](docs/img/poster-high-r1.jpg) **Posters, high r1**, 8.5: the most original | ![Posters, low effort run 2: polished lit skylines](docs/img/poster-low-r2.jpg) **Posters, low r2**, 7.5: the most polished |

Rows: [`results/creative_runs.csv`](results/creative_runs.csv). Every run produced working output and passed its own tests.

---

## Reproducing everything

Everything below assumes the server or CLI is set up as in [Quick start](#quick-start). Stop other GPU users first: the
numbers assume Quartz has both cards to itself.

### Decode and prefill speed (the API table)

```bash
python3 server/quartz_server.py --port 8090 &          # wait for "quartz ready"
python3 bench/bench_api.py 8090 quartz-server --reps 2  # code / prose / JSON + the 30k needle prompt
```

`bench_api.py` is engine-neutral: point it at llama.cpp's or any other OpenAI-compatible server for comparison. It
appends one JSON line per run to `bench_results.jsonl`. The 30k needle prompt is in `bench/needle/n30000.txt`; the answer
is 13817.

### CLI speed (4 seeds, adaptive MTP)

```bash
build/quartz --mtp 3 --chat -n 1024 --reps 4 --show 0 --temp 1 --top-p 0.95 --top-k 20 \
  -p "Write a complete, well-commented C++17 program that implements an LRU cache template class with get/put, a thread-safe wrapper using std::shared_mutex, and a main() with tests. Code only."
```

The three prompts (code, prose, JSON) are at the top of `bench/bench_api.py`. `--mtp 0` turns MTP off; `QK=n` fixes the
number of drafts.

### Long context

```bash
python3 bench/make_needle.py 225000 0.5 7 /tmp/n225k.txt     # prints the hidden number
bench/longctx.sh n225k /tmp/n225k.txt 240000 --kv-ram --kv8   # prefill + 4 × 400-token decodes + lowest free RAM
```

`longctx.sh` prints prefill speed, mean decode speed, the block-cache miss rate and the lowest `MemAvailable` seen.
The table above used target sizes 30k, 52k, 108k, 180k, 225k, 387k and 612k (two documents joined). Pass `--kv-vram`
style options straight through to compare: no flags = context in VRAM (fp16), `--kv-ram` = RAM, `--kv-ram --kv8` = final.

### Perplexity and correctness

```bash
build/quartz --ppl bench/docs_corpus.txt --ppl-ctx 512 --chunks 20       # ~5.85-5.87
build/quartz --mtp 0 --chat -p "Hello" -n 256 --show 100000 2>/dev/null | grep -A999 '^text:' | md5sum   # greedy (temp 0 is the default)
build/quartz --mtp 3 --chat -p "Hello" -n 256 --show 100000 2>/dev/null | grep -A999 '^text:' | md5sum   # same text expected
```

Compare with llama.cpp's `llama-perplexity -f bench/docs_corpus.txt -c 512 --chunks 20` on the same GGUF.
Use 20 chunks: with 4, the noise (±0.04) is bigger than the differences you're looking for.

### Agent tests

```bash
npm install -g opencode-ai          # 1.18.x was used; 1.19.6 for the creative tests
pip install pytest
python3 server/quartz_server.py --port 8090 --max-tokens 65536 -- --presence-penalty 1.0 &
cd evals/agent
OPENCODE=$(which opencode) python3 run_suite.py quartz-low 1 t1_ledger t2_cron t3_cpp t4_todo t5_code t6_sql
OPENCODE=$(which opencode) python3 run_suite.py quartz-high 1 t1_ledger t2_cron t3_cpp t4_todo t5_code t6_sql
python3 fuzz_cron.py runs/quartz-low_t2_cron_r1     # random expressions vs the reference in ref_t2/
python3 fuzz_sql.py  runs/quartz-low_t6_sql_r1      # random queries vs SQLite (Python's sqlite3 module)
```

- the agent sees only `fix/<task>/` and the prompt in `run_suite.py`; hidden tests live in `hidden/` and are copied in
  only for scoring, after the agent is done
- token counts and decode speed come from the server's `engine.log` (`QUARTZ_LOG` if it isn't `server/engine.log`)
- `t5_code` asks about a snapshot of Quartz's source in `fix/t5_code/`; grade `ANSWERS.md` against `t5_key.md` by hand
- results are appended to `evals/agent/results.jsonl`

### Creative tests

```bash
cd evals/creative
for e in low high; do OPENCODE=$(which opencode) python3 cre_suite.py $e 1 c1_game c2_art c3_adventure c4_notes; done
python3 shot.py runs/low_c1_game_r1 shots/low-game     # Firefox headless screenshots: title + scripted play
```

Judging is up to you (and your taste). We copied the runs under random letters and scored them before looking at the key.

---

## Knobs and environment variables

**Command line** (`build/quartz`): `-m FILE` model shard 1 · `-p TEXT` / `-f FILE` / `-t ids` prompt · `--chat` wrap in the
chat template · `-n N` tokens to generate · `--mtp K` max drafts (0 = off) · `--temp` `--top-p` `--top-k` `--presence-penalty`
`--seed` · `--ctx N` · `--split L` (layers on the helper, default 14) · `--kv-ram` `--kv8` · `--mmproj FILE` ·
`--reps N` `--show N` (benchmarking) · `--ppl FILE --ppl-ctx N --chunks N` · `--serve` (used by the server) ·
`--ckpt-slots N` (prefix checkpoints, default 8).

**Environment** (mostly for experiments and debugging):

| Variable | Effect |
|---|---|
| `QUARTZ_MODEL`, `QUARTZ_MMPROJ` | default model shard 1 / vision encoder |
| `QK=n` | fix the draft count (no adaptation) |
| `QDVOCAB=n` | draft vocabulary size (default 65536) |
| `QPB`, `QPBH` | prefill batch on the main card / helper sub-batch (default: sized from free VRAM) |
| `QRSV0`, `QRSV1` | VRAM reserve in MB per card when sizing |
| `QKVRAM`, `QKV8` | same as `--kv-ram`, `--kv8` |
| `QKVT` | context tile size for RAM-mode prefill (default 16384 cells) |
| `QKVC` | block-cache pools per attention layer (default 8192) |
| `QREPKEEP=1` | with `--reps`, reuse the prompt state between reps (multi-seed decode) |
| `QMEMDBG=1` | print free VRAM per card |
| `QDUMP=1` | per-layer dumps (named like llama.cpp's eval-callback) |
| `QVI`, `QVH=pattern` | vision: int8 activations / force fp16 for matching tensors |
| `QNOMMQ`, `QNOTC`, `QNOGDNF`, `QNOQSA`, `QNOASPL`, `QNOBIG`, `QIDXOLD`, `QKVCSER` | turn off one optimization each, for A/B tests |
| `QS_DUMP=dir` (server) | dump each request and reply |

---

## Limitations and known issues

- **One model, one quant, one GPU pairing.** See [Is this for me?](#is-this-for-me). This is the whole point and also the whole problem.
- **One request at a time.** The engine has one model and one cache; the server serializes requests.
- **No "live" resume:** in-flight MTP steps run a little past a stop sequence before the engine notices.
- **Very long prompts are slow to read:** 387k takes ~5 minutes, 612k ~10. Decode is fine; the first token is not.
- **Qwen's XML tool-call format** can be confused by a literal `</parameter>` or `</tool_call>` inside file content an agent writes.
- **No ncu profiling** on the development machine (no perf-counter permission), so kernel tuning was done with nsys and stopwatches.
- **nsys needs a smaller `QPB`**, or it runs out of memory.
- Greedy `"Paris. ... not London"` vs `"... Berlin"` flips between builds. It's a near-tie in the model, not a bug. We checked. Twice.

---

## FAQ

**Will it run on my RTX 4090?**
It will compile, look at your 4090, find no compute-capability-12 card and no compute-capability-8 card to pair it with,
and politely exit. Your 4090 is too good for us.

**What about a 5090 + 3060?**
A 3060 is compute capability 8.6 with 12 GB, so it *could* be the helper. Nobody has tried it. You'd be the first. Write home.

**Why not just contribute to llama.cpp?**
llama.cpp has to work for thousands of models on every backend ever made. Quartz has to work for one model on two cards.
Many of the tricks here (hard-coded shapes, fusion across ops that only appear together in this architecture, buffers
aliased by hand) only make sense under that constraint. llama.cpp is the reference everything here was checked against,
and huge thanks to its authors.

**Does MTP change the output?**
No. Sample-and-match verification keeps the distribution exact; greedy output is byte-identical with and without it.

**Why IQ4_XS?**
It's the largest quant where all 256 experts of all 40 layers, the vision encoder and the MTP block fit in 24 GB with
room for prefill buffers. Everything bigger needs experts in RAM, and we don't do that here.

**Why "Quartz"?**
It's a crystal that keeps very precise time under a lot of pressure. Also, its sibling engine on the same machine is called
Quill, and the naming convention is now "things that start with Q", which Qwen made very easy.

**Is low or high thinking effort better?**
Low for well-specified coding (same results, half the time). High for creative or open-ended work (better best results).
See the benchmarks above.

---

## Credits and licenses

**Quartz** is released into the **public domain** under [The Unlicense](LICENSE): do whatever you want with it, no
conditions, no attribution required.

It includes or uses, under their own licenses:

- **ggml** quantization codebooks in `engine/quant_tables.h` (MIT, © the ggml authors). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **nlohmann/json** in `engine/vendor/` (MIT, © Niels Lohmann).
- **llama.cpp documentation** as benchmark text in `bench/docs_corpus.txt` and `bench/needle/` (MIT, © the ggml authors).
- **Qwen4-35B-A3B** by the Qwen team and the **GGUF quantization** by Unsloth are *not* included; download them yourself
  and follow their license terms (see the model card on Hugging Face).

Thanks to the **llama.cpp / ggml** project, the reference for GGUF, the quant formats and the Qwen graphs; to the
**Qwen** team for a model that is a joy to optimize for; to **Unsloth** for the quants; and to the 3070 for refusing to
retire.
