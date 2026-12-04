# SPEC.md — Mini Inference Engine

The blueprint for the capstone. It defines the code repo, the website, the slide deck, and the
companion book. Every number and name used here is pinned in `FACTS.md`; nothing in any surface may
contradict it. The honesty rule in `FACTS.md` §0 governs all four surfaces: published figures are
cited, and anything we have not run is shown as "measure with the harness" next to its command.

**What the student builds.** A minimal serving engine, from tokenizer to scheduler to a paged KV
cache to continuous (in-flight) batching to token streaming, then a benchmark harness that runs it
head-to-head against vLLM on the same GPU and the same small model (Qwen3-0.6B or Gemma 3 1B). The
deliverable is a single honest sentence: our engine reached X% of vLLM's throughput at equal p95
TTFT, where X is measured, and the write-up explains how much of vLLM's win is PagedAttention plus
scheduling rather than the model.

The package is called `nanoserve`.

---

## Part A — The repository file tree

```
mini-inference-engine/
├── README.md                     What this is, the one-command quickstart, the honest headline
├── FACTS.md                      Pinned source of truth (models, published numbers, hardware)
├── SPEC.md                       This blueprint
├── STYLE.md                      Figure color grammar + the house writing voice, for all agents
├── LICENSE                       Apache-2.0 for this code (Qwen3 is Apache-2.0; Gemma 3 is under
│                                 the Gemma Terms of Use)
├── pyproject.toml                Package metadata + deps (torch, transformers, safetensors, fastapi)
├── requirements.txt              Pinned dependency versions for a reproducible env
├── .env.example                  HF_TOKEN, MODEL_ID, HOST/PORT — copied to .env, never committed
├── gen_figures.py                Renders the hand-drawn figures from [[fig:]] blocks in docs/*.md
│
├── nanoserve/                    The engine package
│   ├── __init__.py               Public API: LLM (offline), AsyncEngine (server)
│   ├── config.py                 EngineConfig + SamplingParams dataclasses (block size, budgets)
│   │
│   ├── tokenizer.py              HF fast tokenizer + chat template; incremental detokenization
│   │
│   ├── model/
│   │   ├── __init__.py           Model registry: model_id -> forward implementation
│   │   ├── loader.py             Stream safetensors shards from HF into BF16 GPU tensors
│   │   ├── layers.py             RMSNorm, RoPE, SwiGLU MLP, and the paged-KV attention block
│   │   ├── qwen3.py              Qwen3-0.6B forward: 28 layers, GQA 16/8 heads, QK-Norm
│   │   └── gemma3.py             Gemma 3 1B forward: 26 layers, 1152 dim, 256 head dim
│   │
│   ├── kv/
│   │   ├── __init__.py
│   │   ├── block_allocator.py    Fixed-size KV blocks + free list; alloc/free, no double-free
│   │   ├── block_table.py        Per-sequence logical->physical block map; append, fork, free
│   │   └── cache.py              The physical KV tensor pool; write new tokens, gather for attn
│   │
│   ├── attention/
│   │   ├── __init__.py
│   │   ├── paged_attention.py    Reference paged attention in PyTorch (gather blocks, SDPA per seq)
│   │   └── triton_paged.py       Optional Triton kernel: attention that reads KV block-by-block
│   │
│   ├── scheduler/
│   │   ├── __init__.py
│   │   ├── request.py            Request + Sequence state machine (WAITING/RUNNING/PREEMPTED/DONE)
│   │   ├── scheduler.py          Continuous batching: admit, preempt, recompute vs swap, token budget
│   │   └── policy.py             Prefill/decode mixing, max-num-seqs, max-num-batched-tokens
│   │
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── llm_engine.py         The step() loop: schedule -> forward -> sample -> stream -> free
│   │   ├── model_runner.py       Builds the flat batch + block tables, calls the model forward
│   │   ├── sampler.py            Greedy / temperature / top-k / top-p, batched on the GPU
│   │   └── sequence.py           Logits -> next token, stop strings/EOS, per-step detokenize
│   │
│   ├── server/
│   │   ├── __init__.py
│   │   ├── api.py                FastAPI app: /v1/completions, /v1/chat/completions (SSE), /health
│   │   └── protocol.py           OpenAI-compatible request/response schemas (Pydantic)
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logging.py            Structured run logs with the env stamp from scripts/env_report
│       └── timing.py             TTFT / ITL / throughput timers used by the engine and the harness
│
├── examples/
│   ├── offline_generate.py       Smallest possible batch generation with nanoserve.LLM
│   ├── serve.py                  Launch the server (uvicorn) on one GPU
│   └── stream_client.py          Minimal SSE client that prints tokens as they arrive
│
├── bench/                        The head-to-head harness (all numbers come from here)
│   ├── __init__.py
│   ├── harness.py                Poisson-arrival load generator over a prompt set, async client
│   ├── run_ours.py               Benchmark nanoserve at a sweep of request rates
│   ├── run_vllm.py               Benchmark vLLM on the identical GPU + model + prompts
│   ├── metrics.py                Throughput, p50/p95 TTFT, ITL, goodput, KV utilisation
│   ├── plot.py                   Throughput-vs-p95-TTFT curves; nanoserve vs vLLM overlaid
│   ├── report.py                 Write docs/RESULTS.md from measured JSON — no hardcoded numbers
│   └── workloads/
│       ├── sharegpt_sample.jsonl A small shared prompt set (or a downloader that fetches it)
│       └── fixed_len.py          Synthetic fixed input/output length sweeps for clean rooflines
│
├── tests/
│   ├── test_block_allocator.py   Alloc/free correctness, reuse, no double-free, capacity limit
│   ├── test_paged_attention.py   Paged attention matches dense SDPA within tolerance (parity)
│   ├── test_scheduler.py         Admission, preemption, and recompute preserve output tokens
│   ├── test_sampler.py           Greedy determinism; top-p keeps the right probability mass
│   ├── test_parity.py            First-token logits match HF transformers for both models
│   └── test_streaming.py         Incremental detokenization equals full-string decode
│
├── docs/
│   ├── ARCHITECTURE.md           The step loop and data structures, with [[fig:]] scenes
│   ├── RESULTS.md                Generated: published reference rows (cited) + you-will-measure rows
│   └── figures/                  Rendered hand-drawn PNGs (gen_figures.py output)
│
└── scripts/
    ├── download_model.py         Pull Qwen3-0.6B / Gemma 3 1B weights + tokenizer from HF
    ├── env_report.py             Print + stamp GPU, driver, CUDA, torch, vLLM versions
    └── smoke.sh                  End-to-end: download -> offline generate -> serve -> one request
```

**The only hard build order** (everything else is independent): weights load before the forward
pass runs; the KV allocator and block table exist before paged attention can gather; the scheduler
wraps the model runner before continuous batching means anything; the server wraps the engine; the
harness drives the server. Tests gate each layer. Figures render after `docs/*.md` is written.

---

## Part B — The website content spine

A single-file static site (`website/index.html`), same house aesthetic as the README and the slides:
Inter for text, JetBrains Mono for code, a `:root` token block, hero, stat cards, two-column
figure sections, dark code blocks, honest results table, reproduce block, citations. One media query
for mobile. Deployed as its own Vercel project.

The content spine, each section under an `.eyebrow` label:

1. **Hero.** Title: "Build a mini inference engine." One-line tagline: a serving engine from
   tokenizer to paged KV cache to continuous batching, benchmarked head-to-head against vLLM on one
   small model. Buttons: Code (GitHub subtree), Read the book, Slides. A hero figure of the step loop.
2. **The whole idea.** Why a single decode stream wastes the GPU, and why batching is the entire
   game. States the memory-bound roofline in one sentence, links to the arithmetic.
3. **What you build.** The five stages as stat cards: tokenizer, paged KV cache, scheduler,
   continuous batching, streaming. Each card names the file it lives in.
4. **Method.** The step loop drawn out: schedule -> build the flat batch + block tables -> one
   forward -> sample -> stream freed tokens -> free finished blocks. The paged KV cache and block
   table explained with a figure. Continuous batching (iteration-level admission) explained with a
   figure, crediting Orca.
5. **Results, with the honest caveats up front.** The table renders from measured JSON. Published
   reference rows are cited inline (vLLM's 24x-over-HF, V1's 1.7x-over-V0, all with their hardware and
   model). The student's own rows read `measure with the harness` until a run fills them. The
   headline sentence is a template: "reached __% of vLLM throughput at equal p95 TTFT on __ / __".
   A short paragraph states plainly that we do not ship a number we did not run, and that the gap to
   vLLM is the lesson, not a failure.
6. **What the gap teaches.** How much of vLLM's win is PagedAttention plus scheduling versus the
   model. Where our engine is expected to fall short (no CUDA graphs, no fused kernels, simpler
   scheduler) and why that is the interesting part.
7. **Reproduce.** A dark code block with the exact commands: download the model, run the smoke test,
   run our benchmark, run the vLLM benchmark on the same GPU, plot the curves, regenerate the table.
   The `scripts/env_report.py` line comes first so the reader records their hardware.
8. **Citations.** PagedAttention (SOSP 2023), vLLM V1 blog, SGLang / RadixAttention (NeurIPS 2024),
   Orca (OSDI 2022), the two model cards, the GPU datasheets. Each a real link from `FACTS.md`.

---

## Part C — The slide deck arc

A Slidev deck in the shared "paper" aesthetic, reusing the book's hand-drawn figures from
`public/figures/`. Built with `--base /lecture-inference-engine/` for the decks hub. Section by
section:

- **§0 · Cover.** "Build a mini inference engine." One line: from tokenizer to a paged KV cache to
  continuous batching, then measured against vLLM.
- **§1 · Why serving is hard.** A trained model is a function; serving is a systems problem. The
  single-stream roofline: decode is memory-bound, one stream leaves the GPU idle. (Arithmetic from
  `FACTS.md` §4, labelled as such.)
- **§2 · The tokenizer and the forward pass.** Text to tokens, the decoder block (GQA, RoPE,
  RMSNorm, SwiGLU), and where the KV cache comes from. Qwen3-0.6B as the running example.
- **§3 · The KV cache, and why it is the bottleneck.** Contiguous KV wastes 60–80% of memory
  (cited). The idea of paging: fixed-size blocks, a free list, a per-sequence block table.
- **§4 · PagedAttention.** Attention that reads KV block by block. Memory waste falls under 4%
  (cited, PagedAttention / SOSP 2023). Bigger batches fit, so throughput rises.
- **§5 · Scheduling and continuous batching.** Static batching stalls on the slowest sequence.
  Iteration-level scheduling admits a new request the moment a slot frees (Orca, OSDI 2022, cited).
  Prefill/decode mixing and the token budget.
- **§6 · Streaming.** Incremental detokenization, SSE, and the OpenAI-compatible surface so one
  client drives both engines.
- **§7 · The benchmark.** What we measure (throughput, p50/p95 TTFT, ITL, goodput) and how the
  harness drives our engine and vLLM identically. The results slide is a template with
  `measure with the harness` placeholders, not invented numbers.
- **§8 · What the gap teaches.** Published expectations (vLLM's 24x over HF, 1.7x V1 over V0, cited)
  versus what a from-scratch engine reaches. How much of the win is PagedAttention plus scheduling
  rather than the model. The one honest sentence.
- **§9 · Where this goes next.** CUDA graphs, fused and Triton kernels, chunked prefill, prefix
  caching (RadixAttention, SGLang, cited), speculative decoding. What to read.

---

## Part D — The companion book chapter list (titles only)

A book-forge book in the two-surface reader (dark terminal shell + warm-white article pages).
Sections fan out to chapters:

**Part I — The problem**
1. What a serving engine actually does
2. The memory wall: why one token reads the whole model
3. A tour of the stack we are about to rebuild

**Part II — From text to logits**
4. The tokenizer and the chat template
5. One decoder block, by hand
6. Where the KV cache comes from

**Part III — The paged KV cache**
7. Why a contiguous KV cache wastes most of your memory
8. Blocks, free lists, and the block table
9. PagedAttention: reading the cache block by block
10. Forking and sharing blocks

**Part IV — The scheduler**
11. Static batching and the slowest-sequence stall
12. Iteration-level scheduling
13. Continuous batching, admission, and preemption
14. Prefill, decode, and the token budget

**Part V — Serving it**
15. The step loop, end to end
16. Sampling: greedy, temperature, top-k, top-p
17. Streaming tokens and incremental detokenization
18. An OpenAI-compatible server

**Part VI — The head-to-head**
19. What to measure: throughput, TTFT, ITL, goodput
20. Building the benchmark harness
21. Running against vLLM on one GPU
22. Reading the curves honestly: how much is the model, how much is the engine

**Part VII — Beyond the mini engine**
23. CUDA graphs and fused kernels
24. Prefix caching and RadixAttention
25. Speculative decoding, and what to read next
