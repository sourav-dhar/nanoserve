# FACTS.md — Mini Inference Engine

The single source of truth for this capstone. The repo, the website, the slide deck, and
the companion book all draw their numbers and names from this file and must not contradict it.

---

## The honesty rule (read first, obey everywhere)

Every writer, figure, and code agent working on this project obeys the following.

1. **No fabricated benchmarks.** We cannot run a GPU or production serving stack inside this
   authoring environment, so we never invent a throughput, latency, or memory number and present
   it as measured. Every number in any surface is one of two kinds:
   - **(a) a real published figure**, quoted with its source URL and the hardware and model it was
     measured on; or
   - **(b) a "you will measure this"** value, shown as a blank or a placeholder next to the exact
     command that produces it on the reader's own hardware.
2. **A results table may mix both**, as long as each row is labelled. Published reference rows are
   cited. Rows the student fills in are marked `measure with the harness` and never carry a
   pre-filled guess.
3. **Derived arithmetic is allowed when the inputs are pinned.** A roofline computed from the GPU
   specs below is arithmetic, not a benchmark. We show the formula and label the result
   "arithmetic from pinned specs, not a measurement" so no reader mistakes it for a run.
4. **When a precise number is not here, describe the trend in words.** "Decode throughput rises with
   batch size until the KV cache fills, then plateaus" is honest. A specific tok/s figure with no run
   behind it is not.
5. A sharp, paying student will check every claim. Correct beats impressive.

The headline framing for the whole project follows this rule literally:

> Our engine reached **X%** of vLLM's throughput at equal p95 TTFT on the same GPU and model,
> where **X is a number the student measures**, not one we ship. The point of the capstone is to
> see how much of vLLM's win comes from PagedAttention and continuous scheduling rather than from
> the model itself.

---

## 1. The served models (small, open, current)

We serve one of two small open models. Both are dense (no mixture-of-experts), so the engine stays
simple and the KV-cache math is clean.

### Qwen3-0.6B
- Total parameters: **0.6B** (0.44B non-embedding).
- Layers: **28** decoder blocks.
- Attention: grouped-query attention with **16 query heads and 8 key/value heads**.
- Context length: **32,768** tokens.
- Nonlinearity / norms: SwiGLU MLP, RMSNorm, QK-Norm, RoPE.
- Weights: safetensors, **BF16**. Type: causal language model. License: **Apache 2.0**.
- Source: [Qwen/Qwen3-0.6B model card, Hugging Face](https://huggingface.co/Qwen/Qwen3-0.6B).

### Gemma 3 1B (text-only)
- Total parameters: **1B**, trained on ~2T tokens.
- Layers: **26**. Embedding / model dimension: **1,152**. MLP hidden dimension: **6,912**.
  Head dimension: **256**.
- Tokenizer: SentencePiece, **262K** vocabulary. Text-only variant (the larger Gemma 3 sizes are
  multimodal; the 1B is not).
- Context length: **32K** for the 1B variant (raised from Gemma 2's 8K).
- Sources: [Welcome Gemma 3 (Hugging Face blog)](https://huggingface.co/blog/gemma3);
  [Gemma 3 on mobile and web with Google AI Edge (Google Developers Blog)](https://developers.googleblog.com/gemma-3-on-mobile-and-web-with-google-ai-edge/).

We default to **Qwen3-0.6B** for the head-to-head because it is the smaller of the two, which makes
the "how little of the win is the model" argument sharper. Gemma 3 1B is the second target so the
engine is shown to be model-agnostic.

---

## 2. The reference systems and their published numbers

These are the systems we compare against and the mechanisms we reimplement. Each number below is
published; each is quoted with the hardware and model it was measured on. We do not reuse these as
our own results. They are context, and they set expectations for what the student's own run should
look like.

### vLLM + PagedAttention (Kwon et al., SOSP 2023)
- Reported **up to 24x higher throughput than Hugging Face Transformers**, and up to **3.5x higher
  than Hugging Face Text Generation Inference (TGI)**, with no model architecture change.
- Measured on **LLaMA-7B on an NVIDIA A10G** and **LLaMA-13B on an NVIDIA A100 40GB**.
- KV-cache memory waste: **under 4%** with PagedAttention, versus **60–80%** wasted in the prior
  systems it compared against.
- Paper title: *Efficient Memory Management for Large Language Model Serving with PagedAttention.*
- Sources: [vLLM launch blog (2023-06-20)](https://vllm.ai/blog/2023-06-20-vllm);
  [PagedAttention paper, SOSP 2023 (arXiv:2309.06180)](https://arxiv.org/abs/2309.06180).

### vLLM V1 engine (2025)
- The V1 core reports **up to 1.7x higher throughput than V0** for text models, measured on
  **Llama 3.1 8B and Llama 3.3 70B on NVIDIA H100**, using the ShareGPT dataset.
- V1's prefix caching is near-free: **less than 1% throughput decrease even at a 0% cache-hit rate**.
- V1 became the default engine in the vLLM 0.8.x series (2025). Check the installed version with
  `pip show vllm`; treat whatever is installed at run time as the reference build and record it.
- Source: [vLLM V1 alpha release blog (2025-01-27)](https://vllm.ai/blog/2025-01-27-v1-alpha-release).

### SGLang + RadixAttention (Zheng et al., NeurIPS 2024)
- Reported **up to 5x higher throughput** on workloads with shared prefixes, by reusing KV cache
  across requests through an LRU radix tree.
- Sources: [Fast and Expressive LLM Inference with RadixAttention and SGLang (LMSYS blog, 2024-01-17)](https://www.lmsys.org/blog/2024-01-17-sglang/);
  [SGLang paper (arXiv:2312.07104)](https://arxiv.org/abs/2312.07104).

### Orca — continuous batching (Yu et al., OSDI 2022)
- Introduced **iteration-level scheduling** and **selective batching**: schedule at the granularity
  of one decode step, and admit a new request as soon as a slot frees, rather than waiting for a
  whole batch to finish.
- Reported **36.9x throughput at the same latency** versus NVIDIA FasterTransformer, on GPT-3 175B.
- Source: [Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu).

---

## 3. Hardware (for the roofline and the honest "run it here" table)

We pin specs for three GPUs a student is likely to rent or own. All figures are from the vendor
datasheets. Tensor-core FLOPS are the **dense** figures; the "with sparsity" numbers (roughly 2x)
apply only to structured-sparse workloads, which LLM decode is not, so we use dense throughout.

| GPU | BF16 dense (TFLOPS) | Memory | Bandwidth | TDP |
|---|---|---|---|---|
| NVIDIA A100 40GB SXM | 312 | 40 GB HBM2 | 1,555 GB/s | 400 W |
| NVIDIA H100 80GB SXM | ~989 (1,979 w/ sparsity) | 80 GB HBM3 | 3.35 TB/s | 700 W |
| NVIDIA RTX 4090 | ~83 FP16 (non-tensor) | 24 GB GDDR6X | 1,008 GB/s | 450 W |

- A100 source: [NVIDIA A100 Tensor Core GPU datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf).
- H100 source: [NVIDIA H100 Tensor Core GPU datasheet](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet).
- RTX 4090 source: [NVIDIA GeForce RTX 4090 specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/).

If the student runs on a different GPU (L4, L40S, A10G, or a consumer card), they record its
datasheet bandwidth and BF16 FLOPS in `scripts/env_report.py` output and use those instead. No spec
in a surface is ever guessed.

---

## 4. The roofline (arithmetic from pinned specs, not a measurement)

Single-stream decode is **memory-bandwidth bound**: every generated token reads all model weights
(and the growing KV cache) out of HBM once. So a floor on per-token latency, and a ceiling on
single-stream tokens/second, follows directly from the numbers above.

For Qwen3-0.6B in BF16, the weights are about `0.6e9 params x 2 bytes ≈ 1.2 GB`.

- On an **A100** (1,555 GB/s), the weight-read floor per token is `1.2 GB / 1,555 GB/s ≈ 0.77 ms`,
  so single-stream decode cannot exceed roughly **~1.3k tok/s** from weight traffic alone (ignoring
  KV reads, kernel launch, and sampling overhead).
- On an **H100** (3.35 TB/s), the same floor is about `0.36 ms`, a ceiling near **~2.8k tok/s**.

These two numbers are **arithmetic from the pinned bandwidths, not benchmarks.** The lesson is the
one the capstone is built to show: a single stream leaves the GPU's compute almost idle, and the
only way to use the hardware is to **batch many sequences so one weight-read serves many tokens**.
That is what continuous batching plus a paged KV cache buys, and it is exactly what the student's
harness measures against vLLM.

The reader recomputes this for their own model and GPU with `scripts/env_report.py` and the formula
`per_token_floor_ms = weight_bytes / bandwidth_bytes_per_s * 1000`.

---

## 5. The metrics we report (all measured by the harness, never pre-filled)

Standard serving metrics, defined once so every surface uses the same words:

- **Throughput** — output tokens per second across all concurrent requests, at a fixed request rate.
- **TTFT** (time to first token) — arrival to first streamed token; dominated by prefill and queueing.
  We report **p50 and p95**.
- **ITL** (inter-token latency) — the gap between successive output tokens during decode.
- **Goodput** — throughput counting only requests that met a TTFT / ITL service-level objective.
- **KV utilisation** — fraction of allocated KV blocks actually holding live tokens (the number
  PagedAttention drives toward 100%).

Every one of these is produced by `bench/` on the reader's hardware and written to JSON by
`bench/report.py`. The website results table and the book results chapter render from that JSON.
Until a run exists, those rows read `measure with the harness` next to their reproduce command.

---

## 6. Tools and versions (record the exact build at run time)

- **Python** 3.11+, **PyTorch** 2.x, **CUDA** 12.x, on Linux + NVIDIA.
- **Reference engine:** vLLM (V1 default engine, 0.8.x line and later, 2025). Pin and print the exact
  installed version in every benchmark log.
- **Model loading:** Hugging Face `transformers` + `safetensors` for weights and the fast tokenizer
  and chat template. **Optional:** Triton for a hand-written paged-attention kernel; FlashAttention
  as a faster attention path when available.
- **Server:** FastAPI + `uvicorn`, OpenAI-compatible `/v1/completions` and `/v1/chat/completions`
  with SSE token streaming, so the harness can drive our engine and vLLM through the same client.
- Every benchmark run records GPU name, driver, CUDA, torch, and vLLM versions via
  `scripts/env_report.py`, and stamps them into the results JSON. A result without its environment
  stamp is not reported.
