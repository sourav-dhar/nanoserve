# STYLE.md — figure grammar and writing voice for every agent on this project

Two things are pinned here: how figures are drawn, and how prose reads. Every writer,
figure, and code agent obeys both, so the README, the website, the deck, and the book stay
one artifact. Numbers come from `FACTS.md`; the honesty rule there governs all of it.

## The writing voice (calm, plain, tic-free)

Modeled on Sebastian Raschka's *Build a Large Language Model (From Scratch)*.

- Complete, measured sentences. Reach for "however" where you were about to reach for a dash.
- Never announce your own honesty, simplicity, or clarity. State the thing; a claim is honest
  by being correct, not by being called honest.
- Plain words. Use the shorter word that carries the meaning. The only hard words allowed are
  the technical ones (prefill, KV cache, TTFT, paging).
- Signpost structure, not feeling: "As the figure shows", "The following code", "Note that".
- First person, collaborative: "we compute", "let us", "we can".
- Concrete over grand. A real number with its source beats any adjective.
- State, do not hype. Show it working and let the reader conclude.

## The figure convention: `[[fig: … || …]]`

Figures are authored inline in `docs/*.md`, one per line, never in a separate manifest:

```
[[fig: <detailed hand-drawn scene, naming every box, arrow, and label and its color> || <one-line caption>]]
```

The part before `||` is the drawing prompt; the part after is the caption. The scene must be
self-contained. It **must start at the beginning of a line** — a mid-paragraph `[[fig:` breaks
figure numbering. `gen_figures.py` scans `docs/*.md`, names each figure `<file-stem>-<n>.png`,
and renders it to `docs/figures/` with Gemini. The renderer is idempotent (skips good files),
threaded, and reads its key from `GEMINI_API_KEY` in the environment. Never hardcode the key.

## The semantic color grammar (colors carry meaning)

- **black** — structure: titles, main boxes, labels.
- **blue** — mechanism and flow: how data and control move, the arrows between stages.
- **green** — numbers, sizes, throughput, and memory figures (`1.2 GB`, `16 tok/block`).
- **red** — the problem or the "before": wasted KV memory, the stalled batch, a warning.
- **purple** — literal code and shell (`step()`, `block_table`, `pip show vllm`).
- **orange** — the single "look here" emphasis per figure.
- **pale-green fill** — the "after" / good card (paged, batched). **pale-red fill** — the "before" / bad card (contiguous, static).

Two hard rules: never invent a number or constant that is not in the scene, and draw color as
ink, never write the color name as a label (a green `1.2 GB`, not the word "green").
