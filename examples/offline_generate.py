"""Generate text offline, with no server: ``LLM.generate`` and ``LLM.chat``.

    uv run python examples/offline_generate.py --model ./models/Qwen__Qwen3-0.6B

``--model`` is a Hugging Face id or a local path. Temperature 0 (the default here) is greedy, so
a rerun on the same machine prints the same text. The chat call turns Qwen3's thinking off with
``chat_template_kwargs``; a model whose template has no such switch ignores it.
"""

from __future__ import annotations

import argparse
import sys

from nanoserve.config import SamplingParams
from nanoserve.engine import LLM

PROMPTS = [
    "The capital of France is",
    "Write a haiku about the sea:",
    "def fibonacci(n):",
]
CHAT = [{"role": "user", "content": "Say hello in five words."}]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="0 is greedy (default); 1 samples"
    )
    args = parser.parse_args(argv)

    llm = LLM(args.model)
    params = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)
    texts = llm.generate(PROMPTS, params)
    for prompt, text in zip(PROMPTS, texts):
        print(f"prompt: {prompt}\noutput: {text}\n")
    (reply,) = llm.chat([CHAT], params, chat_template_kwargs={"enable_thinking": False})
    print(f"chat: {CHAT[-1]['content']}\noutput: {reply}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
