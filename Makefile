# nanoserve — the key commands, in one place.
# Later sessions add more targets (serve, bench, figures, ...).

.PHONY: lint test test-mps test-parity test-golden test-server smoke smoke-tiny demo readme readme-check secrets check

lint:
	uv run ruff check . && uv run ruff format --check .

test:
	uv run pytest -m "not mps and not cuda and not parity"

test-mps:
	uv run pytest -m "mps and not parity"

# Needs the real weights of both models in ./models/: Qwen/Qwen3-0.6B and google/gemma-3-1b-it.
#   uv run python scripts/download_model.py --model Qwen/Qwen3-0.6B
# Gemma is gated: accept its license on huggingface.co and put HF_TOKEN in .env, then
#   uv run --env-file .env python scripts/download_model.py --model google/gemma-3-1b-it
test-parity:
	uv run pytest -m "parity and not cuda" -rs tests/test_parity.py

# Golden greedy ids of both real models on CPU and MPS (tests/golden/*.json). Needs the same
# weights as test-parity. Regenerate only on purpose, one pair at a time:
#   uv run python scripts/record_golden.py --model Qwen/Qwen3-0.6B --device cpu
test-golden:
	uv run pytest -m "parity and not cuda" -rs tests/test_golden.py

# The server over the real Qwen3-0.6B on MPS (text equals the engine's, enable_thinking,
# concurrent streams). Needs the Qwen weights as test-parity does (not Gemma) and the golden file
# of Qwen3 on MPS:
#   uv run python scripts/download_model.py --model Qwen/Qwen3-0.6B
test-server:
	uv run pytest -m "parity and not cuda" -rs tests/test_server_real.py

# End-to-end smoke: model, offline generation, a server, and curl checks of every endpoint.
# `uv run bash` puts the project's Python on PATH for the script. smoke uses MODEL_ID (default
# Qwen/Qwen3-0.6B; a local directory such as ./models/Qwen__Qwen3-0.6B skips the download);
# smoke-tiny writes a tiny random checkpoint and serves it on CPU, with no network or weights.
smoke:
	uv run bash scripts/smoke.sh

smoke-tiny:
	SMOKE_TINY=1 uv run bash scripts/smoke.sh

# Records docs/media/stream.gif from docs/media/tapes/stream.tape: starts the server on port 8765
# with the real Qwen3-0.6B on MPS, streams one chat reply through examples/stream_client.py, and
# stops the server. Needs vhs, ffmpeg and ttyd (brew install vhs) and the local weights in
# ./models/Qwen__Qwen3-0.6B; it runs the real model on MPS, so it takes about a minute.
demo:
	vhs docs/media/tapes/stream.tape

readme:
	uv run python scripts/readme_sync.py

readme-check:
	uv run python scripts/readme_sync.py --check

# Scan the full git history and the staged changes for secrets (needs the gitleaks binary).
secrets:
	gitleaks git --redact -v
	gitleaks git --staged --redact -v

# The local gate before opening a PR.
check: lint test readme-check
