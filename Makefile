# nanoserve — the key commands, in one place.
# Later sessions add more targets (serve, bench, figures, ...).

.PHONY: lint test test-mps test-parity test-golden test-server readme readme-check secrets check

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
