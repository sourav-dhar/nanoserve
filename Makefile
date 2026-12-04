# nanoserve — the key commands, in one place.
# Later sessions add more targets (serve, bench, figures, ...).

.PHONY: lint test test-mps test-parity readme readme-check secrets check

lint:
	uv run ruff check . && uv run ruff format --check .

test:
	uv run pytest -m "not mps and not cuda and not parity"

test-mps:
	uv run pytest -m "mps and not parity"

# Needs the real Qwen3-0.6B weights: uv run python scripts/download_model.py --model Qwen/Qwen3-0.6B
test-parity:
	uv run pytest -m "parity and not cuda" -rs tests/test_parity.py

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
