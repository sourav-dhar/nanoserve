# nanoserve — the key commands, in one place.
# Later sessions add more targets (serve, bench, figures, ...).

.PHONY: lint test test-mps readme readme-check secrets check

lint:
	uv run ruff check . && uv run ruff format --check .

test:
	uv run pytest -m "not mps and not cuda and not parity"

test-mps:
	uv run pytest -m "mps and not parity"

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
