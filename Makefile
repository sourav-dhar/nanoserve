# nanoserve — the key commands, in one place.
# Later sessions add more targets (serve, bench, figures, ...).

.PHONY: lint test test-mps readme readme-check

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
