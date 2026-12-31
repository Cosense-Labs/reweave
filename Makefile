.PHONY: lint format fix

lint:
	uv run --no-sync ruff check reweave

format:
	uv run --no-sync ruff format reweave

fix:
	uv run --no-sync ruff check --fix reweave && uv run --no-sync ruff format reweave