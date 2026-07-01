lint:
	uv run mypy hydra/ tests/
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix-only .
	uv run ruff format .

test:
	uv run pytest || [ $$? -eq 5 ]

.PHONY: lint format test
