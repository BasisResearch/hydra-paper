lint:
	uv run mypy hydra/ tests/
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix-only .
	uv run ruff format .

test: FORCE
	./scripts/test_modules.sh

test_fast: FORCE
	./scripts/test_modules.sh -m "not llama and not gemma2 and not qwen2 and not qwen3 and not slow"

test_notebooks: FORCE
	./scripts/test_notebooks.sh

test_experiments_smoke: FORCE
	./scripts/test_experiment_smoke.sh

coverage: FORCE
	xdg-open tests/coverage/index.html

install-hooks:
	git config core.hooksPath .githooks

FORCE:

.PHONY: lint format test test_fast test_notebooks test_experiments_smoke coverage install-hooks
