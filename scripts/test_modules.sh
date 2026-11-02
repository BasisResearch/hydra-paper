#!/bin/bash
set -euo pipefail

uv run python -m pytest -s -m "not llama and not gemma2 and not qwen2 and not qwen3" --ignore=tests/golden --cov --cov-report=term-missing --cov-report=html "$@"

TOTAL=$(uv run python -m coverage report | tail -1 | awk '{print $NF}')
HTML="file://$(realpath tests/coverage/index.html)"

echo
echo "================================ Coverage ================================"
echo "Overall coverage: ${TOTAL}"
echo "HTML report:      ${HTML}"
echo "=========================================================================="
