#!/bin/bash
set -euo pipefail

uv run python -m pytest -s -m "not llama and not qwen3" --cov --cov-report=term-missing "$@"

TOTAL=$(uv run python -m coverage report | tail -1 | awk '{print $NF}')

echo
echo "================================ Coverage ================================"
echo "Overall coverage: ${TOTAL}"
echo "For an HTML report: uv run coverage html && open tests/coverage/index.html"
echo "=========================================================================="
