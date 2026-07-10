#!/bin/bash
set -euxo pipefail

# Run every notebook under docs/source and fail if any cell errors.
# --nbval-lax executes cells and checks they run without raising (output is
# not compared). addopts is cleared so the module-test defaults
# (--doctest-modules, testpaths) don't apply here.
NOTEBOOKS="docs/source"

CI=1 uv run pytest -o addopts="" --nbval-lax --dist loadscope -n auto "$NOTEBOOKS"
