#!/bin/bash
set -euxo pipefail

# Run every notebook under docs/source and fail if any cell errors.
# --nbval-lax executes cells and checks they run without raising (output is
# not compared). addopts is cleared so the module-test defaults
# (--doctest-modules, testpaths) don't apply here.
NOTEBOOKS="docs/source"

# Notebooks under docs/source pin metadata.kernelspec.name to "hydra". nbval
# resolves that name against the kernels registered on the machine running
# the tests, so it must exist here too (CI has nothing registered by
# default).
uv run python -m ipykernel install --sys-prefix --name hydra --display-name "Python (hydra)"

CI=1 uv run pytest -o addopts="" --nbval-lax --dist loadscope -n auto "$NOTEBOOKS"
