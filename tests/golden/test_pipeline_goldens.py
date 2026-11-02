"""Pin smoke-size pipeline runs to stored numbers, so a refactor that changes them fails.

Regenerate after an intended change with ``pytest tests/golden --update-goldens``
and review the JSON diff.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

from hydra.evaluation import NieWitnessConfig, NieWitnessExperiment
from tests.golden import _golden

# the reference scripts' ladder (experiments/rafal/nie_exp_gpt2_low, exp_nie_qwen)
REFERENCE_LADDER = (20, 10, 6, 3, 1)

# Sized for a CPU laptop with a few GB free: every stage that ranks or trains, with a
# single shuffle, short walks and no control task. world_batch bounds memory and
# leaves the numbers alone.
LEAN: dict[str, Any] = dict(
    other_tasks=(), random_orders=1, k_walk=(0, 2), faithfulness_proportions=(0.5, 1.0), world_batch=4
)

CASES: dict[str, dict[str, Any]] = {
    "gpt2_ioi_nie": dict(task="ioi"),
    "gpt2_ioi_and": dict(task="ioi", objective="nie_pie_bottleneck"),
    # the arms of experiments/rafal/exp_gpt2_meas_nie; a one-rung arm cannot take a measurement stage
    "gpt2_ioi_measured": dict(
        task="ioi",
        junta_measurement_min_draws=4,
        junta_arms=(
            ("free (ref, measured)", 0.0, REFERENCE_LADDER),
            ("free (wide, measured)", 0.0, (72, 32, 16, 4, 1)),
        ),
    ),
}


@pytest.fixture
def deterministic():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(threads)


@pytest.mark.gpt2
@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_pipeline_matches_golden(name, tmp_path, request, deterministic):
    config = NieWitnessConfig(junta_k_ladder=REFERENCE_LADDER, **CASES[name]).to_smoke()
    config = replace(config, root=tmp_path, device="cpu", **LEAN)
    actual = _golden.extract(NieWitnessExperiment(config).run())

    if request.config.getoption("--update-goldens"):
        _golden.save(name, actual)
        pytest.skip(f"golden {name} written")
    mismatches = _golden.compare(actual, _golden.load(name))
    if mismatches:
        _golden.save(name, actual, actual=True)
    assert not mismatches, "\n".join(mismatches[:40])
