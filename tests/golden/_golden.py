"""Extract, store and compare the numbers a pipeline run is pinned to."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from hydra.evaluation import NieWitnessResult

GOLDEN_DIR = Path(__file__).parent / "data"
ACTUAL_DIR = Path(__file__).parent / "actual"
TOP = 10
# rankings may swap near-tied candidates across platforms; top-TOP sets must share this many
MIN_TOP_OVERLAP = 8
# Linux and Windows differ by up to 1.7e-5 absolute (2026-11-02); real changes move far more
RTOL = 1e-3
ATOL = 1e-4


def _floats(values: Any) -> list[float]:
    return [float(v) for v in values]


def extract(result: NieWitnessResult) -> dict[str, Any]:
    """The pinned numbers of one run, as plain JSON types."""
    baseline = result.baseline_test
    return {
        "baseline_test": {
            "margin": baseline.margin,
            "top1": baseline.top1,
            "correct_over_incorrect": baseline.correct_over_incorrect,
            "n_prompts": baseline.n_prompts,
        },
        "rankings": {
            label: {
                "top": ranking.ordering[:TOP],
                "scores": None if ranking.scores is None else _floats(ranking.scores.flatten()[:TOP]),
            }
            for label, ranking in sorted(result.rankings.items())
        },
        "curves": {label: _floats(curve.margin_removed) for label, curve in sorted(result.curves.items())},
        "control_curves": {
            task: {label: _floats(curve.margin_removed) for label, curve in sorted(curves.items())}
            for task, curves in sorted(result.control_curves.items())
        },
        "faithfulness": {label: _floats(curve.f) for label, curve in sorted(result.faithfulness.items())},
        "junta": {
            f"{arm}/{seed}": {
                "k": [int(k) for k in trace.k],
                "loss": _floats(trace.loss),
                "objective_mean": _floats(trace.objective_mean),
            }
            for (arm, seed), trace in sorted(result.junta_traces.items())
        },
    }


def load(name: str) -> dict[str, Any]:
    return json.loads((GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8"))


def save(name: str, golden: dict[str, Any], *, actual: bool = False) -> None:
    """Write a golden, or with ``actual`` the numbers of a failing run next to it, for review."""
    folder = ACTUAL_DIR if actual else GOLDEN_DIR
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.json").write_text(
        json.dumps(golden, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def compare(actual: Any, expected: Any, path: str = "") -> list[str]:
    """Every mismatch between two extracted runs, as readable lines."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            got = sorted(actual) if isinstance(actual, dict) else type(actual).__name__
            return [f"{path}: keys {got} != {sorted(expected)}"]
        if set(expected) == {"top", "scores"}:
            return _compare_ranking(actual, expected, path)
        return [line for key in expected for line in compare(actual[key], expected[key], f"{path}/{key}")]
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return [f"{path}: length {len(actual) if isinstance(actual, list) else '-'} != {len(expected)}"]
        return [line for i, (a, e) in enumerate(zip(actual, expected)) for line in compare(a, e, f"{path}[{i}]")]
    if isinstance(expected, float) or isinstance(actual, float):
        if actual is None or expected is None:
            return [] if actual is expected else [f"{path}: {actual} != {expected}"]
        if math.isnan(expected) and math.isnan(actual):
            return []
        return [] if math.isclose(actual, expected, rel_tol=RTOL, abs_tol=ATOL) else [f"{path}: {actual} != {expected}"]
    return [] if actual == expected else [f"{path}: {actual!r} != {expected!r}"]


def _compare_ranking(actual: dict[str, Any], expected: dict[str, Any], path: str) -> list[str]:
    overlap = len(set(actual["top"]) & set(expected["top"]))
    lines = [] if overlap >= MIN_TOP_OVERLAP else [f"{path}/top: overlap {overlap} < {MIN_TOP_OVERLAP}"]
    if overlap == len(expected["top"]) and actual["top"] == expected["top"]:
        lines += compare(actual["scores"], expected["scores"], f"{path}/scores")
    return lines
