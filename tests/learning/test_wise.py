"""hydra.learning.wise: score_paired, junta_step and the junta_anneal ladders, run through a toy model."""

import pyro
import pytest
import torch

from hydra.estimands.mediation import natural_indirect_effect, nie_pie_bottleneck, nie_plus_pie, pure_indirect_effect
from hydra.learning.wise import PairSchedule, RungResult, junta_anneal, junta_anneal_adaptive, junta_step, score_paired
from hydra.samplers.pairing import IndependentPartner, PairedCandidateSampler, SharedNoisePartner
from tests.estimands.conftest import C_PROJ, HEADS, build_toy_pci


def _logit_diff(target_logits: torch.Tensor) -> torch.Tensor:
    return target_logits[..., 0] - target_logits[..., 1]


def _paired(pci, partner=None) -> PairedCandidateSampler:
    return PairedCandidateSampler(pci.cand_sampler, partner=partner)


def test_returns_one_score_per_candidate() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    paired = _paired(pci)
    included, excluded = score_paired(pci, paired, draws=4, candidates=HEADS, metric=_logit_diff)
    assert included.shape == (len(HEADS),)
    assert excluded.shape == (len(HEADS),)


def test_scores_carry_no_gradient_by_default() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    paired = _paired(pci)
    included, excluded = score_paired(pci, paired, draws=4, candidates=HEADS, metric=_logit_diff)
    assert not included.requires_grad
    assert not excluded.requires_grad


def test_gradient_reaches_cand_sampler_logits_from_included() -> None:
    """The gradient passes through a forward pass of pci, beyond the mask tensors alone."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    paired = _paired(pci)
    included, _ = score_paired(pci, paired, draws=6, candidates=HEADS, metric=_logit_diff, enable_grad=True)
    assert included.requires_grad
    included.sum().backward()
    assert pci.cand_sampler.logits.grad is not None
    assert bool((pci.cand_sampler.logits.grad != 0).any())
    pci.cand_sampler.logits.grad = None


def test_gradient_reaches_cand_sampler_logits_from_excluded() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    paired = _paired(pci)
    _, excluded = score_paired(pci, paired, draws=6, candidates=HEADS, metric=_logit_diff, enable_grad=True)
    assert excluded.requires_grad
    excluded.sum().backward()
    assert pci.cand_sampler.logits.grad is not None
    assert bool((pci.cand_sampler.logits.grad != 0).any())
    pci.cand_sampler.logits.grad = None


def test_gradient_reaches_logits_from_the_wise_contrast() -> None:
    """included - excluded is score(i) of eq. 9; both halves reach the logits in one backward pass."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    paired = _paired(pci)
    included, excluded = score_paired(pci, paired, draws=6, candidates=HEADS, metric=_logit_diff, enable_grad=True)
    contrast = (included - excluded).sum()
    contrast.backward()
    assert pci.cand_sampler.logits.grad is not None
    assert bool((pci.cand_sampler.logits.grad != 0).any())
    pci.cand_sampler.logits.grad = None


def test_shared_noise_partner_also_composes_end_to_end() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    paired = _paired(pci, SharedNoisePartner())
    included, excluded = score_paired(pci, paired, draws=4, candidates=HEADS, metric=_logit_diff)
    assert included.shape == (len(HEADS),)
    assert excluded.shape == (len(HEADS),)


def test_included_side_matches_a_hand_rolled_nie_at_the_realized_masks() -> None:
    """Checks that the flatten/reshape adapter assigns each world's score to the right candidate.

    The reference is natural_indirect_effect on a plain pci.sample(candidate_masks=...) call.
    """
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    paired = _paired(pci, IndependentPartner())
    with torch.no_grad():
        included_masks, _ = paired.sample(5, [HEADS[0]])
        flat = {site: mask.reshape(-1) for site, mask in included_masks.items()}
        result = pci.sample(n_worlds=5, candidate_masks=flat, base="factual")
        expected = natural_indirect_effect(result, pci.clean_targets, _logit_diff).values.mean(dim=-1).mean()

        # Patch sample() so score_paired sees the same realized masks.
        paired.sample = lambda draws, candidates: (included_masks, included_masks)  # type: ignore[method-assign]
        actual, _ = score_paired(pci, paired, draws=5, candidates=[HEADS[0]], metric=_logit_diff)
    torch.testing.assert_close(actual[0], expected)


# ---------------------------------------------------------------------------
# junta_step: one gradient step on pci.cand_sampler's unforced draw.
# PairedCandidateSampler's forced draw gives no training signal for the forced
# candidate: its NIE has zero derivative in that candidate's logit.
# ---------------------------------------------------------------------------


def test_junta_step_moves_the_logits() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    before = pci.cand_sampler.logits.detach().clone()
    pyro.set_rng_seed(0)
    junta_step(pci, opt, num_worlds=8, metric=_logit_diff)
    assert not torch.equal(pci.cand_sampler.logits.detach(), before)


def test_junta_step_returns_the_detached_mean_nie() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    mean_nie = junta_step(pci, opt, num_worlds=8, metric=_logit_diff)
    assert mean_nie.shape == ()
    assert not mean_nie.requires_grad


def test_junta_step_leaves_no_residual_gradient_between_steps() -> None:
    """A sentinel .grad must be overwritten by the step, so zero_grad() ran."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    sentinel = torch.full_like(pci.cand_sampler.logits, 1000.0)
    pci.cand_sampler.logits.grad = sentinel.clone()
    pyro.set_rng_seed(0)
    junta_step(pci, opt, num_worlds=8, metric=_logit_diff)
    assert pci.cand_sampler.logits.grad is not None
    assert not torch.allclose(pci.cand_sampler.logits.grad, sentinel, atol=1.0)


def test_junta_step_calls_require_reseed_false_to_progress() -> None:
    """Regression: without reseed=False, pci.seed resets pyro's RNG every call and each step draws the same worlds."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    junta_step(pci, opt, num_worlds=8, metric=_logit_diff)
    assert pci.cand_sampler.logits.grad is not None
    first_grad = pci.cand_sampler.logits.grad.clone()
    junta_step(pci, opt, num_worlds=8, metric=_logit_diff)
    assert pci.cand_sampler.logits.grad is not None
    second_grad = pci.cand_sampler.logits.grad.clone()
    assert not torch.equal(first_grad, second_grad)


# ---------------------------------------------------------------------------
# Ground-truth recovery.
# ---------------------------------------------------------------------------


def _four_heads() -> list[str]:
    return [f"{C_PROJ}:in:head{i}" for i in range(4)]


def _true_nie(pci, candidates: list[str]) -> torch.Tensor:
    """Each candidate's NIE with it patched alone, computed without score_paired or junta_step."""
    values = []
    for candidate in candidates:
        masks = {c: torch.ones(1) if c == candidate else torch.zeros(1) for c in candidates}
        result = pci.sample(n_worlds=1, candidate_masks=masks, base="factual")
        values.append(natural_indirect_effect(result, pci.clean_targets, _logit_diff).values.mean())
    return torch.stack(values)


def test_junta_step_training_recovers_the_top_candidate() -> None:
    """The largest true NIE (head1, a clear outlier) gets the largest trained logit.

    The other three true NIEs are within noise of each other, so their order is not checked.
    """
    candidates = _four_heads()
    pci = build_toy_pci(candidates=candidates, candidate_k=1, seed=0, witnesses=[])
    true_nie = _true_nie(pci, candidates)
    true_top = int(true_nie.argmax())

    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    for _ in range(150):
        junta_step(pci, opt, num_worlds=8, metric=_logit_diff)

    trained_top = int(pci.cand_sampler.logits.detach().argmax())
    assert trained_top == true_top, (
        f"trained logits {pci.cand_sampler.logits.detach().tolist()} "
        f"vs true NIE {true_nie.tolist()}: top candidate disagrees"
    )


def test_junta_step_top_candidate_recovery_is_robust_to_optimizer_seed() -> None:
    candidates = _four_heads()
    pci = build_toy_pci(candidates=candidates, candidate_k=1, seed=0, witnesses=[])
    true_top = int(_true_nie(pci, candidates).argmax())

    for opt_seed in (0, 1, 2):
        pci = build_toy_pci(candidates=candidates, candidate_k=1, seed=0, witnesses=[])
        opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
        pyro.set_rng_seed(opt_seed)
        for _ in range(150):
            junta_step(pci, opt, num_worlds=8, metric=_logit_diff)
        trained_top = int(pci.cand_sampler.logits.detach().argmax())
        assert trained_top == true_top, f"seed {opt_seed}: top candidate {trained_top} vs true {true_top}"


# ---------------------------------------------------------------------------
# junta_anneal: a cardinality ladder over junta_step, with a fixed step budget per rung.
# ---------------------------------------------------------------------------


def test_junta_anneal_rejects_an_empty_ladder() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    with pytest.raises(ValueError, match="k_ladder must be non-empty"):
        junta_anneal(pci, opt, k_ladder=(), steps_per_rung=1, num_worlds=4, metric=_logit_diff)


@pytest.mark.parametrize("k_ladder", [(0,), (3,), (1, 3)])
def test_junta_anneal_rejects_k_out_of_range(k_ladder) -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])  # pool size 2
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    with pytest.raises(ValueError, match="every k must satisfy"):
        junta_anneal(pci, opt, k_ladder=k_ladder, steps_per_rung=1, num_worlds=4, metric=_logit_diff)


def test_junta_anneal_rejects_non_positive_steps_per_rung() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    with pytest.raises(ValueError, match="steps_per_rung must be at least 1"):
        junta_anneal(pci, opt, k_ladder=(1,), steps_per_rung=0, num_worlds=4, metric=_logit_diff)


def test_junta_anneal_leaves_cand_sampler_k_at_the_last_rung() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=2, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    junta_anneal(pci, opt, k_ladder=(2, 1), steps_per_rung=2, num_worlds=4, metric=_logit_diff)
    assert pci.cand_sampler.k == 1


def test_junta_anneal_returns_one_result_per_rung_in_order() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=2, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    results = junta_anneal(pci, opt, k_ladder=(2, 1), steps_per_rung=2, num_worlds=4, metric=_logit_diff)
    assert [r.k for r in results] == [2, 1]
    assert all(isinstance(r, RungResult) for r in results)
    assert all(not r.mean_nie.requires_grad for r in results)


def _eight_heads() -> list[str]:
    return [f"transformer.blocks.{block}.attn.c_proj:in:head{head}" for block in range(2) for head in range(4)]


def test_junta_anneal_narrows_to_the_true_top_candidate() -> None:
    """Narrowing from k=4 to k=1 finds the true top candidate.

    Eight heads across both toy blocks; the top head's NIE is about 6x the runner-up's.
    """
    candidates = _eight_heads()
    pci = build_toy_pci(candidates=candidates, candidate_k=4, seed=0, witnesses=[])
    true_top = int(_true_nie(pci, candidates).argmax())

    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    junta_anneal(pci, opt, k_ladder=(4, 2, 1), steps_per_rung=80, num_worlds=8, metric=_logit_diff)

    assert pci.cand_sampler.k == 1
    trained_top = int(pci.cand_sampler.logits.detach().argmax())
    assert trained_top == true_top, (
        f"trained logits {pci.cand_sampler.logits.detach().tolist()} vs true top {candidates[true_top]!r}"
    )


def test_junta_anneal_narrowing_is_robust_to_optimizer_seed() -> None:
    candidates = _eight_heads()
    pci = build_toy_pci(candidates=candidates, candidate_k=4, seed=0, witnesses=[])
    true_top = int(_true_nie(pci, candidates).argmax())

    for opt_seed in (0, 1, 2):
        pci = build_toy_pci(candidates=candidates, candidate_k=4, seed=0, witnesses=[])
        opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
        pyro.set_rng_seed(opt_seed)
        junta_anneal(pci, opt, k_ladder=(4, 2, 1), steps_per_rung=80, num_worlds=8, metric=_logit_diff)
        trained_top = int(pci.cand_sampler.logits.detach().argmax())
        assert trained_top == true_top, (
            f"seed {opt_seed}: top {candidates[trained_top]!r} vs true {candidates[true_top]!r}"
        )


# ---------------------------------------------------------------------------
# Witness pinning during training. pci.sample() pins witnesses whenever
# pci.witness_sampler exists, and junta_step never overrides witness_masks=.
# ---------------------------------------------------------------------------


def _witnessed_true_nie(pci, candidates: list[str], draws: int = 400) -> torch.Tensor:
    """Each candidate's NIE patched alone, with witnesses drawn as in junta_step, averaged over ``draws``.

    Witness pinning is random, so this averages many worlds.
    """
    values = []
    pyro.set_rng_seed(0)
    for candidate in candidates:
        masks = {c: (torch.ones(draws) if c == candidate else torch.zeros(draws)) for c in candidates}
        result = pci.sample(n_worlds=draws, candidate_masks=masks, base="factual", reseed=False)
        values.append(natural_indirect_effect(result, pci.clean_targets, _logit_diff).values.mean())
    return torch.stack(values)


def test_junta_step_runs_with_witnesses_active() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0)  # default witnesses (witness_k=2, mode=drop)
    assert pci.witness_sampler is not None
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    mean_nie = junta_step(pci, opt, num_worlds=8, metric=_logit_diff)
    assert torch.isfinite(mean_nie)


def test_junta_step_gradient_reaches_logits_with_witnesses_active() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0)
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    before = pci.cand_sampler.logits.detach().clone()
    pyro.set_rng_seed(0)
    junta_step(pci, opt, num_worlds=8, metric=_logit_diff)
    assert not torch.equal(pci.cand_sampler.logits.detach(), before)


def test_witnesses_are_genuinely_pinned_during_a_training_call() -> None:
    """The pci.sample() call junta_step makes pins at least one witness."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0)
    pyro.set_rng_seed(0)
    result = pci.sample(n_worlds=8, base="factual", enable_grad=True, reseed=False)
    assert result.witness_indicators
    total_pinned = sum(v.sum().item() for v in result.witness_indicators.values())
    assert total_pinned > 0


def test_witnessed_and_unwitnessed_training_diverge() -> None:
    """Witnesses reach the gradient: one seed and budget with and without witnesses trains different logits."""
    candidates = HEADS
    pci_with = build_toy_pci(candidates=candidates, candidate_k=1, seed=0)
    pci_without = build_toy_pci(candidates=candidates, candidate_k=1, seed=0, witnesses=[])

    opt_with = torch.optim.Adam([pci_with.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    for _ in range(30):
        junta_step(pci_with, opt_with, num_worlds=8, metric=_logit_diff)

    opt_without = torch.optim.Adam([pci_without.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    for _ in range(30):
        junta_step(pci_without, opt_without, num_worlds=8, metric=_logit_diff)

    assert not torch.allclose(pci_with.cand_sampler.logits.detach(), pci_without.cand_sampler.logits.detach())


def test_junta_step_with_witnesses_recovers_the_witnessed_ground_truth() -> None:
    """At fixed k=1, training finds the top of the witnessed ground truth.

    Witness pinning changes the measured effect, so the unwitnessed ground truth is the wrong reference.
    """
    candidates = _eight_heads()
    pci = build_toy_pci(candidates=candidates, candidate_k=1, seed=0)
    true_top = int(_witnessed_true_nie(pci, candidates).argmax())

    for opt_seed in (0, 1, 2):
        pci = build_toy_pci(candidates=candidates, candidate_k=1, seed=0)
        opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
        pyro.set_rng_seed(opt_seed)
        for _ in range(150):
            junta_step(pci, opt, num_worlds=8, metric=_logit_diff)
        trained_top = int(pci.cand_sampler.logits.detach().argmax())
        assert trained_top == true_top, (
            f"seed {opt_seed}: top {candidates[trained_top]!r} vs true {candidates[true_top]!r}"
        )


def test_junta_anneal_runs_end_to_end_with_witnesses_active() -> None:
    """A mechanical check only; the ranking is not asserted.

    Higher-k rungs optimize joint-set effects, and on this scenario they converge
    to a different candidate than the isolated witnessed ground truth favors.
    """
    candidates = _eight_heads()
    pci = build_toy_pci(candidates=candidates, candidate_k=4, seed=0)
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    results = junta_anneal(pci, opt, k_ladder=(4, 2, 1), steps_per_rung=40, num_worlds=8, metric=_logit_diff)
    assert pci.cand_sampler.k == 1
    assert [r.k for r in results] == [4, 2, 1]
    assert all(torch.isfinite(r.mean_nie) for r in results)


# ---------------------------------------------------------------------------
# junta_anneal_adaptive: ends each rung by JuntaLearner's stage_should_end.
# ---------------------------------------------------------------------------


def test_junta_anneal_adaptive_rejects_an_empty_ladder() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    with pytest.raises(ValueError, match="k_ladder must be non-empty"):
        junta_anneal_adaptive(pci, opt, k_ladder=(), num_worlds=4, metric=_logit_diff)


@pytest.mark.parametrize("k_ladder", [(0,), (3,), (1, 3)])
def test_junta_anneal_adaptive_rejects_k_out_of_range(k_ladder) -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])  # pool size 2
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    with pytest.raises(ValueError, match="every k must satisfy"):
        junta_anneal_adaptive(pci, opt, k_ladder=k_ladder, num_worlds=4, metric=_logit_diff)


def test_junta_anneal_adaptive_rejects_non_positive_ceiling() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    with pytest.raises(ValueError, match="ceiling must be at least 1"):
        junta_anneal_adaptive(pci, opt, k_ladder=(1,), num_worlds=4, metric=_logit_diff, ceiling=0)


def test_junta_anneal_adaptive_leaves_cand_sampler_k_at_the_last_rung() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=2, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    junta_anneal_adaptive(pci, opt, k_ladder=(2, 1), num_worlds=4, metric=_logit_diff, ceiling=10)
    assert pci.cand_sampler.k == 1


def test_junta_anneal_adaptive_never_exceeds_the_ceiling() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=2, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    results = junta_anneal_adaptive(pci, opt, k_ladder=(2, 1), num_worlds=4, metric=_logit_diff, ceiling=5)
    assert all(r.steps_used is not None and r.steps_used <= 5 for r in results)


def test_junta_anneal_adaptive_records_steps_used_per_rung() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=2, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    results = junta_anneal_adaptive(pci, opt, k_ladder=(2, 1), num_worlds=4, metric=_logit_diff, ceiling=10)
    assert [r.k for r in results] == [2, 1]
    assert all(isinstance(r.steps_used, int) and r.steps_used >= 1 for r in results)


def test_junta_anneal_adaptive_stops_before_the_ceiling_when_settled() -> None:
    """With a ceiling of 80, at least one rung settles early; which rung is not asserted."""
    candidates = _eight_heads()
    pci = build_toy_pci(candidates=candidates, candidate_k=4, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    results = junta_anneal_adaptive(pci, opt, k_ladder=(4, 2, 1), num_worlds=8, metric=_logit_diff, ceiling=80)
    assert any(r.steps_used is not None and r.steps_used < 80 for r in results)


def test_junta_anneal_adaptive_narrows_to_the_true_top_candidate() -> None:
    candidates = _eight_heads()
    pci = build_toy_pci(candidates=candidates, candidate_k=4, seed=0, witnesses=[])
    true_top = int(_true_nie(pci, candidates).argmax())

    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    junta_anneal_adaptive(pci, opt, k_ladder=(4, 2, 1), num_worlds=8, metric=_logit_diff, ceiling=80)

    assert pci.cand_sampler.k == 1
    trained_top = int(pci.cand_sampler.logits.detach().argmax())
    assert trained_top == true_top, (
        f"trained logits {pci.cand_sampler.logits.detach().tolist()} vs true top {candidates[true_top]!r}"
    )


def test_junta_anneal_adaptive_narrowing_is_robust_to_optimizer_seed() -> None:
    candidates = _eight_heads()
    pci = build_toy_pci(candidates=candidates, candidate_k=4, seed=0, witnesses=[])
    true_top = int(_true_nie(pci, candidates).argmax())

    for opt_seed in (0, 1, 2):
        pci = build_toy_pci(candidates=candidates, candidate_k=4, seed=0, witnesses=[])
        opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
        pyro.set_rng_seed(opt_seed)
        junta_anneal_adaptive(pci, opt, k_ladder=(4, 2, 1), num_worlds=8, metric=_logit_diff, ceiling=80)
        trained_top = int(pci.cand_sampler.logits.detach().argmax())
        assert trained_top == true_top, (
            f"seed {opt_seed}: top {candidates[trained_top]!r} vs true {candidates[true_top]!r}"
        )


# ---------------------------------------------------------------------------
# batch_size bounds the prompt-pair axis. pci.sample refuses world_batch_size
# under enable_grad=True, so this is a training step's only memory bound.
# ---------------------------------------------------------------------------


def test_junta_step_runs_with_a_bounded_batch_size() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[], n_pairs=6)
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    before = pci.cand_sampler.logits.detach().clone()
    pyro.set_rng_seed(0)
    junta_step(pci, opt, num_worlds=4, metric=_logit_diff, batch_size=2)
    assert not torch.equal(pci.cand_sampler.logits.detach(), before)


def test_junta_anneal_forwards_batch_size_to_every_step() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=2, seed=0, witnesses=[], n_pairs=6)
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    results = junta_anneal(pci, opt, k_ladder=(2, 1), steps_per_rung=2, num_worlds=4, metric=_logit_diff, batch_size=2)
    assert [r.k for r in results] == [2, 1]


def test_junta_anneal_adaptive_forwards_batch_size_to_every_step() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=2, seed=0, witnesses=[], n_pairs=6)
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    results = junta_anneal_adaptive(
        pci, opt, k_ladder=(2, 1), num_worlds=4, metric=_logit_diff, ceiling=5, batch_size=2
    )
    assert [r.k for r in results] == [2, 1]


def test_score_paired_runs_with_bounded_world_batch_and_batch_size() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[], n_pairs=6)
    paired = PairedCandidateSampler(pci.cand_sampler)
    included, excluded = score_paired(
        pci, paired, draws=6, candidates=HEADS, metric=_logit_diff, world_batch_size=4, batch_size=2
    )
    assert included.shape == (len(HEADS),)
    assert excluded.shape == (len(HEADS),)


def test_score_paired_scores_included_and_excluded_on_the_same_prompt_sweep() -> None:
    """estimand.tex eq. 102: both halves of one comparison read the same prompt draw.

    score_paired calls pci.sample once per half; without a shared
    pair_permutation each call would sweep the pool in its own order.
    """
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[], n_pairs=6)
    paired = PairedCandidateSampler(pci.cand_sampler)
    seen_permutations: list[list[int] | None] = []
    real_sample = pci.sample

    def _spy(*args, **kwargs):
        seen_permutations.append(kwargs.get("pair_permutation"))
        return real_sample(*args, **kwargs)

    pci.sample = _spy  # type: ignore[method-assign]
    score_paired(pci, paired, draws=6, candidates=HEADS, metric=_logit_diff, world_batch_size=4, batch_size=2)
    assert len(seen_permutations) == 2, "expected exactly one sample() call per half"
    assert seen_permutations[0] is not None
    assert seen_permutations[0] == seen_permutations[1]


def test_score_paired_honors_a_caller_supplied_pair_permutation() -> None:
    """Callers scoring disjoint candidate slices (mc_ranking's candidate_chunk loop) pass one permutation to all."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[], n_pairs=6)
    paired = PairedCandidateSampler(pci.cand_sampler)
    given = list(reversed(range(6)))
    seen_permutations: list[list[int] | None] = []
    real_sample = pci.sample

    def _spy(*args, **kwargs):
        seen_permutations.append(kwargs.get("pair_permutation"))
        return real_sample(*args, **kwargs)

    pci.sample = _spy  # type: ignore[method-assign]
    score_paired(
        pci,
        paired,
        draws=6,
        candidates=HEADS,
        metric=_logit_diff,
        world_batch_size=4,
        batch_size=2,
        pair_permutation=given,
    )
    assert seen_permutations == [given, given]


def test_shared_pair_permutation_puts_disjoint_candidate_slices_on_the_same_prompts() -> None:
    """Row r of one call and row r of the next get the same prompt slice, draw for draw.

    This holds because both calls lay worlds out draw-major over the same number of rows.
    """
    other_heads = [f"{C_PROJ}:in:head2", f"{C_PROJ}:in:head3"]
    pci = build_toy_pci(candidates=HEADS + other_heads, candidate_k=1, seed=0, witnesses=[], n_pairs=6)
    paired = PairedCandidateSampler(pci.cand_sampler)
    draws, world_batch_size, batch_size = 6, 4, 2
    permutation = torch.randperm(6).tolist()
    real_sample = pci.sample
    seen: list[torch.Tensor] = []

    def _spy(*args, **kwargs):
        result = real_sample(*args, **kwargs)
        seen.append(torch.as_tensor(result.pair_indices))
        return result

    pci.sample = _spy  # type: ignore[method-assign]
    for piece in (HEADS, other_heads):
        score_paired(
            pci,
            paired,
            draws=draws,
            candidates=piece,
            metric=_logit_diff,
            world_batch_size=world_batch_size,
            batch_size=batch_size,
            pair_permutation=permutation,
        )
    assert len(seen) == 4  # two halves per call
    first_call, second_call = seen[0], seen[2]
    torch.testing.assert_close(first_call, seen[1])  # the two halves of one call, as before
    torch.testing.assert_close(first_call, second_call)


def test_score_paired_does_not_pass_a_permutation_when_sweeping_is_inactive() -> None:
    """Without both world_batch_size and batch_size pci.sample does not sweep and rejects a pair_permutation."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    paired = _paired(pci)
    seen_permutations: list[list[int] | None] = []
    real_sample = pci.sample

    def _spy(*args, **kwargs):
        seen_permutations.append(kwargs.get("pair_permutation"))
        return real_sample(*args, **kwargs)

    pci.sample = _spy  # type: ignore[method-assign]
    score_paired(pci, paired, draws=4, candidates=HEADS, metric=_logit_diff)
    assert seen_permutations == [None, None]


def test_score_paired_force_excludes_each_rows_own_candidate_from_its_witnesses() -> None:
    """estimand.tex eq. 111-112: the excluded half conditions on i not in C u T.

    WitnessSampler's self_active rule excludes only candidates a world drew
    active, which in the excluded half is never row r's own. So force_exclude
    must name row r's candidate for each of its worlds, in draw-major layout.
    """
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, n_pairs=6)
    paired = PairedCandidateSampler(pci.cand_sampler)
    rows, draws = len(HEADS), 3
    seen_force_excludes: list[dict[str, torch.Tensor] | None] = []
    real_sample = pci.sample

    def _spy(*args, **kwargs):
        seen_force_excludes.append(kwargs.get("witness_force_exclude"))
        return real_sample(*args, **kwargs)

    pci.sample = _spy  # type: ignore[method-assign]
    score_paired(pci, paired, draws=draws, candidates=HEADS, metric=_logit_diff, world_batch_size=4, batch_size=2)
    assert len(seen_force_excludes) == 2
    for forced in seen_force_excludes:
        assert forced is not None
        assert set(forced.keys()) == set(HEADS)
        for site in HEADS:
            per_row = torch.tensor([1.0 if site == HEADS[r] else 0.0 for r in range(rows)])
            expected = per_row.unsqueeze(1).expand(rows, draws).transpose(0, 1).reshape(-1)
            torch.testing.assert_close(forced[site], expected)


def test_score_paired_spreads_each_candidates_draws_across_more_than_one_prompt_slice() -> None:
    """Regression: a row-major (rows, draws) layout put each candidate's draws in one or two prompt slices.

    That is unbiased per candidate but adds the slice's noise to the ranking.
    world_batch_size == draws is the worst case: the old layout used one slice per row.
    """
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[], n_pairs=6)
    paired = PairedCandidateSampler(pci.cand_sampler)
    rows, draws, batch_size, world_batch_size = len(HEADS), 6, 2, 6
    seen_pair_indices: list[torch.Tensor] = []
    real_sample = pci.sample

    def _spy(*args, **kwargs):
        result = real_sample(*args, **kwargs)
        seen_pair_indices.append(torch.as_tensor(result.pair_indices))
        return result

    pci.sample = _spy  # type: ignore[method-assign]
    score_paired(
        pci,
        paired,
        draws=draws,
        candidates=HEADS,
        metric=_logit_diff,
        world_batch_size=world_batch_size,
        batch_size=batch_size,
    )
    pair_indices = seen_pair_indices[0]  # (rows * draws, batch_size), draw-major: world = d * rows + r

    old_row_major_slices_per_row = draws // world_batch_size or 1  # each row bunched into one chunk here
    assert old_row_major_slices_per_row == 1, "test setup must reproduce the old bug's worst case"
    for r in range(rows):
        worlds = [d * rows + r for d in range(draws)]
        distinct_slices = {tuple(pair_indices[w].tolist()) for w in worlds}
        assert len(distinct_slices) > 1, f"row {r} is still locked onto a single prompt slice"


def test_score_paired_bounded_and_unbounded_give_close_estimates() -> None:
    """Chunking does not change the estimator: at 300 draws bounded and unbounded estimates agree."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[], n_pairs=6)
    paired = PairedCandidateSampler(pci.cand_sampler)

    pyro.set_rng_seed(0)
    unbounded_included, _ = score_paired(pci, paired, draws=300, candidates=HEADS, metric=_logit_diff)
    pyro.set_rng_seed(0)
    bounded_included, _ = score_paired(
        pci, paired, draws=300, candidates=HEADS, metric=_logit_diff, world_batch_size=50, batch_size=3
    )
    torch.testing.assert_close(unbounded_included, bounded_included, atol=0.05, rtol=0.1)


# ---------------------------------------------------------------------------
# objective: "nie" (the default, used above), "pie", "nie_plus_pie" and
# "nie_pie_bottleneck", as NieWitnessExperiment._train_arm passes to JuntaLearner.
# ---------------------------------------------------------------------------


def test_junta_step_rejects_an_unknown_objective() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    with pytest.raises(ValueError, match="objective"):
        junta_step(pci, opt, num_worlds=8, metric=_logit_diff, objective="nie_minus_pie")  # type: ignore[arg-type]


def test_score_paired_rejects_an_unknown_objective() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    paired = _paired(pci)
    with pytest.raises(ValueError, match="objective"):
        score_paired(pci, paired, draws=4, candidates=HEADS, metric=_logit_diff, objective="bogus")  # type: ignore[arg-type]


def test_included_side_matches_a_hand_rolled_pie_at_the_realized_masks() -> None:
    """The NIE check above for objective="pie", against pci.sample(base="alternative")."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    paired = _paired(pci, IndependentPartner())
    with torch.no_grad():
        included_masks, _ = paired.sample(5, [HEADS[0]])
        flat = {site: mask.reshape(-1) for site, mask in included_masks.items()}
        result = pci.sample(n_worlds=5, candidate_masks=flat, base="alternative")
        expected = pure_indirect_effect(result, pci.alternative_targets, _logit_diff).values.mean(dim=-1).mean()

        paired.sample = lambda draws, candidates: (included_masks, included_masks)  # type: ignore[method-assign]
        actual, _ = score_paired(pci, paired, draws=5, candidates=[HEADS[0]], metric=_logit_diff, objective="pie")
    torch.testing.assert_close(actual[0], expected)


def test_included_side_matches_a_hand_rolled_nie_plus_pie_at_the_realized_masks() -> None:
    """The same check for objective="nie_plus_pie", from a base="both" pci.sample() call."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    paired = _paired(pci, IndependentPartner())
    with torch.no_grad():
        included_masks, _ = paired.sample(5, [HEADS[0]])
        flat = {site: mask.reshape(-1) for site, mask in included_masks.items()}
        factual, alternative = pci.sample(n_worlds=5, candidate_masks=flat, base="both")
        expected = nie_plus_pie(factual, alternative, pci.clean_targets, pci.alternative_targets, _logit_diff).mean()

        paired.sample = lambda draws, candidates: (included_masks, included_masks)  # type: ignore[method-assign]
        actual, _ = score_paired(
            pci, paired, draws=5, candidates=[HEADS[0]], metric=_logit_diff, objective="nie_plus_pie"
        )
    torch.testing.assert_close(actual[0], expected)


def test_included_side_matches_a_hand_rolled_nie_pie_bottleneck_at_the_realized_masks() -> None:
    """The same check for objective="nie_pie_bottleneck", from a base="both" pci.sample() call."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    paired = _paired(pci, IndependentPartner())
    with torch.no_grad():
        included_masks, _ = paired.sample(5, [HEADS[0]])
        flat = {site: mask.reshape(-1) for site, mask in included_masks.items()}
        factual, alternative = pci.sample(n_worlds=5, candidate_masks=flat, base="both")
        expected = nie_pie_bottleneck(
            factual, alternative, pci.clean_targets, pci.alternative_targets, _logit_diff
        ).mean()

        paired.sample = lambda draws, candidates: (included_masks, included_masks)  # type: ignore[method-assign]
        actual, _ = score_paired(
            pci, paired, draws=5, candidates=[HEADS[0]], metric=_logit_diff, objective="nie_pie_bottleneck"
        )
    torch.testing.assert_close(actual[0], expected)


def _true_pie(pci, candidates: list[str]) -> torch.Tensor:
    """Each candidate's PIE, patched alone to its clean value on the alternative prompt."""
    values = []
    for candidate in candidates:
        masks = {c: torch.ones(1) if c == candidate else torch.zeros(1) for c in candidates}
        result = pci.sample(n_worlds=1, candidate_masks=masks, base="alternative")
        values.append(pure_indirect_effect(result, pci.alternative_targets, _logit_diff).values.mean())
    return torch.stack(values)


def test_junta_step_pie_training_recovers_the_top_candidate() -> None:
    candidates = _four_heads()
    pci = build_toy_pci(candidates=candidates, candidate_k=1, seed=0, witnesses=[])
    true_top = int(_true_pie(pci, candidates).argmax())

    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    for _ in range(150):
        junta_step(pci, opt, num_worlds=8, metric=_logit_diff, objective="pie")

    trained_top = int(pci.cand_sampler.logits.detach().argmax())
    assert trained_top == true_top, (
        f"trained logits {pci.cand_sampler.logits.detach().tolist()} "
        f"vs true PIE {_true_pie(pci, candidates).tolist()}: top candidate disagrees"
    )


def test_junta_step_nie_plus_pie_moves_the_logits() -> None:
    """objective="nie_plus_pie" passes a (factual, alternative) tuple through _mean_over_pairs."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    before = pci.cand_sampler.logits.detach().clone()
    pyro.set_rng_seed(0)
    mean_effect = junta_step(pci, opt, num_worlds=8, metric=_logit_diff, objective="nie_plus_pie")
    assert mean_effect.shape == ()
    assert not mean_effect.requires_grad
    assert not torch.equal(pci.cand_sampler.logits.detach(), before)


def test_junta_anneal_adaptive_accepts_pie_objective() -> None:
    pci = build_toy_pci(candidates=_four_heads(), candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    results = junta_anneal_adaptive(
        pci, opt, k_ladder=(2, 1), num_worlds=4, metric=_logit_diff, objective="pie", ceiling=5
    )
    assert [r.k for r in results] == [2, 1]


def test_junta_anneal_accepts_nie_plus_pie_objective() -> None:
    pci = build_toy_pci(candidates=_four_heads(), candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    results = junta_anneal(
        pci, opt, k_ladder=(2, 1), steps_per_rung=2, num_worlds=4, metric=_logit_diff, objective="nie_plus_pie"
    )
    assert [r.k for r in results] == [2, 1]


def test_junta_step_nie_pie_bottleneck_moves_the_logits() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    before = pci.cand_sampler.logits.detach().clone()
    pyro.set_rng_seed(0)
    mean_effect = junta_step(pci, opt, num_worlds=8, metric=_logit_diff, objective="nie_pie_bottleneck")
    assert mean_effect.shape == ()
    assert not mean_effect.requires_grad
    assert not torch.equal(pci.cand_sampler.logits.detach(), before)


def test_junta_anneal_adaptive_accepts_nie_pie_bottleneck_objective() -> None:
    pci = build_toy_pci(candidates=_four_heads(), candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    results = junta_anneal_adaptive(
        pci, opt, k_ladder=(2, 1), num_worlds=4, metric=_logit_diff, objective="nie_pie_bottleneck", ceiling=5
    )
    assert [r.k for r in results] == [2, 1]


# ---------------------------------------------------------------------------
# Gradient accumulation (chunk_size), prompt scheduling (PairSchedule,
# prompts_per_step) and gradient clipping (clip_norm).
# ---------------------------------------------------------------------------


def test_gradient_accumulation_math_matches_one_unchunked_backward() -> None:
    """Summing (-chunk.sum() / num_worlds).backward() over chunks equals one unchunked backward.

    Checked with plain autograd: chunking changes which worlds pyro draws, so
    end-to-end results differ.
    """
    torch.manual_seed(0)
    logits = torch.randn(10, requires_grad=True)
    num_worlds = 8
    world_idx = torch.randint(0, 10, (num_worlds,))
    # Per-world weight, independent of chunk boundaries, as real per-world scores are.
    weight = torch.arange(1, num_worlds + 1, dtype=torch.float32)

    def per_world_scores(idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return (logits[idx] ** 2) * w

    logits.grad = None
    (-per_world_scores(world_idx, weight).sum() / num_worlds).backward()
    assert logits.grad is not None
    unchunked = logits.grad.clone()

    for chunk_size in (1, 3, num_worlds):
        logits.grad = None
        drawn = 0
        while drawn < num_worlds:
            n = min(chunk_size, num_worlds - drawn)
            piece_idx, piece_w = world_idx[drawn : drawn + n], weight[drawn : drawn + n]
            (-per_world_scores(piece_idx, piece_w).sum() / num_worlds).backward()
            drawn += n
        assert logits.grad is not None
        assert torch.allclose(logits.grad, unchunked, atol=1e-6), f"chunk_size={chunk_size} diverged"


def test_junta_step_rejects_an_out_of_range_chunk_size() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    with pytest.raises(ValueError, match="chunk_size"):
        junta_step(pci, opt, num_worlds=8, metric=_logit_diff, chunk_size=0)
    with pytest.raises(ValueError, match="chunk_size"):
        junta_step(pci, opt, num_worlds=8, metric=_logit_diff, chunk_size=9)


def test_junta_step_with_chunking_still_moves_the_logits_and_zeros_between_calls() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    before = pci.cand_sampler.logits.detach().clone()
    pyro.set_rng_seed(0)
    mean_effect = junta_step(pci, opt, num_worlds=8, metric=_logit_diff, chunk_size=3)
    assert not torch.equal(pci.cand_sampler.logits.detach(), before)
    assert mean_effect.shape == ()
    sentinel = torch.full_like(pci.cand_sampler.logits, 1000.0)
    pci.cand_sampler.logits.grad = sentinel.clone()
    junta_step(pci, opt, num_worlds=8, metric=_logit_diff, chunk_size=3)
    assert not torch.allclose(pci.cand_sampler.logits.grad, sentinel, atol=1.0)


def test_junta_step_chunked_training_still_recovers_the_top_candidate() -> None:
    candidates = _four_heads()
    pci = build_toy_pci(candidates=candidates, candidate_k=1, seed=0, witnesses=[])
    true_nie = _true_nie(pci, candidates)
    true_top = int(true_nie.argmax())

    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    for _ in range(150):
        junta_step(pci, opt, num_worlds=8, metric=_logit_diff, chunk_size=3)

    trained_top = int(pci.cand_sampler.logits.detach().argmax())
    assert trained_top == true_top


@pytest.mark.parametrize("objective", ["nie", "pie", "nie_plus_pie", "nie_pie_bottleneck"])
def test_junta_step_chunking_composes_with_every_objective(objective) -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    mean_effect = junta_step(pci, opt, num_worlds=8, metric=_logit_diff, objective=objective, chunk_size=3)
    assert mean_effect.shape == ()
    assert not mean_effect.requires_grad


def test_junta_step_clip_norm_bounds_the_applied_gradient() -> None:
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    junta_step(pci, opt, num_worlds=8, metric=_logit_diff, clip_norm=0.001)
    assert pci.cand_sampler.logits.grad is not None
    assert pci.cand_sampler.logits.grad.abs().max() <= 0.001 + 1e-6


def test_junta_step_clip_norm_none_leaves_gradient_unclipped() -> None:
    """Without clip_norm the gradient exceeds 0.001, so the bound above comes from clipping."""
    pci = build_toy_pci(candidates=HEADS, candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    junta_step(pci, opt, num_worlds=8, metric=_logit_diff)
    assert pci.cand_sampler.logits.grad is not None
    assert pci.cand_sampler.logits.grad.abs().max() > 0.001


def test_pair_schedule_covers_every_pair_before_repeating() -> None:
    schedule = PairSchedule(n_pairs=5, seed=0)
    first_pass = schedule.next(5)
    assert sorted(first_pass) == [0, 1, 2, 3, 4]
    second_pass = schedule.next(5)
    assert sorted(second_pass) == [0, 1, 2, 3, 4]


def test_pair_schedule_is_reproducible_from_its_seed() -> None:
    a = PairSchedule(n_pairs=20, seed=7).next(6)
    b = PairSchedule(n_pairs=20, seed=7).next(6)
    assert a == b


def test_pair_schedule_rejects_a_count_larger_than_the_pool() -> None:
    schedule = PairSchedule(n_pairs=3, seed=0)
    with pytest.raises(ValueError, match="count"):
        schedule.next(4)


def test_junta_anneal_adaptive_forwards_prompts_per_step_as_pair_indices() -> None:
    """Smoke test; the PairSchedule tests above cover the coverage guarantee."""
    pci = build_toy_pci(candidates=_four_heads(), candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    results = junta_anneal_adaptive(
        pci, opt, k_ladder=(2, 1), num_worlds=4, metric=_logit_diff, ceiling=5, prompts_per_step=2, seed=0
    )
    assert [r.k for r in results] == [2, 1]


def test_junta_anneal_forwards_prompts_per_step_as_pair_indices() -> None:
    pci = build_toy_pci(candidates=_four_heads(), candidate_k=1, seed=0, witnesses=[])
    opt = torch.optim.Adam([pci.cand_sampler.logits], lr=0.3)
    pyro.set_rng_seed(0)
    results = junta_anneal(
        pci, opt, k_ladder=(2, 1), steps_per_rung=3, num_worlds=4, metric=_logit_diff, prompts_per_step=2, seed=0
    )
    assert [r.k for r in results] == [2, 1]
