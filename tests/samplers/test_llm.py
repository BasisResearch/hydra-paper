import contextlib
import itertools

import pyro
import pyro.poutine as poutine
import pytest
import torch

from hydra.datasets.ioi_dataset import make_ioi_dataset
from hydra.samplers.candidates import CausalCandidateSampler
from hydra.samplers.llm import LLMSampler, exhaustive_masks, independent_bernoulli_masks, sample_pair_indices
from hydra.utils.io import Query
from tests.samplers._support import build_llm_sampler, make_query, site_value
from tests.wrapper.models import TwoLayerModel

# Most tests run on pretrained GPT-2 from tests/samplers/conftest.py's session
# fixtures. tests/conftest.py says why every gpt2 module shares one xdist group.
pytestmark = [pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")]


def test_sampler_is_a_pyro_module(sampler):
    assert isinstance(sampler, pyro.nn.PyroModule)
    assert isinstance(sampler, torch.nn.Module)


def test_the_frozen_language_model_is_not_registered_as_parameters(sampler):
    """``self.pm`` wraps the LM in a plain ``HookedModel``, so no optimizer walks its weights."""
    assert list(sampler.parameters()) == []
    assert sampler.state_dict() == {}


def test_attached_learnable_state_is_registered(sampler, sites):
    """A candidate sampler assigned onto the sampler adds its logits to ``.parameters()``."""
    sampler.candidates = CausalCandidateSampler(sites, k=2)
    try:
        params = dict(sampler.named_parameters())
        assert "candidates.logits" in params
        assert params["candidates.logits"].shape == (len(sites),)
    finally:
        del sampler.candidates  # module-scoped fixture: leave it as found


def test_wrapping_is_noop(model, sampler, tokenizer, datasets):
    clean, _ = datasets
    enc_s = {
        "input_ids": clean.toks[:1],
        "attention_mask": torch.ones_like(clean.toks[:1]),
    }
    with torch.no_grad():
        plain_logits = model(**enc_s).logits
    with poutine.trace():
        wrapped_logits = sampler.pm(**enc_s).logits
    assert torch.equal(wrapped_logits, plain_logits)


def test_harvest_idempotent(sampler, sites):
    """A repeat harvest() keeps the cached tensor."""
    before = sampler.clean()[sites["primary"]]
    sampler.harvest()
    after = sampler.clean()[sites["primary"]]
    assert before is after


def test_harvest_scores_each_row_against_its_own_target_tokens(model, tokenizer, datasets, sites):
    """Guards against one row's target being shared across the batch."""
    clean, _ = datasets
    assert clean.correct_tokenIDs[0] != clean.correct_tokenIDs[1], "test needs two rows with distinct IO names"
    query = make_query(datasets, candidates=[sites["primary"]], n_pairs=2)
    llm_sampler = build_llm_sampler(model, tokenizer, datasets, query, sites["logits"])

    clean_vals, alternative_vals = llm_sampler.clean(), llm_sampler.alternative()
    n_s, values = _independent_no_grad_forward(llm_sampler)
    full_clean_logits = values[sites["logits"]][:n_s].squeeze(1)  # (2, vocab)
    full_alternative_logits = values[sites["logits"]][n_s:].squeeze(1)
    assert torch.equal(clean_vals["target_logits"][0, 0], full_clean_logits[0, clean.correct_tokenIDs[0]])
    assert torch.equal(clean_vals["target_logits"][1, 0], full_clean_logits[1, clean.correct_tokenIDs[1]])
    assert torch.equal(alternative_vals["target_logits"][0, 0], full_alternative_logits[0, clean.correct_tokenIDs[0]])
    assert torch.equal(alternative_vals["target_logits"][1, 0], full_alternative_logits[1, clean.correct_tokenIDs[1]])


def test_base_site_auto_resolves_for_a_registered_architecture(model, tokenizer, datasets, sites):
    """base_site=None resolves via resolve_base_site. The base site is harvested
    and traced though the query does not name it."""
    query = make_query(datasets, candidates=[sites["primary"]])
    sampler = build_llm_sampler(model, tokenizer, datasets, query, sites["logits"])
    assert sampler.base_site == sites["base"]
    assert sites["base"] not in sampler.sites
    assert sites["base"] in sampler._traced_sites
    assert sites["base"] in sampler.clean()
    assert sites["base"] in sampler.alternative()


def test_base_site_explicit_override_is_used_instead_of_auto_resolve(model, tokenizer, datasets, sites):
    query = make_query(datasets, candidates=[sites["primary"]])
    clean, alternative = datasets
    enc_s = {"input_ids": clean.toks, "attention_mask": torch.ones_like(clean.toks)}
    enc_n = {"input_ids": alternative.toks, "attention_mask": torch.ones_like(alternative.toks)}
    target_ids = torch.tensor([[tid] for tid in clean.correct_tokenIDs[: len(query.i_s)]])
    sampler = LLMSampler(
        model,
        query,
        sites["logits"],
        enc_s=enc_s,
        enc_n=enc_n,
        target_ids=target_ids,
        tokenizer=tokenizer,
        base_site=sites["backup"],
    )
    assert sampler.base_site == sites["backup"]


def test_base_site_defaults_to_none_for_an_unregistered_architecture():
    """TwoLayerModel is absent from BASE_SITE_REGISTRY. No base site is a normal
    outcome, so auto-resolve must not raise."""
    model = TwoLayerModel()
    query = Query(i_s=["a"], i_n=["b"], candidates=["layer_a:out"], witnesses=[], target_tokens=[["t"]])
    enc = {"input_ids": torch.zeros(1, 3), "attention_mask": torch.ones(1, 3)}
    sampler = LLMSampler(
        model, query, "layer_a:out", enc_s=enc, enc_n=enc, target_ids=torch.tensor([[0]]), tokenizer=None
    )
    assert sampler.base_site is None
    assert sampler._traced_sites == sampler.sites


def _indicators(result, sampler):
    """Per-site indicator columns, in the sampler's site order."""
    return torch.stack([result.candidate_indicators[site] for site in sampler.sites], dim=1)


def _independent_no_grad_forward(sampler, *, no_grad: bool = True) -> tuple[int, dict[str, torch.Tensor]]:
    """harvest()'s trace-then-slice forward pass, re-run as independent ground truth.

    Shows that harvest()'s no_grad(), clone() and dropped full-vocab logits
    change no number, and supplies ``logits_site``'s full-vocab value, which
    harvest() does not pool by default. ``no_grad=False`` gives a grad-enabled
    reference: a no_grad-vs-no_grad comparison cannot tell no_grad() from a no-op.
    """
    n_s = sampler._enc_s["input_ids"].shape[0]
    batch = {k: torch.cat([sampler._enc_s[k], sampler._enc_n[k]], dim=0) for k in sampler._enc_s}
    grad_context: contextlib.AbstractContextManager = torch.no_grad() if no_grad else contextlib.nullcontext()
    with grad_context, poutine.trace() as tr:
        sampler.pm(**batch)
    values: dict[str, torch.Tensor] = {}
    for name in sampler._traced_sites:
        value = tr.trace.nodes[name]["value"]
        assert value is not None
        values[name] = value.detach()
    return n_s, values


def test_exhaustive_enumerates_every_on_off_pattern(sampler, query):
    """2**n_sites worlds. Every world spans all pairs, so the world axis carries
    only the intervention pattern.
    """
    n_sites = len(sampler.sites)
    result = sampler.sample(exhaustive_masks(sampler.sites))

    assert result.n_worlds == 2**n_sites
    assert result.batch_size == sampler.n_pairs == len(query.i_s)
    assert result.logits.shape == (2**n_sites, sampler.n_pairs, result.vocab_size)
    assert result.target_logits.shape == (2**n_sites, sampler.n_pairs, len(query.target_tokens[0]))

    combos = _indicators(result, sampler)
    uniq = combos.unique(dim=0)
    assert uniq.shape[0] == 2**n_sites
    observed = {tuple(row) for row in combos.tolist()}
    assert observed == set(itertools.product([False, True], repeat=n_sites))


def test_sampled_sizes(sampler, query):
    """n-sampled gives exactly n worlds, each still spanning every pair."""
    n_check = 7
    result = sampler.sample(independent_bernoulli_masks(sampler.sites, n_check))

    assert result.n_worlds == n_check
    assert result.batch_size == sampler.n_pairs
    for site in sampler.sites:
        assert result.candidate_indicators[site].shape == (n_check,)
        assert result.candidate_indicators[site].is_floating_point()


def test_clean_world_matches_an_independent_forward_pass(sampler, sites):
    """``logits_site`` is neither candidate nor witness in the shared query, so
    harvest() does not pool its full-vocab value. The expected value comes from
    an independent forward pass.
    """
    n_s, values = _independent_no_grad_forward(sampler)
    result = sampler.sample(exhaustive_masks(sampler.sites))

    clean = ~_indicators(result, sampler).bool().any(dim=1)
    assert clean.sum().item() == 1

    expected = values[sites["logits"]][:n_s].squeeze(1)  # (n_pairs, vocab)
    assert torch.allclose(result.logits[clean][0], expected, atol=1e-3, rtol=1e-4)


def test_alt_world_matches_an_independent_forward_pass(sampler, sites):
    """The expected value comes from an independent forward pass, as in
    :func:`test_clean_world_matches_an_independent_forward_pass`.
    """
    n_s, values = _independent_no_grad_forward(sampler)
    result = sampler.sample(exhaustive_masks(sampler.sites))

    alt = _indicators(result, sampler).bool().all(dim=1)
    assert alt.sum().item() == 1

    expected = values[sites["logits"]][n_s:].squeeze(1)  # (n_pairs, vocab)
    assert torch.allclose(result.logits[alt][0], expected, atol=1e-3, rtol=1e-4)


def test_target_logits_are_a_slice_of_logits(sampler):
    """SampleResult cannot check this itself: it has no token-id mapping."""
    result = sampler.sample(independent_bernoulli_masks(sampler.sites, 3))
    expected = result.logits.gather(2, sampler.target_ids.unsqueeze(0).expand(result.n_worlds, -1, -1))
    assert torch.equal(result.target_logits, expected)


def test_trace_defaults_to_absent(sampler):
    """trace and bwc hold every site's value in every world, so they are opt-in."""
    result = sampler.sample(independent_bernoulli_masks(sampler.sites, 3))
    assert result.trace is None
    assert result.bwc is None


def test_trace_true_makes_a_selected_site_readable(sampler, sites):
    """A candidate forced on must read back as ``alternative()[site]``."""
    site = sites["primary"]
    alt_vals = sampler.alternative()
    masks = {s: (torch.ones(1) if s == site else torch.zeros(1)) for s in sampler.sites}

    result = sampler.sample(masks, trace=True)
    assert result.trace is not None
    assert result.bwc is not None

    actual = site_value(result, site, world=0, shape=alt_vals[site].shape)
    torch.testing.assert_close(actual, alt_vals[site], atol=1e-3, rtol=1e-4)


def test_sample_pair_indices_draws_distinct_indices_in_range():
    indices = sample_pair_indices(10, 4)
    assert len(indices) == 4
    assert len(set(indices)) == 4
    assert all(0 <= i < 10 for i in indices)


def test_sample_pair_indices_rejects_out_of_range_n_batch():
    with pytest.raises(ValueError, match="n_batch"):
        sample_pair_indices(5, 6)
    with pytest.raises(ValueError, match="n_batch"):
        sample_pair_indices(5, -1)


def test_batch_size_none_uses_the_whole_harvested_pool(sampler):
    """The default uses every harvested pair."""
    result = sampler.sample(independent_bernoulli_masks(sampler.sites, 3))
    assert result.pair_indices is None
    assert result.batch_size == sampler.n_pairs


def test_batch_size_subsamples_the_harvested_pool(sampler, sites):
    """batch_size indexes into harvest()'s values with no new LM pass. Each row
    must equal its own pair's clean value."""
    assert sampler.n_pairs > 2, "test needs a pool bigger than the subsample"
    zero_masks = {site: torch.zeros(1) for site in sampler.sites}

    result = sampler.sample(zero_masks, batch_size=2)

    assert result.batch_size == 2
    assert result.pair_indices is not None
    assert len(result.pair_indices) == 2
    assert len(set(result.pair_indices)) == 2
    assert all(0 <= i < sampler.n_pairs for i in result.pair_indices)

    # logits_site is unpooled by default, so the reference comes from an
    # independent forward pass.
    n_s, values = _independent_no_grad_forward(sampler)
    expected = values[sites["logits"]][:n_s].squeeze(1)[list(result.pair_indices)]
    torch.testing.assert_close(result.logits[0], expected, atol=1e-3, rtol=1e-4)

    # target_logits must use the subsampled rows' own target ids; full-width
    # target_ids would score the wrong rows.
    expected_target_ids = sampler.target_ids[list(result.pair_indices)]
    expected_target_logits = expected.gather(1, expected_target_ids)
    torch.testing.assert_close(result.target_logits[0], expected_target_logits, atol=1e-3, rtol=1e-4)


def _build_sampler(model, tokenizer, datasets, sites, candidates, witnesses, n_pairs=None):
    """A freshly harvested LLMSampler over a hand-picked candidate/witness split,
    for a site role the shared ``sampler`` query does not give."""
    query = make_query(datasets, candidates=candidates, witnesses=witnesses, n_pairs=n_pairs)
    return build_llm_sampler(model, tokenizer, datasets, query, sites["logits"])


def test_sample_with_candidates_witness_reverts_to_clean(model, tokenizer, datasets, sites):
    """A selected witness takes ``clean()[site]``, read from the traced site value."""
    base, primary = sites["base"], sites["primary"]
    witness_sampler = _build_sampler(
        model, tokenizer, datasets, sites, candidates=[base], witnesses=[primary], n_pairs=1
    )
    clean_vals, alt_vals = witness_sampler.clean(), witness_sampler.alternative()

    result = witness_sampler.sample(
        {base: torch.tensor([1.0])}, witness_masks={primary: torch.tensor([1.0])}, trace=True
    )
    actual = site_value(result, primary, world=0, shape=clean_vals[primary].shape)

    tol = {"atol": 1e-3, "rtol": 1e-4}
    torch.testing.assert_close(actual, clean_vals[primary], **tol)
    assert not torch.allclose(actual, alt_vals[primary], **tol)


def test_sample_with_candidates_witness_shares_a_site_with_a_candidate(model, tokenizer, datasets, sites):
    """A candidate downstream of another candidate is a valid witness in rows
    where it is not active. The two mask mappings pick each site's role per
    row, and the nested do() must apply each role without the other
    overwriting it.
    """
    n = 4
    primary, backup, base = sites["primary"], sites["backup"], sites["base"]
    s = _build_sampler(
        model, tokenizer, datasets, sites, candidates=[base, primary, backup], witnesses=[primary], n_pairs=1
    )

    candidate_masks = {
        base: torch.zeros(n),
        primary: torch.tensor([1.0, 1.0, 0.0, 0.0]),  # rows 0,1: primary is the active candidate
        backup: torch.zeros(n),
    }
    witness_masks = {primary: torch.tensor([0.0, 0.0, 1.0, 1.0])}  # rows 2,3: primary is an active witness

    result = s.sample(candidate_masks, witness_masks=witness_masks)

    # logits_site plays neither role, so the reference comes from an
    # independent forward pass.
    n_s, values = _independent_no_grad_forward(s)
    tol = {"atol": 1e-3, "rtol": 1e-4}
    expected_clean = values[sites["logits"]][:n_s].squeeze(1).expand(2, -1)  # (2, vocab)
    witness_active_logits = result.logits[2:].squeeze(1)  # (2, vocab)
    candidate_active_logits = result.logits[:2].squeeze(1)  # (2, vocab)

    # Witness-active rows: primary held at its clean value and nothing else
    # intervened, so the logits equal the clean world's.
    torch.testing.assert_close(witness_active_logits, expected_clean, **tol)

    # Candidate-active rows differ from clean, so the mask=0 witness action did
    # not overwrite the candidate patch.
    assert not torch.allclose(candidate_active_logits, expected_clean, **tol)


def test_sample_with_a_site_active_as_both_candidate_and_witness_in_the_same_row(model, tokenizer, datasets, sites):
    """Nothing in ``sample()`` checks ``candidate_masks`` against ``witness_masks``
    for a shared site; ``Query`` leaves that to the caller, and
    ``WitnessSampler``'s self-exclusion does it. ``sample()`` nests
    ``do(candidate_actions)`` outside ``do(witness_actions)``, so the witness
    action wins and the candidate patch is discarded with no error, warning or NaN.
    """
    primary, base = sites["primary"], sites["base"]
    s = _build_sampler(model, tokenizer, datasets, sites, candidates=[base, primary], witnesses=[primary], n_pairs=1)
    clean_vals, alt_vals = s.clean(), s.alternative()

    result = s.sample(
        {base: torch.tensor([0.0]), primary: torch.tensor([1.0])},
        witness_masks={primary: torch.tensor([1.0])},
        trace=True,
    )

    assert not torch.isnan(result.logits).any()
    actual = site_value(result, primary, world=0, shape=clean_vals[primary].shape)
    tol = {"atol": 1e-3, "rtol": 1e-4}
    # The witness action wins: the site ends up clean.
    torch.testing.assert_close(actual, clean_vals[primary], **tol)
    assert not torch.allclose(actual, alt_vals[primary], **tol)


def test_witness_masks_none_is_a_true_no_op(sampler, sites):
    """Omitting witness_masks, passing None and passing {} agree when
    query.witnesses is empty, as for the shared ``sampler``."""
    n = 4
    primary, backup, base = sites["primary"], sites["backup"], sites["base"]
    candidate_masks = {
        base: torch.zeros(n),
        primary: torch.tensor([1.0, 0.0, 1.0, 0.0]),
        backup: torch.zeros(n),
    }

    pyro.set_rng_seed(0)
    omitted = sampler.sample(candidate_masks)
    pyro.set_rng_seed(0)
    explicit_none = sampler.sample(candidate_masks, witness_masks=None)
    pyro.set_rng_seed(0)
    empty_dict = sampler.sample(candidate_masks, witness_masks={})

    torch.testing.assert_close(omitted.logits, explicit_none.logits)
    torch.testing.assert_close(omitted.logits, empty_dict.logits)


def test_harvest_detaches_every_site_from_the_autograd_graph(sampler):
    """sample() builds its own graph through BatchedAction's blend, so nothing
    differentiates through clean() or alternative()."""
    for cache in (sampler.clean(), sampler.alternative()):
        for value in cache.values():
            if isinstance(value, torch.Tensor):
                assert value.requires_grad is False
                assert value.grad_fn is None


def test_harvest_values_match_an_independent_no_grad_forward_pass(sampler, sites):
    """Detaching, cloning and torch.no_grad() change no harvested number. Only
    the grad-enabled reference can show that no_grad() left the values unchanged."""
    n_s, values = _independent_no_grad_forward(sampler)
    for site in (sites["base"], sites["primary"], sites["backup"]):
        assert torch.equal(sampler.clean()[site], values[site][:n_s])
        assert torch.equal(sampler.alternative()[site], values[site][n_s:])

    n_s_grad, values_grad = _independent_no_grad_forward(sampler, no_grad=False)
    assert n_s_grad == n_s
    for site in (sites["base"], sites["primary"], sites["backup"]):
        assert torch.equal(sampler.clean()[site], values_grad[site][:n_s])
        assert torch.equal(sampler.alternative()[site], values_grad[site][n_s:])


def test_sample_gradient_path_survives_a_detached_harvest(sampler, query):
    """The mask's gradient flows through sample()'s BatchedAction blend, so a
    no_grad() harvest must not break backward()."""
    n_worlds = 3
    mask_logits = {site: torch.nn.Parameter(torch.zeros(n_worlds)) for site in query.candidates}
    candidate_masks = {site: torch.sigmoid(param) for site, param in mask_logits.items()}

    result = sampler.sample(candidate_masks=candidate_masks, witness_masks={})
    result.logits.sum().backward()

    for param in mask_logits.values():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum().item() > 0


def test_harvested_site_storage_matches_its_own_narrow_shape(sampler, sites):
    """``primary`` is a head- and position-sliced site. ``dist.Delta(...).rsample()``
    aliases a view of the full residual stream (see wrapper.py's ``_sample_tree``),
    so without harvest()'s ``.clone()`` the entry would keep GPT-2's 768-wide
    hidden state for one 64-wide head. ``clean()`` and ``alternative()`` are
    row-slices of the one clone, so together they fill its storage exactly."""
    clean_value = sampler.clean()[sites["primary"]]
    alt_value = sampler.alternative()[sites["primary"]]
    assert clean_value.untyped_storage().data_ptr() == alt_value.untyped_storage().data_ptr()

    storage_bytes = clean_value.untyped_storage().nbytes()
    narrow_clone_bytes = (clean_value.numel() + alt_value.numel()) * clean_value.element_size()
    assert storage_bytes == narrow_clone_bytes


def test_logits_site_is_not_pooled_when_not_a_candidate_or_witness(sampler, sites, query):
    """sample() takes the full-vocab rank from ``self._logits_event_dim``, so
    harvest() need not keep the full-vocab tensor."""
    logits_site = sites["logits"]
    assert logits_site not in query.candidates
    assert logits_site not in query.witnesses
    assert logits_site not in sampler.clean()
    assert logits_site not in sampler.alternative()


def test_logits_event_dim_matches_the_full_tensor_ndim_it_replaces(sampler, sites):
    _, values = _independent_no_grad_forward(sampler)
    assert sampler._logits_event_dim == values[sites["logits"]].ndim


def test_logits_site_kept_when_also_a_candidate(model, tokenizer, datasets, sites):
    """sample() reads clean[logits_site] and alternative[logits_site] as
    intervention values here, so harvest() must keep them."""
    logits_site = sites["logits"]
    s = _build_sampler(model, tokenizer, datasets, sites, candidates=[logits_site], witnesses=[], n_pairs=1)

    assert logits_site in s.clean()
    assert logits_site in s.alternative()

    n_s, values = _independent_no_grad_forward(s)
    assert torch.equal(s.clean()[logits_site], values[logits_site][:n_s])
    assert torch.equal(s.alternative()[logits_site], values[logits_site][n_s:])


def test_split_heads_none_default_is_noop(model, tokenizer, datasets, sites):
    query = make_query(datasets, candidates=[sites["base"], sites["primary"]], witnesses=[], n_pairs=1)
    logits_site = sites["logits"]

    # split_heads omitted
    clean, alternative = datasets
    n_pairs = len(query.i_s)
    toks_s = clean.toks[:n_pairs]
    toks_n = alternative.toks[:n_pairs]
    enc_s = {"input_ids": toks_s, "attention_mask": torch.ones_like(toks_s)}
    enc_n = {"input_ids": toks_n, "attention_mask": torch.ones_like(toks_n)}
    target_ids = torch.tensor([[clean.correct_tokenIDs[0]]])

    sampler_default = LLMSampler(
        model,
        query,
        logits_site,
        enc_s=enc_s,
        enc_n=enc_n,
        target_ids=target_ids,
        tokenizer=tokenizer,
    )
    sampler_default.harvest()

    # split_heads=None explicitly
    sampler_explicit_none = LLMSampler(
        model,
        query,
        logits_site,
        enc_s=enc_s,
        enc_n=enc_n,
        target_ids=target_ids,
        tokenizer=tokenizer,
        split_heads=None,
    )
    sampler_explicit_none.harvest()

    assert sampler_default._traced_sites == sampler_explicit_none._traced_sites

    # Count every sample site in the trace, harvested or not.
    batch = {k: torch.cat([enc_s[k], enc_n[k]], dim=0) for k in enc_s}

    with torch.no_grad(), poutine.trace() as tr_default:
        sampler_default.pm(**batch)
    default_all_sites = [name for name, node in tr_default.trace.nodes.items() if node["type"] == "sample"]

    with torch.no_grad(), poutine.trace() as tr_explicit:
        sampler_explicit_none.pm(**batch)
    explicit_all_sites = [name for name, node in tr_explicit.trace.nodes.items() if node["type"] == "sample"]

    default_site_count = len(default_all_sites)
    explicit_site_count = len(explicit_all_sites)

    assert default_site_count == explicit_site_count


def test_split_heads_with_none_entry_disables_head_splitting(model, tokenizer, datasets, sites):
    """With default split_heads the unsliced ``c_proj:in`` site also gets
    per-head sites; a None entry removes them.
    """
    c_proj_unsliced = "transformer.h.9.attn.c_proj:in"
    query = make_query(
        datasets,
        candidates=["transformer.h.0:in", c_proj_unsliced],
        witnesses=[],
        n_pairs=1,
    )
    logits_site = sites["logits"]

    clean, alternative = datasets
    n_pairs = len(query.i_s)
    toks_s = clean.toks[:n_pairs]
    toks_n = alternative.toks[:n_pairs]
    enc_s = {"input_ids": toks_s, "attention_mask": torch.ones_like(toks_s)}
    enc_n = {"input_ids": toks_n, "attention_mask": torch.ones_like(toks_n)}
    target_ids = torch.tensor([[clean.correct_tokenIDs[0]]])

    # Default: c_proj is head-split.
    sampler_default = LLMSampler(
        model,
        query,
        logits_site,
        enc_s=enc_s,
        enc_n=enc_n,
        target_ids=target_ids,
        tokenizer=tokenizer,
    )

    sampler_no_heads = LLMSampler(
        model,
        query,
        logits_site,
        enc_s=enc_s,
        enc_n=enc_n,
        target_ids=target_ids,
        tokenizer=tokenizer,
        split_heads={c_proj_unsliced: None},
    )

    # Count every sample site in the trace, harvested or not.
    batch = {k: torch.cat([enc_s[k], enc_n[k]], dim=0) for k in enc_s}

    with torch.no_grad(), poutine.trace() as tr_default:
        sampler_default.pm(**batch)
    default_all_sites = [name for name, node in tr_default.trace.nodes.items() if node["type"] == "sample"]

    with torch.no_grad(), poutine.trace() as tr_no_heads:
        sampler_no_heads.pm(**batch)
    no_heads_all_sites = [name for name, node in tr_no_heads.trace.nodes.items() if node["type"] == "sample"]

    default_site_count = len(default_all_sites)
    no_heads_site_count = len(no_heads_all_sites)

    # Head-splitting gives c_proj 1 + n_heads sites; disabling it gives 1.
    assert no_heads_site_count < default_site_count


def test_batch_size_subbatch_matches_a_fresh_smaller_harvest(model, tokenizer, datasets, sites):
    """Subbatching a larger harvest must reproduce a second LLMSampler harvested
    on only the drawn pairs' prompts, with the batch axis sized to ``batch_size``.
    """
    candidate_site, logits_site = sites["primary"], sites["logits"]
    clean, alternative = datasets

    full_query = make_query((clean, alternative), candidates=[candidate_site])
    full_sampler = build_llm_sampler(model, tokenizer, (clean, alternative), full_query, logits_site)
    pool_size = full_sampler.n_pairs

    masks = independent_bernoulli_masks([candidate_site], 3)
    subbatched = full_sampler.sample(masks, batch_size=3)
    assert subbatched.pair_indices is not None
    pair_indices = torch.tensor(subbatched.pair_indices)
    assert len(pair_indices) < pool_size

    # Index the dataset's tensors directly; HydraDataset.__getitem__ re-tokenizes
    # on every call.
    sub_query = Query(
        i_s=[full_query.i_s[i] for i in pair_indices.tolist()],
        i_n=[full_query.i_n[i] for i in pair_indices.tolist()],
        candidates=[candidate_site],
        witnesses=[],
        target_tokens=[full_query.target_tokens[i] for i in pair_indices.tolist()],
    )
    toks_s, toks_n = clean.toks[pair_indices], alternative.toks[pair_indices]
    enc_s = {"input_ids": toks_s, "attention_mask": torch.ones_like(toks_s)}
    enc_n = {"input_ids": toks_n, "attention_mask": torch.ones_like(toks_n)}
    target_ids = torch.tensor([[clean.correct_tokenIDs[i]] for i in pair_indices.tolist()])
    small_sampler = LLMSampler(
        model, sub_query, logits_site, enc_s=enc_s, enc_n=enc_n, target_ids=target_ids, tokenizer=tokenizer
    )
    small_sampler.harvest()

    fresh = small_sampler.sample(masks)

    assert subbatched.batch_size == len(pair_indices) == fresh.batch_size
    assert full_sampler.n_pairs == pool_size  # batch_size leaves the harvested pool unchanged

    tol = {"atol": 1e-3, "rtol": 1e-4}
    torch.testing.assert_close(subbatched.logits, fresh.logits, **tol)


def test_batch_size_subbatch_forwards_only_the_requested_rows(model, tokenizer, sites):
    """Spies on the row count passed to ``self.pm`` to check that cost scales with
    ``batch_size``. Wall-clock timing would be slow and load-sensitive.
    """
    clean, alternative = make_ioi_dataset(N=40, tokenizer=tokenizer, seed=7)
    query = make_query((clean, alternative), candidates=[sites["primary"]])
    big_sampler = build_llm_sampler(model, tokenizer, (clean, alternative), query, sites["logits"])

    seen_row_counts: list[int] = []
    original_pm = big_sampler.pm

    def spy_pm(**kwargs: torch.Tensor):
        seen_row_counts.append(kwargs["input_ids"].shape[0])
        return original_pm(**kwargs)

    big_sampler.pm = spy_pm
    try:
        masks = independent_bernoulli_masks(big_sampler.sites, 3)
        big_sampler.sample(masks, batch_size=4)
        big_sampler.sample(masks, batch_size=None)
    finally:
        big_sampler.pm = original_pm

    assert seen_row_counts == [4, big_sampler.n_pairs]


# ---------------------------------------------------------------------------
# Error paths: sample()'s documented :raises
# ---------------------------------------------------------------------------


def test_sample_raises_on_missing_candidate_mask(sampler):
    masks = independent_bernoulli_masks(sampler.sites, 3)
    del masks[sampler.sites[0]]
    with pytest.raises(ValueError, match="candidate_masks must cover exactly its pool"):
        sampler.sample(masks)


def test_sample_raises_on_extra_candidate_mask(sampler):
    masks = independent_bernoulli_masks(sampler.sites, 3)
    masks["not_a_real_site"] = torch.zeros(3)
    with pytest.raises(ValueError, match="candidate_masks must cover exactly its pool"):
        sampler.sample(masks)


def test_sample_raises_on_unexpected_witness_mask(sampler, sites):
    """query.witnesses is empty for the shared ``sampler``, so any witness mask is extra."""
    masks = independent_bernoulli_masks(sampler.sites, 3)
    with pytest.raises(ValueError, match="witness_masks must cover exactly its pool"):
        sampler.sample(masks, witness_masks={sites["primary"]: torch.zeros(3)})


def test_sample_raises_on_mismatched_mask_world_counts(sampler):
    masks = independent_bernoulli_masks(sampler.sites, 3)
    masks[sampler.sites[0]] = torch.zeros(5)  # a different world count than every other mask
    with pytest.raises(ValueError, match="every mask must share the same leading dimension"):
        sampler.sample(masks)


def test_sample_raises_on_wrong_shaped_mask(sampler):
    masks = independent_bernoulli_masks(sampler.sites, 3)
    masks[sampler.sites[0]] = torch.zeros(3, 1)  # extra trailing dim, same leading dim as the rest
    with pytest.raises(ValueError, match=r"must have shape \(3,\)"):
        sampler.sample(masks)


def _fresh_unharvested_sampler(model, tokenizer, datasets, sites):
    query = make_query(datasets, candidates=[sites["primary"]], n_pairs=1)
    clean, alternative = datasets
    enc_s = {"input_ids": clean.toks[:1], "attention_mask": torch.ones_like(clean.toks[:1])}
    enc_n = {"input_ids": alternative.toks[:1], "attention_mask": torch.ones_like(alternative.toks[:1])}
    target_ids = torch.tensor([[clean.correct_tokenIDs[0]]])
    return LLMSampler(
        model, query, sites["logits"], enc_s=enc_s, enc_n=enc_n, target_ids=target_ids, tokenizer=tokenizer
    )


def test_clean_alternative_and_sample_raise_before_harvest(model, tokenizer, datasets, sites):
    fresh = _fresh_unharvested_sampler(model, tokenizer, datasets, sites)
    with pytest.raises(RuntimeError, match="harvest"):
        fresh.clean()
    with pytest.raises(RuntimeError, match="harvest"):
        fresh.alternative()
    with pytest.raises(RuntimeError, match="harvest"):
        fresh.sample(independent_bernoulli_masks(fresh.sites, 1))


def test_init_raises_on_enc_row_count_mismatch(model, tokenizer, datasets, sites):
    query = make_query(datasets, candidates=[sites["primary"]], n_pairs=2)
    clean, alternative = datasets
    enc_s = {"input_ids": clean.toks[:2], "attention_mask": torch.ones_like(clean.toks[:2])}
    enc_n = {
        "input_ids": alternative.toks[:1],
        "attention_mask": torch.ones_like(alternative.toks[:1]),
    }  # 1 row, query pairs 2
    target_ids = torch.tensor([[tid] for tid in clean.correct_tokenIDs[:2]])
    with pytest.raises(ValueError, match="enc_n has"):
        LLMSampler(model, query, sites["logits"], enc_s=enc_s, enc_n=enc_n, target_ids=target_ids, tokenizer=tokenizer)


def test_init_raises_on_enc_sequence_length_mismatch(model, tokenizer, datasets, sites):
    query = make_query(datasets, candidates=[sites["primary"]], n_pairs=1)
    clean, alternative = datasets
    enc_s = {"input_ids": clean.toks[:1], "attention_mask": torch.ones_like(clean.toks[:1])}
    shorter = alternative.toks[:1, :-1]
    enc_n = {"input_ids": shorter, "attention_mask": torch.ones_like(shorter)}
    target_ids = torch.tensor([[clean.correct_tokenIDs[0]]])
    with pytest.raises(ValueError, match="same sequence length"):
        LLMSampler(model, query, sites["logits"], enc_s=enc_s, enc_n=enc_n, target_ids=target_ids, tokenizer=tokenizer)


def test_init_raises_on_target_ids_shape_mismatch(model, tokenizer, datasets, sites):
    query = make_query(datasets, candidates=[sites["primary"]], n_pairs=1, target_tokens=[["io"]])
    clean, alternative = datasets
    enc_s = {"input_ids": clean.toks[:1], "attention_mask": torch.ones_like(clean.toks[:1])}
    enc_n = {"input_ids": alternative.toks[:1], "attention_mask": torch.ones_like(alternative.toks[:1])}
    target_ids = torch.tensor(
        [[clean.correct_tokenIDs[0], clean.correct_tokenIDs[0]]]
    )  # (1, 2), query.target_tokens is (1, 1)
    with pytest.raises(ValueError, match="target_ids must have shape"):
        LLMSampler(model, query, sites["logits"], enc_s=enc_s, enc_n=enc_n, target_ids=target_ids, tokenizer=tokenizer)


def test_base_factual_is_the_default_and_matches_explicit_factual(sampler):
    """Regression guard for the default of ``base``."""
    masks = independent_bernoulli_masks(sampler.sites, 5)
    pyro.set_rng_seed(0)
    omitted = sampler.sample(masks)
    pyro.set_rng_seed(0)
    explicit = sampler.sample(masks, base="factual")
    torch.testing.assert_close(omitted.logits, explicit.logits)


def test_base_alternative_all_zero_matches_alternative_activations(sampler, sites):
    """With every mask off, base="alternative" reproduces the alternative-prompt pass."""
    n_s, values = _independent_no_grad_forward(sampler)
    zero_masks = {site: torch.zeros(1) for site in sampler.sites}
    result = sampler.sample(zero_masks, base="alternative")
    expected = values[sites["logits"]][n_s:].squeeze(1)
    torch.testing.assert_close(result.logits[0], expected, atol=1e-3, rtol=1e-4)


def test_base_alternative_candidate_forces_clean_value(sampler, sites):
    """The reverse of base="factual", where candidate mask=1 forces alternative[site]."""
    site = sites["primary"]
    clean_vals = sampler.clean()
    masks = {s: (torch.ones(1) if s == site else torch.zeros(1)) for s in sampler.sites}

    result = sampler.sample(masks, base="alternative", trace=True)
    actual = site_value(result, site, world=0, shape=clean_vals[site].shape)
    torch.testing.assert_close(actual, clean_vals[site], atol=1e-3, rtol=1e-4)


def test_base_alternative_witness_pins_to_alternative_value(model, tokenizer, datasets, sites):
    """The reverse of base="factual", where witness mask=1 pins to clean[site]."""
    base_site, primary = sites["base"], sites["primary"]
    witness_sampler = _build_sampler(
        model, tokenizer, datasets, sites, candidates=[base_site], witnesses=[primary], n_pairs=1
    )
    clean_vals, alternative_vals = witness_sampler.clean(), witness_sampler.alternative()

    result = witness_sampler.sample(
        {base_site: torch.tensor([1.0])},
        witness_masks={primary: torch.tensor([1.0])},
        base="alternative",
        trace=True,
    )
    actual = site_value(result, primary, world=0, shape=alternative_vals[primary].shape)

    tol = {"atol": 1e-3, "rtol": 1e-4}
    torch.testing.assert_close(actual, alternative_vals[primary], **tol)
    assert not torch.allclose(actual, clean_vals[primary], **tol)


def test_base_rejects_invalid_value(sampler):
    masks = {site: torch.zeros(1) for site in sampler.sites}
    with pytest.raises(ValueError, match="base must be 'factual', 'alternative', or 'both'"):
        sampler.sample(masks, base="FACTUAL")


def test_base_alternative_respects_batch_size_subsampling(sampler, sites):
    """Under base="alternative", batch_size must slice enc_n as well as enc_s, or
    the forward pass runs on rows that do not match the sliced activations."""
    assert sampler.n_pairs > 2, "test needs a pool bigger than the subsample"
    zero_masks = {site: torch.zeros(1) for site in sampler.sites}

    result = sampler.sample(zero_masks, base="alternative", batch_size=2)

    assert result.batch_size == 2
    assert result.pair_indices is not None
    n_s, values = _independent_no_grad_forward(sampler)
    expected = values[sites["logits"]][n_s:].squeeze(1)[list(result.pair_indices)]
    torch.testing.assert_close(result.logits[0], expected, atol=1e-3, rtol=1e-4)


# ---------------------------------------------------------------------------
# base="both": one forward pass scoring both directions at once.
# ---------------------------------------------------------------------------


def test_base_both_returns_a_factual_alternative_pair(sampler):
    masks = independent_bernoulli_masks(sampler.sites, 3)
    result = sampler.sample(masks, base="both")
    assert isinstance(result, tuple)
    factual, alternative = result
    assert factual.batch_size == sampler.n_pairs
    assert alternative.batch_size == sampler.n_pairs
    assert factual.n_worlds == alternative.n_worlds == 3


def test_base_both_matches_two_separate_factual_and_alternative_calls(sampler):
    """base="both" scores both directions in one forward pass; with fixed masks it
    must equal separate base="factual" and base="alternative" calls."""
    masks = independent_bernoulli_masks(sampler.sites, 4)
    factual_both, alternative_both = sampler.sample(masks, base="both")
    factual_only = sampler.sample(masks, base="factual")
    alternative_only = sampler.sample(masks, base="alternative")

    tol = {"atol": 1e-3, "rtol": 1e-3}
    torch.testing.assert_close(factual_both.logits, factual_only.logits, **tol)
    torch.testing.assert_close(factual_both.target_logits, factual_only.target_logits, **tol)
    torch.testing.assert_close(alternative_both.logits, alternative_only.logits, **tol)
    torch.testing.assert_close(alternative_both.target_logits, alternative_only.target_logits, **tol)


def test_base_both_shares_indicators_and_pair_indices_between_the_two_halves(sampler):
    """One draw scored twice: indicators and pair_indices agree though the logits differ."""
    masks = independent_bernoulli_masks(sampler.sites, 3)
    factual, alternative = sampler.sample(masks, base="both", batch_size=2)
    for site in sampler.sites:
        torch.testing.assert_close(factual.candidate_indicators[site], alternative.candidate_indicators[site])
    assert factual.pair_indices == alternative.pair_indices


def test_base_both_trace_covers_both_halves(sampler):
    """Both halves come from one forward pass, so they share one trace and bwc."""
    masks = independent_bernoulli_masks(sampler.sites, 2)
    factual, alternative = sampler.sample(masks, base="both", trace=True)
    assert factual.trace is not None and factual.bwc is not None
    assert alternative.trace is not None and alternative.bwc is not None
    assert factual.trace is alternative.trace
    assert factual.bwc is alternative.bwc


# ---------------------------------------------------------------------------
# pair_indices: caller-supplied pairs in place of a random draw.
# ---------------------------------------------------------------------------


def test_pair_indices_uses_the_exact_caller_supplied_pairs(sampler, sites):
    assert sampler.n_pairs > 2, "test needs a pool bigger than the subsample"
    zero_masks = {site: torch.zeros(1) for site in sampler.sites}
    chosen = [0, 2]

    result = sampler.sample(zero_masks, pair_indices=chosen)

    assert result.batch_size == len(chosen)
    assert result.pair_indices == tuple(chosen)
    n_s, values = _independent_no_grad_forward(sampler)
    expected = values[sites["logits"]][:n_s].squeeze(1)[chosen]
    torch.testing.assert_close(result.logits[0], expected, atol=1e-3, rtol=1e-4)


def test_pair_indices_and_batch_size_are_mutually_exclusive(sampler):
    masks = {site: torch.zeros(1) for site in sampler.sites}
    with pytest.raises(ValueError, match="at most one of pair_indices"):
        sampler.sample(masks, pair_indices=[0], batch_size=1)


def test_pair_indices_combines_with_base_both(sampler):
    """Both halves use the same caller-chosen rows, as with batch_size."""
    assert sampler.n_pairs > 2, "test needs a pool bigger than the subsample"
    masks = independent_bernoulli_masks(sampler.sites, 2)
    chosen = [1, 0]

    factual, alternative = sampler.sample(masks, pair_indices=chosen, base="both")
    assert factual.batch_size == len(chosen)
    assert alternative.batch_size == len(chosen)
    assert factual.pair_indices == tuple(chosen) == alternative.pair_indices
