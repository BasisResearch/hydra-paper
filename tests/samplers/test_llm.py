import contextlib
import itertools

import pyro
import pyro.poutine as poutine
import pytest
import torch

from hydra.samplers.candidates import CausalCandidateSampler
from hydra.samplers.llm import LLMSampler, exhaustive_masks, independent_bernoulli_masks, sample_pair_indices
from hydra.utils.io import Query
from hydra.utils.ioi_dataset import make_ioi_dataset
from tests.samplers._support import build_llm_sampler, make_query, site_value
from tests.wrapper.models import TwoLayerModel

# Most tests here run against the real pretrained GPT-2 checkpoint via
# tests/samplers/conftest.py's session-scoped fixtures -- see tests/conftest.py's
# docstring for why every gpt2-dependent module needs the same xdist group.
pytestmark = [pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")]


def test_sampler_is_a_pyro_module(sampler):
    assert isinstance(sampler, pyro.nn.PyroModule)
    assert isinstance(sampler, torch.nn.Module)


def test_the_frozen_language_model_is_not_registered_as_parameters(sampler):
    """``self.pm`` wraps the LM in a plain ``HookedModel``, not an ``nn.Module``,
    so the LM's weights stay out of ``.parameters()``.

    Deliberate: nothing here trains the LM, and registering it would hand an
    optimizer millions of tensors to walk on every step.
    """
    assert list(sampler.parameters()) == []
    assert sampler.state_dict() == {}


def test_attached_learnable_state_is_registered(sampler, sites):
    """The reason for being a ``PyroModule``: a candidate sampler assigned onto
    it contributes its logits to ``.parameters()``, so an optimizer can find
    them without the caller tracking them separately.
    """
    sampler.candidates = CausalCandidateSampler(sites, k=2)
    try:
        params = dict(sampler.named_parameters())
        assert "candidates.logits" in params
        assert params["candidates.logits"].shape == (len(sites),)
    finally:
        del sampler.candidates  # module-scoped fixture: leave it as found


def test_wrapping_is_noop(model, sampler, tokenizer, datasets):
    """Chirhoized model must match plain model output absent any intervention."""
    star, _ = datasets
    enc_s = {
        "input_ids": star.toks[:1],
        "attention_mask": torch.ones_like(star.toks[:1]),
    }
    with torch.no_grad():
        plain_logits = model(**enc_s).logits
    with poutine.trace():
        wrapped_logits = sampler.pm(**enc_s).logits
    assert torch.equal(wrapped_logits, plain_logits)


def test_harvest_idempotent(sampler, sites):
    """Repeat harvest() must return the same cached tensor."""
    before = sampler.clean()[sites["primary"]]
    sampler.harvest()
    after = sampler.clean()[sites["primary"]]
    assert before is after


def test_harvest_scores_each_row_against_its_own_target_tokens(model, tokenizer, datasets, sites):
    """Two rows with genuinely different target tokens must each be scored
    against their own, not silently share one row's target across the whole
    batch -- the whole point of per-row target_tokens."""
    star, _ = datasets
    assert star.io_tokenIDs[0] != star.io_tokenIDs[1], "test needs two rows with distinct IO names"
    query = make_query(datasets, candidates=[sites["primary"]], n_pairs=2)
    llm_sampler = build_llm_sampler(model, tokenizer, datasets, query, sites["logits"])

    clean_vals, alternative_vals = llm_sampler.clean(), llm_sampler.alternative()
    n_s, values = _independent_no_grad_forward(llm_sampler)
    full_clean_logits = values[sites["logits"]][:n_s].squeeze(1)  # (2, vocab)
    full_alternative_logits = values[sites["logits"]][n_s:].squeeze(1)
    assert torch.equal(clean_vals["target_logits"][0, 0], full_clean_logits[0, star.io_tokenIDs[0]])
    assert torch.equal(clean_vals["target_logits"][1, 0], full_clean_logits[1, star.io_tokenIDs[1]])
    assert torch.equal(alternative_vals["target_logits"][0, 0], full_alternative_logits[0, star.io_tokenIDs[0]])
    assert torch.equal(alternative_vals["target_logits"][1, 0], full_alternative_logits[1, star.io_tokenIDs[1]])


def test_base_site_auto_resolves_for_a_registered_architecture(model, tokenizer, datasets, sites):
    """base_site defaults to None, which auto-resolves via resolve_base_site --
    harvested and chirhoized even though it is neither a candidate nor a
    witness in this query."""
    query = make_query(datasets, candidates=[sites["primary"]])
    sampler = build_llm_sampler(model, tokenizer, datasets, query, sites["logits"])
    assert sampler.base_site == sites["base"]
    assert sites["base"] not in sampler.sites
    assert sites["base"] in sampler._traced_sites
    assert sites["base"] in sampler.clean()
    assert sites["base"] in sampler.alternative()


def test_base_site_explicit_override_is_used_instead_of_auto_resolve(model, tokenizer, datasets, sites):
    query = make_query(datasets, candidates=[sites["primary"]])
    star, prime = datasets
    enc_s = {"input_ids": star.toks, "attention_mask": torch.ones_like(star.toks)}
    enc_n = {"input_ids": prime.toks, "attention_mask": torch.ones_like(prime.toks)}
    target_ids = torch.tensor([[tid] for tid in star.io_tokenIDs[: len(query.i_s)]])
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
    """TwoLayerModel's class is absent from BASE_SITE_REGISTRY -- auto-resolve
    must fail silently (no base site is a normal outcome, not an error)."""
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
    """Re-run harvest()'s exact trace-then-slice forward pass standalone, as an
    independent ground truth. Used both to check that no_grad()/clone()/dropping
    the full-vocab logits tensor changed retention only, never a single number,
    and (for ``logits_site``, which harvest() no longer pools by default) as the
    only remaining way to get its full-vocab value for a test assertion.

    ``no_grad=False`` runs the reference pass with gradient tracking enabled,
    for the one comparison that needs to confirm harvest()'s no_grad() output
    is bit-identical to a grad-enabled pass, not just to another no_grad
    pass -- a no_grad-vs-no_grad comparison alone can't tell no_grad() apart
    from a no-op."""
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
    """exhaustive_masks gives 2**n_sites worlds, one per distinct mask combo.

    The old pool design multiplied this by K alternatives; under the query's
    pairing every world already spans all pairs, so the world axis carries the
    intervention pattern alone.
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
    """The all-factual world must reproduce the untouched forward pass.

    ``logits_site`` is not itself a candidate/witness for the shared
    ``sampler`` fixture's query, so harvest() no longer pools its full-vocab
    value in ``clean()`` -- the expected value comes from an independent
    no_grad forward pass instead.
    """
    n_s, values = _independent_no_grad_forward(sampler)
    result = sampler.sample(exhaustive_masks(sampler.sites))

    clean = ~_indicators(result, sampler).bool().any(dim=1)
    assert clean.sum().item() == 1

    expected = values[sites["logits"]][:n_s].squeeze(1)  # (n_pairs, vocab)
    assert torch.allclose(result.logits[clean][0], expected, atol=1e-3, rtol=1e-4)


def test_alt_world_matches_an_independent_forward_pass(sampler, sites):
    """The all-alternative world must reproduce the paired alternative pass.

    See :func:`test_clean_world_matches_an_independent_forward_pass` on why
    the expected value comes from an independent forward pass rather than
    ``alternative()``.
    """
    n_s, values = _independent_no_grad_forward(sampler)
    result = sampler.sample(exhaustive_masks(sampler.sites))

    alt = _indicators(result, sampler).bool().all(dim=1)
    assert alt.sum().item() == 1

    expected = values[sites["logits"]][n_s:].squeeze(1)  # (n_pairs, vocab)
    assert torch.allclose(result.logits[alt][0], expected, atol=1e-3, rtol=1e-4)


def test_target_logits_are_a_slice_of_logits(sampler):
    """SampleResult cannot check this itself -- it has no token-id mapping."""
    result = sampler.sample(independent_bernoulli_masks(sampler.sites, 3))
    expected = result.logits.gather(2, sampler.target_ids.unsqueeze(0).expand(result.n_worlds, -1, -1))
    assert torch.equal(result.target_logits, expected)


def test_trace_defaults_to_absent(sampler):
    """trace/bwc are heavy (every site's value, every world) -- opt-in only."""
    result = sampler.sample(independent_bernoulli_masks(sampler.sites, 3))
    assert result.trace is None
    assert result.bwc is None


def test_trace_true_makes_a_selected_site_readable(sampler, sites):
    """A candidate forced on (mask=1) must read back as its own alternative
    activation (``alternative()[site]``) when the trace is requested."""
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
    """The default: no pooling/minibatching, every harvested pair is used,
    same as before batch_size existed."""
    result = sampler.sample(independent_bernoulli_masks(sampler.sites, 3))
    assert result.pair_indices is None
    assert result.batch_size == sampler.n_pairs


def test_batch_size_subsamples_the_harvested_pool(sampler, sites):
    """batch_size draws a subset of the harvested pool -- no new forward pass
    through the LM, just indexing into what harvest() already computed -- and
    each row must match that specific pair's own clean activation, not just
    have the right shape."""
    assert sampler.n_pairs > 2, "test needs a pool bigger than the subsample"
    zero_masks = {site: torch.zeros(1) for site in sampler.sites}

    result = sampler.sample(zero_masks, batch_size=2)

    assert result.batch_size == 2
    assert result.pair_indices is not None
    assert len(result.pair_indices) == 2
    assert len(set(result.pair_indices)) == 2
    assert all(0 <= i < sampler.n_pairs for i in result.pair_indices)

    # clean()[logits_site] isn't pooled by default (harvest() only keeps it
    # when logits_site doubles as a candidate/witness); an independent
    # no_grad forward pass is the ground truth for its full-vocab value
    # instead.
    n_s, values = _independent_no_grad_forward(sampler)
    expected = values[sites["logits"]][:n_s].squeeze(1)[list(result.pair_indices)]
    torch.testing.assert_close(result.logits[0], expected, atol=1e-3, rtol=1e-4)

    # target_logits must follow the same subsampled rows' OWN target ids, not
    # the full pool's -- a stale/full-width target_ids here would silently
    # score the wrong rows once batch_size no longer matches n_pairs.
    expected_target_ids = sampler.target_ids[list(result.pair_indices)]
    expected_target_logits = expected.gather(1, expected_target_ids)
    torch.testing.assert_close(result.target_logits[0], expected_target_logits, atol=1e-3, rtol=1e-4)


def _build_sampler(model, tokenizer, datasets, sites, candidates, witnesses, n_pairs=None):
    """A fresh LLMSampler over a hand-picked candidate/witness split, sharing
    the module-scoped model/tokenizer/dataset fixtures but harvesting its own
    trace -- needed whenever a test wants a site to play a role (witness) the
    shared ``sampler`` fixture's query doesn't give it."""
    query = make_query(datasets, candidates=candidates, witnesses=witnesses, n_pairs=n_pairs)
    return build_llm_sampler(model, tokenizer, datasets, query, sites["logits"])


def test_sample_with_candidates_witness_reverts_to_clean(model, tokenizer, datasets, sites):
    """A selected witness must revert to its own clean activation
    (``clean()[site]``), unlike a selected candidate, which jumps to the
    alternative (``alternative()[site]``). Checked directly against the
    site's realized value via ``sample(..., trace=True)``, not inferred
    indirectly from logits.
    """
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
    """A site can legally be both a candidate and a witness -- e.g. a
    candidate downstream of another candidate is a valid witness whenever it
    isn't itself the active one in that row. ``query.candidates`` and
    ``query.witnesses`` are pools; which role a site plays in a given row is
    decided by the two mask mappings, and the nested do() composition must
    resolve that per-row choice cleanly, with neither role silently
    clobbering the other.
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
    witness_masks = {primary: torch.tensor([0.0, 0.0, 1.0, 1.0])}  # rows 2,3: primary is an active witness instead

    result = s.sample(candidate_masks, witness_masks=witness_masks)

    # logits_site is not a candidate/witness here either, so its full-vocab
    # value must come from an independent forward pass -- see
    # test_clean_world_matches_an_independent_forward_pass.
    n_s, values = _independent_no_grad_forward(s)
    tol = {"atol": 1e-3, "rtol": 1e-4}
    expected_clean = values[sites["logits"]][:n_s].squeeze(1).expand(2, -1)  # (2, vocab)
    witness_active_logits = result.logits[2:].squeeze(1)  # (2, vocab)
    candidate_active_logits = result.logits[:2].squeeze(1)  # (2, vocab)

    # Witness-active rows: primary frozen to its own clean value, base clean,
    # backup inactive -- nothing at all is intervened, so this must exactly
    # reproduce the fully clean world.
    torch.testing.assert_close(witness_active_logits, expected_clean, **tol)

    # Candidate-active rows: primary patched to its alternative value -- must
    # differ from clean, proving the candidate action actually landed rather
    # than being overwritten by the (structurally inactive, mask=0) witness action.
    assert not torch.allclose(candidate_active_logits, expected_clean, **tol)


def test_witness_masks_none_is_a_true_no_op(sampler, sites):
    """witness_masks defaults to None -- omitting it, passing None explicitly,
    and passing {} must all produce identical results when query.witnesses is
    empty (as it is for the shared ``sampler`` fixture)."""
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
    """harvest()'s forward pass must run under torch.no_grad() -- nothing
    downstream ever differentiates through clean()/alternative(); sample()
    builds its own fresh graph for its mask-to-loss path via BatchedAction's
    blend."""
    for cache in (sampler.clean(), sampler.alternative()):
        for value in cache.values():
            if isinstance(value, torch.Tensor):
                assert value.requires_grad is False
                assert value.grad_fn is None


def test_harvest_values_match_an_independent_no_grad_forward_pass(sampler, sites):
    """Detaching and cloning must not change a single harvested number -- and
    neither must gating the forward pass itself with torch.no_grad(): compared
    against both a no_grad reference pass and a grad-enabled one, since only
    the latter can show that no_grad() didn't also change the NUMBERS, not
    just whether a graph got built."""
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
    """A learnable candidate mask's gradient flows through sample()'s own
    BatchedAction blend, not through clean()/alternative()'s (now detached)
    harvest-time graph -- so gating harvest()'s forward pass with no_grad()
    must not break loss.backward() on a downstream learnable sampler."""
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
    """``primary`` is a head+position-sliced site: ``dist.Delta(...).rsample()``
    aliases the sliced view of the full residual stream (see wrapper.py's
    ``_sample_tree``), so an un-cloned pool entry would still carry the whole
    parent activation's storage -- e.g. GPT-2's full 768-wide hidden state,
    not just this one 64-wide head. After harvest()'s ``.clone()``, the site's
    storage must be sized to the narrow (cloned) tensor only: ``clean()``/
    ``alternative()`` are themselves row-slices of that one clone (one for
    enc_s's rows, one for enc_n's), so together they account for its entire
    storage exactly."""
    clean_value = sampler.clean()[sites["primary"]]
    alt_value = sampler.alternative()[sites["primary"]]
    assert clean_value.untyped_storage().data_ptr() == alt_value.untyped_storage().data_ptr()

    storage_bytes = clean_value.untyped_storage().nbytes()
    narrow_clone_bytes = (clean_value.numel() + alt_value.numel()) * clean_value.element_size()
    assert storage_bytes == narrow_clone_bytes


def test_logits_site_is_not_pooled_when_not_a_candidate_or_witness(sampler, sites, query):
    """sample() reads the full-vocab shape via ``self._logits_event_dim``, not
    clean()/alternative()[logits_site]'s value, so the full-vocab tensor has
    no reason to be retained when logits_site is not itself a candidate or
    witness."""
    logits_site = sites["logits"]
    assert logits_site not in query.candidates
    assert logits_site not in query.witnesses
    assert logits_site not in sampler.clean()
    assert logits_site not in sampler.alternative()


def test_logits_event_dim_matches_the_full_tensor_ndim_it_replaces(sampler, sites):
    _, values = _independent_no_grad_forward(sampler)
    assert sampler._logits_event_dim == values[sites["logits"]].ndim


def test_logits_site_kept_when_also_a_candidate(model, tokenizer, datasets, sites):
    """Edge case: logits_site coinciding with a candidate/witness -- sample()
    still reads clean[logits_site]/alternative[logits_site] as a real
    intervention value in that case, so harvest() must not omit it the way
    it does by default."""
    logits_site = sites["logits"]
    s = _build_sampler(model, tokenizer, datasets, sites, candidates=[logits_site], witnesses=[], n_pairs=1)

    assert logits_site in s.clean()
    assert logits_site in s.alternative()

    n_s, values = _independent_no_grad_forward(s)
    assert torch.equal(s.clean()[logits_site], values[logits_site][:n_s])
    assert torch.equal(s.alternative()[logits_site], values[logits_site][n_s:])


def test_split_heads_none_default_is_noop(model, tokenizer, datasets, sites):
    """Passing split_heads=None must produce behavior identical to omitting it.

    Verified by checking that site_names match and sample-site count is identical
    for two identical samplers constructed with and without explicit split_heads=None.
    """
    query = make_query(datasets, candidates=[sites["base"], sites["primary"]], witnesses=[], n_pairs=1)
    logits_site = sites["logits"]

    # Sampler 1: constructed without passing split_heads (omitted, defaults to None)
    star, prime = datasets
    n_pairs = len(query.i_s)
    toks_s = star.toks[:n_pairs]
    toks_n = prime.toks[:n_pairs]
    enc_s = {"input_ids": toks_s, "attention_mask": torch.ones_like(toks_s)}
    enc_n = {"input_ids": toks_n, "attention_mask": torch.ones_like(toks_n)}
    target_ids = torch.tensor([[star.io_tokenIDs[0]]])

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

    # Sampler 2: constructed with explicit split_heads=None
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

    # Both must have identical traced sites
    assert sampler_default._traced_sites == sampler_explicit_none._traced_sites

    # Both must produce the same trace-site count (same number of pyro.sample sites).
    # Count ALL sample sites in the trace (not just the harvested ones), which
    # directly verifies that omitting split_heads and passing split_heads=None
    # produce identical traced site counts.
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
    """Passing split_heads={\"site:in\": None} must disable head-splitting for
    that site, resulting in fewer traced sites than the default case.

    Uses a simpler query without head-sliced sites to isolate the effect of
    disabling head-splitting: the unsliced site itself (e.g., \"c_proj:in\")
    will always appear, but with default split_heads we get additional per-head
    sites that disappear when split_heads disables head-splitting.
    """
    # Use a query with the unsliced c_proj site, not the head-sliced version
    c_proj_unsliced = "transformer.h.9.attn.c_proj:in"
    query = make_query(
        datasets,
        candidates=["transformer.h.0:in", c_proj_unsliced],
        witnesses=[],
        n_pairs=1,
    )
    logits_site = sites["logits"]

    # Prepare shared inputs
    star, prime = datasets
    n_pairs = len(query.i_s)
    toks_s = star.toks[:n_pairs]
    toks_n = prime.toks[:n_pairs]
    enc_s = {"input_ids": toks_s, "attention_mask": torch.ones_like(toks_s)}
    enc_n = {"input_ids": toks_n, "attention_mask": torch.ones_like(toks_n)}
    target_ids = torch.tensor([[star.io_tokenIDs[0]]])

    # Sampler 1: default behavior (head-splitting enabled for c_proj)
    sampler_default = LLMSampler(
        model,
        query,
        logits_site,
        enc_s=enc_s,
        enc_n=enc_n,
        target_ids=target_ids,
        tokenizer=tokenizer,
    )

    # Sampler 2: with split_heads={c_proj:in: None} to disable head-splitting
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

    # Count ALL sample sites in the trace (not just the harvested ones), which
    # reflects the actual head-splitting effect
    batch = {k: torch.cat([enc_s[k], enc_n[k]], dim=0) for k in enc_s}

    with torch.no_grad(), poutine.trace() as tr_default:
        sampler_default.pm(**batch)
    default_all_sites = [name for name, node in tr_default.trace.nodes.items() if node["type"] == "sample"]

    with torch.no_grad(), poutine.trace() as tr_no_heads:
        sampler_no_heads.pm(**batch)
    no_heads_all_sites = [name for name, node in tr_no_heads.trace.nodes.items() if node["type"] == "sample"]

    default_site_count = len(default_all_sites)
    no_heads_site_count = len(no_heads_all_sites)

    # The no-heads version must have fewer sites than the default (head-split) version
    # because head-splitting creates extra sites for each head (1 + n_heads total vs 1 alone)
    assert no_heads_site_count < default_site_count


def test_batch_size_subbatch_matches_a_fresh_smaller_harvest(model, tokenizer, datasets, sites):
    """The real correctness bar: subbatching an existing, larger harvest by
    `batch_size` must reproduce exactly what a second, independently-constructed
    `LLMSampler` -- harvested on only the drawn pair_indices' prompts -- would
    produce. Also checks that the returned SampleResult's batch axis is sized
    to `batch_size`, not the full harvested pool.
    """
    candidate_site, logits_site = sites["primary"], sites["logits"]
    star, prime = datasets

    full_query = make_query((star, prime), candidates=[candidate_site])
    full_sampler = build_llm_sampler(model, tokenizer, (star, prime), full_query, logits_site)
    pool_size = full_sampler.n_pairs

    masks = independent_bernoulli_masks([candidate_site], 3)
    subbatched = full_sampler.sample(masks, batch_size=3)
    assert subbatched.pair_indices is not None
    pair_indices = torch.tensor(subbatched.pair_indices)
    assert len(pair_indices) < pool_size

    # A second sampler harvested on only the drawn pair_indices' prompts,
    # built by indexing the dataset's own tensors/lists directly (never via
    # HydraDataset.__getitem__, which fully re-tokenizes on every call).
    sub_query = Query(
        i_s=[full_query.i_s[i] for i in pair_indices.tolist()],
        i_n=[full_query.i_n[i] for i in pair_indices.tolist()],
        candidates=[candidate_site],
        witnesses=[],
        target_tokens=[full_query.target_tokens[i] for i in pair_indices.tolist()],
    )
    toks_s, toks_n = star.toks[pair_indices], prime.toks[pair_indices]
    enc_s = {"input_ids": toks_s, "attention_mask": torch.ones_like(toks_s)}
    enc_n = {"input_ids": toks_n, "attention_mask": torch.ones_like(toks_n)}
    target_ids = torch.tensor([[star.io_tokenIDs[i]] for i in pair_indices.tolist()])
    small_sampler = LLMSampler(
        model, sub_query, logits_site, enc_s=enc_s, enc_n=enc_n, target_ids=target_ids, tokenizer=tokenizer
    )
    small_sampler.harvest()

    fresh = small_sampler.sample(masks)

    assert subbatched.batch_size == len(pair_indices) == fresh.batch_size
    assert full_sampler.n_pairs == pool_size  # the harvested pool's own size is untouched by batch_size

    tol = {"atol": 1e-3, "rtol": 1e-4}
    torch.testing.assert_close(subbatched.logits, fresh.logits, **tol)


def test_batch_size_subbatch_forwards_only_the_requested_rows(model, tokenizer, sites):
    """sample() must not force every call to forward the *entire* harvested
    pool: the property that actually matters -- cost tracks `batch_size`, not
    the harvested pool size -- is checked directly here by spying on the row
    count `self.pm` is actually called with, rather than via wall-clock
    timing (12 real GPT-2 forward passes, slow and load-sensitive on a
    contended runner).
    """
    star, prime = make_ioi_dataset(N=40, tokenizer=tokenizer, seed=7)
    query = make_query((star, prime), candidates=[sites["primary"]])
    big_sampler = build_llm_sampler(model, tokenizer, (star, prime), query, sites["logits"])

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
# Error paths: sample()'s own documented :raises contracts
# ---------------------------------------------------------------------------


def test_sample_raises_on_missing_candidate_mask(sampler):
    masks = independent_bernoulli_masks(sampler.sites, 3)
    del masks[sampler.sites[0]]
    with pytest.raises(ValueError, match="candidate_masks must cover exactly query.candidates"):
        sampler.sample(masks)


def test_sample_raises_on_extra_candidate_mask(sampler):
    masks = independent_bernoulli_masks(sampler.sites, 3)
    masks["not_a_real_site"] = torch.zeros(3)
    with pytest.raises(ValueError, match="candidate_masks must cover exactly query.candidates"):
        sampler.sample(masks)


def test_sample_raises_on_unexpected_witness_mask(sampler, sites):
    """query.witnesses is empty for the shared ``sampler`` fixture, so any
    non-empty witness_masks is already "extra"."""
    masks = independent_bernoulli_masks(sampler.sites, 3)
    with pytest.raises(ValueError, match="witness_masks must cover exactly query.witnesses"):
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
    star, prime = datasets
    enc_s = {"input_ids": star.toks[:1], "attention_mask": torch.ones_like(star.toks[:1])}
    enc_n = {"input_ids": prime.toks[:1], "attention_mask": torch.ones_like(prime.toks[:1])}
    target_ids = torch.tensor([[star.io_tokenIDs[0]]])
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
    star, prime = datasets
    enc_s = {"input_ids": star.toks[:2], "attention_mask": torch.ones_like(star.toks[:2])}
    enc_n = {"input_ids": prime.toks[:1], "attention_mask": torch.ones_like(prime.toks[:1])}  # 1 row, query pairs 2
    target_ids = torch.tensor([[tid] for tid in star.io_tokenIDs[:2]])
    with pytest.raises(ValueError, match="enc_n has"):
        LLMSampler(model, query, sites["logits"], enc_s=enc_s, enc_n=enc_n, target_ids=target_ids, tokenizer=tokenizer)


def test_init_raises_on_enc_sequence_length_mismatch(model, tokenizer, datasets, sites):
    query = make_query(datasets, candidates=[sites["primary"]], n_pairs=1)
    star, prime = datasets
    enc_s = {"input_ids": star.toks[:1], "attention_mask": torch.ones_like(star.toks[:1])}
    shorter = prime.toks[:1, :-1]
    enc_n = {"input_ids": shorter, "attention_mask": torch.ones_like(shorter)}
    target_ids = torch.tensor([[star.io_tokenIDs[0]]])
    with pytest.raises(ValueError, match="same sequence length"):
        LLMSampler(model, query, sites["logits"], enc_s=enc_s, enc_n=enc_n, target_ids=target_ids, tokenizer=tokenizer)


def test_init_raises_on_target_ids_shape_mismatch(model, tokenizer, datasets, sites):
    query = make_query(datasets, candidates=[sites["primary"]], n_pairs=1, target_tokens=[["io"]])
    star, prime = datasets
    enc_s = {"input_ids": star.toks[:1], "attention_mask": torch.ones_like(star.toks[:1])}
    enc_n = {"input_ids": prime.toks[:1], "attention_mask": torch.ones_like(prime.toks[:1])}
    target_ids = torch.tensor([[star.io_tokenIDs[0], star.io_tokenIDs[0]]])  # (1, 2), query.target_tokens is (1, 1)
    with pytest.raises(ValueError, match="target_ids must have shape"):
        LLMSampler(model, query, sites["logits"], enc_s=enc_s, enc_n=enc_n, target_ids=target_ids, tokenizer=tokenizer)


def test_base_factual_is_the_default_and_matches_explicit_factual(sampler):
    """base defaults to "factual"; passing it explicitly must be identical --
    a pure regression guard for the new parameter's default."""
    masks = independent_bernoulli_masks(sampler.sites, 5)
    pyro.set_rng_seed(0)
    omitted = sampler.sample(masks)
    pyro.set_rng_seed(0)
    explicit = sampler.sample(masks, base="factual")
    torch.testing.assert_close(omitted.logits, explicit.logits)


def test_base_alternative_all_zero_matches_alternative_activations(sampler, sites):
    """base="alternative" with every mask off must reproduce the untouched
    alternative-prompt pass -- the mirror of test_alt_world_matches_alternative_activations."""
    n_s, values = _independent_no_grad_forward(sampler)
    zero_masks = {site: torch.zeros(1) for site in sampler.sites}
    result = sampler.sample(zero_masks, base="alternative")
    expected = values[sites["logits"]][n_s:].squeeze(1)
    torch.testing.assert_close(result.logits[0], expected, atol=1e-3, rtol=1e-4)


def test_base_alternative_candidate_forces_clean_value(sampler, sites):
    """Under base="alternative", a candidate mask=1 must force its site to
    its own CLEAN value clean[site] -- the flipped mirror of base="factual",
    where mask=1 forces alternative[site] instead."""
    site = sites["primary"]
    clean_vals = sampler.clean()
    masks = {s: (torch.ones(1) if s == site else torch.zeros(1)) for s in sampler.sites}

    result = sampler.sample(masks, base="alternative", trace=True)
    actual = site_value(result, site, world=0, shape=clean_vals[site].shape)
    torch.testing.assert_close(actual, clean_vals[site], atol=1e-3, rtol=1e-4)


def test_base_alternative_witness_pins_to_alternative_value(model, tokenizer, datasets, sites):
    """Under base="alternative", a witness mask=1 must pin its site to its
    own ALTERNATIVE value alternative[site] -- the flipped mirror of
    base="factual", where witness mask=1 pins to clean[site] instead."""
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
    """batch_size subsampling must slice enc_n (not just enc_s) when
    base="alternative" -- otherwise the forward pass would run on the wrong
    rows relative to the sliced clean/alternative activations."""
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
    """base="both" must be a pure batching optimization -- scoring both
    directions in one forward pass -- not a different computation. Given the
    same fixed masks (no randomness once masks are fixed), it must reproduce
    exactly what two separate base="factual"/base="alternative" calls
    produce."""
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
    """One shared draw scored twice: the factual and alternative halves must
    report the exact same candidate/witness indicators and pair_indices,
    even though their logits differ."""
    masks = independent_bernoulli_masks(sampler.sites, 3)
    factual, alternative = sampler.sample(masks, base="both", batch_size=2)
    for site in sampler.sites:
        torch.testing.assert_close(factual.candidate_indicators[site], alternative.candidate_indicators[site])
    assert factual.pair_indices == alternative.pair_indices


def test_base_both_trace_covers_both_halves(sampler):
    """trace=True together with base="both" must still attach a usable
    trace/bwc -- both halves came from the same underlying forward pass."""
    masks = independent_bernoulli_masks(sampler.sites, 2)
    factual, alternative = sampler.sample(masks, base="both", trace=True)
    assert factual.trace is not None and factual.bwc is not None
    assert alternative.trace is not None and alternative.bwc is not None
    # Same underlying trace/bwc object -- one forward pass, not two.
    assert factual.trace is alternative.trace
    assert factual.bwc is alternative.bwc


# ---------------------------------------------------------------------------
# pair_indices: exact caller-supplied pairs, instead of a fresh random draw.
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
    """pair_indices must compose with base="both" the same way batch_size
    does: the doubled pair axis is built from the SAME caller-chosen rows on
    both halves, not two independent selections."""
    assert sampler.n_pairs > 2, "test needs a pool bigger than the subsample"
    masks = independent_bernoulli_masks(sampler.sites, 2)
    chosen = [1, 0]

    factual, alternative = sampler.sample(masks, pair_indices=chosen, base="both")
    assert factual.batch_size == len(chosen)
    assert alternative.batch_size == len(chosen)
    assert factual.pair_indices == tuple(chosen) == alternative.pair_indices
