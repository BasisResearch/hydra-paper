import pyro.poutine as poutine
import pytest
import torch
from chirho.counterfactual.handlers.counterfactual import BatchedWorldCounterfactual
from chirho.interventional.handlers import do
from pyro.poutine.trace_struct import Trace

from hydra.models.toy import ToyGPT
from hydra.utils.io import Query, SampleResult
from hydra.utils.wrapper import as_pyro_model


def _valid_query_kwargs() -> dict:
    return {
        "i_s": ["factual sentence one", "factual sentence two"],
        "i_n": ["alternative sentence one", "alternative sentence two"],
        "candidates": ["blocks.0.attn.c_proj:in"],
        "witnesses": ["blocks.1.mlp.c_proj:out"],
        "target_tokens": [["tok0", "tok1"], ["tok0", "tok1"]],
    }


def test_query_constructs_with_valid_fields() -> None:
    query = Query(**_valid_query_kwargs())
    assert query.i_s == ("factual sentence one", "factual sentence two")
    assert query.i_n == ("alternative sentence one", "alternative sentence two")
    assert query.candidates == ("blocks.0.attn.c_proj:in",)
    assert query.witnesses == ("blocks.1.mlp.c_proj:out",)
    assert query.target_tokens == (("tok0", "tok1"), ("tok0", "tok1"))


def test_query_normalizes_sequence_fields_to_tuples() -> None:
    """frozen=True promises immutability; storing whatever sequence type the
    caller passed (typically a mutable list) would leave that promise -- and
    hashability -- resting on the caller's choice rather than the dataclass's."""
    query = Query(**_valid_query_kwargs())
    assert isinstance(query.i_s, tuple)
    assert isinstance(query.i_n, tuple)
    assert isinstance(query.candidates, tuple)
    assert isinstance(query.witnesses, tuple)
    assert isinstance(query.target_tokens, tuple)
    hash(query)  # must not raise

    other = Query(**_valid_query_kwargs())
    assert query == other
    assert hash(query) == hash(other)


def test_query_allows_empty_witnesses() -> None:
    kwargs = _valid_query_kwargs()
    kwargs["witnesses"] = []
    query = Query(**kwargs)
    assert query.witnesses == ()


def test_query_rejects_mismatched_i_s_i_n_lengths() -> None:
    kwargs = _valid_query_kwargs()
    kwargs["i_n"] = ["only one alternative"]
    with pytest.raises(ValueError, match="i_s and i_n"):
        Query(**kwargs)


def test_query_rejects_empty_i_s() -> None:
    kwargs = _valid_query_kwargs()
    kwargs["i_s"] = []
    kwargs["i_n"] = []
    with pytest.raises(ValueError, match="i_s and i_n"):
        Query(**kwargs)


def test_query_rejects_empty_candidates() -> None:
    kwargs = _valid_query_kwargs()
    kwargs["candidates"] = []
    with pytest.raises(ValueError, match="candidates"):
        Query(**kwargs)


def test_query_rejects_empty_target_tokens() -> None:
    kwargs = _valid_query_kwargs()
    kwargs["target_tokens"] = []
    with pytest.raises(ValueError, match="one entry per i_s pair"):
        Query(**kwargs)


def test_query_rejects_target_tokens_rows_of_unequal_length() -> None:
    kwargs = _valid_query_kwargs()
    kwargs["target_tokens"] = [["tok0", "tok1"], ["tok0"]]
    with pytest.raises(ValueError, match="same, non-empty length"):
        Query(**kwargs)


def test_query_rejects_empty_target_tokens_row() -> None:
    kwargs = _valid_query_kwargs()
    kwargs["target_tokens"] = [[], []]
    with pytest.raises(ValueError, match="same, non-empty length"):
        Query(**kwargs)


def test_query_rejects_a_flat_target_tokens_sequence() -> None:
    """A bare str is itself iterable (as its own characters) -- passing a
    flat Sequence[str] where a per-pair Sequence[Sequence[str]] is expected
    must raise clearly, not silently split each row into characters."""
    kwargs = _valid_query_kwargs()
    kwargs["target_tokens"] = ["tok0", "tok1"]
    with pytest.raises(ValueError, match="flat sequence of strings"):
        Query(**kwargs)


def test_query_allows_overlapping_candidates_and_witnesses() -> None:
    """A site can be downstream of another candidate -- and so a legitimate
    witness -- while also being a candidate in its own right. Which role it
    plays in a given world is a per-row mask choice, not something Query
    resolves, so the pools are allowed to overlap."""
    kwargs = _valid_query_kwargs()
    shared_site = kwargs["candidates"][0]
    kwargs["witnesses"] = [shared_site, "blocks.1.mlp.c_proj:out"]
    query = Query(**kwargs)
    assert shared_site in query.candidates
    assert shared_site in query.witnesses


def _valid_sample_result_kwargs() -> dict:
    query = Query(**_valid_query_kwargs())
    n_worlds, batch_size, n_targets, vocab_size = 3, 2, 2, 6
    return {
        "query": query,
        "candidate_indicators": {
            "blocks.0.attn.c_proj:in": torch.tensor([0.0, 1.0, 1.0]),
        },
        "witness_indicators": {
            "blocks.1.mlp.c_proj:out": torch.tensor([0.0, 0.0, 1.0]),
        },
        "logits": torch.zeros(n_worlds, batch_size, vocab_size),
        "target_logits": torch.zeros(n_worlds, batch_size, n_targets),
    }


def test_sample_result_constructs_with_valid_fields() -> None:
    result = SampleResult(**_valid_sample_result_kwargs())
    assert result.n_worlds == 3
    assert result.batch_size == 2
    assert result.vocab_size == 6


def test_sample_result_equality_is_by_identity_and_does_not_raise() -> None:
    """The dataclass-generated __eq__ would compare fields via tuple equality,
    and tensor1 == tensor2 on a multi-element tensor returns an elementwise
    bool tensor rather than one bool -- the tuple comparison then raises
    trying to coerce it. eq=False falls back to identity comparison instead,
    same as any object with no custom __eq__."""
    kwargs = _valid_sample_result_kwargs()
    a = SampleResult(**kwargs)
    b = SampleResult(**kwargs)
    assert a == a
    assert a != b
    assert hash(a) is not None


def test_sample_result_allows_empty_witness_indicators() -> None:
    kwargs = _valid_query_kwargs()
    kwargs["witnesses"] = []
    query = Query(**kwargs)
    result = SampleResult(
        query=query,
        candidate_indicators={"blocks.0.attn.c_proj:in": torch.tensor([0.0, 1.0, 1.0])},
        witness_indicators={},
        logits=torch.zeros(3, 2, 6),
        target_logits=torch.zeros(3, 2, 2),
    )
    assert result.witness_indicators == {}


def test_sample_result_rejects_non_3d_logits() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["logits"] = torch.zeros(3, 2)  # missing the vocabulary axis
    with pytest.raises(ValueError, match="logits must be 3-dimensional"):
        SampleResult(**kwargs)


def test_sample_result_rejects_logits_batch_size_mismatching_query() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["logits"] = torch.zeros(3, 5, 6)  # batch_size 5, but query.i_s has 2
    with pytest.raises(ValueError, match="logits batch axis"):
        SampleResult(**kwargs)


def test_sample_result_rejects_vocab_smaller_than_target_tokens() -> None:
    # target_logits is meant to be a column slice of logits, so a vocabulary
    # narrower than the target set cannot possibly be consistent with it.
    kwargs = _valid_sample_result_kwargs()
    kwargs["logits"] = torch.zeros(3, 2, 1)  # vocab of 1, but 2 target tokens
    with pytest.raises(ValueError, match="smaller than the number of target"):
        SampleResult(**kwargs)


def test_sample_result_rejects_logits_and_target_logits_disagreeing_on_n_worlds() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["target_logits"] = torch.zeros(4, 2, 2)  # 4 worlds, but logits has 3
    with pytest.raises(ValueError, match="target_logits must have shape"):
        SampleResult(**kwargs)


def test_sample_result_rejects_missing_candidate_indicator() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["candidate_indicators"] = {}
    with pytest.raises(ValueError, match="candidate_indicators"):
        SampleResult(**kwargs)


def test_sample_result_rejects_extra_candidate_indicator() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["candidate_indicators"] = {
        "blocks.0.attn.c_proj:in": torch.tensor([0.0, 1.0, 1.0]),
        "unexpected.site:in": torch.tensor([0.0, 1.0, 1.0]),
    }
    with pytest.raises(ValueError, match="candidate_indicators"):
        SampleResult(**kwargs)


def test_sample_result_rejects_missing_witness_indicator() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["witness_indicators"] = {}
    with pytest.raises(ValueError, match="witness_indicators"):
        SampleResult(**kwargs)


def test_sample_result_rejects_extra_witness_indicator() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["witness_indicators"] = {
        "blocks.1.mlp.c_proj:out": torch.tensor([0.0, 0.0, 1.0]),
        "unexpected.site:out": torch.tensor([0.0, 0.0, 1.0]),
    }
    with pytest.raises(ValueError, match="witness_indicators"):
        SampleResult(**kwargs)


def test_sample_result_rejects_wrong_length_indicator_tensor() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["candidate_indicators"] = {
        "blocks.0.attn.c_proj:in": torch.tensor([0.0, 1.0]),  # length 2, not 3
    }
    with pytest.raises(ValueError, match="n_worlds"):
        SampleResult(**kwargs)


def test_sample_result_rejects_non_floating_indicator_tensor() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["candidate_indicators"] = {
        "blocks.0.attn.c_proj:in": torch.tensor([0, 1, 1]),  # int64, not floating
    }
    with pytest.raises(ValueError, match="dtype"):
        SampleResult(**kwargs)


def test_sample_result_rejects_bool_indicator_tensor() -> None:
    """A bool mask can't carry a gradient back to a learnable sampler's
    logits -- straight-through masks must stay float, never detached to
    bool."""
    kwargs = _valid_sample_result_kwargs()
    kwargs["candidate_indicators"] = {
        "blocks.0.attn.c_proj:in": torch.tensor([False, True, True]),
    }
    with pytest.raises(ValueError, match="floating dtype"):
        SampleResult(**kwargs)


def test_sample_result_rejects_trace_without_bwc() -> None:
    """bwc cannot be reconstructed from trace alone -- see the SampleResult
    docstring's note on why the two fields must travel together."""
    kwargs = _valid_sample_result_kwargs()
    kwargs["trace"] = Trace()
    with pytest.raises(ValueError, match="trace and bwc must both be set"):
        SampleResult(**kwargs)


def test_sample_result_rejects_bwc_without_trace() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["bwc"] = BatchedWorldCounterfactual()
    with pytest.raises(ValueError, match="trace and bwc must both be set"):
        SampleResult(**kwargs)


def test_sample_result_accepts_a_subsampled_pair_indices() -> None:
    """A sampler that only ran a subset of a larger harvested pool this call
    attaches which rows of query.i_s/i_n that subset came from, rather than
    query itself shrinking to match."""
    kwargs = _valid_sample_result_kwargs()
    kwargs["logits"] = torch.zeros(3, 1, 6)
    kwargs["target_logits"] = torch.zeros(3, 1, 2)
    kwargs["pair_indices"] = [1]
    result = SampleResult(**kwargs)
    assert result.pair_indices == (1,)
    assert result.batch_size == 1
    assert len(result.query.i_s) == 2  # query still describes the whole pool


def test_sample_result_rejects_pair_indices_with_duplicates() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["logits"] = torch.zeros(3, 2, 6)
    kwargs["target_logits"] = torch.zeros(3, 2, 2)
    kwargs["pair_indices"] = [0, 0]
    with pytest.raises(ValueError, match="duplicates"):
        SampleResult(**kwargs)


def test_sample_result_rejects_out_of_range_pair_indices() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["logits"] = torch.zeros(3, 1, 6)
    kwargs["target_logits"] = torch.zeros(3, 1, 2)
    kwargs["pair_indices"] = [5]  # query.i_s only has 2 entries
    with pytest.raises(ValueError, match="out of range"):
        SampleResult(**kwargs)


def test_sample_result_rejects_pair_indices_length_mismatching_batch_size() -> None:
    kwargs = _valid_sample_result_kwargs()  # logits batch axis is 2
    kwargs["pair_indices"] = [0]  # only one index for a batch of 2
    with pytest.raises(ValueError, match="logits batch axis must match the pair count"):
        SampleResult(**kwargs)


def test_sample_result_rejects_negative_pair_indices() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["logits"] = torch.zeros(3, 1, 6)
    kwargs["target_logits"] = torch.zeros(3, 1, 2)
    kwargs["pair_indices"] = [-1]
    with pytest.raises(ValueError, match="out of range"):
        SampleResult(**kwargs)


def test_sample_result_rejects_pair_indices_with_more_than_two_dims() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["pair_indices"] = torch.zeros(3, 2, 1, dtype=torch.long)
    with pytest.raises(ValueError, match="1D .* or 2D"):
        SampleResult(**kwargs)


def test_sample_result_accepts_pair_indices_as_a_bare_tensor() -> None:
    """1D pair_indices need not be a plain Python sequence -- a caller
    handing back a tensor directly (e.g. from torch.randperm) must work
    exactly like the equivalent list."""
    kwargs = _valid_sample_result_kwargs()
    kwargs["logits"] = torch.zeros(3, 1, 6)
    kwargs["target_logits"] = torch.zeros(3, 1, 2)
    kwargs["pair_indices"] = torch.tensor([1])
    result = SampleResult(**kwargs)
    assert result.pair_indices == (1,)


# ---------------------------------------------------------------------------
# 2D pair_indices: one subsample per world, e.g. what SampleResult.concat()
# produces out of several single-shared-subsample chunks.
# ---------------------------------------------------------------------------


def test_sample_result_accepts_2d_pair_indices_one_row_per_world() -> None:
    kwargs = _valid_sample_result_kwargs()  # n_worlds=3, batch_size=2
    kwargs["pair_indices"] = torch.tensor([[0, 1], [1, 0], [0, 1]])
    result = SampleResult(**kwargs)
    assert isinstance(result.pair_indices, torch.Tensor)
    torch.testing.assert_close(result.pair_indices, torch.tensor([[0, 1], [1, 0], [0, 1]]))


def test_sample_result_allows_duplicate_pair_indices_across_different_worlds() -> None:
    """Different worlds routinely reuse the same pairs -- only duplicates
    WITHIN one world's own row are forbidden."""
    kwargs = _valid_sample_result_kwargs()
    kwargs["pair_indices"] = torch.tensor([[0, 1], [0, 1], [0, 1]])
    SampleResult(**kwargs)  # must not raise


def test_sample_result_rejects_2d_pair_indices_with_duplicates_within_a_world() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["pair_indices"] = torch.tensor([[0, 1], [0, 0], [0, 1]])
    with pytest.raises(ValueError, match="duplicates"):
        SampleResult(**kwargs)


def test_sample_result_rejects_2d_pair_indices_wrong_n_worlds() -> None:
    """The 2D shape's first dim must match n_worlds exactly, not just be
    broadcastable to it -- a mismatch here means pair_indices was built for
    a different-sized batch of worlds than logits actually holds."""
    kwargs = _valid_sample_result_kwargs()  # n_worlds=3
    kwargs["pair_indices"] = torch.tensor([[0, 1], [1, 0]])  # only 2 rows
    with pytest.raises(ValueError, match="must match n_worlds"):
        SampleResult(**kwargs)


def test_sample_result_rejects_out_of_range_2d_pair_indices() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["pair_indices"] = torch.tensor([[0, 1], [0, 5], [0, 1]])  # query.i_s only has 2 entries
    with pytest.raises(ValueError, match="out of range"):
        SampleResult(**kwargs)


# ---------------------------------------------------------------------------
# SampleResult.concat(): stitching consecutive world-axis chunks together,
# e.g. PCI.sample()'s world_batch_size chunking.
# ---------------------------------------------------------------------------


def _chunk(query: Query, *, n_worlds: int, candidate_value: float, pair_indices=None) -> SampleResult:
    """A minimal, internally-consistent one-candidate/one-witness chunk over
    ``query``'s 2-pair pool -- every field filled with a distinct, easily
    traceable value so concat() ordering can be checked precisely."""
    if pair_indices is None:
        batch_size = 2
    else:
        arr = pair_indices if isinstance(pair_indices, torch.Tensor) else torch.as_tensor(pair_indices)
        batch_size = arr.shape[-1]
    return SampleResult(
        query=query,
        candidate_indicators={"blocks.0.attn.c_proj:in": torch.full((n_worlds,), candidate_value)},
        witness_indicators={"blocks.1.mlp.c_proj:out": torch.zeros(n_worlds)},
        pair_indices=pair_indices,
        logits=torch.full((n_worlds, batch_size, 6), candidate_value),
        target_logits=torch.full((n_worlds, batch_size, 2), candidate_value),
    )


def test_concat_stacks_along_the_world_axis_in_order() -> None:
    query = Query(**_valid_query_kwargs())
    chunk_a = _chunk(query, n_worlds=2, candidate_value=0.0)
    chunk_b = _chunk(query, n_worlds=3, candidate_value=1.0)
    result = SampleResult.concat([chunk_a, chunk_b])

    assert result.n_worlds == 5
    torch.testing.assert_close(
        result.candidate_indicators["blocks.0.attn.c_proj:in"], torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0])
    )
    torch.testing.assert_close(result.logits[:2], chunk_a.logits)
    torch.testing.assert_close(result.logits[2:], chunk_b.logits)


def test_concat_of_a_single_chunk_reproduces_it() -> None:
    query = Query(**_valid_query_kwargs())
    chunk = _chunk(query, n_worlds=4, candidate_value=0.5)
    result = SampleResult.concat([chunk])
    assert result.n_worlds == chunk.n_worlds
    torch.testing.assert_close(result.logits, chunk.logits)


def test_concat_broadcasts_shared_1d_pair_indices_to_one_row_per_world() -> None:
    """A chunk's own pair_indices is shared across every world IN THAT
    CHUNK -- concat() must broadcast it out to one row per world, not
    concatenate the raw 1D arrays end to end."""
    query = Query(**_valid_query_kwargs())
    chunk_a = _chunk(query, n_worlds=2, candidate_value=0.0, pair_indices=[0])
    chunk_b = _chunk(query, n_worlds=3, candidate_value=1.0, pair_indices=[1])
    result = SampleResult.concat([chunk_a, chunk_b])

    assert isinstance(result.pair_indices, torch.Tensor)
    assert result.pair_indices.shape == (5, 1)
    torch.testing.assert_close(result.pair_indices, torch.tensor([[0], [0], [1], [1], [1]]))


def test_concat_preserves_pair_indices_already_2d() -> None:
    query = Query(**_valid_query_kwargs())
    chunk = _chunk(query, n_worlds=2, candidate_value=0.0, pair_indices=torch.tensor([[0, 1], [1, 0]]))
    result = SampleResult.concat([chunk, chunk])
    assert isinstance(result.pair_indices, torch.Tensor)
    assert result.pair_indices.shape == (4, 2)


def test_concat_none_pair_indices_throughout_stays_none() -> None:
    query = Query(**_valid_query_kwargs())
    chunk_a = _chunk(query, n_worlds=2, candidate_value=0.0)
    chunk_b = _chunk(query, n_worlds=2, candidate_value=1.0)
    assert chunk_a.pair_indices is None and chunk_b.pair_indices is None
    result = SampleResult.concat([chunk_a, chunk_b])
    assert result.pair_indices is None


def test_concat_rejects_an_empty_list() -> None:
    with pytest.raises(ValueError, match="at least one"):
        SampleResult.concat([])


def test_concat_rejects_chunks_with_different_queries() -> None:
    """Concatenating results scored against different pools would silently
    mislabel rows -- every chunk must share the exact same query."""
    query = Query(**_valid_query_kwargs())
    other_kwargs = _valid_query_kwargs()
    other_kwargs["i_s"] = ["a different factual sentence one", "a different factual sentence two"]
    other_query = Query(**other_kwargs)

    chunk_a = _chunk(query, n_worlds=2, candidate_value=0.0)
    chunk_b = _chunk(other_query, n_worlds=2, candidate_value=1.0)
    with pytest.raises(ValueError, match="share results\\[0\\].query"):
        SampleResult.concat([chunk_a, chunk_b])


def test_sample_result_rejects_wrong_target_logits_batch_size() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["target_logits"] = torch.zeros(3, 5, 2)  # batch_size 5, not 2
    with pytest.raises(ValueError, match="target_logits"):
        SampleResult(**kwargs)


def test_sample_result_rejects_wrong_target_logits_n_targets() -> None:
    kwargs = _valid_sample_result_kwargs()
    kwargs["target_logits"] = torch.zeros(3, 2, 5)  # 5 target tokens, not 2
    with pytest.raises(ValueError, match="target_logits"):
        SampleResult(**kwargs)


def test_sample_result_holds_real_chirho_worlds() -> None:
    """Build a small batch of paired (i_s, i_n) worlds by hand on a toy model,
    package the outcome into a SampleResult, and confirm it validates.

    This is the one place proving the Query/SampleResult shape fits genuine
    ChiRho `do()` computation, even though no general-purpose sampler exists
    yet to produce SampleResults directly.
    """
    torch.manual_seed(0)
    embed_dim, seq_len, batch_size = 8, 3, 2
    model = ToyGPT(embed_dim=embed_dim, num_heads=2, num_layers=2)
    model.eval()

    candidate_site = "blocks.0.attn.c_proj:in"
    witness_site = "blocks.1.mlp.c_proj:out"
    pyro_model = as_pyro_model(
        model,
        input_sites=["blocks.0.attn.c_proj"],
        output_sites=["blocks.1.mlp.c_proj"],
    )

    vocab_size = 6
    target_token_ids = [0, 1]
    lm_head = torch.nn.Linear(embed_dim, vocab_size)

    i_s_inputs = [torch.randn(1, seq_len, embed_dim) for _ in range(batch_size)]
    i_n_inputs = [torch.randn(1, seq_len, embed_dim) for _ in range(batch_size)]

    def harvest(x: torch.Tensor) -> dict[str, torch.Tensor]:
        with poutine.trace() as tr:
            pyro_model(x)
        candidate_value = tr.trace.nodes[candidate_site]["value"]
        witness_value = tr.trace.nodes[witness_site]["value"]
        assert candidate_value is not None
        assert witness_value is not None
        return {candidate_site: candidate_value, witness_site: witness_value}

    factual = [harvest(i_s_inputs[k]) for k in range(batch_size)]
    alternative = [harvest(i_n_inputs[k]) for k in range(batch_size)]

    # A candidate forced to its i_n-harvested value is the sufficiency half of
    # the pattern; a witness is never forced to i_n at all -- selected pins it
    # back to its own i_s-harvested (clean) value, the necessity half, and
    # unselected omits it from actions entirely so it floats free, propagating
    # whatever the candidate's forcing produced upstream of it. This is the
    # same rule hydra.samplers.llm.LLMSampler.sample_with_candidates uses,
    # spelled out by hand on plain do() instead of a masked BatchedAction.
    world_patterns = [
        (False, False),  # all-factual: reproduces the untouched pass
        (True, False),  # candidate forced to alternative, witness floats free
        (True, True),  # candidate forced to alternative, witness pinned to clean -- necessity test
    ]

    logits_by_world = []
    for candidate_forced, witness_pinned in world_patterns:
        logits_by_pair = []
        for k in range(batch_size):
            actions = {candidate_site: (alternative if candidate_forced else factual)[k][candidate_site]}
            if witness_pinned:
                actions[witness_site] = factual[k][witness_site]
            with do(actions=actions):
                output = pyro_model(i_s_inputs[k])
            logits_by_pair.append(lm_head(output[0, -1]))
        logits_by_world.append(torch.stack(logits_by_pair))
    logits = torch.stack(logits_by_world)
    target_logits = logits[..., target_token_ids]

    query = Query(
        i_s=["pair_0_factual", "pair_1_factual"],
        i_n=["pair_0_alternative", "pair_1_alternative"],
        candidates=[candidate_site],
        witnesses=[witness_site],
        target_tokens=[["tok0", "tok1"], ["tok0", "tok1"]],
    )
    result = SampleResult(
        query=query,
        candidate_indicators={
            candidate_site: torch.tensor([float(cf) for cf, _ in world_patterns]),
        },
        witness_indicators={
            witness_site: torch.tensor([float(wp) for _, wp in world_patterns]),
        },
        logits=logits,
        target_logits=target_logits,
    )

    assert result.n_worlds == 3
    assert result.batch_size == 2
    assert result.vocab_size == vocab_size
    assert result.logits.shape == (3, 2, vocab_size)
    assert result.target_logits.shape == (3, 2, 2)
    # The dataclass cannot check this itself (it has no token-id mapping), so
    # pin the intended relationship here: target_logits is a column slice.
    assert torch.equal(result.target_logits, result.logits[..., target_token_ids])

    # World 0 is all-factual (no do() overrides differ from the untouched pass), so it must
    # reproduce a plain forward pass exactly. Worlds 1 and 2 force a real do() intervention on
    # the candidate, so their logits must genuinely diverge from world 0 -- if they didn't,
    # the do() plumbing would be silently doing nothing.
    plain_target_logits = torch.stack(
        [lm_head(model(i_s_inputs[k])[0, -1])[target_token_ids] for k in range(batch_size)]
    )
    assert torch.allclose(result.target_logits[0], plain_target_logits, atol=1e-5)
    assert not torch.allclose(result.target_logits[1], result.target_logits[0], atol=1e-5)
    assert not torch.allclose(result.target_logits[2], result.target_logits[0], atol=1e-5)
    # World 1 (witness floats free) vs world 2 (witness pinned back to clean) must
    # also differ: witness_site is genuinely downstream of candidate_site, so pinning
    # it is a real necessity-test intervention, not a no-op alongside the candidate.
    assert not torch.allclose(result.target_logits[1], result.target_logits[2], atol=1e-5)
