import pytest
import torch

from hydra.graph import build_causal_graph, expand_heads, expand_positions, select_sites
from hydra.models.toy import ToyGPT
from hydra.utils.heads import HeadSpec
from tests.graph.models import SequentialModel


def _sequential_head_graph(x):
    graph = build_causal_graph(SequentialModel(), x)
    return expand_heads(graph, split_heads={"layer_a:out": HeadSpec(n_heads=2, head_dim=2)})


def test_matches_by_literal_substring(x):
    graph = _sequential_head_graph(x)
    assert select_sites(graph, "layer_a:out") == ["layer_a:out:head0", "layer_a:out:head1"]


def test_no_match_returns_empty_list(x):
    graph = _sequential_head_graph(x)
    assert select_sites(graph, "nonexistent") == []


def test_iterable_of_names_is_a_union(x):
    graph = build_causal_graph(SequentialModel(), x)
    graph = expand_heads(
        graph,
        split_heads={"layer_a:out": HeadSpec(n_heads=2, head_dim=2), "layer_b:out": HeadSpec(n_heads=2, head_dim=2)},
    )
    result = select_sites(graph, ("layer_a:out", "layer_b:out"))
    assert result == ["layer_a:out:head0", "layer_a:out:head1", "layer_b:out:head0", "layer_b:out:head1"]


def test_result_is_sorted_and_deduplicated(x):
    graph = _sequential_head_graph(x)
    # overlapping substrings must not double-count the same node
    result = select_sites(graph, ("layer_a:out", "layer_a"))
    assert result == sorted(set(result))
    assert result == ["layer_a:out:head0", "layer_a:out:head1"]


def test_empty_string_name_matches_only_head_family_sites_not_everything(x):
    """ "" is a substring of every node's id, so it name-matches the whole
    graph indiscriminately -- but that same universal match makes it a
    head-family match too (every head-separable node contains "" as a
    substring), which triggers the head-vs-whole-module preference and
    silently drops every non-head-separable node. The result is not "every
    site in the graph"; it is only every head-separable one -- layer_b/
    layer_c (whole-module, no head geometry) never appear."""
    graph = _sequential_head_graph(x)
    result = select_sites(graph, "")
    assert result == ["layer_a:out:head0", "layer_a:out:head1"]


def test_at_layer_number_restricts_to_matching_dotted_numeral_segment():
    torch.manual_seed(0)
    model = ToyGPT(embed_dim=8, num_heads=2, num_layers=3)
    x = torch.randn(1, 3, 8)
    graph = build_causal_graph(model, x, expand_heads=True)
    result = select_sites(graph, "attn.c_proj", at=[1])
    assert result
    assert all(".1." in site for site in result)
    assert not any(".0." in site or ".2." in site for site in result)


def test_at_layer_number_with_no_match_returns_empty_not_an_error():
    torch.manual_seed(0)
    model = ToyGPT(embed_dim=8, num_heads=2, num_layers=2)
    x = torch.randn(1, 3, 8)
    graph = build_causal_graph(model, x, expand_heads=True)
    assert select_sites(graph, "attn.c_proj", at=[99]) == []


def test_at_empty_list_matches_nothing_unlike_at_none(x):
    """at=[] and at=None are not interchangeable: at=None means no at=
    restriction at all, while at=[] is an active restriction naming no
    layer or coordinate, so nothing can satisfy it."""
    graph = _sequential_head_graph(x)
    assert select_sites(graph, "layer_a:out", at=None) == ["layer_a:out:head0", "layer_a:out:head1"]
    assert select_sites(graph, "layer_a:out", at=[]) == []


def test_positions_restricts_to_matching_label_after_expand_positions():
    torch.manual_seed(0)
    model = ToyGPT(embed_dim=8, num_heads=2, num_layers=1)
    x = torch.randn(1, 3, 8)
    graph = build_causal_graph(model, x, expand_heads=True)
    graph = expand_positions(graph, split_positions={"blocks.0.attn.c_proj:in": {"END": 2, "MID": 1}})

    end_only = select_sites(graph, "attn.c_proj", positions=["END"])
    assert end_only
    assert all(":posEND" in site for site in end_only)
    assert not any(":posMID" in site for site in end_only)


def test_positions_with_no_matching_refinement_returns_empty_not_an_error(x):
    """positions= reveals refinement that already happened; it does not call
    expand_positions itself."""
    graph = _sequential_head_graph(x)
    assert select_sites(graph, "layer_a:out", positions=["END"]) == []


def test_positions_empty_list_matches_nothing():
    """positions=[] is an active, unsatisfiable filter, not "no filter":
    no node's position label can be a member of an empty set, so every node
    is rejected -- unlike positions=None, which applies no such filter."""
    torch.manual_seed(0)
    model = ToyGPT(embed_dim=8, num_heads=2, num_layers=1)
    x = torch.randn(1, 3, 8)
    graph = build_causal_graph(model, x, expand_heads=True)
    graph = expand_positions(graph, split_positions={"blocks.0.attn.c_proj:in": {"END": 2}})
    assert select_sites(graph, "attn.c_proj", positions=None)
    assert select_sites(graph, "attn.c_proj", positions=[]) == []


def test_bare_projection_name_prefers_head_family_over_whole_module():
    """ToyMLP's c_proj shares a literal name with ToyAttention's, but has no
    head structure -- select_sites must not return it when "c_proj" resolves
    to attention heads."""
    torch.manual_seed(0)
    model = ToyGPT(embed_dim=8, num_heads=2, num_layers=1)
    x = torch.randn(1, 3, 8)
    graph = build_causal_graph(model, x, expand_heads=True)

    result = select_sites(graph, "c_proj")
    assert result
    assert all("mlp" not in site for site in result)
    assert all(":head" in site for site in result)


def test_mixed_head_and_whole_module_names_both_resolve_correctly():
    """A head-matched name in the same call as a whole-module-only name must
    not suppress the whole-module name's legitimate match -- the head-vs-
    whole-module preference applies per matched name, not to the whole query."""
    torch.manual_seed(0)
    model = ToyGPT(embed_dim=8, num_heads=2, num_layers=1)
    x = torch.randn(1, 3, 8)
    graph = build_causal_graph(model, x, expand_heads=True)

    result = select_sites(graph, ["c_proj", "ln_1"])
    assert any(":head" in site for site in result), "c_proj should still resolve to attention heads"
    assert "blocks.0.ln_1:out" in result, "ln_1 must not be suppressed by c_proj's head-family match"


def test_longer_substring_reaches_the_whole_mlp_module():
    torch.manual_seed(0)
    model = ToyGPT(embed_dim=8, num_heads=2, num_layers=1)
    x = torch.randn(1, 3, 8)
    graph = build_causal_graph(model, x, expand_heads=True)

    result = select_sites(graph, "mlp.c_proj")
    assert result == ["blocks.0.mlp.c_proj:out"]


def _gpt2_model_and_input():
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(n_layer=2, n_head=2, n_embd=8, vocab_size=50, bos_token_id=0, eos_token_id=1)
    model = GPT2LMHeadModel(config)
    token_ids = torch.randint(0, 50, (1, 4))
    return model, token_ids


def _llama_gqa_model_and_input():
    from transformers import LlamaConfig, LlamaModel

    config = LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=50,
    )
    model = LlamaModel(config)
    token_ids = torch.randint(0, 50, (1, 4))
    return model, token_ids


def test_at_explicit_coordinate_pairs():
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    result = select_sites(graph, "c_proj", at=[(0, 1), (1, 0)])
    assert result == ["transformer.h.0.attn.c_proj:in:head1", "transformer.h.1.attn.c_proj:in:head0"]


def test_at_coordinate_against_qkv_layout_resolves_to_three_sites():
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    result = select_sites(graph, "c_attn", at=[(0, 1)])
    assert result == [
        "transformer.h.0.attn.c_attn:out:head1:k",
        "transformer.h.0.attn.c_attn:out:head1:q",
        "transformer.h.0.attn.c_attn:out:head1:v",
    ]


def test_at_coordinate_gqa_fewer_kv_heads_than_query():
    model, token_ids = _llama_gqa_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    assert select_sites(graph, "q_proj", at=[(0, 3)])  # query has 4 heads (0-3): valid
    with pytest.raises(ValueError, match=r"\(0, 3\)"):
        select_sites(graph, "k_proj", at=[(0, 3)])  # kv has only 2 heads (0-1): invalid


def test_at_layer_number_works_on_llama_path_convention():
    model, token_ids = _llama_gqa_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    result = select_sites(graph, "q_proj", at=[0])
    assert result
    assert all(".0." in site for site in result)


def test_at_layer_number_respects_gqa_fewer_kv_heads():
    """A bare layer number means "every head in this layer" -- for k_proj/
    v_proj under GQA that must still be the smaller kv head count, not the
    query head count, the same distinction test_at_coordinate_gqa_fewer_kv_heads_than_query
    already locks in for the exact-coordinate path."""
    model, token_ids = _llama_gqa_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    assert len(select_sites(graph, "q_proj", at=[0])) == 4
    assert len(select_sites(graph, "k_proj", at=[0])) == 2


def test_at_coordinate_out_of_range_index_raises():
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    with pytest.raises(ValueError, match=r"\(0, 99\)"):
        select_sites(graph, "c_proj", at=[(0, 99)])


def test_at_coordinate_nonexistent_layer_raises():
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    with pytest.raises(ValueError, match=r"\(99, 0\)"):
        select_sites(graph, "c_proj", at=[(99, 0)])


def test_at_coordinate_against_non_head_separable_name_raises():
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    with pytest.raises(ValueError, match="head-separable"):
        select_sites(graph, "mlp.c_fc", at=[(0, 0)])


def test_at_mixes_layer_breadth_and_exact_coordinates_in_one_call():
    """A bare layer number and an exact coordinate can appear in the same
    `at` list: everything in the given layers, plus exactly the given
    coordinates elsewhere -- the whole point of unifying layers/heads into
    one parameter instead of two mutually exclusive ones."""
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    result = select_sites(graph, "c_proj", at=[0, (1, 1)])
    assert set(result) == {
        "transformer.h.0.attn.c_proj:in:head0",
        "transformer.h.0.attn.c_proj:in:head1",
        "transformer.h.1.attn.c_proj:in:head1",
    }


def test_at_coordinate_respects_positions_filter():
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    graph = expand_positions(graph, split_positions={"transformer.h.0.attn.c_proj:in": {"END": 3}})
    result = select_sites(graph, "c_proj", at=[(0, 0)], positions=["END"])
    assert result == ["transformer.h.0.attn.c_proj:in:head0:posEND"]


def test_at_coordinate_and_positions_together_raises_when_never_expanded():
    """A coordinate in `at` carries claim-of-existence semantics even when
    the miss is caused by positions= naming a label that was never refined --
    this raises, unlike a bare layer number, where an unmatched positions=
    label just returns an empty result."""
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    with pytest.raises(ValueError, match=r"\(0, 0\)"):
        select_sites(graph, "c_proj", at=[(0, 0)], positions=["END"])


def test_bare_name_still_prefers_head_family_after_full_position_expansion():
    """Regression: expand_positions strips kind="head" from every node it
    refines. Once no kind="head" node remains for a name, the head-vs-whole-
    module preference guard must still work -- it cannot silently go blind
    and let an unrelated whole-module site (e.g. mlp.c_proj) leak into a
    bare, unnarrowed call."""
    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    graph = expand_positions(
        graph,
        split_positions={
            "transformer.h.0.attn.c_proj:in": {"END": 3},
            "transformer.h.1.attn.c_proj:in": {"END": 3},
        },
    )
    result = select_sites(graph, "c_proj")
    assert result
    assert all("mlp" not in site for site in result), f"unrelated MLP site leaked in: {result}"
    assert all(":head" in site for site in result), f"non-head-separable site leaked in: {result}"


def test_every_result_round_trips_through_parse_site_name():
    """Every name select_sites returns must be a real pyro site the naming
    grammar recognizes, not a raw untranslated node id."""
    from hydra.utils.heads import parse_site_name

    model, token_ids = _gpt2_model_and_input()
    graph = build_causal_graph(model, token_ids, expand_heads=True)
    for site in select_sites(graph, ("c_proj", "mlp.c_fc")):
        assert parse_site_name(site) is not None, f"{site!r} did not round-trip"
