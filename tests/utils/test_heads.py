import torch

from hydra.graph import build_causal_graph, expand_positions
from hydra.models.toy import ToyGPT
from hydra.utils.heads import SiteName, parse_site_name


def test_parse_returns_none_for_bare_module_path():
    assert parse_site_name("blocks.0.attn.c_proj") is None


def test_parse_returns_none_for_garbage_string():
    assert parse_site_name("not a site name") is None


def test_parse_plain_hook_site():
    assert parse_site_name("blocks.0.attn.c_proj:in") == SiteName("blocks.0.attn.c_proj", "in")


def test_parse_head_site():
    assert parse_site_name("blocks.0.attn.c_proj:in:head2") == SiteName("blocks.0.attn.c_proj", "in", head=2)


def test_parse_qkv_head_site():
    assert parse_site_name("blocks.0.attn.c_attn:out:head1:q") == SiteName(
        "blocks.0.attn.c_attn", "out", head=1, qkv="q"
    )


def test_parse_position_refined_plain_site():
    assert parse_site_name("blocks.0.attn.c_proj:in:posEND") == SiteName(
        "blocks.0.attn.c_proj", "in", position_label="END"
    )


def test_parse_position_refined_head_site():
    assert parse_site_name("blocks.0.attn.c_proj:in:head2:posEND") == SiteName(
        "blocks.0.attn.c_proj", "in", head=2, position_label="END"
    )


def test_parse_position_refined_qkv_head_site():
    assert parse_site_name("blocks.0.attn.c_attn:out:head1:q:posEND") == SiteName(
        "blocks.0.attn.c_attn", "out", head=1, qkv="q", position_label="END"
    )


def test_round_trips_every_node_shape_expand_heads_and_expand_positions_produce():
    torch.manual_seed(0)
    model = ToyGPT(embed_dim=16, num_heads=2, num_layers=1)
    x = torch.randn(1, 3, 16)
    graph = build_causal_graph(model, x, expand_heads=True)
    site = "blocks.0.attn.c_proj:in"
    graph = expand_positions(graph, split_positions={site: {"END": 2}})

    saw_head = saw_qkv = saw_position = False
    for node, data in graph.nodes(data=True):
        if data.get("kind") not in ("head", "position"):
            continue
        parsed = parse_site_name(node)
        assert parsed is not None, f"{node!r} should parse under the grammar"
        assert node.startswith(parsed.module_path)
        saw_head = saw_head or parsed.head is not None
        saw_qkv = saw_qkv or parsed.qkv is not None
        saw_position = saw_position or parsed.position_label is not None
    assert saw_head and saw_qkv and saw_position, "fixture didn't exercise all three grammar features"
