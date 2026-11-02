"""Contract tests: every concrete dataset must satisfy PatchDataset."""

import pytest
import torch

from hydra.datasets import (
    PatchDataset,
    make_arithmetic_dataset,
    make_greater_than_dataset,
    make_induction_dataset,
    make_ioi_dataset,
    make_sva_dataset,
)

pytestmark = [pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")]


@pytest.fixture(scope="module")
def tokenizer(gpt2_tokenizer):
    return gpt2_tokenizer


def test_patch_dataset_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        PatchDataset()  # type: ignore[abstract]


class _FakeTokenizer:
    """Minimal stand-in exposing only what ``_end_positions`` reads."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id


def test_end_positions_finds_the_last_real_token_regardless_of_bos_pad_collision() -> None:
    """``_end_positions`` must find the last non-pad token whether or not BOS shares the pad id.

    Guards against IOI's old ``get_end_idxs``, whose ``int(prepend_bos)`` offset
    works only when BOS is the pad id (GPT-2, row 2). With distinct ids (Llama,
    Gemma) and trailing padding (row 1), it skipped one pad too many.
    """
    pad_id = 0
    bos_id = 99  # distinct from pad_id: the Llama/Gemma case
    toks = torch.tensor(
        [
            [bos_id, 5, 6, 7, pad_id, pad_id],  # BOS != pad, two real trailing pads
            [pad_id, 5, 6, 7, 8, 9],  # BOS collides with pad (GPT-2), no trailing pad
        ]
    )
    ends = PatchDataset._end_positions(toks, _FakeTokenizer(pad_id))
    assert ends.tolist() == [3, 5]


def test_end_positions_falls_back_to_last_column_when_a_row_is_all_real() -> None:
    """A row with no pad token anywhere still resolves to its last column."""
    pad_id = 0
    toks = torch.tensor([[1, 2, 3, 4]])
    ends = PatchDataset._end_positions(toks, _FakeTokenizer(pad_id))
    assert ends.tolist() == [3]


def test_end_positions_handles_bos_pad_collision_together_with_real_trailing_padding() -> None:
    """A row with BOS equal to the pad id (GPT-2) that is also shorter than the widest row.

    The pad id is at both ends of the row, and ``end`` must still be the last
    real token in the middle.
    """
    pad_id = 0
    toks = torch.tensor(
        [
            [pad_id, 5, 6, 7, 8, 9],  # BOS collides with pad, batch's widest row: no trailing pad
            [pad_id, 5, 6, pad_id, pad_id, pad_id],  # BOS collides with pad, AND real trailing pad
        ]
    )
    ends = PatchDataset._end_positions(toks, _FakeTokenizer(pad_id))
    assert ends.tolist() == [5, 2]


FACTORIES = [
    ("ioi", lambda tok: make_ioi_dataset(N=4, tokenizer=tok, seed=0)),
    ("sva", lambda tok: make_sva_dataset("simple", n=4, tokenizer=tok, seed=0)),
    ("arithmetic", lambda tok: make_arithmetic_dataset("addition", n=4, tokenizer=tok, seed=0)),
    ("greater_than", lambda tok: make_greater_than_dataset(n=4, tokenizer=tok, seed=0)),
    ("induction", lambda tok: make_induction_dataset(n=4, tokenizer=tok, seed=0)),
]


@pytest.mark.parametrize("name,factory", FACTORIES)
def test_isinstance_patch_dataset(name, factory, tokenizer):
    clean, alt = factory(tokenizer)
    assert isinstance(clean, PatchDataset), f"{name} clean side not a PatchDataset"
    assert isinstance(alt, PatchDataset), f"{name} alt side not a PatchDataset"


@pytest.mark.parametrize("name,factory", FACTORIES)
def test_n_attribute(name, factory, tokenizer):
    clean, _ = factory(tokenizer)
    assert isinstance(clean.N, int)
    assert clean.N == 4


@pytest.mark.parametrize("name,factory", FACTORIES)
def test_sentences_attribute(name, factory, tokenizer):
    clean, _ = factory(tokenizer)
    assert isinstance(clean.sentences, list)
    assert len(clean.sentences) == clean.N
    assert all(isinstance(s, str) for s in clean.sentences)


@pytest.mark.parametrize("name,factory", FACTORIES)
def test_toks_attribute(name, factory, tokenizer):
    clean, _ = factory(tokenizer)
    assert isinstance(clean.toks, torch.Tensor)
    assert clean.toks.dtype == torch.long
    assert clean.toks.shape[0] == clean.N


@pytest.mark.parametrize("name,factory", FACTORIES)
def test_correct_token_ids(name, factory, tokenizer):
    clean, _ = factory(tokenizer)
    assert isinstance(clean.correct_tokenIDs, list)
    assert len(clean.correct_tokenIDs) == clean.N
    assert all(isinstance(t, int) for t in clean.correct_tokenIDs)


@pytest.mark.parametrize("name,factory", FACTORIES)
def test_incorrect_token_ids(name, factory, tokenizer):
    clean, _ = factory(tokenizer)
    assert isinstance(clean.incorrect_tokenIDs, list)
    assert len(clean.incorrect_tokenIDs) == clean.N
    assert all(isinstance(t, int) for t in clean.incorrect_tokenIDs)


@pytest.mark.parametrize("name,factory", FACTORIES)
def test_len(name, factory, tokenizer):
    clean, _ = factory(tokenizer)
    assert len(clean) == clean.N


@pytest.mark.parametrize("name,factory", FACTORIES)
def test_getitem_returns_patch_dataset(name, factory, tokenizer):
    clean, _ = factory(tokenizer)
    one = clean[0]
    assert isinstance(one, PatchDataset)
    assert one.N == 1
    assert len(one.sentences) == 1
    assert len(one.correct_tokenIDs) == 1
    assert len(one.incorrect_tokenIDs) == 1


# ---------------------------------------------------------------------------
# The BOS-pad collision, across all 5 factories.
#
# GPT-2's tokenizer has bos == eos == pad, so prepend_bos=True puts the pad id
# at column 0 of every row, for every factory.
# ---------------------------------------------------------------------------

BOS_FACTORIES = [
    ("ioi", lambda tok: make_ioi_dataset(N=12, tokenizer=tok, prepend_bos=True, seed=0)),
    ("sva", lambda tok: make_sva_dataset("simple", n=12, tokenizer=tok, prepend_bos=True, seed=0)),
    ("arithmetic", lambda tok: make_arithmetic_dataset("addition", n=12, tokenizer=tok, prepend_bos=True, seed=0)),
    ("greater_than", lambda tok: make_greater_than_dataset(n=12, tokenizer=tok, prepend_bos=True, seed=0)),
    ("induction", lambda tok: make_induction_dataset(n=12, tokenizer=tok, prepend_bos=True, seed=0)),
]


@pytest.mark.parametrize("name,factory", BOS_FACTORIES)
def test_end_position_correct_under_bos_pad_collision(name, factory, tokenizer):
    """Every row starts with the pad id, and ``end`` must still be the row's last real token.

    The expected position comes from tokenizing the sentence alone, with no padding.
    """
    assert tokenizer.bos_token_id == tokenizer.pad_token_id, "this test needs the GPT-2 bos==eos==pad collision"
    clean, _ = factory(tokenizer)
    assert (clean.toks[:, 0] == tokenizer.pad_token_id).all(), "prepend_bos puts the collision at column 0"

    for i, sentence in enumerate(clean.sentences):
        solo = PatchDataset._pad_tokenize([sentence], tokenizer, prepend_bos=True)
        expected_end = solo.shape[1] - 1
        assert clean.word_idx["end"][i].item() == expected_end, f"{name} row {i}"


# The pad id at both ends of one row also needs a ragged batch. Only SVA and
# arithmetic give one: IOI's factory uses one template per batch, and
# greater_than and induction each have a single template, so their rows share
# a width. This seed is ragged for both. The `_FakeTokenizer` test above
# covers the other factories' shared implementation.
RAGGED_BOS_FACTORIES = [
    ("sva", lambda tok: make_sva_dataset("simple", n=12, tokenizer=tok, prepend_bos=True, seed=0)),
    ("arithmetic", lambda tok: make_arithmetic_dataset("addition", n=12, tokenizer=tok, prepend_bos=True, seed=0)),
]


@pytest.mark.parametrize("name,factory", RAGGED_BOS_FACTORIES)
def test_end_position_correct_under_bos_pad_collision_and_real_padding(name, factory, tokenizer):
    assert tokenizer.bos_token_id == tokenizer.pad_token_id, "this test needs the GPT-2 bos==eos==pad collision"
    clean, _ = factory(tokenizer)

    assert (clean.toks[:, 0] == tokenizer.pad_token_id).all(), "prepend_bos puts the collision at column 0"
    row_has_trailing_pad = (clean.toks[:, 1:] == tokenizer.pad_token_id).any(dim=1)
    assert row_has_trailing_pad.any(), f"{name}: batch has no ragged row, so this test exercises nothing"

    for i, sentence in enumerate(clean.sentences):
        solo = PatchDataset._pad_tokenize([sentence], tokenizer, prepend_bos=True)
        expected_end = solo.shape[1] - 1
        assert clean.word_idx["end"][i].item() == expected_end, f"{name} row {i}"
