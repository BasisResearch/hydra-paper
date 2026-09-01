"""Tests for the IOI/ABC prompt dataset in ``hydra/datasets/ioi_dataset.py``.

``word_idx`` maps a semantic role (second mention of the subject, position the
answer is predicted from) to a token index.  It derives none of those indices
from tokenizer offsets; they come from ``list.index`` over first subtokens plus
hand-rolled arithmetic.  So every test here decodes ``toks`` at the returned
index and checks the string against the word the role names.  Nothing else
catches an off-by-one.

Four layers:

* Pool invariants.  Each index assumes every name, place and object is one
  GPT-2 token: a two-token entry shifts ``PatchDataset._end_positions`` by
  that many extra tokens, ``correct_tokenIDs`` keeps ``encode(...)[0]``,
  ``_get_name_idxs`` searches ``tokenize(...)[0]``.  A two-token name corrupts
  the whole dataset and raises nothing.  ``dataset.py`` does not check this;
  these tests do.
* Construction.  ABBA is BABA with the first clause swapped, and ABC drops the
  coreference IOI turns on.
* Index correctness, over all six templates, both modes, padded and unpadded
  batches, with and without a prepended BOS.
* Contracts ``docs/source/pci_prototype.ipynb`` relies on: clean and alternative share
  a sequence length, and ``toks`` already excludes the answer token.  Both hold
  only while every filler is one token.

Marked ``gpt2`` and pinned to the xdist group of
``tests/interventions/test_gpt2.py``.  The tokenizer downloads on first run and
``IOIDataset(tokenizer=None)`` fetches it itself, so ``-m "not gpt2"`` skips
these too.
"""

from __future__ import annotations

import random
import re
from typing import cast

import pytest
import torch

from hydra.datasets.ioi_dataset import (
    ABBA_TEMPLATES,
    BABA_TEMPLATES,
    IOI_TEMPLATES,
    NAMES_PRIME,
    NAMES_STAR,
    OBJECTS,
    PLACES,
    IOIDataset,
    gen_prompts,
    make_ioi_dataset,
)

pytestmark = [pytest.mark.gpt2, pytest.mark.xdist_group(name="gpt2")]

SEED = 20260721


@pytest.fixture
def tokenizer(gpt2_tokenizer):
    return gpt2_tokenizer


def build(template: str, names: list[str], n: int, *, abc: bool, tokenizer, prepend_bos: bool = False) -> IOIDataset:
    """Build a dataset from one template, reseeding first so a failure repeats.

    :param template: Template to fill.
    :param names: Name pool to draw from.
    :param n: How many prompts.
    :param abc: Break the coreference, as :func:`gen_prompts` does.
    :param tokenizer: Tokenizer to share across datasets.
    :param prepend_bos: Prepend a BOS token.
    :returns: The dataset.
    """
    random.seed(SEED)
    prompts = gen_prompts(template, names, n, abc=abc)
    return IOIDataset(prompts, tokenizer=tokenizer, prepend_bos=prepend_bos, abc=abc)


def decoded(ds: IOIDataset, row: int, idx: int) -> str:
    """Decode one position.

    :param ds: Dataset holding ``toks``.
    :param row: Row index.
    :param idx: Token index within the row.
    :returns: The decoded token; ``cast`` because ``decode`` also types as a list.
    """
    return cast(str, ds.tokenizer.decode(ds.toks[row, idx]))


def occurrences(text: str, name: str) -> int:
    """Count whole-word hits, so ``Eric`` does not match inside ``Erica``.

    :param text: Prompt text.
    :param name: Name to count.
    :returns: Number of occurrences.
    """
    return len(re.findall(rf"\b{re.escape(name)}\b", text))


# --------------------------------------------------------------------------- #
# Pool invariants: the unwritten precondition every index depends on.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("label", "pool"),
    [("NAMES_STAR", NAMES_STAR), ("NAMES_PRIME", NAMES_PRIME), ("PLACES", PLACES), ("OBJECTS", OBJECTS)],
)
def test_every_filler_is_a_single_token(label: str, pool: list[str], tokenizer) -> None:
    """One token each, in mid-sentence (leading-space) position.

    ``end`` is the last non-pad position in ``toks``.  A two-token entry
    shifts ``end`` and every ``S2``/``C`` index, and raises nothing.
    """
    multi = {name: tokenizer.tokenize(" " + name) for name in pool if len(tokenizer.tokenize(" " + name)) > 1}
    assert multi == {}, f"{label} entries are not single tokens: {multi}"


@pytest.mark.parametrize(("label", "pool"), [("NAMES_STAR", NAMES_STAR), ("NAMES_PRIME", NAMES_PRIME)])
def test_names_are_unique_within_pool(label: str, pool: list[str]) -> None:
    """``gen_prompts`` rejects a repeat draw by value; duplicates would skew sampling."""
    assert len(set(pool)) == len(pool), f"{label} has duplicates"


def test_name_pools_are_disjoint() -> None:
    """clean and alternative must not share names, or a patched pair could collide on identity."""
    assert set(NAMES_STAR) & set(NAMES_PRIME) == set()


# --------------------------------------------------------------------------- #
# Templates
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("template", IOI_TEMPLATES)
def test_template_placeholder_counts(template: str) -> None:
    """Two of each name slot, one place, one object: what ``gen_prompts`` assumes."""
    assert template.count("[A]") == 2
    assert template.count("[B]") == 2
    assert template.count("[PLACE]") == 1
    assert template.count("[OBJECT]") == 1


@pytest.mark.parametrize(("baba", "abba"), list(zip(BABA_TEMPLATES, ABBA_TEMPLATES)))
def test_abba_is_baba_with_only_the_first_clause_swapped(baba: str, abba: str) -> None:
    """The char-walking construction is order-sensitive; pin the result it produces."""
    assert baba.index("[B]") < baba.index("[A]"), "BABA's first clause must be B-then-A"
    assert abba.index("[A]") < abba.index("[B]"), "ABBA's first clause must be A-then-B"
    # Only the two first-clause slots differ; everything after is untouched.
    tail_start = max(baba.index("[A]"), baba.index("[B]")) + 3
    assert baba[tail_start:] == abba[tail_start:]


def test_ioi_templates_covers_both_orders() -> None:
    assert IOI_TEMPLATES == BABA_TEMPLATES + ABBA_TEMPLATES
    assert len(IOI_TEMPLATES) == 6


# --------------------------------------------------------------------------- #
# Prompt generation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("template", IOI_TEMPLATES)
def test_ioi_prompt_structure(template: str) -> None:
    """IOI: three distinct roles filled, subject repeated (the coreference under study)."""
    random.seed(SEED)
    for p in gen_prompts(template, NAMES_STAR, 20, abc=False):
        assert "[" not in p["text"], f"unfilled placeholder in {p['text']!r}"
        assert p["IO"] != p["S"]
        assert p["IO"] in NAMES_STAR and p["S"] in NAMES_STAR
        assert occurrences(p["text"], p["S"]) == 2, "S is the repeated subject"
        assert occurrences(p["text"], p["IO"]) == 2, "IO appears in the first clause and as the answer"
        assert p["text"].split()[-1] == p["IO"], "the answer token ends the prompt"


@pytest.mark.parametrize("template", IOI_TEMPLATES)
def test_abc_breaks_the_coreference(template: str) -> None:
    """ABC: a third name takes the second subject slot, so no name is repeated as subject."""
    random.seed(SEED)
    for p in gen_prompts(template, NAMES_PRIME, 20, abc=True):
        assert "[" not in p["text"]
        assert len({p["IO"], p["S"], p["C"]}) == 3
        assert occurrences(p["text"], p["S"]) == 1, "S no longer repeats — that is the manipulation"
        assert occurrences(p["text"], p["C"]) == 1
        assert occurrences(p["text"], p["IO"]) == 2
        assert p["text"].split()[-1] == p["IO"]


def test_gen_prompts_returns_exactly_n() -> None:
    random.seed(SEED)
    assert len(gen_prompts(BABA_TEMPLATES[0], NAMES_STAR, 7, abc=False)) == 7


# --------------------------------------------------------------------------- #
# Index correctness: decode what each index points at.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("template", IOI_TEMPLATES)
def test_ioi_name_indices_point_at_their_names(template: str, tokenizer) -> None:
    ds = build(template, NAMES_STAR, 8, abc=False, tokenizer=tokenizer)
    for i, p in enumerate(ds.prompts):
        assert decoded(ds, i, ds.word_idx["IO"][i].item()) == " " + p["IO"]
        assert decoded(ds, i, ds.word_idx["S"][i].item()) == " " + p["S"]
        assert decoded(ds, i, ds.word_idx["S2"][i].item()) == " " + p["S"]
        assert ds.word_idx["S2"][i] > ds.word_idx["S"][i], "S2 is the *second* mention"


@pytest.mark.parametrize("template", IOI_TEMPLATES)
def test_abc_name_indices_point_at_their_names(template: str, tokenizer) -> None:
    ds = build(template, NAMES_PRIME, 8, abc=True, tokenizer=tokenizer)
    for i, p in enumerate(ds.prompts):
        assert decoded(ds, i, ds.word_idx["IO"][i].item()) == " " + p["IO"]
        assert decoded(ds, i, ds.word_idx["S"][i].item()) == " " + p["S"]
        assert decoded(ds, i, ds.word_idx["C"][i].item()) == " " + p["C"]
        assert ds.word_idx["C"][i] > ds.word_idx["S"][i], "C sits in the second subject slot"


@pytest.mark.parametrize("template", IOI_TEMPLATES)
@pytest.mark.parametrize("abc", [False, True])
def test_end_is_the_position_the_answer_is_predicted_from(template: str, abc: bool, tokenizer) -> None:
    """``end`` names the last token in ``toks`` (the token before the answer),
    so ``logits[end]`` scores the IO name.
    """
    pool = NAMES_PRIME if abc else NAMES_STAR
    ds = build(template, pool, 8, abc=abc, tokenizer=tokenizer)
    for i, p in enumerate(ds.prompts):
        end = ds.word_idx["end"][i].item()
        assert decoded(ds, i, end) == " to", "the prompt's last real token before the answer"
        assert end == ds.toks.shape[1] - 1 or ds.toks[i, end + 1].item() == tokenizer.pad_token_id, (
            "end must be the last real token in toks"
        )


@pytest.mark.parametrize("template", IOI_TEMPLATES)
def test_punct_is_the_clause_boundary(template: str, tokenizer) -> None:
    """``punct`` separates the two clauses: after both first-clause names, before S2."""
    ds = build(template, NAMES_STAR, 8, abc=False, tokenizer=tokenizer)
    for i in range(len(ds)):
        punct = ds.word_idx["punct"][i].item()
        assert decoded(ds, i, punct) in {",", "."}
        assert punct > max(ds.word_idx["IO"][i].item(), ds.word_idx["S"][i].item())
        assert punct < ds.word_idx["S2"][i].item()


def test_offset_keys_are_neighbours(tokenizer) -> None:
    ds = build(BABA_TEMPLATES[0], NAMES_STAR, 4, abc=False, tokenizer=tokenizer)
    for role in ("IO", "S", "S2"):
        assert torch.equal(ds.word_idx[f"{role}-1"], ds.word_idx[role] - 1)
        assert torch.equal(ds.word_idx[f"{role}+1"], ds.word_idx[role] + 1)
    assert torch.equal(ds.word_idx["starts"], torch.zeros_like(ds.word_idx["end"]))


# --------------------------------------------------------------------------- #
# Padding: the shorter templates exercise the real-padding branch of end-position lookup.
# --------------------------------------------------------------------------- #


def test_indices_survive_a_mixed_length_padded_batch(tokenizer) -> None:
    """Templates 1 and 2 tokenize to different lengths, so the batch pads on the right.

    The shorter row's ``end`` must land on its own last real token, not the
    batch's max width.  Only this ragged-batch case exercises that.
    """
    random.seed(SEED)
    prompts = gen_prompts(BABA_TEMPLATES[0], NAMES_STAR, 4, abc=False) + gen_prompts(
        BABA_TEMPLATES[1], NAMES_STAR, 4, abc=False
    )
    ds = IOIDataset(prompts, tokenizer=tokenizer, abc=False)

    # toks now excludes the answer token; the stripped text is one word shorter
    stripped_widths = {len(tokenizer(" ".join(p["text"].split()[:-1])).input_ids) for p in prompts}
    assert len(stripped_widths) > 1, "this test is only meaningful if the batch really is ragged"
    assert ds.toks.shape[1] == max(stripped_widths)

    for i, p in enumerate(ds.prompts):
        stripped_len = len(tokenizer(" ".join(p["text"].split()[:-1])).input_ids)
        end = ds.word_idx["end"][i].item()
        assert end == stripped_len - 1, "end must be the last real token in the stripped row"
        assert decoded(ds, i, end) == " to"


# --------------------------------------------------------------------------- #
# prepend_bos
# --------------------------------------------------------------------------- #


def test_prepend_bos_shifts_the_name_and_end_indices(tokenizer) -> None:
    """A BOS column pushes every real token right by one, and every index follows.

    ``punct`` once did not.  ``_get_word_idxs`` re-tokenizes the raw text without
    the BOS token, so it adds the offset back explicitly, as the name and end
    helpers already did.
    """
    plain = build(BABA_TEMPLATES[0], NAMES_STAR, 6, abc=False, tokenizer=tokenizer)
    bos = build(BABA_TEMPLATES[0], NAMES_STAR, 6, abc=False, tokenizer=tokenizer, prepend_bos=True)

    assert bos.toks.shape[1] == plain.toks.shape[1] + 1
    assert (bos.toks[:, 0] == tokenizer.bos_token_id).all()
    assert torch.equal(bos.toks[:, 1:], plain.toks)

    for role in ("IO", "S", "S2", "end", "punct"):
        assert torch.equal(bos.word_idx[role], plain.word_idx[role] + 1), f"{role} did not shift with BOS"

    for i, p in enumerate(bos.prompts):
        assert decoded(bos, i, bos.word_idx["end"][i].item()) == " to"
        assert decoded(bos, i, bos.word_idx["IO"][i].item()) == " " + p["IO"]


@pytest.mark.parametrize("template", IOI_TEMPLATES)
def test_punct_still_lands_on_punctuation_under_prepend_bos(template: str, tokenizer) -> None:
    """Regression: ``punct`` used to be one short under BOS, landing on the preceding word."""
    bos = build(template, NAMES_STAR, 6, abc=False, tokenizer=tokenizer, prepend_bos=True)
    for i in range(len(bos)):
        assert decoded(bos, i, bos.word_idx["punct"][i].item()) in {",", "."}


# --------------------------------------------------------------------------- #
# IOIDataset surface
# --------------------------------------------------------------------------- #


def test_dataset_basics(tokenizer) -> None:
    ds = build(BABA_TEMPLATES[0], NAMES_STAR, 5, abc=False, tokenizer=tokenizer)
    assert len(ds) == ds.N == 5
    assert ds.toks.shape[0] == 5
    assert ds.toks.dtype == torch.long
    assert ds.sentences == [" ".join(p["text"].split()[:-1]) for p in ds.prompts]
    assert ds.max_len == max(len(tokenizer(p["text"]).input_ids) for p in ds.prompts)


def test_answer_token_ids_decode_to_the_names(tokenizer) -> None:
    ds = build(BABA_TEMPLATES[0], NAMES_STAR, 5, abc=False, tokenizer=tokenizer)
    for i, p in enumerate(ds.prompts):
        assert tokenizer.decode(ds.correct_tokenIDs[i]) == " " + p["IO"]
        assert tokenizer.decode(ds.incorrect_tokenIDs[i]) == " " + p["S"]
        assert ds.correct_tokenIDs[i] != ds.incorrect_tokenIDs[i], "IO and S must be distinguishable in the logits"


@pytest.mark.parametrize("key", [0, 3, slice(1, 4), slice(None)])
def test_getitem_preserves_indices(key, tokenizer) -> None:
    """Slicing re-tokenizes from scratch, so the indices could silently drift."""
    ds = build(BABA_TEMPLATES[0], NAMES_STAR, 6, abc=False, tokenizer=tokenizer)
    sub = ds[key]
    rows = range(*key.indices(len(ds))) if isinstance(key, slice) else [key]

    assert isinstance(sub, IOIDataset)
    assert len(sub) == len(rows)
    assert sub.abc == ds.abc and sub.prepend_bos == ds.prepend_bos
    for j, i in enumerate(rows):
        assert sub.sentences[j] == ds.sentences[i]
        for role in ("IO", "S", "S2", "end", "punct"):
            assert sub.word_idx[role][j] == ds.word_idx[role][i], f"{role} drifted when sliced"


def test_default_tokenizer_is_gpt2_with_a_pad_token() -> None:
    """``tokenizer=None`` must produce a padding-capable tokenizer, or batching raises."""
    random.seed(SEED)
    ds = IOIDataset(gen_prompts(BABA_TEMPLATES[0], NAMES_STAR, 3, abc=False))
    assert ds.tokenizer.pad_token == ds.tokenizer.eos_token
    assert ds.toks.shape[0] == 3


def test_abc_flag_must_match_the_prompts(tokenizer) -> None:
    """IOI prompts carry no ``C``; asking for ABC indices over them is a hard error."""
    random.seed(SEED)
    ioi = gen_prompts(BABA_TEMPLATES[0], NAMES_STAR, 2, abc=False)
    with pytest.raises(KeyError):
        IOIDataset(ioi, tokenizer=tokenizer, abc=True)


# --------------------------------------------------------------------------- #
# make_ioi_dataset, and the contracts the notebook leans on.
# --------------------------------------------------------------------------- #


def test_make_ioi_dataset_pairs_star_ioi_with_prime_abc(tokenizer) -> None:
    random.seed(SEED)
    clean, alternative = make_ioi_dataset(N=6, tokenizer=tokenizer)

    assert len(clean) == len(alternative) == 6
    assert clean.abc is False and alternative.abc is True
    assert "S2" in clean.word_idx and "C" not in clean.word_idx
    assert "C" in alternative.word_idx and "S2" not in alternative.word_idx

    for p in clean.prompts:
        assert {p["IO"], p["S"]} <= set(NAMES_STAR)
    for p in alternative.prompts:
        assert {p["IO"], p["S"], p["C"]} <= set(NAMES_PRIME)


@pytest.mark.parametrize("template", IOI_TEMPLATES)
def test_explicit_template_is_used_for_both_halves(template: str, tokenizer) -> None:
    """Putting each drawn filler back as its placeholder rebuilds the template.

    Match on word boundaries: ``NAMES_PRIME`` holds both ``Eric`` and ``Erica``,
    and a plain ``str.replace`` corrupts the longer name.
    """
    random.seed(SEED)
    clean, alternative = make_ioi_dataset(N=4, tokenizer=tokenizer, template=template)

    for ds in (clean, alternative):
        for p in ds.prompts:
            text = p["text"]
            # C fills the second [B] slot, so it maps back to [B] as well.
            for role, placeholder in (("IO", "[A]"), ("S", "[B]"), ("C", "[B]")):
                if role in p:
                    text = re.sub(rf"\b{re.escape(p[role])}\b", placeholder, text)
            text = text.replace(p["[PLACE]"], "[PLACE]").replace(p["[OBJECT]"], "[OBJECT]")
            assert text == template


@pytest.mark.parametrize("template", IOI_TEMPLATES)
def test_star_and_prime_share_a_sequence_length(template: str, tokenizer) -> None:
    """``LLMSampler`` asserts ``enc_s`` and ``enc_n`` have equal width.

    That holds because both halves share one template and every filler is one
    token.  ``make_ioi_dataset`` enforces neither.
    """
    random.seed(SEED)
    clean, alternative = make_ioi_dataset(N=6, tokenizer=tokenizer, template=template)
    assert clean.toks.shape[1] == alternative.toks.shape[1]
    assert (clean.toks != tokenizer.pad_token_id).all(), "an unpadded batch is what the notebook slices"
    assert (alternative.toks != tokenizer.pad_token_id).all()


@pytest.mark.parametrize("template", IOI_TEMPLATES)
def test_toks_excludes_the_answer_token(template: str, tokenizer) -> None:
    """``toks`` must not contain the answer token — it is what the model predicts."""
    random.seed(SEED)
    clean, alternative = make_ioi_dataset(N=6, tokenizer=tokenizer, template=template)
    for ds in (clean, alternative):
        for i, p in enumerate(ds.prompts):
            assert tokenizer.decode(ds.toks[i]) == p["text"].rsplit(" ", 1)[0]
            assert ds.word_idx["end"][i].item() == ds.toks.shape[1] - 1, "END is the last position in toks"
