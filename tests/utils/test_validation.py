import pytest

from hydra.utils.validation import check_mask_coverage


def test_exact_match_does_not_raise():
    check_mask_coverage("masks", {"a": 1, "b": 2}, ["a", "b"])


def test_exact_match_is_order_independent():
    check_mask_coverage("masks", {"b": 2, "a": 1}, ["a", "b"])


def test_empty_masks_against_empty_pool_does_not_raise():
    check_mask_coverage("masks", {}, [])


def test_missing_key_raises_with_key_named():
    with pytest.raises(ValueError, match=r"missing \['b'\]"):
        check_mask_coverage("masks", {"a": 1}, ["a", "b"])


def test_extra_key_raises_with_key_named():
    with pytest.raises(ValueError, match=r"unexpected \['c'\]"):
        check_mask_coverage("masks", {"a": 1, "b": 2, "c": 3}, ["a", "b"])


def test_missing_and_extra_are_both_reported_together():
    with pytest.raises(ValueError, match=r"missing \['b'\], unexpected \['c'\]"):
        check_mask_coverage("masks", {"a": 1, "c": 3}, ["a", "b"])


def test_nonempty_masks_against_empty_pool_raises():
    with pytest.raises(ValueError, match=r"unexpected \['a'\]"):
        check_mask_coverage("masks", {"a": 1}, [])


def test_empty_masks_against_nonempty_pool_raises():
    with pytest.raises(ValueError, match=r"missing \['a'\]"):
        check_mask_coverage("masks", {}, ["a"])


def test_label_appears_verbatim_in_the_message():
    with pytest.raises(ValueError, match=r"^candidate_masks must cover exactly its pool"):
        check_mask_coverage("candidate_masks", {}, ["a"])


def test_pool_accepts_any_iterable_not_just_a_list():
    # pool is typed as Iterable[str]; a generator must work as well as a list,
    # and a pool with a duplicate name must not demand two masks for it.
    check_mask_coverage("masks", {"a": 1}, (name for name in ["a", "a"]))


def test_missing_and_extra_lists_are_sorted():
    with pytest.raises(ValueError, match=r"missing \['x', 'y', 'z'\]"):
        check_mask_coverage("masks", {"c": 1}, ["z", "x", "y"])
