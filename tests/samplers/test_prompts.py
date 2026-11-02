import pytest

from hydra.models.toy import ToyTokenizer
from hydra.samplers.prompts import PromptEncoder


def test_target_ids_resolves_each_row_against_its_own_target_tokens():
    i_s = ["alice gave the ball to bob", "carol gave the ball to dave"]
    i_n = ["erin gave the ball to frank", "gina gave the ball to hank"]
    tokenizer = ToyTokenizer(i_s + i_n)
    encoder = PromptEncoder(i_s, i_n, [["bob"], ["dave"]], tokenizer)

    assert encoder.target_ids.shape == (2, 1)
    assert encoder.target_ids[0, 0].item() == tokenizer.convert_tokens_to_ids(["bob"])[0]
    assert encoder.target_ids[1, 0].item() == tokenizer.convert_tokens_to_ids(["dave"])[0]
    assert encoder.target_ids[0, 0].item() != encoder.target_ids[1, 0].item()


def test_target_ids_supports_multiple_targets_per_row():
    i_s = ["alice gave the ball to bob"]
    i_n = ["carol gave the ball to dave"]
    tokenizer = ToyTokenizer(i_s + i_n)
    encoder = PromptEncoder(i_s, i_n, [["bob", "alice"]], tokenizer)

    assert encoder.target_ids.shape == (1, 2)
    assert encoder.target_ids[0].tolist() == tokenizer.convert_tokens_to_ids(["bob", "alice"])


def test_rejects_a_flat_target_tokens_sequence():
    """A str is iterable, so a flat Sequence[str] would otherwise be split into characters."""
    i_s = ["alice gave the ball to bob"]
    i_n = ["carol gave the ball to dave"]
    tokenizer = ToyTokenizer(i_s + i_n)
    with pytest.raises(ValueError, match="flat sequence of strings"):
        PromptEncoder(i_s, i_n, ["bob"], tokenizer)


def test_rejects_ragged_target_tokens_rows():
    """Guards against torch.tensor()'s raw "expected sequence of length N at dim 1"
    error. PCI builds this class before its Query, so Query's check never runs."""
    i_s = ["alice gave the ball to bob", "carol gave the ball to dave"]
    i_n = ["erin gave the ball to frank", "gina gave the ball to hank"]
    tokenizer = ToyTokenizer(i_s + i_n)
    with pytest.raises(ValueError, match="same length"):
        PromptEncoder(i_s, i_n, [["bob"], ["dave", "carol"]], tokenizer)
