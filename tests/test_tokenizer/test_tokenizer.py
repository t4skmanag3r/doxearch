import pytest

from doxearch.tokenizer.tokenizer import Tokenizer


class SplitTokenizer(Tokenizer):
    """Minimal concrete Tokenizer that doesn't override tokenize_batch."""

    def tokenize(self, text: str) -> list[str]:
        return text.split()


@pytest.fixture
def tokenizer():
    """Fixture to provide a minimal concrete Tokenizer instance."""
    return SplitTokenizer()


def test_tokenize_batch_default_matches_per_text_tokenize(tokenizer):
    """Test that the default tokenize_batch sequentially applies tokenize()."""
    texts = ["hello world", "foo bar baz", ""]

    expected = [tokenizer.tokenize(text) for text in texts]
    result = tokenizer.tokenize_batch(texts)

    assert result == expected


def test_tokenize_batch_default_ignores_n_process(tokenizer):
    """Test that the default tokenize_batch produces the same result regardless of n_process."""
    texts = ["one two", "three"]

    assert tokenizer.tokenize_batch(texts, n_process=1) == tokenizer.tokenize_batch(
        texts, n_process=4
    )
