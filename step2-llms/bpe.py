"""Byte Pair Encoding from scratch (character-level, simplified).

Implement the four functions below. Contracts are in the docstrings;
`test_bpe.py` is the feedback loop.
"""


def get_stats(tokens: list[str]) -> dict[tuple[str, str], int]:
    """Count how often each adjacent pair occurs in `tokens`.

    Example: get_stats(["a", "b", "a", "b"]) == {("a", "b"): 2, ("b", "a"): 1}
    """
    raise NotImplementedError


def merge_pair(tokens: list[str], pair: tuple[str, str]) -> list[str]:
    """Return a new list with every occurrence of `pair` merged.

    Merging is left-to-right and non-overlapping:
    merge_pair(["a", "a", "a"], ("a", "a")) == ["aa", "a"]
    """
    raise NotImplementedError


def train_bpe(corpus: str, vocab_size: int) -> list[tuple[str, str]]:
    """Learn BPE merges from `corpus`.

    Start from the individual characters of the corpus. Repeatedly
    merge the most frequent adjacent pair, recording each merge in
    order, until the vocabulary (initial characters + merges) reaches
    `vocab_size`, or no pair occurs at least twice.

    Returns the merges in the order they were learned.
    """
    raise NotImplementedError


def encode(text: str, merges: list[tuple[str, str]]) -> list[str]:
    """Tokenize `text` by applying `merges` in learned order.

    Characters never seen in training stay as single-character tokens,
    so any text can be encoded.
    """
    raise NotImplementedError


def decode(tokens: list[str]) -> str:
    """Rebuild the original text from tokens."""
    raise NotImplementedError
