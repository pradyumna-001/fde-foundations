"""Byte Pair Encoding from scratch (character-level, simplified).

Implement the four functions below. Contracts are in the docstrings;
`test_bpe.py` is the feedback loop.
"""


from collections import Counter


def get_stats(tokens: list[str]) -> dict[tuple[str, str], int]:
    """Count how often each adjacent pair occurs in `tokens`.

    Example: get_stats(["a", "b", "a", "b"]) == {("a", "b"): 2, ("b", "a"): 1}
    """
    left = 0
    right = 1
    res = {}

    while right < len(tokens):
        cur = (tokens[left], tokens[right])
        res[cur] = res.get(cur, 0) + 1

        left += 1
        right += 1

    return res


def merge_pair(tokens: list[str], pair: tuple[str, str]) -> list[str]:
    """Return a new list with every occurrence of `pair` merged.

    Merging is left-to-right and non-overlapping:
    merge_pair(["a", "a", "a"], ("a", "a")) == ["aa", "a"]
    """
    left = 0
    right = 1
    res = []

    while left < len(tokens):
        if right >= len(tokens):
            res.append(tokens[left])
            break

        cur = (tokens[left], tokens[right])

        if cur != pair:
            res.append(tokens[left])
            left += 1
            right += 1
        else:
            res.append(''.join(cur))
            left += 2
            right += 2

    return res


def train_bpe(corpus: str, vocab_size: int) -> list[tuple[str, str]]:
    """Learn BPE merges from `corpus`.

    Start from the individual characters of the corpus. Repeatedly
    merge the most frequent adjacent pair, recording each merge in
    order, until the vocabulary (initial characters + merges) reaches
    `vocab_size`, or no pair occurs at least twice.

    Returns the merges in the order they were learned.
    """
    tokens = list(corpus)
    merges = []
    len_ = len(set(corpus))
    
    while True:
        stats = get_stats(tokens)

        if all(v < 2 for v in stats.values()):
            break

        if len_ + len(merges) >= vocab_size:
            break

        pair = max(stats, key=stats.get)
        merges.append(pair)
        tokens = merge_pair(tokens, pair)

    return merges


def encode(text: str, merges: list[tuple[str, str]]) -> list[str]:
    """Tokenize `text` by applying `merges` in learned order.

    Characters never seen in training stay as single-character tokens,
    so any text can be encoded.
    """
    tokens = list(text)

    for merge in merges:
        tokens = merge_pair(tokens, merge)

    return tokens


def decode(tokens: list[str]) -> str:
    """Rebuild the original text from tokens."""
    return ''.join(tokens)
