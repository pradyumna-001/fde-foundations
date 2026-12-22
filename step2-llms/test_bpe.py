from bpe import decode, encode, get_stats, merge_pair, train_bpe


def test_get_stats_counts_adjacent_pairs():
    assert get_stats(["a", "b", "a", "b"]) == {("a", "b"): 2, ("b", "a"): 1}
    assert get_stats(["a"]) == {}
    assert get_stats([]) == {}


def test_merge_pair_is_left_to_right_non_overlapping():
    assert merge_pair(["a", "b", "a", "b"], ("a", "b")) == ["ab", "ab"]
    assert merge_pair(["a", "a", "a"], ("a", "a")) == ["aa", "a"]
    assert merge_pair(["a", "b"], ("x", "y")) == ["a", "b"]


def test_train_bpe_learns_most_frequent_pair_first():
    merges = train_bpe("ababab", vocab_size=10)
    assert merges[0] == ("a", "b")


def test_train_bpe_respects_vocab_size():
    corpus = "o cliente pediu uma simulação da parcela da moto"
    initial_vocab = len(set(corpus))
    merges = train_bpe(corpus, vocab_size=initial_vocab + 5)
    assert len(merges) <= 5


def test_train_bpe_stops_when_no_pair_repeats():
    assert train_bpe("abc", vocab_size=100) == []


def test_encode_applies_merges_in_learned_order():
    merges = [("a", "b"), ("ab", "c")]
    assert encode("abc", merges) == ["abc"]
    # Reverse order cannot form "abc": ("ab", "c") never matches first.
    assert encode("abc", list(reversed(merges))) == ["ab", "c"]


def test_roundtrip_on_corpus_text():
    corpus = open("corpus_pt.txt", encoding="utf-8").read()
    merges = train_bpe(corpus, vocab_size=300)
    assert merges, "expected at least one merge from the corpus"
    assert decode(encode(corpus, merges)) == corpus


def test_roundtrip_with_unseen_character():
    merges = train_bpe("ababab", vocab_size=10)
    text = "abzab"
    assert decode(encode(text, merges)) == text
