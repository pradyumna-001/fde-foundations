# Step 2 — How LLMs Work: Block 1 (Tokenization / BPE)

Goal of this block: implement Byte Pair Encoding from scratch, in pure
Python, and be able to explain why merge order matters.

This is a deliberately simplified, character-level BPE over the whole
text (spaces included). Production tokenizers differ in two ways worth
naming when you explain this code: they start from bytes (so any text
is representable) and they pre-split the text with a regex before
merging (so merges never cross certain boundaries).

## What to implement (`bpe.py`)

Implement the four functions in order. Each docstring is the contract.

1. `get_stats(tokens)` — count adjacent pairs.
2. `merge_pair(tokens, pair)` — replace every occurrence of the pair
   with the merged token.
3. `train_bpe(corpus, vocab_size)` — learn merges: start from the
   corpus characters, repeatedly merge the most frequent pair until
   the vocabulary reaches `vocab_size` or no pair repeats.
4. `encode(text, merges)` / `decode(tokens)` — apply the merges in
   the order they were learned; decode by concatenation.

Run the tests after each function:

```bash
cd step2-llms
python -m pytest test_bpe.py -v
```

No third-party packages are needed for this block.

## Done when

- All tests in `test_bpe.py` pass.
- `decode(encode(text, merges)) == text` for a sentence from
  `corpus_pt.txt` and for a sentence with a character that never
  appears in the corpus.
- You can explain, without reading: why neither whole words nor
  single characters work as tokens, and why `encode` must apply
  merges in learned order rather than by frequency in the new text.

## Next in this step (later blocks, not now)

- PT vs EN token-cost experiment. Note: measuring with the BPE above
  would be biased, since it is trained on Portuguese. Use a real
  production tokenizer for that comparison, and say so in the write-up.
- Embeddings + self-attention in NumPy (`attention.py`).
- Transformer architecture walkthrough (token to logits).
- Sampling experiment: temperature vs top-k vs top-p.
