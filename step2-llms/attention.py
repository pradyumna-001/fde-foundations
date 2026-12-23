"""Embeddings + scaled dot-product self-attention from scratch (NumPy).

Block 2 of the mini-GPT. Implement the functions below; contracts are in
the docstrings and `test_attention.py` is the feedback loop.

Shapes used throughout:
- token ids: 1-D array of ints, length T
- embedding matrix E: (vocab_size, d_model)
- X: (T, d_model), one row per token position
- W_q, W_k, W_v: (d_model, d_k)
- attention weights: (T, T), row i = how much position i attends to each position
"""

import numpy as np


def embed(token_ids: np.ndarray, embedding_matrix: np.ndarray) -> np.ndarray:
    """Look up the embedding vector of each token id.

    Example: with E = [[1, 0], [0, 1], [1, 1]] and ids [2, 0],
    embed returns [[1, 1], [1, 0]] with shape (2, 2).
    """
    raise NotImplementedError


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along `axis`.

    Each slice along `axis` sums to 1 and stays in (0, 1).
    Subtracting the max before exp() is what keeps it stable
    for large logits such as [1000, 1001].
    """
    raise NotImplementedError


def causal_mask(t: int) -> np.ndarray:
    """Additive mask that blocks attending to future positions.

    Returns a (t, t) float array with 0.0 where position i may attend
    to position j (j <= i) and -inf where it may not (j > i).
    Adding it to the scores before softmax zeroes the future weights.
    """
    raise NotImplementedError


def attention_scores(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Scaled dot-product scores: Q @ K^T / sqrt(d_k).

    q and k have shape (T, d_k); the result has shape (T, T), where
    entry [i, j] is how much position i wants to attend to position j,
    before masking and softmax.
    """
    raise NotImplementedError


def self_attention(
    x: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One causal self-attention head.

    Steps: Q = X @ W_q, K = X @ W_k, V = X @ W_v; scores from
    attention_scores; add causal_mask; softmax rows; output = weights @ V.

    Returns (output, weights): output has shape (T, d_k), weights (T, T)
    with each row summing to 1 and zeros above the diagonal.
    """
    raise NotImplementedError
