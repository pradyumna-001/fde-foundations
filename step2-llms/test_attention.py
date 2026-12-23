import numpy as np

from attention import attention_scores, causal_mask, embed, self_attention, softmax


def test_embed_looks_up_rows():
    e = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    out = embed(np.array([2, 0, 2]), e)
    assert out.shape == (3, 2)
    assert np.allclose(out, [[1, 1], [1, 0], [1, 1]])


def test_softmax_rows_sum_to_one():
    x = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    out = softmax(x, axis=-1)
    assert np.allclose(out.sum(axis=-1), [1.0, 1.0])
    assert np.allclose(out[1], [1 / 3, 1 / 3, 1 / 3])
    assert out[0, 2] > out[0, 1] > out[0, 0]


def test_softmax_is_numerically_stable():
    out = softmax(np.array([1000.0, 1001.0]))
    assert np.all(np.isfinite(out))
    assert np.allclose(out.sum(), 1.0)
    assert out[1] > out[0]


def test_causal_mask_blocks_future():
    mask = causal_mask(3)
    assert mask.shape == (3, 3)
    assert mask[0, 0] == 0.0
    assert np.isneginf(mask[0, 1]) and np.isneginf(mask[0, 2])
    assert mask[2, 0] == 0.0 and mask[2, 2] == 0.0


def test_attention_scores_shape_and_scaling():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(4, 8))
    k = rng.normal(size=(4, 8))
    scores = attention_scores(q, k)
    assert scores.shape == (4, 4)
    assert np.allclose(scores, q @ k.T / np.sqrt(8))


def test_self_attention_weights_are_causal_distributions():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 8))
    w_q, w_k, w_v = (rng.normal(size=(8, 4)) for _ in range(3))
    out, weights = self_attention(x, w_q, w_k, w_v)
    assert out.shape == (5, 4)
    assert weights.shape == (5, 5)
    assert np.allclose(weights.sum(axis=-1), np.ones(5))
    # No position attends to the future.
    assert np.allclose(np.triu(weights, k=1), 0.0)
    # First position can only attend to itself.
    assert np.isclose(weights[0, 0], 1.0)


def test_self_attention_output_is_weighted_values():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3, 4))
    w_q, w_k, w_v = (rng.normal(size=(4, 4)) for _ in range(3))
    out, weights = self_attention(x, w_q, w_k, w_v)
    assert np.allclose(out, weights @ (x @ w_v))
