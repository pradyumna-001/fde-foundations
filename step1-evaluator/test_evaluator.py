"""Evaluator self-check.

Run with pytest (python -m pytest test_evaluator.py -v) or directly,
with nothing installed: python test_evaluator.py
"""

import math

from evaluator import (
    confusion_matrix,
    evaluate,
    f1,
    precision,
    precision_at_k,
    recall,
    recall_at_k,
)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def test_confusion_matrix_paper_example():
    # The paper example: the system flagged 10, 8 right, 2 false alarms;
    # there were 12 real positives, 4 slipped through.
    y_true = [1] * 8 + [0] * 2 + [1] * 4 + [0] * 6
    y_pred = [1] * 10 + [0] * 10
    tp, fp, fn, tn = confusion_matrix(y_true, y_pred)
    assert (tp, fp, fn, tn) == (8, 2, 4, 6)


def test_precision_recall_of_the_example():
    assert close(precision(8, 2), 0.80)
    assert close(recall(8, 4), 8 / 12)


def test_zero_denominator():
    assert precision(0, 0) == 0.0
    assert recall(0, 0) == 0.0
    assert f1(0.0, 0.0) == 0.0


def test_f1_is_harmonic_mean():
    # F1 stays near the smaller of the two, not at the arithmetic middle.
    assert close(f1(1.0, 0.5), 2 * 1.0 * 0.5 / 1.5)
    assert close(f1(0.9, 0.9), 0.9)


def test_lazy_classifier():
    # 99 negatives, 1 positive; the system says "no" to everything.
    y_true = [0] * 99 + [1]
    y_pred = [0] * 100
    r = evaluate(y_true, y_pred)
    assert close(r["accuracy"], 0.99)
    assert r["recall"] == 0.0  # high accuracy, useless system


def test_evaluate_full():
    y_true = [1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 1, 0, 1, 1]
    r = evaluate(y_true, y_pred)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 2, 1, 1)
    assert close(r["precision"], 0.5)
    assert close(r["recall"], 2 / 3)


def test_precision_at_k():
    # The system returned 5 documents; relevant at positions 1, 3 and 4.
    relevant = [1, 0, 1, 1, 0]
    assert close(precision_at_k(relevant, 3), 2 / 3)
    assert close(precision_at_k(relevant, 5), 3 / 5)
    assert close(precision_at_k(relevant, 99), 3 / 5)


def test_recall_at_k():
    relevant = [1, 0, 1, 1, 0]
    # There are 4 relevant items in total; 2 appeared in the first 3.
    assert close(recall_at_k(relevant, 4, 3), 0.5)
    assert close(recall_at_k(relevant, 4, 5), 0.75)
    assert recall_at_k(relevant, 0, 5) == 0.0


if __name__ == "__main__":
    import sys

    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASSED  {name}")
        except Exception as e:  # noqa: BLE001 - simple self-check
            failures += 1
            detail = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            print(f"FAILED  {name}: {detail}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed.")
    sys.exit(1 if failures else 0)
