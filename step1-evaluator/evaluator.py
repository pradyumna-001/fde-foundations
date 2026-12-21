"""Step 1 evaluator — implement from scratch, numpy only.

Each function carries its signature and contract. The tests in
test_evaluator.py verify the behavior; they do not show the solution.
"""

import numpy as np


def confusion_matrix(y_true, y_pred):
    """Return (tp, fp, fn, tn) as integers.

    y_true and y_pred are 0/1 sequences of the same length.
    TP: predicted 1 and it was 1. FP: predicted 1 and it was 0.
    FN: predicted 0 and it was 1. TN: predicted 0 and it was 0.
    """
    y_true = np.asanyarray(y_true)
    y_pred = np.asanyarray(y_pred)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    return (tp, fp, fn, tn)


def precision(tp, fp):
    """TP / (TP + FP). If TP + FP == 0, return 0.0."""
    if tp + fp == 0:
        return 0.0

    return tp / (tp + fp)


def recall(tp, fn):
    """TP / (TP + FN). If TP + FN == 0, return 0.0."""
    if tp + fn == 0:
        return 0.0

    return tp / (tp + fn)


def f1(p, r):
    """Harmonic mean of p and r. If p + r == 0, return 0.0."""
    if p + r == 0:
        return 0.0

    return 2 * (p * r) / (p + r)


def accuracy_from_cm(tp, fp, fn, tn):
    total = tp + fp + fn + tn
    return (tp + tn) / total if total > 0 else 0.0


def evaluate(y_true, y_pred):
    """Return a dict with tp, fp, fn, tn, precision, recall, f1, accuracy."""
    cm = confusion_matrix(y_true=y_true, y_pred=y_pred)
    tp = cm[0]
    fp = cm[1]
    fn = cm[2]
    tn = cm[3]

    p = precision(tp, fp)
    r = recall(tp, fn)
    _f1 = f1(p, r)
    ac = accuracy_from_cm(tp, fp, fn, tn)

    res = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": p,
        "recall": r,
        "f1": _f1,
        "accuracy": ac
    }

    return res


def precision_at_k(relevant, k):
    """Of the first k items of `relevant` (a 0/1 list in the order the
    system returned them), the fraction that is 1. If k > len, use len."""
    if k > len(relevant):
        k = len(relevant)

    return np.sum((np.asanyarray(relevant[:k]) == 1)) / len(np.asanyarray(relevant[:k]))


def recall_at_k(relevant, total_relevant, k):
    """Of the `total_relevant` relevant items that exist, the fraction
    that appears in the first k of `relevant`. If total == 0, return 0.0."""
    if total_relevant == 0 or k <= 0:
        return 0.0

    first_k = np.asanyarray(relevant[:k])
    hits = np.sum(first_k == 1)

    return float(hits / total_relevant)

