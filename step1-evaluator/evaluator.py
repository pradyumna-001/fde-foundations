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
    raise NotImplementedError


def precision(tp, fp):
    """TP / (TP + FP). If TP + FP == 0, return 0.0."""
    raise NotImplementedError


def recall(tp, fn):
    """TP / (TP + FN). If TP + FN == 0, return 0.0."""
    raise NotImplementedError


def f1(p, r):
    """Harmonic mean of p and r. If p + r == 0, return 0.0."""
    raise NotImplementedError


def evaluate(y_true, y_pred):
    """Return a dict with tp, fp, fn, tn, precision, recall, f1, accuracy."""
    raise NotImplementedError


def precision_at_k(relevant, k):
    """Of the first k items of `relevant` (a 0/1 list in the order the
    system returned them), the fraction that is 1. If k > len, use len."""
    raise NotImplementedError


def recall_at_k(relevant, total_relevant, k):
    """Of the `total_relevant` relevant items that exist, the fraction
    that appears in the first k of `relevant`. If total == 0, return 0.0."""
    raise NotImplementedError
