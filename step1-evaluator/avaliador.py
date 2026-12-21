"""Avaliador do Step 1 — implemente do zero, só com numpy.

Cada função tem a assinatura e o contrato. Os testes em test_avaliador.py
verificam o comportamento; eles não mostram a solução.
"""

import numpy as np


def matriz_confusao(y_true, y_pred):
    """Devolve (tp, fp, fn, tn) como inteiros.

    y_true e y_pred são sequências de 0/1 do mesmo tamanho.
    TP: previu 1 e era 1. FP: previu 1 e era 0.
    FN: previu 0 e era 1. TN: previu 0 e era 0.
    """
    raise NotImplementedError


def precision(tp, fp):
    """TP / (TP + FP). Se TP + FP == 0, retorne 0.0."""
    raise NotImplementedError


def recall(tp, fn):
    """TP / (TP + FN). Se TP + FN == 0, retorne 0.0."""
    raise NotImplementedError


def f1(p, r):
    """Média harmônica de p e r. Se p + r == 0, retorne 0.0."""
    raise NotImplementedError


def avaliar(y_true, y_pred):
    """Devolve dict com tp, fp, fn, tn, precision, recall, f1, acuracia."""
    raise NotImplementedError


def precision_at_k(relevantes, k):
    """Dos k primeiros itens de `relevantes` (lista de 0/1 na ordem
    devolvida pelo sistema), a fração que é 1. Se k > len, use len."""
    raise NotImplementedError


def recall_at_k(relevantes, total_relevantes, k):
    """Dos `total_relevantes` itens relevantes que existem, a fração
    que aparece nos k primeiros de `relevantes`. Se total == 0, 0.0."""
    raise NotImplementedError
