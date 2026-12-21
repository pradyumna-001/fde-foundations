"""Autocheque do avaliador.

Rode com pytest (python -m pytest test_avaliador.py -v) ou direto,
sem instalar nada: python test_avaliador.py
"""

import math

from avaliador import (
    avaliar,
    f1,
    matriz_confusao,
    precision,
    precision_at_k,
    recall,
    recall_at_k,
)


def perto(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def test_matriz_confusao_exemplo_do_papel():
    # O exemplo da sua folha: sistema marcou 10, 8 certos, 2 alarmes falsos;
    # existiam 12 positivos reais, 4 escaparam.
    y_true = [1] * 8 + [0] * 2 + [1] * 4 + [0] * 6
    y_pred = [1] * 10 + [0] * 10
    tp, fp, fn, tn = matriz_confusao(y_true, y_pred)
    assert (tp, fp, fn, tn) == (8, 2, 4, 6)


def test_precision_recall_do_exemplo():
    assert perto(precision(8, 2), 0.80)
    assert perto(recall(8, 4), 8 / 12)


def test_denominador_zero():
    assert precision(0, 0) == 0.0
    assert recall(0, 0) == 0.0
    assert f1(0.0, 0.0) == 0.0


def test_f1_e_media_harmonica():
    # F1 fica perto do menor dos dois, não no meio aritmético.
    assert perto(f1(1.0, 0.5), 2 * 1.0 * 0.5 / 1.5)
    assert perto(f1(0.9, 0.9), 0.9)


def test_classificador_preguicoso():
    # 99 negativos, 1 positivo; o sistema diz "não" para tudo.
    y_true = [0] * 99 + [1]
    y_pred = [0] * 100
    r = avaliar(y_true, y_pred)
    assert perto(r["acuracia"], 0.99)
    assert r["recall"] == 0.0  # acurácia alta, sistema inútil


def test_avaliar_completo():
    y_true = [1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 1, 0, 1, 1]
    r = avaliar(y_true, y_pred)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 2, 1, 1)
    assert perto(r["precision"], 0.5)
    assert perto(r["recall"], 2 / 3)


def test_precision_at_k():
    # O sistema devolveu 5 documentos; relevantes nas posições 1, 3 e 4.
    relevantes = [1, 0, 1, 1, 0]
    assert perto(precision_at_k(relevantes, 3), 2 / 3)
    assert perto(precision_at_k(relevantes, 5), 3 / 5)
    assert perto(precision_at_k(relevantes, 99), 3 / 5)


def test_recall_at_k():
    relevantes = [1, 0, 1, 1, 0]
    # Existem 4 relevantes no total; nos 3 primeiros apareceram 2.
    assert perto(recall_at_k(relevantes, 4, 3), 0.5)
    assert perto(recall_at_k(relevantes, 4, 5), 0.75)
    assert recall_at_k(relevantes, 0, 5) == 0.0


if __name__ == "__main__":
    import sys

    testes = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    falhas = 0
    for nome, fn in testes:
        try:
            fn()
            print(f"PASSOU  {nome}")
        except Exception as e:  # noqa: BLE001 - autocheque simples
            falhas += 1
            detalhe = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            print(f"FALHOU  {nome}: {detalhe}")
    print(f"\n{len(testes) - falhas}/{len(testes)} testes passaram.")
    sys.exit(1 if falhas else 0)
