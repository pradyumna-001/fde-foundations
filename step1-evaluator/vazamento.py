"""Experimento B — o vazamento. Complete os TODOs.

Objetivo: ver com os próprios olhos um modelo com erro ~0 no treino
e erro alto no teste, e entender por que avaliar no treino é vazamento.
"""

import numpy as np


def gerar_dados(n=40, ruido=0.3, seed=42):
    # Poucos pontos de propósito: é o cenário em que o grau alto decora
    # o ruído e o erro de teste explode (verificado: grau 12 → treino
    # ≈0,03, teste ≈0,29).
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 1, n))
    y = np.sin(2 * np.pi * x) + rng.normal(0, ruido, n)
    return x, y


def erro_medio_quadratico(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def ajustar_e_avaliar(x_treino, y_treino, x_aval, y_aval, grau):
    """Ajusta polinômio de `grau` em (x_treino, y_treino) e devolve o
    erro quadrático médio em (x_aval, y_aval).

    Dica: np.polyfit devolve os coeficientes; np.polyval aplica.
    """
    # TODO: implemente (2 linhas)
    raise NotImplementedError


def main():
    x, y = gerar_dados()

    # TODO 1: separe treino/teste 70/30 ANTES de qualquer ajuste.
    #         (embaralhe com semente fixa ou corte pela ordem — decida e anote)
    # TODO 2: para grau em [1, 4, 12]:
    #           - erro "com vazamento": ajuste no treino, avalie NO TREINO
    #           - erro honesto: ajuste no treino, avalie NO TESTE
    # TODO 3: imprima a tabela grau x erro-treino x erro-teste
    raise NotImplementedError


if __name__ == "__main__":
    main()
