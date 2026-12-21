"""Experiment B — the leakage. Complete the TODOs.

Goal: see with your own eyes a model with ~0 error on train and high
error on test, and understand why evaluating on train is leakage.
"""

import numpy as np


def generate_data(n=40, noise=0.3, seed=42):
    # Few points on purpose: this is the scenario where a high degree
    # memorizes the noise and the test error explodes (verified:
    # degree 12 -> train ~0.03, test ~0.29).
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 1, n))
    y = np.sin(2 * np.pi * x) + rng.normal(0, noise, n)
    return x, y


def mean_squared_error(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def fit_and_evaluate(x_train, y_train, x_eval, y_eval, degree):
    """Fit a polynomial of `degree` on (x_train, y_train) and return the
    mean squared error on (x_eval, y_eval).

    Hint: np.polyfit returns the coefficients; np.polyval applies them.
    """
    # TODO: implement (2 lines)
    coef = np.polyfit(x_train, y_train, degree)
    y_pred = np.polyval(coef, x_eval)
    return mean_squared_error(y_eval, y_pred)


def main():
    x, y = generate_data()

    # TODO 1: split 70/30 embaralhado, semente fixa
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(x))
    corte = int(0.7 * len(x))
    tr, te = idx[:corte], idx[corte:]
    x_train, y_train = x[tr], y[tr]
    x_test, y_test = x[te], y[te]

    # TODO 2 e 3: para cada grau, erro vazado (treino) e honesto (teste)
    print("grau | erro treino | erro teste")
    for grau in [1, 4, 12]:
        erro_treino = fit_and_evaluate(x_train, y_train, x_train, y_train, grau)
        erro_teste = fit_and_evaluate(x_train, y_train, x_test, y_test, grau)
        print(f"{grau} | {erro_treino:.4f} | {erro_teste:.4f}")


if __name__ == "__main__":
    main()
