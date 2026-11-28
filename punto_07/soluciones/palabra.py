"""Clasificador posicional one-hot con una capa tanh entrenada en NumPy."""

import numpy as np


def preparar(entradas):
    return {"ancho": max(len(secuencia) for secuencia in entradas)}


def codificar(entradas, codificador):
    ancho = codificador["ancho"]
    X = np.zeros((len(entradas), ancho * 26), dtype=np.float64)
    for fila, secuencia in enumerate(entradas):
        ids = np.asarray(secuencia, dtype=np.int64)
        if len(ids) > ancho or np.any((ids < 0) | (ids > 26)):
            raise ValueError("Longitud o ID de letra inválido")
        posiciones = np.flatnonzero(ids)
        columnas = posiciones * 26 + (ids[posiciones] - 1)
        X[fila, columnas] = 1
    return X


def log_softmax(Z):
    D = Z - Z.max(axis=1, keepdims=True)
    return D - np.log(np.exp(D).sum(axis=1, keepdims=True))


def forward(X, pesos):
    H = np.tanh(X @ pesos["W1"] + pesos["b1"])
    return H, log_softmax(H @ pesos["W2"] + pesos["b2"])


def fit(X, y, n_clases):
    ocultas = 16
    n, columnas = X.shape
    rng = np.random.default_rng(642)
    escala1 = np.sqrt(6 / (columnas + ocultas))
    escala2 = np.sqrt(6 / (ocultas + n_clases))
    pesos = {"W1": rng.uniform(-escala1, escala1, (columnas, ocultas)),
             "b1": np.zeros(ocultas),
             "W2": rng.uniform(-escala2, escala2, (ocultas, n_clases)),
             "b2": np.zeros(n_clases)}
    filas = np.arange(n)
    perdidas = []
    for paso in range(301):
        H, log_p = forward(X, pesos)
        perdidas.append(-log_p[filas, y].mean())
        if paso == 300:
            break
        delta = np.exp(log_p)
        delta[filas, y] -= 1
        delta /= n
        delta_oculta = (delta @ pesos["W2"].T) * (1 - H**2)
        pesos["W2"] -= 0.25 * (H.T @ delta)
        pesos["b2"] -= 0.25 * delta.sum(axis=0)
        pesos["W1"] -= 0.25 * (X.T @ delta_oculta)
        pesos["b1"] -= 0.25 * delta_oculta.sum(axis=0)
    return pesos, np.asarray(perdidas)


def predict_proba(X, pesos):
    return np.exp(forward(X, pesos)[1])
