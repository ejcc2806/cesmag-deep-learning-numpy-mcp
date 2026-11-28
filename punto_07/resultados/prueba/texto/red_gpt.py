"""Clasificador TF-IDF con una red ReLU entrenada en NumPy."""

import re

import numpy as np


def tokens(texto):
    return re.findall(r"[^\W\d_]+", texto.casefold())


def preparar(entradas):
    documentos = [tokens(texto) for texto in entradas]
    vocabulario = sorted({palabra for documento in documentos for palabra in documento})
    conjuntos = [set(documento) for documento in documentos]
    frecuencias = np.array([sum(palabra in documento for documento in conjuntos)
                            for palabra in vocabulario], dtype=np.float64)
    idf = 1 + np.log((len(documentos) + 1) / (1 + frecuencias))
    return {"vocabulario": vocabulario, "idf": idf.tolist()}


def codificar(entradas, codificador):
    vocabulario = codificador["vocabulario"]
    indice = {palabra: j for j, palabra in enumerate(vocabulario)}
    X = np.zeros((len(entradas), len(vocabulario)))
    for i, texto in enumerate(entradas):
        columnas = [indice[palabra] for palabra in tokens(texto) if palabra in indice]
        np.add.at(X[i], columnas, 1)
    X *= np.asarray(codificador["idf"])
    norma = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(norma == 0, 1, norma)


def log_softmax(Z):
    desplazado = Z - Z.max(axis=1, keepdims=True)
    return desplazado - np.log(np.exp(desplazado).sum(axis=1, keepdims=True))


def forward(X, pesos):
    H = np.maximum(X @ pesos["W1"] + pesos["b1"], 0)
    return H, log_softmax(H @ pesos["W2"] + pesos["b2"])


def fit(X, y, n_clases):
    rng = np.random.default_rng(642)
    entradas, columnas = X.shape
    ocultas = 16
    pesos = {"W1": rng.normal(0, np.sqrt(2 / columnas), (columnas, ocultas)),
             "b1": np.zeros(ocultas),
             "W2": rng.normal(0, np.sqrt(1 / ocultas), (ocultas, n_clases)),
             "b2": np.zeros(n_clases)}
    filas = np.arange(entradas)
    perdidas = []
    for paso in range(301):
        H, log_p = forward(X, pesos)
        perdidas.append(-np.mean(log_p[filas, y]))
        if paso == 300:
            break
        dZ = np.exp(log_p)
        dZ[filas, y] -= 1
        dZ /= entradas
        dH = (dZ @ pesos["W2"].T) * (H > 0)
        pesos["W2"] -= 0.25 * (H.T @ dZ)
        pesos["b2"] -= 0.25 * dZ.sum(axis=0)
        pesos["W1"] -= 0.25 * (X.T @ dH)
        pesos["b1"] -= 0.25 * dH.sum(axis=0)
    return pesos, np.asarray(perdidas)


def predict_proba(X, pesos):
    _, log_p = forward(X, pesos)
    return np.exp(log_p)
