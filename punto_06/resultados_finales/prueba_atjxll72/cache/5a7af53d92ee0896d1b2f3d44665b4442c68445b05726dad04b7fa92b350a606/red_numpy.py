"""Red NumPy generada por el agente CESMAG."""

DOMINIO = 'palabra'
MODO = 'posicional'
ACTIVATION = 'tanh'
HIDDEN = 16
RATE = 0.25
PASOS = 300
SEED = 642
N_CLASSES = 3

import re
import numpy as np


def tokens(documento):
    return re.findall(r"[^\W\d_]+", documento.casefold())


def preparar(entradas):
    if DOMINIO == "texto":
        vocabulario = sorted({palabra for texto in entradas for palabra in tokens(texto)})
        if not 1 <= len(vocabulario) <= 2048:
            raise ValueError("El vocabulario debe contener entre 1 y 2048 palabras")
        codificador = {"vocabulario": vocabulario}
        if MODO == "tfidf":
            X = codificar(entradas, codificador)
            idf = np.log((1 + len(X)) / (1 + np.count_nonzero(X, axis=0))) + 1
            codificador["idf"] = idf.tolist()
        return codificador
    ancho = max(len(entrada) for entrada in entradas)
    return {"ancho": ancho}


def codificar(entradas, codificador):
    if DOMINIO == "texto":
        indice = {palabra: i for i, palabra in enumerate(codificador["vocabulario"])}
        X = np.zeros((len(entradas), len(indice)), dtype=np.float64)
        for fila, texto in enumerate(entradas):
            for palabra in tokens(texto):
                columna = indice.get(palabra)
                if columna is not None:
                    X[fila, columna] += 1
        if MODO == "incidencia":
            return (X > 0).astype(np.float64)
        if "idf" in codificador:
            X *= np.asarray(codificador["idf"])
            norma = np.linalg.norm(X, axis=1, keepdims=True)
            X /= np.where(norma > 0, norma, 1)
        return X

    ancho = codificador["ancho"]
    ids = np.zeros((len(entradas), ancho), dtype=np.int64)
    for fila, valores in enumerate(entradas):
        if len(valores) > ancho:
            raise ValueError(f"La secuencia excede el ancho entrenado de {ancho}")
        ids[fila, :len(valores)] = valores
    one_hot = np.eye(27, dtype=np.float64)[ids][..., 1:]
    if MODO == "histograma":
        return one_hot.sum(axis=1)
    return one_hot.reshape(len(ids), ancho * 26)


def forward(X, state):
    W, b, V, c = state
    h0 = X @ W + b
    if HIDDEN == 0:
        return h0, None
    h = np.maximum(h0, 0) if ACTIVATION == "relu" else np.tanh(h0)
    return h @ V + c, h


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    return exp_shifted / exp_shifted.sum(axis=1, keepdims=True)


def fit(X, y):
    rng = np.random.default_rng(SEED)
    n, d = X.shape
    width = HIDDEN or N_CLASSES
    W = rng.normal(0, 0.1, (d, width))
    b = np.zeros(width)
    V = rng.normal(0, 0.1, (width, N_CLASSES)) if HIDDEN else None
    c = np.zeros(N_CLASSES) if HIDDEN else None
    rows = np.arange(n)
    losses = []
    # Una iteración adicional registra la pérdida con los pesos finales.
    for step in range(PASOS + 1):
        logits, h = forward(X, (W, b, V, c))
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_norm = np.log(np.exp(shifted).sum(axis=1))
        losses.append(np.mean(log_norm - shifted[rows, y]))
        if step == PASOS:
            break
        dz = softmax(logits)
        dz[rows, y] -= 1
        dz /= n
        if HIDDEN:
            derivative = (h > 0) if ACTIVATION == "relu" else 1 - h * h
            dh = (dz @ V.T) * derivative
            V -= RATE * (h.T @ dz)
            c -= RATE * dz.sum(axis=0)
            dz = dh
        W -= RATE * (X.T @ dz)
        b -= RATE * dz.sum(axis=0)
    return (W, b, V, c), np.array(losses)


def predict_proba(X, state):
    logits, _ = forward(X, state)
    return softmax(logits)
