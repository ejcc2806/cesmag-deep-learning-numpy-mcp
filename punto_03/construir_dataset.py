"""Construye pares de destilación supervisada para el taller CESMAG."""

import hashlib
import json
from pathlib import Path
from pprint import pformat


ROOT = Path(__file__).resolve().parent

TEXT_GROUPS = (
    ("biblioteca", (("prestamo", "libro novela lectura"), ("archivo", "folio catalogo manuscrito"), ("visita", "guia exposicion recorrido"))),
    ("cultivos", (("siembra", "semilla surco germinacion"), ("riego", "manguera goteo humedad"), ("cosecha", "fruto canasta recoleccion"))),
    ("musica", (("ensayo", "partitura ensayo afinacion"), ("concierto", "tarima concierto publico"), ("grabacion", "estudio toma mezcla"))),
    ("transporte", (("bus", "ruta paradero bus"), ("tren", "riel vagon locomotora"), ("bici", "pedal casco ciclovia"))),
    ("museo", (("pintura", "oleo lienzo pincel"), ("escultura", "marmol cincel pedestal"), ("fotografia", "lente enfoque obturador"))),
    ("panaderia", (("prep", "harina amasado levadura"), ("horno", "bandeja calor corteza"), ("servicio", "vitrina pedido despacho"))),
    ("deportes", (("natacion", "piscina brazada nadador"), ("ciclismo", "bicicleta sprint peloton"), ("atletismo", "pista atleta relevo"))),
    ("universidad", (("agenda", "horario aula calendario"), ("evaluacion", "parcial nota rubricacion"), ("tutoria", "asesoria consulta orientacion"))),
    ("meteorologia", (("lluvia", "lluvia aguacero precipitacion"), ("viento", "viento rafaga vendaval"), ("niebla", "bruma niebla visibilidad"))),
    ("salas", (("reserva", "turno reserva disponibilidad"), ("equipo", "proyector parlante cable"), ("acceso", "credencial llave porteria"))),
    ("audiovisual", (("edicion", "corte montaje secuencia"), ("sonido", "microfono sonido ganancia"), ("luz", "foco iluminacion sombra"))),
    ("cartografia", (("relieve", "ladera altura pendiente"), ("hidrografia", "rio cauce afluente"), ("simbolos", "leyenda icono coordenadas"))),
)

# Las palabras de este ejercicio son formas sintéticas, codificadas con a=1 ... z=26.
WORD_GROUPS = (
    ("inicio", "inicio", ("b", "m", "r")),
    ("terminacion", "final", ("d", "p", "t")),
    ("centro", "centro", ("f", "k", "v")),
    ("repeticion", "conteo", ("b", "g", "j")),
    ("parejas", "pares", ("br", "cl", "fr")),
    ("prefijos", "pares", ("pl", "tr", "gr")),
    ("final_oculto", "completar", ("ba", "se", "to")),
    ("series", "conteo", ("h", "l", "n")),
    ("posicion_fija", "centro", ("d", "g", "z")),
    ("silabas", "pares", ("ch", "fl", "pr")),
    ("lexico_parcial", "completar", ("ge", "mi", "ru")),
    ("sellos", "final", ("c", "s", "x")),
)

LAYERS = (
    ("lineal", 0, 0.4),
    ("relu", 9, 0.32),
    ("tanh", 10, 0.35),
    ("relu", 15, 0.25),
)
TEXT_MODES = ("conteos", "incidencia", "tfidf", "tfidf")
TRAIN_TAGS = ("apertura", "paquete", "zona")
TEST_TAGS = ("registro", "tarjeta")
WORD_TRAIN = ("aeio", "oiua", "euoa")
WORD_TEST = ("uiae", "auio")

TEXT_ENCODER = '''import re

import numpy as np


def encode(train, query):
    def tokens(doc):
        return re.findall(r"[^\\W\\d_]+", doc.casefold())

    vocabulary = sorted({word for doc in train for word in tokens(doc)})
    index = {word: column for column, word in enumerate(vocabulary)}

    def transform(docs):
        X = np.zeros((len(docs), len(index)), dtype=np.float64)
        for row, doc in enumerate(docs):
            for word in tokens(doc):
                column = index.get(word)
                if column is not None:
                    X[row, column] += 1
        return X

    X, Q = transform(train), transform(query)
    if MODE == "incidencia":
        X, Q = (X > 0).astype(float), (Q > 0).astype(float)
    elif MODE == "tfidf":
        idf = np.log((1 + len(X)) / (1 + np.count_nonzero(X, axis=0))) + 1
        for matrix in (X, Q):
            matrix *= idf
            norm = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix /= np.where(norm > 0, norm, 1)
    return X, Q
'''

WORD_ENCODER = '''import numpy as np


def encode(sequences):
    ids = np.asarray(sequences)
    if ids.ndim != 2 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Se requiere una matriz 2D de enteros")
    if np.any((ids < 0) | (ids > 26)):
        raise ValueError("Los índices válidos van de 0 a 26")

    if MODE == "bigramas":
        X = np.zeros((len(ids), 26 * 26))
        rows = np.broadcast_to(np.arange(len(ids))[:, None], ids[:, 1:].shape)
        left, right = ids[:, :-1], ids[:, 1:]
        valid = (left > 0) & (right > 0)
        columns = (left[valid] - 1) * 26 + right[valid] - 1
        np.add.at(X, (rows[valid], columns), 1)
        return X

    one_hot = np.eye(27, dtype=np.float64)[ids][..., 1:]
    if MODE == "histograma":
        return one_hot.sum(axis=1)
    return one_hot.reshape(len(ids), ids.shape[1] * 26)
'''

NETWORK = '''def forward(X, state):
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
    for step in range(251):
        logits, h = forward(X, (W, b, V, c))
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_norm = np.log(np.exp(shifted).sum(axis=1))
        losses.append(np.mean(log_norm - shifted[rows, y]))
        if step == 250:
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
'''


def text_fixtures(categories, variant):
    train, y, query, expected = [], [], [], []
    active = categories[: 2 if variant == 1 else 3]
    for label, (_, terms) in enumerate(active):
        a, b, c = terms.split()
        parts = ((a, b), (b, c), (c, a))
        for slot, (first, second) in enumerate(parts):
            text = " ".join((TRAIN_TAGS[slot], first, second))
            train.append(text if variant % 2 == 0 else text + " " + first)
            y.append(label)
        query.extend((f"{a.upper()}, {c} {TEST_TAGS[0]}", f"{b} {a} {TEST_TAGS[1]}"))
        expected.extend((label, label))
    return train, y, query, expected


def word_fixture(marker, kind, filler, index):
    a, b, c, d = filler
    if kind in ("inicio", "completar"):
        return marker[0] + filler + "e"
    if kind == "final":
        return "e" + filler + marker
    if kind == "centro":
        return a + b + marker + c + d + "e"
    if kind == "conteo":
        return (a + marker + b + marker + c + d if index % 2 == 0
                else marker + a + b + c + marker + d)
    return (a + marker + b + c + d if index % 2 == 0
            else a + b + c + marker + d)


def ids(word, padding):
    return [ord(letter) - 96 for letter in word] + [0] * padding


def word_fixtures(kind, markers, variant):
    train, y, query, expected = [], [], [], []
    for label, marker in enumerate(markers[: 2 if variant == 1 else 3]):
        for index, filler in enumerate(WORD_TRAIN):
            train.append(ids(word_fixture(marker, kind, filler, index), variant % 3))
            y.append(label)
        for index, filler in enumerate(WORD_TEST):
            query.append(ids(word_fixture(marker, kind, filler, index), variant % 3))
            expected.append(label)
    return train, y, query, expected


def section(group_index):
    return ("entrenamiento" if group_index < 8 else
            "validacion" if group_index < 10 else "evaluacion")


def fixture_text(train, y, query, expected):
    names = ("train", "labels", "query", "expected")
    return "\n".join(f"{name} = {pformat(value, width=88)}"
                      for name, value in zip(names, (train, y, query, expected)))


def where_to_encode(domain):
    if domain == "texto":
        return ("    X, Q = encode(train, query)\n"
                "    _, unknown = encode(train, ['zzztokenx'])\n"
                "    assert np.count_nonzero(unknown) == 0\n"
                "    _, blank = encode(train, [''])\n"
                "    assert np.count_nonzero(blank) == 0\n")
    return ("    X, Q = encode(train), encode(query)\n"
            "    assert not encode([[0] * len(train[0])]).any()\n"
            "    try:\n"
            "        encode([[27]])\n"
            "    except ValueError:\n"
            "        pass\n"
            "    else:\n"
            "        raise AssertionError('Se esperaba validar el rango de los IDs')\n")


def checks(domain, train, y, query, expected):
    examples = fixture_text(train, y, query, expected)
    body = "\n".join("    " + row for row in examples.splitlines())
    return ("def validar():\n" + body + "\n" + where_to_encode(domain) + """
    labels = np.array(labels, dtype=np.int64)
    expected = np.array(expected, dtype=np.int64)
    assert X.shape[0] == len(labels) and Q.shape[0] == len(expected)
    assert X.shape[1] == Q.shape[1] and X.shape[1] > 0
    state, losses = fit(X, labels)
    probabilities = predict_proba(Q, state)
    assert probabilities.shape == (len(Q), N_CLASSES)
    assert np.all(np.isfinite(losses)) and np.all(np.isfinite(probabilities))
    assert losses[-1] < 0.7 * losses[0], losses.tolist()
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.array_equal(probabilities.argmax(axis=1), expected), probabilities
    extreme = softmax(np.array([[10000., 10001., 10002.], [-10000., -10001., -10002.]]))
    assert np.isfinite(extreme).all() and np.allclose(extreme.sum(axis=1), 1)
    return dict(perdida_inicial=float(losses[0]), perdida_final=float(losses[-1]),
                accuracy=float(np.mean(probabilities.argmax(axis=1) == expected)),
                ejemplos_train=len(X), ejemplos_prueba=len(Q))


if __name__ == "__main__":
    print(validar())
""")


def pair(domain, group, group_index, variant, mode, explanation, categories, data):
    train, y, query, expected = data
    assert set(map(str, train)).isdisjoint(map(str, query))
    activation, hidden, rate = LAYERS[variant]
    split = section(group_index)
    seed = 101 + group_index * 4 + variant
    topology = (f"capa oculta de {hidden} neuronas con {activation} y salida softmax"
                if hidden else "una capa afín y salida softmax")
    required_format = ("Incluye un bloque Python con la solución y otro bloque con "
                       "pruebas que comprueben formas, pérdida, inferencia y estabilidad.")
    request = (
        f"{explanation} Clases por ID, desde 0: {', '.join(categories)}. "
        f"Utiliza {topology}, entropía cruzada, 250 actualizaciones por lotes, "
        f"tasa {rate} y semilla {seed}. Implementa pesos, sesgos, propagación, "
        "retropropagación y actualización manual con Python y NumPy. "
        f"{required_format}\n\n"
        f"{fixture_text(train, y, query, expected).split(chr(10) + 'expected =', 1)[0]}"
    )
    code = (TEXT_ENCODER if domain == "texto" else WORD_ENCODER) + (
        f"\n\nMODE = {mode!r}\nN_CLASSES = {len(categories)}\n"
        f"ACTIVATION = {activation!r}\nHIDDEN = {hidden}\nRATE = {rate}\nSEED = {seed}\n\n\n"
    ) + NETWORK
    tests = checks(domain, train, y, query, expected)
    compile(code, group, "exec")
    compile(tests, group + "_pruebas", "exec")
    identifier = f"{domain}_{group}_{variant + 1:02}"
    user_message = {"role": "user", "content": request}
    return {
        "id": identifier, "dominio": domain, "familia": group, "particion": split,
        "origen": "GPT, autoría de ejemplos y plantillas expandidas programáticamente",
        "representacion": mode, "arquitectura": activation,
        "codigo_numpy": code, "pruebas": tests,
        "messages": [user_message, {"role": "assistant",
                                    "content": f"```python\n{code}```\n\n"
                                               f"```python\n{tests}```"}]
    }


def records():
    for index, (group, categories) in enumerate(TEXT_GROUPS):
        for variant, mode in enumerate(TEXT_MODES):
            count = 2 if variant == 1 else 3
            titles = [label for label, _ in categories[:count]]
            explanation = (f"Clasifica textos cortos del dominio {group} utilizando {mode}. "
                           "Tokeniza palabras en minúsculas y aprende el vocabulario "
                           "solo con los textos de entrenamiento. Ignora tokens desconocidos.")
            if mode == "tfidf":
                explanation += " Usa IDF suavizada log((1+n)/(1+df))+1 y normalización L2 por fila."
            yield pair("texto", group, index, variant, mode, explanation, titles,
                       text_fixtures(categories, variant))

    modes = {"inicio": "posicional", "final": "posicional", "centro": "posicional",
             "conteo": "histograma", "pares": "bigramas", "completar": "posicional"}
    for index, (group, kind, markers) in enumerate(WORD_GROUPS):
        for variant in range(4):
            mode = modes[kind]
            count = 2 if variant == 1 else 3
            titles = [m[-1] if kind == "completar" else f"patron_{m}" for m in markers[:count]]
            objective = ("predice la última letra omitida" if kind == "completar"
                         else f"infiere la categoría del patrón {kind}")
            explanation = (f"Para el corpus sintético {group}, {objective} a partir de "
                           f"secuencias de IDs (a=1, z=26, 0=relleno). Usa representación "
                           f"{mode} e ignora los ceros de relleno. Rechaza IDs inválidos.")
            yield pair("palabra", group, index, variant, mode, explanation, titles,
                       word_fixtures(kind, markers, variant))


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    data = list(records())
    assert len(data) == len({row["id"] for row in data}) == 96
    prompts = {row["messages"][0]["content"] for row in data}
    assert len(prompts) == len(data)
    split_files = {
        "entrenamiento": "train.jsonl", "validacion": "validation.jsonl",
        "evaluacion": "evaluacion_referencias.jsonl",
    }
    counts, files = {}, {}
    for split, filename in split_files.items():
        selected = [row for row in data if row["particion"] == split]
        path = ROOT / filename
        write_jsonl(path, selected)
        counts[split] = {domain: sum(row["dominio"] == domain for row in selected)
                         for domain in ("texto", "palabra")}
        if split == "evaluacion":
            prompts_only = ROOT / "evaluacion_prompts.jsonl"
            write_jsonl(prompts_only, ({"id": row["id"], "dominio": row["dominio"],
                                         "prompt": row["messages"][0]["content"]}
                                        for row in selected))
            files[prompts_only.name] = hashlib.sha256(prompts_only.read_bytes()).hexdigest()
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "docente_referencia": ["Representación vectorial de palabras",
                               "Estructura y comportamiento de una red neuronal",
                               "Cómo aprende una red neuronal"],
        "teacher": "GPT",
        "forma_de_generacion": "Autoría de soluciones y pruebas por GPT con expansión reproducible de variantes",
        "total": len(data), "conteos": counts, "sha256": files,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    print(json.dumps({"total": len(data), "conteos": counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
