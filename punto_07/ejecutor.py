"""Entrena e infiere NumPy en un proceso local con límites de recursos."""

import builtins
from contextlib import redirect_stdout
import json
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

# python -I excluye el directorio del script de la búsqueda de módulos.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from servidor_mcp import sha, verify_code


def write_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.partition(".")[0] not in {"numpy", "re"}:
        raise ImportError(name)
    return builtins.__import__(name, globals, locals, fromlist, level)


def load(source):
    allowed = ["len", "range", "sum", "float", "int", "enumerate", "zip", "min", "max",
               "set", "sorted", "isinstance", "list", "tuple", "dict", "ValueError", "TypeError"]
    safe = {name: getattr(builtins, name) for name in allowed}
    scope = {"__name__": "red_gpt", "__builtins__": dict(safe, __import__=restricted_import)}
    exec(verify_code(source), scope)
    return scope


def features(scope, inputs, encoder):
    X = np.asarray(scope["codificar"](inputs, encoder), dtype=np.float64)
    if X.ndim != 2 or X.shape[0] != len(inputs) or not X.shape[1] or not np.isfinite(X).all():
        raise ValueError("Dimensiones o valores de codificación inválidos")
    return X


def probabilities(scope, X, state, n_classes):
    p = np.asarray(scope["predict_proba"](X, state))
    if (p.shape != (len(X), n_classes) or not np.isfinite(p).all()
            or (p < 0).any() or not np.allclose(p.sum(axis=1), 1)):
        raise ValueError("Probabilidades inválidas")
    return p


def fit(scope, directory, request, code_sha):
    model = directory / "modelo"
    if model.exists():
        raise ValueError("Esta corrida ya contiene pesos entrenados")
    rows = request["entrenamiento"]
    labels = sorted({r["clase"] for r in rows})
    X_raw = [r["entrada"] for r in rows]
    y = np.asarray([labels.index(r["clase"]) for r in rows], dtype=np.int64)
    encoder = scope["preparar"](X_raw)
    X = features(scope, X_raw, encoder)
    begin = perf_counter()
    state, losses = scope["fit"](X, y, len(labels))
    training_seconds = perf_counter() - begin
    losses = np.asarray(losses, dtype=np.float64)
    if (losses.shape != (301,) or not np.isfinite(losses).all() or
            not 0 <= losses[-1] < 0.7 * losses[0]):
        raise ValueError("Se esperan 301 pérdidas finitas y una reducción superior al 30 %")
    if not isinstance(state, dict) or set(state) != {"W1", "b1", "W2", "b2"}:
        raise ValueError("Se requieren W1, b1, W2 y b2")
    shapes = {"W1": (X.shape[1], 16), "b1": (16,), "W2": (16, len(labels)),
              "b2": (len(labels),)}
    for key, shape in shapes.items():
        w = np.asarray(state[key])
        if w.shape != shape or w.dtype.kind != "f" or not np.isfinite(w).all():
            raise ValueError(f"Array de pesos inválido: {key}")
    p = probabilities(scope, X, state, len(labels))
    with TemporaryDirectory(prefix=".ajuste-", dir=directory) as temp:
        staging = Path(temp) / "modelo"
        staging.mkdir()
        weights = staging / "pesos.npz"
        np.savez_compressed(weights, **state)
        meta = {"clases": labels, "codificador": encoder, "perdidas": losses.tolist(),
                "perdida_inicial": float(losses[0]), "perdida_final": float(losses[-1]),
                "accuracy_entrenamiento": float(np.mean(p.argmax(axis=1) == y)),
                "segundos_entrenamiento": round(training_seconds, 6),
                "sha256_codigo": code_sha, "sha256_pesos": sha(weights.read_bytes())}
        write_json(staging / "metadata.json", meta)
        staging.rename(model)
    return {key: meta[key] for key in ("perdida_inicial", "perdida_final", "segundos_entrenamiento",
                                        "accuracy_entrenamiento", "sha256_pesos")} | {
             "estado": "serializado", "artefacto": str(model / "pesos.npz")}


def infer(scope, directory, request, code_sha):
    model = directory / "modelo"
    if not (model / "pesos.npz").exists():
        raise ValueError("Primero invoca entrenar_numpy")
    meta = read_json(model / "metadata.json")
    weights = model / "pesos.npz"
    if code_sha != meta["sha256_codigo"] or sha(weights.read_bytes()) != meta["sha256_pesos"]:
        raise ValueError("Falló la verificación de integridad")
    with np.load(weights, allow_pickle=False) as file:
        state = {name: file[name] for name in file.files}
    inputs = request["consultas"]
    X = features(scope, inputs, meta["codificador"])
    p = probabilities(scope, X, state, len(meta["clases"]))
    predictions = [{"entrada": entry, "clase": meta["clases"][int(row.argmax())],
                    "probabilidades": dict(zip(meta["clases"], row.tolist()))}
                   for entry, row in zip(inputs, p)]
    result = {"estado": "inferido", "pesos_cargados": str(weights), "predicciones": predictions}
    write_json(directory / "inferencias.json", result)
    return result


def main():
    resource.setrlimit(resource.RLIMIT_CPU, (6, 7))
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    method, output, data = sys.argv[1:]
    directory = Path(output)
    source = (directory / "red_gpt.py").read_text(encoding="utf-8")
    call = fit if method == "entrenar_numpy" else infer
    with redirect_stdout(sys.stderr), np.errstate(divide="raise", over="raise", invalid="raise"):
        result = call(load(source), directory, read_json(Path(data)), sha(source.encode()))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
