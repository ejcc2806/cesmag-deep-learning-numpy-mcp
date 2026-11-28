"""Ejecuta una solución NumPy y las pruebas externas en un proceso separado."""

import ast
import builtins
import json
from pathlib import Path
import re
import resource
import sys

import numpy as np


IMPORTS = {"numpy", "re", "math", "collections", "itertools", "typing", "string",
           "unicodedata", "__future__"}
BUILTINS = {
    "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int",
    "isinstance", "len", "list", "map", "max", "min", "object", "ord", "pow",
    "print", "range", "reversed", "round", "set", "slice", "sorted", "str", "sum",
    "tuple", "type", "zip", "Exception", "AssertionError", "ValueError",
    "TypeError", "RuntimeError", "IndexError", "KeyError", "ZeroDivisionError",
    "__build_class__",
}
IO_ATTRIBUTES = {
    "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt",
    "genfromtxt", "fromfile", "memmap", "DataSource", "tofile", "dump",
    "ctypeslib", "ctypes", "lib", "f2py", "pickle", "testing",
}
FENCES = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\r?\n(.*?)```",
                    re.IGNORECASE | re.DOTALL)


def controlled_import(name, globals=None, locals=None, fromlist=(), level=0):
    # Las operaciones de NumPy pueden cargar submódulos desde su código C.
    # Las importaciones escritas por el candidato se limitan antes, en el AST.
    if level or name.partition(".")[0] not in IMPORTS:
        raise ImportError(name)
    return builtins.__import__(name, globals, locals, fromlist, level)


def check_code(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [x.name for x in node.names] if isinstance(node, ast.Import) else [node.module]
            if getattr(node, "level", 0) or any(name not in IMPORTS for name in modules):
                raise ImportError(", ".join(str(name) for name in modules))
            if isinstance(node, ast.ImportFrom) and node.module == "numpy":
                if any(name.name in IO_ATTRIBUTES or name.name == "*" for name in node.names):
                    raise ImportError("Importación de NumPy fuera del perfil del taller")
        if isinstance(node, ast.Attribute) and (
                node.attr.startswith("_") or node.attr in IO_ATTRIBUTES):
            raise ValueError(f"Atributo fuera del perfil NumPy del taller: {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__") and node.id != "__name__":
            raise ValueError(f"Nombre reservado: {node.id}")
    return compile(tree, "codigo_generado.py", "exec")


def tests_from_case(case):
    test = ast.parse(case["pruebas"])
    validation = next(x for x in test.body if isinstance(x, ast.FunctionDef) and x.name == "validar")
    inputs = {}
    for node in validation.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List):
            name = node.targets[0]
            if isinstance(name, ast.Name) and name.id in {"train", "query", "labels", "expected"}:
                inputs[name.id] = ast.literal_eval(node.value)
    return inputs


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def evaluate(scope, case, results):
    values = tests_from_case(case)
    train, query = values["train"], values["query"]
    expected = np.asarray(values["expected"], dtype=np.int64)
    y = np.asarray(values["labels"], dtype=np.int64)
    classes = int(y.max()) + 1
    results["etapa"] = "interfaz"
    encode, fit = scope["encode"], scope["fit"]
    predict, softmax = scope["predict_proba"], scope["softmax"]

    results["etapa"] = "dimensiones"
    if case["dominio"] == "texto":
        X, Q = encode(train, query)
        _, unknown = encode(train, ["", "zzztokenx"])
        check(not np.asarray(unknown).any(), "Texto vacío o palabra desconocida con valor distinto de cero")
    else:
        X, Q = encode(train), encode(query)
        check(not np.asarray(encode([[0] * len(train[0])])).any(), "El relleno cero produjo activaciones")
        for invalid in ([[27]], [[-1]]):
            try:
                encode(invalid)
            except ValueError:
                continue
            raise AssertionError("Se esperaba ValueError para un ID inválido")
    X, Q = np.asarray(X), np.asarray(Q)
    check(X.ndim == Q.ndim == 2, "Los datos codificados deben ser matrices")
    check(X.shape[0] == len(train) and Q.shape[0] == len(query), "Número de filas incorrecto")
    check(X.shape[1] == Q.shape[1] and X.shape[1] > 0, "Columnas incompatibles")
    check(np.isfinite(X).all() and np.isfinite(Q).all(), "Codificación no finita")

    results["etapa"] = "entrenamiento"
    state, losses = fit(X.copy(), y.copy())
    losses = np.asarray(losses, dtype=float)
    check(losses.ndim == 1 and len(losses) > 1, "El historial debe guardar al menos dos pérdidas")
    check(np.isfinite(losses).all(), "Pérdida NaN o infinita")
    results["perdida_inicial"] = float(losses[0])
    results["perdida_final"] = float(losses[-1])
    check(0 <= losses[-1] < 0.7 * losses[0], "La pérdida debe bajar más del 30 %")

    results["etapa"] = "inferencia"
    prob = np.asarray(predict(Q, state), dtype=float)
    check(prob.shape == (len(query), classes), f"Forma de salida incorrecta: {prob.shape}")
    check(np.isfinite(prob).all() and (prob >= 0).all(), "Probabilidades inválidas")
    check(np.allclose(prob.sum(axis=1), 1), "La suma por fila debe ser uno")
    results["accuracy"] = float(np.mean(prob.argmax(axis=1) == expected))
    check(np.array_equal(prob.argmax(axis=1), expected), "IDs de inferencia incorrectos")

    results["etapa"] = "estabilidad"
    extreme = np.asarray(softmax(np.array([[10000., 10001., 10002.],
                                           [-10000., -10001., -10002.]])))
    check(extreme.shape == (2, 3) and np.isfinite(extreme).all() and
          np.allclose(extreme.sum(axis=1), 1), "Softmax inestable con logits extremos")
    check(extreme[0].argmax() == 2 and extreme[1].argmax() == 0, "Orden incorrecto en softmax")

    results["etapa"] = "reentrenamiento"
    state, _ = fit(X.copy(), (y + 1) % classes)
    alternative = np.asarray(predict(Q, state), dtype=float)
    check(alternative.shape == prob.shape and np.isfinite(alternative).all() and
          np.array_equal(alternative.argmax(axis=1), (expected + 1) % classes),
          "La inferencia no siguió las etiquetas permutadas")


def main():
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    resource.setrlimit(resource.RLIMIT_CPU, (5, 6))
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    results = {"estado": "fallo", "etapa": "sintaxis"}
    source = request["source"].strip()
    blocks = FENCES.findall(source)
    safe = {name: getattr(builtins, name) for name in BUILTINS}
    safe["__import__"] = controlled_import
    safe["print"] = lambda *args, **kwargs: None
    scope = {"__builtins__": safe, "__name__": "candidato_numpy"}
    try:
        if len(source) > 24000:
            raise ValueError("Código sobrepasa el límite")
        code = check_code(blocks[0] if blocks else source)
        for extra in blocks[1:]:
            check_code(extra)
        results["etapa"] = "carga"
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            exec(code, scope)
            evaluate(scope, request["caso"], results)
        results.update(estado="aprobado", etapa="completo")
    except ImportError as error:
        results.update(etapa="importaciones", error=str(error)[:300])
    except Exception as error:
        results["error"] = f"{type(error).__name__}: {str(error)[:300]}"
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
