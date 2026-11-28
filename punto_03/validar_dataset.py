"""Verifica las referencias NumPy generadas para este paquete."""

import argparse
import ast
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys


ROOT = Path(__file__).resolve().parent
SETS = {"train.jsonl": "entrenamiento", "validation.jsonl": "validacion",
        "evaluacion_referencias.jsonl": "evaluacion"}
ALLOWED = {"numpy", "re"}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def validate_source(source, identifier):
    tree = ast.parse(source, filename=identifier)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = {name.name.partition(".")[0] for name in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules = {(node.module or "").partition(".")[0]}
            assert node.level == 0, identifier
        else:
            continue
        assert modules <= ALLOWED, (identifier, modules)
    return compile(tree, identifier, "exec")


def validate_structure():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for filename, digest in manifest["sha256"].items():
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == digest, filename
    entries, families = [], {}
    for filename, split in SETS.items():
        rows = read_jsonl(ROOT / filename)
        assert dict(Counter(r["dominio"] for r in rows)) == manifest["conteos"][split]
        families[split] = {(r["dominio"], r["familia"]) for r in rows}
        for row in rows:
            assert row["particion"] == split
            assert [m["role"] for m in row["messages"]] == ["user", "assistant"]
            assert "\nexpected =" not in row["messages"][0]["content"], row["id"]
            assert row["codigo_numpy"] in row["messages"][1]["content"], row["id"]
            assert row["pruebas"] in row["messages"][1]["content"], row["id"]
            code = validate_source(row["codigo_numpy"], row["id"])
            tests = validate_source(row["pruebas"], row["id"] + "_pruebas")
            entries.append((row, code, tests))
    assert all(a.isdisjoint(b) for a, b in itertools.combinations(families.values(), 2))
    assert len(entries) == len({row["id"] for row, _, _ in entries}) == manifest["total"]
    assert len(entries) == len({row["messages"][0]["content"] for row, _, _ in entries})
    references = {row["id"]: row["messages"][0]["content"] for row, _, _ in entries
                  if row["particion"] == "evaluacion"}
    prompts = read_jsonl(ROOT / "evaluacion_prompts.jsonl")
    assert len(prompts) == len(references)
    for row in prompts:
        assert set(row) == {"id", "dominio", "prompt"}
        assert row["prompt"] == references[row["id"]]
    return entries, manifest


def validate_numpy(entries):
    import numpy as np

    successes, failures = [], []
    for row, code, tests in entries:
        scope = {"__name__": "referencia_numpy"}
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                exec(code, scope)
                exec(tests, scope)
                result = scope["validar"]()
            successes.append({"id": row["id"], "particion": row["particion"],
                              "dominio": row["dominio"], **result})
        except Exception as exc:
            failures.append({"id": row["id"], "error": repr(exc)})
    return np.__version__, successes, failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--estructura", action="store_true", help="Comprueba estructura y sintaxis")
    parser.add_argument("--salida", type=Path, default=ROOT / "validacion_numpy.json")
    args = parser.parse_args()
    entries, manifest = validate_structure()
    print(f"Estructura, integridad y sintaxis: {len(entries)}/{len(entries)}")
    print("Sin familias compartidas entre las tres particiones")
    for split, counts in manifest["conteos"].items():
        print(f"{split:15}  texto={counts['texto']:2}  palabra={counts['palabra']:2}")
    if args.estructura:
        return 0
    version, successes, failures = validate_numpy(entries)
    summary = {"python": platform.python_version(), "arquitectura": platform.machine(),
               "numpy": version, "aprobados": len(successes), "fallidos": len(failures),
               "pruebas": successes, "errores": failures}
    args.salida.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    for failure in failures:
        print(f"ERROR {failure['id']} {failure['error'][:240]}")
    print(f"Python {summary['python']} | NumPy {version} | {summary['arquitectura']}")
    print(f"Pruebas NumPy: {len(successes)}/{len(entries)}; fallidas: {len(failures)}")
    print(f"Reporte: {args.salida}")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
