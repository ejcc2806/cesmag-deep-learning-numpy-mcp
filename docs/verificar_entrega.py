"""Comprueba datos, registros y pesos del taller sin repetir el entrenamiento."""

from collections import Counter
import csv
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_dataset():
    folder = ROOT / "punto_03"
    manifest = read(folder / "manifest.json")
    for filename, expected in manifest["sha256"].items():
        require(digest(folder / filename) == expected, f"SHA-256 incorrecto: {filename}")
    names = ("train.jsonl", "validation.jsonl", "evaluacion_referencias.jsonl")
    counts = tuple(len((folder / x).read_text(encoding="utf-8").splitlines()) for x in names)
    require(counts == (64, 16, 16), "Tamaño inesperado del dataset")
    validation = read(folder / "validacion_numpy.json")
    require(validation["aprobados"] == 96 and validation["fallidos"] == 0, "Validación NumPy incompleta")
    print("Dataset: 64 + 16 + 16 pares | 96 referencias verificadas")


def verify_benchmark():
    directory = ROOT / "punto_05/resultados"
    indexes = list(directory.glob("*/*/[1-5].json"))
    seeds = {}
    counts = Counter()
    for path in indexes:
        result = read(path)
        key = path.parent.parent.name, path.parent.name
        counts[key] += 1
        seeds.setdefault(key, set()).add(result["semilla"])
    summary = read(directory / "resumen.json")
    require(len(indexes) == summary["intentos_procesados"] == 80, "Faltan intentos del benchmark")
    require(len(counts) == 16 and set(counts.values()) == {5}
            and all(len(value) == 5 for value in seeds.values()), "Muestras o semillas duplicadas")
    with (directory / "por_prompt.csv").open(encoding="utf-8", newline="") as output:
        rows = list(csv.DictReader(output))
    require(len(rows) == 16 and sum(int(x["intentos"]) for x in rows) == 80,
            "El CSV del benchmark no coincide")
    print("Benchmark: 80 intentos | 4 variantes, 4 requerimientos y 5 semillas")


def verify_models():
    cache = ROOT / "punto_06/resultados_finales"
    p7 = ROOT / "punto_07/resultados/prueba"
    models = sorted(cache.glob("prueba_*/cache/*/pesos.npz")) + sorted(p7.glob("*/modelo/pesos.npz"))
    require(len(models) == 4, "Se esperaban cuatro pesos")
    for weights in models:
        meta = read(weights.with_name("metadata.json"))
        require(digest(weights) == meta["sha256_pesos"], f"SHA-256 inválido: {weights}")
        p6 = weights.parent.parent.name == "cache"
        code = weights.with_name("red_numpy.py") if p6 else weights.parent.parent / "red_gpt.py"
        require(digest(code) == meta["sha256_codigo"], f"Código distinto: {code}")
        with ZipFile(weights) as archive:
            require(archive.testzip() is None and len(archive.namelist()) == 4, f"NPZ inválido: {weights}")
    summary = read(p7 / "resumen.json")
    require(digest(p7 / "traza_mcp.jsonl") == summary["sha256_traza"], "Traza MCP modificada")
    print("Modelos: 4 archivos NPZ y su código | SHA-256 y traza MCP verificados")


if __name__ == "__main__":
    verify_dataset()
    verify_benchmark()
    verify_models()
