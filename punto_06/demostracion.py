"""Prueba los dos dominios y documenta que la caché omite la etapa de diseño."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from agente import BASE, MODEL, solve, write_json


def read_json(file):
    return json.loads(file.read_text(encoding="utf-8"))


def forbid_planner(*args):
    raise AssertionError("Una entrada en caché no debe consultar el modelo Ollama")


def show(report, directory):
    print(f"Punto 6 | Agente NumPy | {report['modelo']}")
    for name, evidence in report["casos"].items():
        new, hit = evidence["primera"], evidence["segunda"]
        print(f"\n{name.upper()} | {new['arquitectura']['representacion']} / "
              f"{new['arquitectura']['activacion']} / {new['arquitectura']['neuronas']} neuronas")
        print(f"CACHE MISS | Ollama sí | síntesis sí | entrenamiento sí | {new['segundos']['total']:.4f} s")
        print(f"CACHE HIT  | Ollama no | síntesis no | entrenamiento no | {hit['segundos']['total']:.4f} s")
        print(f"Firma común: {new['firma'][:16]} | Artefacto: pesos.npz")
        print(f"Pérdida: {new['perdida_inicial']:.6f} -> {new['perdida_final']:.6f}")
        labels = ", ".join(p["clase"] for p in hit["predicciones"])
        print(f"Predicciones: {labels}")
        print(f"Exactitud: {evidence['correctas']}/{len(hit['predicciones'])} | "
              "predicciones y archivos iguales")
    print(f"\nEvidencia: {directory}")


def demo(directory):
    directory.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="prueba_", dir=directory))
    expected = read_json(BASE / "esperado.json")
    report = {"modelo": MODEL, "casos": {}}
    for domain in ("texto", "palabra"):
        print(f"Generando y entrenando la red de {domain}...", flush=True)
        request = read_json(BASE / f"{domain}.json")
        first = solve(request, run / "cache")
        artifact = Path(first["artefacto"])
        files = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in artifact.iterdir()}
        print(f"{domain}: repitiendo sin acceso al planificador...", flush=True)
        hit = solve(request, run / "cache", planner=forbid_planner)
        alternate = solve(dict(request, consultas=request["consultas"][:1]), run / "cache",
                          planner=forbid_planner)
        assert first["ruta"] == "cache_miss" and hit["ruta"] == alternate["ruta"] == "cache_hit"
        assert first["firma"] == hit["firma"] == alternate["firma"]
        assert first["predicciones"] == hit["predicciones"]
        assert alternate["predicciones"] == hit["predicciones"][:1]
        assert all(not hit[key] for key in ("ollama_invocado", "sintesis_ejecutada", "entrenado"))
        assert all((artifact / name).stat().st_mtime_ns == time and
                   (artifact / name).read_bytes() == content for name, (time, content) in files.items())
        labels = [p["clase"] for p in first["predicciones"]]
        correct = sum(prediction == target for prediction, target in zip(labels, expected[domain]))
        report["casos"][domain] = {"primera": first, "segunda": hit, "otra_consulta": alternate,
                                    "esperadas": expected[domain], "correctas": correct}
        write_json(run / "demostracion.json", report)
    show(report, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=BASE / "resultados")
    parser.add_argument("--mostrar", type=Path)
    args = parser.parse_args()
    if args.mostrar:
        show(read_json(args.mostrar), args.mostrar.parent)
    else:
        demo(args.salida)


if __name__ == "__main__":
    main()
