"""Contraste reproducible entre los artefactos de los puntos 6 y 7."""

import argparse
import ast
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np


BASE = Path(__file__).resolve().parent
CASES = ("texto", "palabra")
REPEATS = 5


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def trace_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def mcp_window(guest_trace):
    host = trace_rows(BASE / "lectura_gpt_mcp.jsonl")
    start = min(datetime.fromisoformat(row["fecha_utc"]) for row in host
                if row["mensaje"].get("method") == "resources/read")
    records = trace_rows(guest_trace)
    replies = [row for row in records if row["mensaje"].get("result", {})
               .get("structuredContent", {}).get("estado") == "inferido"]
    end = max(datetime.fromisoformat(row["fecha_utc"]) for row in replies)
    return {"primera_lectura_utc": start.isoformat(), "ultima_inferencia_utc": end.isoformat(),
            "ventana_observada_segundos": round((end - start).total_seconds(), 3)}


def check_stability(scope, state, shape, route):
    X0 = np.zeros((2, shape[0]), dtype=np.float64)
    logits = [np.array([10000., 10001., 10002.]), np.array([-10000., -10001., -10002.])]
    for bias, winner in zip(logits, (2, 0)):
        if route == "p6":
            W, b, V, _ = state
            trial = W, b, np.zeros_like(V), bias
        else:
            trial = dict(state, W2=np.zeros_like(state["W2"]), b2=bias)
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            p = scope["predict_proba"](X0, trial)
        if not (p.shape == (2, 3) and np.isfinite(p).all() and
                np.allclose(p.sum(axis=1), 1) and (p.argmax(axis=1) == winner).all()):
            raise ValueError("El caso de logits extremos no pasó")


def audit(directory, route, request, expected):
    if route == "p6":
        code_path = directory / "red_numpy.py"
        model_path = directory
    else:
        code_path = directory / "red_gpt.py"
        model_path = directory / "modelo"
    meta = read(model_path / "metadata.json")
    source, weights = code_path.read_bytes(), model_path / "pesos.npz"
    if sha(source) != meta["sha256_codigo"] or sha(weights.read_bytes()) != meta["sha256_pesos"]:
        raise ValueError(f"Falló la verificación de integridad de {directory}")
    tree = ast.parse(source)
    imports = {name.name for node in ast.walk(tree) if isinstance(node, ast.Import)
               for name in node.names}
    if not imports <= {"numpy", "re"} or any(isinstance(n, ast.ImportFrom) for n in ast.walk(tree)):
        raise ValueError("Se detectó una importación fuera del perfil")
    scope = {"__name__": "revision_numpy"}
    exec(compile(tree, str(code_path), "exec"), scope)
    with np.load(weights, allow_pickle=False) as f:
        state = tuple(f[k] for k in ("W", "b", "V", "c")) if route == "p6" else dict(f)
    gain = meta["historial"] if route == "p6" else meta
    losses = np.asarray(gain["perdidas"])
    if losses.shape != (301,) or not np.isfinite(losses).all() or not 0 <= losses[-1] < losses[0]:
        raise ValueError("El historial de pérdida no pasó la verificación")
    X = scope["codificar"](request["consultas"], meta["codificador"])
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        p = scope["predict_proba"](X, state)
    W1 = state[0] if route == "p6" else state["W1"]
    W2 = state[2] if route == "p6" else state["W2"]
    if (X.shape != (len(expected), W1.shape[0]) or W1.shape[1] != 16 or W2.shape != (16, 3)
            or not np.isfinite(X).all() or not np.isfinite(W1).all() or not np.isfinite(W2).all()):
        raise ValueError("Dimensiones de matrices inválidas")
    if (p.shape != (len(expected), 3) or not np.isfinite(p).all() or
            not np.allclose(p.sum(axis=1), 1) or np.any(p < 0)):
        raise ValueError("Probabilidades inválidas")
    check_stability(scope, state, W1.shape, route)
    predictions = [meta["clases"][int(i)] for i in p.argmax(axis=1)]
    return {"aciertos": sum(x == y for x, y in zip(predictions, expected)), "consultas": len(expected),
            "predicciones": predictions, "perdida_inicial": float(losses[0]),
            "perdida_final": float(losses[-1]), "valores_perdida": len(losses),
            "softmax_extremo": "OK", "forma_entrada": list(X.shape),
            "forma_W1": list(W1.shape), "forma_W2": list(W2.shape),
            "importaciones": sorted(imports), "bytes_pesos": weights.stat().st_size,
            "funciones": sum(isinstance(x, ast.FunctionDef) for x in tree.body),
            "sha256_codigo": meta["sha256_codigo"]}


def runner_rss():
    largest = 0
    for pid in Path("/proc").iterdir():
        if not pid.name.isdecimal():
            continue
        try:
            if (pid / "comm").read_text().strip() != "llama-server":
                continue
            status = (pid / "status").read_text()
            parent = next(line.split()[1] for line in status.splitlines()
                          if line.startswith("PPid:"))
            if (Path("/proc") / parent / "comm").read_text().strip() != "ollama":
                continue
            largest = max(largest, next(int(line.split()[1]) for line in status.splitlines()
                                        if line.startswith("VmRSS:")))
        except (OSError, StopIteration):
            continue
    return largest


def time_route(route, case, root, folder, expected):
    command = [sys.executable, str(BASE / "medir.py"), route, case, str(root), str(folder)]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    begin = perf_counter()
    rss_runner = 0
    if route == "p6_nueva":
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              encoding="utf-8", env=env) as process:
            while process.poll() is None:
                rss_runner = max(rss_runner, runner_rss())
                if perf_counter() - begin > 140:
                    process.kill()
                    raise TimeoutError("Se excedieron 140 segundos en el diseño local")
                sleep(0.02)
            stdout, stderr = process.communicate(timeout=5)
            if process.returncode:
                raise RuntimeError(stderr[-700:])
    else:
        process = subprocess.run(command, capture_output=True, encoding="utf-8", env=env,
                                 timeout=20, check=True)
        stdout = process.stdout
    seconds = perf_counter() - begin
    result = json.loads(stdout)
    if result["clases"] != expected:
        raise ValueError(f"Cambió la predicción en {route}/{case}")
    result["total_subproceso_segundos"] = round(seconds, 6)
    result["rss_ollama_runner_kib"] = rss_runner
    return result


def print_report(report):
    print("Punto 8 | Comparación de redes NumPy en Ubuntu")
    print("Mismos datos | 12 ejemplos y 6 consultas por caso | Softmax extremo verificado")
    for case, details in report["casos"].items():
        print(f"\n{case.upper()} | Aciertos P6/P7: "
              f"{details['auditoria']['p6']['aciertos']}/6 y {details['auditoria']['p7']['aciertos']}/6")
        print("Original P6 (nueva / caché): "
              f"{details['original']['p6_nueva']:.4f} / {details['original']['p6_cache']:.4f} s")
        print(f"Original P7 (tres herramientas): {details['original']['p7_herramientas']:.4f} s")
        print("Inferencia con pesos existentes, 5 CLI nuevas por flujo:")
        for route in ("p6_cache", "p7_mcp"):
            measures = details["muestras"][route]
            elapsed = median(row["total_subproceso_segundos"] for row in measures) * 1000
            cpu = median(row["cpu_segundos"] for row in measures) * 1000
            rss = max(row["rss_max_proceso_kib"] for row in measures) / 1024
            print(f"  {route:10} | {elapsed:7.1f} ms mediana | CPU {cpu:6.1f} ms | RSS {rss:5.1f} MiB")
        cold = details["muestras"]["p6_nueva"][0]
        print(f"P6 nuevo en esta auditoría: runner Ollama RSS observado "
              f"{cold['rss_ollama_runner_kib']/1024:.1f} MiB")
    window = report["sesion_mcp"]["ventana_observada_segundos"]
    print(f"\nP7 lectura inicial a última inferencia: {window:.1f} s (sesión completa de trabajo)")
    print("El tiempo de herramientas P7 mide ejecución local; la síntesis GPT se hizo en Codex.")
    print("Evidencia procesada: punto_08/resultados/comparacion.json")


def run(root, destination):
    p6 = root / "punto_06"
    p7 = root / "punto_07"
    p7_run = p7 / "resultados/prueba"
    reports = list((p6 / "resultados_finales").glob("prueba_*/demostracion.json"))
    if len(reports) != 1:
        raise ValueError("Se requiere una demostración final de punto 6")
    p6_report = read(reports[0])["casos"]
    p7_summary = read(p7_run / "resumen.json")
    if sha((p7_run / "traza_mcp.jsonl").read_bytes()) != p7_summary["sha256_traza"]:
        raise ValueError("Traza MCP distinta de la auditada en punto 7")
    expected = read(p6 / "esperado.json")
    if expected != read(p7 / "tareas/esperado.json"):
        raise ValueError("Cambian las etiquetas de evaluación")
    report = {"n_repeticiones": REPEATS, "python": sys.version.split()[0],
              "numpy": np.__version__, "cpus_detectadas": os.cpu_count(),
              "sesion_mcp": mcp_window(p7_run / "traza_mcp.jsonl"), "casos": {}}
    with TemporaryDirectory(prefix=".mediciones-", dir=destination) as folder:
        temp = Path(folder)
        run_copy = temp / "mcp"
        run_copy.mkdir()
        for case in CASES:
            p6_data = (p6 / f"{case}.json").read_bytes()
            if p6_data != (p7 / "tareas" / f"{case}.json").read_bytes():
                raise ValueError(f"El caso {case} no usa datos idénticos")
            original = p6_report[case]
            request = json.loads(p6_data)
            shutil.copytree(p7_run / case, run_copy / case)
            p6_original = reports[0].parent / "cache" / original["primera"]["firma"]
            audit_results = {"p6": audit(p6_original, "p6", request, expected[case]),
                             "p7": audit(p7_run / case, "p7", request, expected[case])}
            measurements = {"p6_nueva": [], "p6_cache": [], "p7_mcp": []}
            print(f"Auditando {case}: dimensiones y estabilidad; midiendo procesos nuevos...",
                  file=sys.stderr, flush=True)
            measurements["p6_nueva"].append(time_route(
                "p6_nueva", case, root, temp / "p6", expected[case]))
            for _ in range(REPEATS):
                measurements["p6_cache"].append(time_route(
                    "p6_cache", case, root, p6_original.parent, expected[case]))
                measurements["p7_mcp"].append(time_route(
                    "p7_mcp", case, root, run_copy, expected[case]))
            report["casos"][case] = {"sha256_tarea": sha(p6_data),
                "original": {"p6_nueva": original["primera"]["segundos"]["total"],
                             "p6_cache": original["segunda"]["segundos"]["total"],
                             "p7_herramientas": p7_summary["casos"][case]["segundos_herramientas"]},
                "auditoria": audit_results, "muestras": measurements}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mostrar", action="store_true")
    parser.add_argument("--evidencias", type=Path, default=BASE.parent)
    opts = parser.parse_args()
    directory = BASE / "resultados"
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / "comparacion.json"
    if opts.mostrar:
        report = read(file)
    else:
        report = run(opts.evidencias.resolve(), directory)
        file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_report(report)


if __name__ == "__main__":
    main()
