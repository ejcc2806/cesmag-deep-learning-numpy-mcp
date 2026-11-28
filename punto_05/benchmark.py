"""Benchmark reproducible de las dos familias de modelos en Ollama."""

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
from math import comb
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "validar.py"
MODELS = (
    ("qwen_base", "qwen2.5-coder:1.5b-instruct-q4_K_M"),
    ("qwen_ajustado", "Tune_qwen2.5-coder-1.5b:latest"),
    ("deepseek_base", "deepseek-coder:1.3b-instruct-q4_K_M"),
    ("deepseek_ajustado", "Tune_deepseek-coder-1.3b:latest"),
)
CASE_IDS = ("texto_audiovisual_01", "texto_cartografia_04",
            "palabra_lexico_parcial_03", "palabra_sellos_02")
SAMPLES = 5
OPTIONS = {"num_ctx": 3072, "num_predict": 1400, "temperature": 0.6, "top_p": 0.95,
           "top_k": 40, "num_thread": 3}
DEPENDENCIES = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
OLD_INSTRUCTION = (" Incluye un bloque Python con la solución y otro bloque con pruebas "
                   "que comprueben formas, pérdida, inferencia y estabilidad.")


def load_jsonl(file):
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def write_json(file, data):
    temporary = file.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(file)


def specifications(dataset):
    names = ("evaluacion_prompts.jsonl", "evaluacion_referencias.jsonl", "train.jsonl",
             "validation.jsonl")
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))["sha256"]
    for name in names:
        if sha(dataset / name) != manifest[name]:
            raise ValueError(f"SHA-256 incorrecto: {name}")
    prompts = {x["id"]: x for x in load_jsonl(dataset / names[0])}
    refs = {x["id"]: x for x in load_jsonl(dataset / names[1])}
    used = {x["familia"] for name in names[2:] for x in load_jsonl(dataset / name)}
    cases = []
    for identifier in CASE_IDS:
        case, entry = refs[identifier], prompts[identifier]
        raw = entry["prompt"]
        if case["familia"] in used or raw != case["messages"][0]["content"]:
            raise ValueError(f"Partición incorrecta: {identifier}")
        if raw.count(OLD_INSTRUCTION) != 1:
            raise ValueError(f"Formato inesperado: {identifier}")
        encode = ("encode(train, query) devuelve las matrices (X, Q)."
                  if case["dominio"] == "texto" else
                  "encode(sequences) devuelve la matriz X. La secuencia de ceros se codifica en cero.")
        case["consulta"] = raw.replace(OLD_INSTRUCTION, "") + (
            "\n\nEntrega un único bloque Python con las funciones y sus dependencias. "
            "El evaluador ejecutará pruebas externas. "
            f"{encode} fit(X, y) devuelve (estado, historial_de_perdida), "
            "con los IDs de clase en y como array NumPy, pérdidas inicial y final incluidas. "
            "predict_proba(X, estado) devuelve una matriz (filas, clases). "
            "softmax(logits) usa normalización estable por filas. Aprende de X e y en fit."
        )
        cases.append(case)
    return cases, {name: manifest[name] for name in names}


def call_api(path, payload=None, timeout=15):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request("http://127.0.0.1:11434" + path, data=body,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def model_digests():
    available = {row["name"]: row["digest"] for row in call_api("/api/tags")["models"]}
    return {slug: available[name] for slug, name in MODELS}


def sample(model, case, seed):
    payload = {"model": model, "prompt": case["consulta"], "stream": False,
               "keep_alive": "15m", "options": dict(OPTIONS, seed=seed)}
    for attempt in range(3):
        try:
            started = perf_counter()
            response = call_api("/api/generate", payload, timeout=360)
            if response.get("done") is True and "response" in response:
                return response, round(perf_counter() - started, 3)
            raise ValueError("Ollama devolvió una generación incompleta")
        except (URLError, TimeoutError, ValueError) as error:
            if attempt == 2:
                raise
            print(f"Reintento de servicio {attempt + 1}: {error}", flush=True)
            sleep(3)


def evaluate(source, case):
    with TemporaryDirectory(prefix="numpy-cesmag-") as directory:
        root = Path(directory)
        write_json(root / "solicitud.json", {"source": source, "caso": {
            "dominio": case["dominio"], "pruebas": case["pruebas"],
        }})
        try:
            out = subprocess.run([sys.executable, "-I", str(WORKER), str(root / "solicitud.json")],
                                 cwd=root, capture_output=True, text=True, timeout=15,
                                 env=dict(os.environ, **DEPENDENCIES))
        except subprocess.TimeoutExpired:
            return {"estado": "fallo", "etapa": "limite", "error": "Tiempo de pruebas excedido"}
        if out.returncode:
            return {"estado": "fallo", "etapa": "proceso",
                    "error": f"Salida {out.returncode}: {out.stderr[-400:]}"}
        return json.loads(out.stdout)


def pass_k(n, c, k):
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError("Conteos incompatibles con pass@k")
    return 1 - comb(n - c, k) / comb(n, k)


def preflight(cases):
    for case in cases:
        result = evaluate(case["codigo_numpy"], case)
        if result["estado"] != "aprobado":
            raise RuntimeError(f"La referencia {case['id']} falló: {result}")
        invalid = evaluate("import torch\n" + case["codigo_numpy"], case)
        if invalid["estado"] != "fallo" or invalid["etapa"] != "importaciones":
            raise RuntimeError("La prueba negativa de frameworks prohibidos falló")
    assert pass_k(5, 0, 3) == 0 and pass_k(5, 5, 3) == 1 and pass_k(5, 2, 2) == 0.7
    print(f"Autoprueba: {len(cases)}/{len(cases)} referencias NumPy aprobadas; frameworks rechazados.",
          flush=True)


def key_seed(identifier, index):
    key = f"cesmag-punto05/{identifier}/{index}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % (2**31 - 1)


def records_for(folder, cases):
    records = {}
    for slug, _ in MODELS:
        for case in cases:
            for index in range(1, SAMPLES + 1):
                file = folder / slug / case["id"] / f"{index}.json"
                if file.exists():
                    row = json.loads(file.read_text(encoding="utf-8"))
                    if row["modelo_id"] != slug or row["id"] != case["id"] or row["intento"] != index:
                        raise ValueError(f"Registro incongruente: {file}")
                    records[(slug, case["id"], index)] = row
    return records


def calculate(folder, cases, records):
    per_case = []
    evaluation = {}
    for slug, name in MODELS:
        for case in cases:
            attempts = [row for (model, key, _), row in records.items() if model == slug and key == case["id"]]
            n = len(attempts)
            c = sum(row["prueba"]["estado"] == "aprobado" for row in attempts)
            counts = Counter(row["prueba"]["etapa"] for row in attempts
                             if row["prueba"]["estado"] != "aprobado")
            row = {"modelo_id": slug, "id": case["id"], "dominio": case["dominio"],
                   "aciertos": c, "intentos": n, "fallos": dict(counts)}
            if n == SAMPLES:
                row.update({f"pass@{k}": pass_k(n, c, k) for k in (1, 2, 3)})
            per_case.append(row)
        rows = [row for row in per_case if row["modelo_id"] == slug]
        evaluation[slug] = {"modelo": name}
        for domain in ("global", "texto", "palabra"):
            subset = [row for row in rows if domain == "global" or row["dominio"] == domain]
            total = {"intentos": sum(row["intentos"] for row in subset),
                     "aciertos": sum(row["aciertos"] for row in subset),
                     "prompts_completos": sum(row["intentos"] == SAMPLES for row in subset)}
            if total["prompts_completos"] == len(subset):
                for metric in ("pass@1", "pass@2", "pass@3"):
                    total[metric] = sum(row[metric] for row in subset) / len(subset)
            evaluation[slug][domain] = total
    changes = {}
    for family in ("qwen", "deepseek"):
        before, after = (evaluation[family + "_" + kind]["global"] for kind in ("base", "ajustado"))
        if "pass@3" in before and "pass@3" in after:
            changes[family] = {m: 100 * (after[m] - before[m])
                               for m in ("pass@1", "pass@2", "pass@3")}
    summary = {"intentos_procesados": len(records), "intentos_planificados": len(MODELS)*len(cases)*SAMPLES,
               "modelos": evaluation, "cambio_puntos_porcentuales": changes, "por_prompt": per_case}
    write_json(folder / "resumen.json", summary)
    return summary


def print_summary(report):
    print(f"Intentos registrados: {report['intentos_procesados']}/{report['intentos_planificados']}")
    print(f"{'Modelo':20} {'Aciertos':>9} {'pass@1':>9} {'pass@2':>9} {'pass@3':>9}")
    for slug, row in report["modelos"].items():
        stats = row["global"]
        count = f"{stats['aciertos']}/{stats['intentos']}"
        scores = ["--" if m not in stats else f"{stats[m]:.2%}" for m in ("pass@1", "pass@2", "pass@3")]
        print(f"{slug:20} {count:>9} " + " ".join(f"{s:>9}" for s in scores))
    print("Referencia: pass@k = 1 - C(n-c,k) / C(n,k). Promedio entre prompts.")


def export_csv(folder, rows):
    cols = ["modelo_id", "id", "dominio", "aciertos", "intentos", "pass@1", "pass@2", "pass@3", "fallos"]
    with (folder / "por_prompt.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, fallos=json.dumps(row["fallos"], ensure_ascii=False)))


def run(folder, cases, checksums):
    preflight(cases)
    configuration = {"modelos": [{"id": slug, "nombre": name, "digest": digest}
                                 for (slug, name), digest in zip(MODELS, model_digests().values())],
                     "casos": {c["id"]: c["consulta"] for c in cases},
                     "muestras_por_caso": SAMPLES, "opciones": OPTIONS, "dataset_sha256": checksums,
                     "validador_sha256": sha(WORKER), "benchmark_sha256": sha(Path(__file__)),
                     "ollama": call_api("/api/version")["version"],
                     "python": platform.python_version(), "arquitectura": platform.machine()}
    config = folder / "configuracion.json"
    if config.exists() and json.loads(config.read_text()) != configuration:
        raise RuntimeError("La configuración cambió. Usa otra carpeta de salida para una corrida nueva.")
    write_json(config, configuration)
    records = records_for(folder, cases)
    print(f"Benchmark: {len(MODELS)} modelos, {len(cases)} prompts, {SAMPLES} intentos por prompt.", flush=True)
    for slug, name in MODELS:
        missing = any((slug, case["id"], index) not in records for case in cases
                      for index in range(1, SAMPLES + 1))
        if not missing:
            continue
        print(f"\nEvaluando {name}", flush=True)
        try:
            for case in cases:
                directory = folder / slug / case["id"]
                directory.mkdir(parents=True, exist_ok=True)
                for index in range(1, SAMPLES + 1):
                    key = slug, case["id"], index
                    if key in records:
                        continue
                    seed = key_seed(case["id"], index)
                    response, seconds = sample(name, case, seed)
                    result = evaluate(response["response"], case)
                    row = {"modelo_id": slug, "id": case["id"], "dominio": case["dominio"],
                           "intento": index, "semilla": seed, "segundos_generacion": seconds,
                           "prueba": result, "ollama": response}
                    write_json(directory / f"{index}.json", row)
                    records[key] = row
                    calculate(folder, cases, records)
                    print(f"[{len(records)}/{len(MODELS)*len(cases)*SAMPLES}] {case['id']} "
                          f"{index}/{SAMPLES} | {result['estado']}:{result['etapa']} | {seconds:.1f} s",
                          flush=True)
        finally:
            call_api("/api/generate", {"model": name, "keep_alive": 0, "stream": False}, timeout=30)
    return calculate(folder, cases, records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datos", type=Path, default=ROOT.parent / "punto_03")
    parser.add_argument("--salida", type=Path, default=ROOT / "resultados")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--resumen", action="store_true")
    args = parser.parse_args()
    cases, checksums = specifications(args.datos)
    if args.preflight:
        preflight(cases)
        return
    args.salida.mkdir(parents=True, exist_ok=True)
    with (args.salida / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = (calculate(args.salida, cases, records_for(args.salida, cases)) if args.resumen
                  else run(args.salida, cases, checksums))
        export_csv(args.salida, report["por_prompt"])
        print_summary(report)


if __name__ == "__main__":
    main()
