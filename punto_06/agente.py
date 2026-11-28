"""Agente de diseño, entrenamiento y caché de redes NumPy."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.error import URLError
from urllib.request import Request, urlopen

# La VM dispone de tres vCPU, compartidas con el motor Ollama.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np


BASE = Path(__file__).resolve().parent
TEMPLATE = BASE / "red_numpy.py.tmpl"
MODEL = "Tune_qwen2.5-coder-1.5b:latest"
MODES = {"texto": ("conteos", "incidencia", "tfidf"),
         "palabra": ("posicional", "histograma")}
ACTIVATIONS = ("lineal", "relu", "tanh")
RATES = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
STEPS = (200, 250, 300, 400)
FIELDS = ("representacion", "activacion", "neuronas", "pasos", "tasa")


def canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def sha(content):
    return hashlib.sha256(content).hexdigest()


def write_json(file, value):
    file.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def normalized_request(raw):
    if not isinstance(raw, dict):
        raise ValueError("La solicitud debe ser un objeto JSON")
    task, examples, query = (raw.get(key) for key in ("tarea", "entrenamiento", "consultas"))
    if not isinstance(task, str) or not 1 <= len(task.strip()) <= 1500:
        raise ValueError("Describe la tarea en texto")
    if not isinstance(examples, list) or not 2 <= len(examples) <= 1000:
        raise ValueError("Incluye de 2 a 1000 ejemplos etiquetados")
    if not isinstance(query, list) or not 1 <= len(query) <= 1000:
        raise ValueError("Incluye de 1 a 1000 consultas")
    data = []
    for row in examples:
        if not isinstance(row, dict) or set(row) != {"entrada", "clase"}:
            raise ValueError("Cada ejemplo necesita entrada y clase")
        if not isinstance(row["clase"], str) or not 1 <= len(row["clase"].strip()) <= 80:
            raise ValueError("La clase debe ser texto no vacío")
        data.append({"entrada": row["entrada"], "clase": row["clase"].strip()})
    domain = "texto" if isinstance(data[0]["entrada"], str) else "palabra"
    for item in [row["entrada"] for row in data] + query:
        if domain == "texto":
            if not isinstance(item, str) or len(item) > 2000:
                raise ValueError("Cada entrada de texto admite hasta 2000 caracteres")
        elif (not isinstance(item, list) or not 1 <= len(item) <= 64 or
              any(type(i) is not int or not 0 <= i <= 26 for i in item)):
            raise ValueError("Cada palabra debe tener de 1 a 64 IDs enteros de 0 a 26")
    classes = sorted({row["clase"] for row in data})
    if not 2 <= len(classes) <= 32:
        raise ValueError("Se necesitan de 2 a 32 clases distintas")
    requested = raw.get("arquitectura", {})
    if not isinstance(requested, dict) or set(requested) - set(FIELDS):
        raise ValueError("Los campos de arquitectura son: " + ", ".join(FIELDS))
    schema_for(domain, requested)
    return task.strip(), data, query, domain, classes, requested


def schema_for(domain, requested):
    choices = {"representacion": MODES[domain], "activacion": ACTIVATIONS,
               "neuronas": (0, 4, 8, 12, 16, 24, 32), "pasos": STEPS, "tasa": RATES}
    for field, value in requested.items():
        if (isinstance(value, bool) or value not in choices[field] or
                (field in ("neuronas", "pasos") and type(value) is not int)):
            raise ValueError(f"Valor no admitido para {field}: {value!r}")
        choices[field] = (value,)
    activation, hidden = requested.get("activacion"), requested.get("neuronas")
    if activation == "lineal" or hidden == 0:
        if activation not in (None, "lineal") or hidden not in (None, 0):
            raise ValueError("La red lineal usa cero neuronas ocultas")
        choices["activacion"], choices["neuronas"] = ("lineal",), (0,)
    elif activation in ("relu", "tanh") or hidden:
        choices["activacion"] = tuple(v for v in choices["activacion"] if v != "lineal")
        choices["neuronas"] = tuple(v for v in choices["neuronas"] if v > 0)
    return {"type": "object", "properties": {k: {"enum": list(v)} for k, v in choices.items()},
            "required": list(FIELDS), "additionalProperties": False}


def validate_plan(plan, schema):
    if not isinstance(plan, dict) or set(plan) != set(FIELDS):
        raise ValueError("La propuesta debe contener todos los campos de arquitectura")
    for name, rule in schema["properties"].items():
        if isinstance(plan[name], bool) or plan[name] not in rule["enum"]:
            raise ValueError(f"Valor fuera del esquema para {name}")
    for field in ("neuronas", "pasos"):
        if type(plan[field]) is not int:
            raise ValueError(f"{field} debe ser entero")
    if (plan["activacion"] == "lineal") != (plan["neuronas"] == 0):
        raise ValueError("Lineal requiere cero neuronas ocultas; ReLU y tanh requieren una capa")
    return plan


def ask_ollama(question, schema, model):
    payload = {"model": model, "prompt": question, "format": schema, "stream": False,
               "keep_alive": 0, "options": {"temperature": 0, "seed": 642,
                                         "num_predict": 250, "num_ctx": 2048, "num_thread": 3}}
    req = Request("http://127.0.0.1:11434/api/generate", data=canon(payload),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        answer = json.load(response)
    if not answer.get("done"):
        raise ValueError("Ollama entregó una respuesta incompleta")
    return json.loads(answer["response"]), answer


def plan_network(task, rows, domain, classes, requested, model, planner):
    schema = schema_for(domain, requested)
    prompt = (
        "Diseña una red neuronal pequeña de NumPy con salida softmax y entropía cruzada. "
        "Devuelve exclusivamente el objeto JSON del esquema. Usa lineal con 0 neuronas, "
        "o relu/tanh con al menos 4 neuronas. Elige hiperparámetros apropiados al problema. "
        "Respeta cada valor de la arquitectura solicitada.\n"
        f"Tarea: {task}\nDominio: {domain}. Clases: {len(classes)}. "
        f"Ejemplos etiquetados: {len(rows)}.\nEsquema: {json.dumps(schema, ensure_ascii=False)}"
    )
    failures = []
    for _ in range(2):
        try:
            plan, raw = planner(prompt, schema, model)
            return validate_plan(plan, schema), raw, failures
        except (ValueError, KeyError) as exc:
            failures.append(str(exc))
            prompt += "\nCorrige este error de la propuesta: " + str(exc)[:160]
    raise ValueError("El modelo no produjo una arquitectura válida: " + "; ".join(failures))


def network_source(template, domain, plan, classes):
    constants = {
        "DOMINIO": domain, "MODO": plan["representacion"], "ACTIVATION": plan["activacion"],
        "HIDDEN": plan["neuronas"], "RATE": plan["tasa"], "PASOS": plan["pasos"],
        "SEED": 642, "N_CLASSES": len(classes),
    }
    header = "\n".join(f"{key} = {value!r}" for key, value in constants.items())
    return '"""Red NumPy generada por el agente CESMAG."""\n\n' + header + "\n\n" + template


def load_network(source):
    scope = {"__name__": "red_numpy"}
    exec(compile(source, "red_numpy.py", "exec"), scope)
    return scope


def state_arrays(scope, rows, classes):
    training = [row["entrada"] for row in rows]
    labels = np.asarray([classes.index(row["clase"]) for row in rows], dtype=np.int64)
    encoder = scope["preparar"](training)
    X = scope["codificar"](training, encoder)
    if not X.any():
        raise ValueError("Todos los ejemplos se codificaron en cero")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        state, losses = scope["fit"](X, labels)
        p = scope["predict_proba"](X, state)
    if not np.isfinite(losses).all() or not losses[-1] < losses[0]:
        raise ValueError("El entrenamiento no redujo la pérdida")
    history = {"perdidas": losses.tolist(), "perdida_inicial": float(losses[0]),
               "perdida_final": float(losses[-1]), "accuracy_entrenamiento":
               float(np.mean(p.argmax(axis=1) == labels))}
    return state, encoder, history


def stored_state(path, meta):
    weights = path / "pesos.npz"
    if sha(weights.read_bytes()) != meta["sha256_pesos"]:
        raise ValueError("El SHA-256 de los pesos guardados no coincide")
    with np.load(weights, allow_pickle=False) as file:
        return tuple(file[key] if key in file.files else None for key in ("W", "b", "V", "c"))


def predict(scope, state, encoder, classes, query):
    X = scope["codificar"](query, encoder)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        probabilities = scope["predict_proba"](X, state)
    if (probabilities.shape != (len(query), len(classes)) or
            not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1)):
        raise ValueError("La salida de inferencia no es una matriz válida de probabilidades")
    return [{"entrada": item, "clase": classes[int(p.argmax())], "probabilidades":
             {name: float(value) for name, value in zip(classes, p)}}
            for item, p in zip(query, probabilities)]


def solve(raw, cache, model=MODEL, planner=ask_ollama):
    started = perf_counter()
    task, rows, query, domain, classes, requested = normalized_request(raw)
    template = TEMPLATE.read_text(encoding="utf-8")
    scope_key = {"tarea": task, "dominio": domain, "arquitectura": requested,
                 "entrenamiento": rows, "modelo": model,
                 "sha256_plantilla": sha(template.encode()), "formato": 1}
    signature = sha(canon(scope_key))
    cache.mkdir(parents=True, exist_ok=True)
    artifact = cache / signature
    timings = {"ollama": 0.0, "sintesis": 0.0, "entrenamiento": 0.0}
    with (cache / f"{signature}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hit = artifact.is_dir()
        if hit:
            meta = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))
            plan = validate_plan(meta["arquitectura"], schema_for(domain, requested))
            source = (artifact / "red_numpy.py").read_text(encoding="utf-8")
            if (meta["firma"] != signature or meta["clases"] != classes or
                    sha(source.encode()) != meta["sha256_codigo"] or
                    sha(canon({"firma": signature, "arquitectura": plan})) != meta["firma_arquitectura"]):
                raise ValueError("Metadatos o código en caché incoherentes")
            scope = load_network(source)
            state = stored_state(artifact, meta)
            encoder = meta["codificador"]
        else:
            begin = perf_counter()
            plan, raw_plan, failures = plan_network(task, rows, domain, classes, requested, model, planner)
            timings["ollama"] = perf_counter() - begin
            begin = perf_counter()
            source = network_source(template, domain, plan, classes)
            scope = load_network(source)
            timings["sintesis"] = perf_counter() - begin
            begin = perf_counter()
            state, encoder, history = state_arrays(scope, rows, classes)
            timings["entrenamiento"] = perf_counter() - begin

        if not hit:
            with TemporaryDirectory(prefix=".entrenando-", dir=cache) as working:
                staging = Path(working) / "artefacto"
                staging.mkdir()
                (staging / "red_numpy.py").write_text(source, encoding="utf-8")
                weights = {key: val for key, val in zip(("W", "b", "V", "c"), state) if val is not None}
                np.savez_compressed(staging / "pesos.npz", **weights)
                meta = {"firma": signature, "firma_arquitectura": sha(canon({
                        "firma": signature, "arquitectura": plan})), "tarea": task,
                        "arquitectura": plan, "arquitectura_solicitada": requested,
                        "modelo": model, "clases": classes, "codificador": encoder,
                        "sha256_codigo": sha(source.encode()),
                        "sha256_pesos": sha((staging / "pesos.npz").read_bytes()),
                        "historial": history}
                write_json(staging / "metadata.json", meta)
                write_json(staging / "propuesta_ollama.json", {"respuesta": raw_plan, "errores": failures})
                staging.rename(artifact)
            state = stored_state(artifact, meta)

        begin = perf_counter()
        predictions = predict(scope, state, encoder, classes, query)
        timings["inferencia"] = perf_counter() - begin
        timings["total"] = perf_counter() - started
    return {"ruta": "cache_hit" if hit else "cache_miss", "modelo": model,
            "firma": signature, "arquitectura": plan, "artefacto": str(artifact),
            "ollama_invocado": not hit, "sintesis_ejecutada": not hit, "entrenado": not hit,
            "segundos": {key: round(sec, 6) for key, sec in timings.items()},
            "perdida_inicial": meta["historial"]["perdida_inicial"],
            "perdida_final": meta["historial"]["perdida_final"], "predicciones": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solicitud", type=Path)
    parser.add_argument("--cache", type=Path, default=BASE / "cache")
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    try:
        result = solve(json.loads(args.solicitud.read_text(encoding="utf-8")), args.cache)
    except (ValueError, TypeError, KeyError, OSError, URLError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    if args.salida:
        write_json(args.salida, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
