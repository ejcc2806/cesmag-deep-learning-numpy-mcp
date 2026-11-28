"""Comprueba la secuencia y resume la traza MCP de una corrida."""

import argparse
import hashlib
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def result_messages(path):
    sent = {}
    calls = []
    methods = set()
    protocol = set()
    resources = set()
    trace = path.read_text(encoding="utf-8")
    for row in map(json.loads, trace.splitlines()):
        message = row["mensaje"]
        if "id" not in message:
            continue
        key = row["sesion"], message["id"]
        if row["sentido"] == "cliente_a_servidor":
            if key in sent:
                raise ValueError("Solicitud duplicada en la traza")
            sent[key] = message
            continue
        request = sent.pop(key)
        if "error" in message or message["result"].get("isError"):
            continue
        methods.add(request["method"])
        if request["method"] == "initialize":
            protocol.add(message["result"]["protocolVersion"])
        if request["method"] == "resources/read":
            resources.add(request["params"]["uri"])
        if request["method"] == "tools/call":
            calls.append((request["params"]["name"], message["result"]["structuredContent"]))
    if sent or protocol != {"2025-11-25"}:
        raise ValueError("Faltan respuestas o la versión MCP no coincide")
    if not {"initialize", "tools/list", "resources/list", "resources/read", "tools/call"} <= methods:
        raise ValueError("Traza incompleta de descubrimiento o invocación")
    if len(resources) != 3:
        raise ValueError("Faltan recursos leídos")
    return calls, hashlib.sha256(trace.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directorio", type=Path)
    args = parser.parse_args()
    root = args.directorio.resolve()
    expected = read(BASE / "tareas/esperado.json")
    calls, trace_sha = result_messages(root / "traza_mcp.jsonl")
    summary = {"protocolo": "2025-11-25", "transporte": "stdio", "modelo": "GPT-6 (Codex)",
               "sha256_traza": trace_sha, "casos": {}}
    print("Punto 7 | GPT por cliente MCP | 2025-11-25 | stdio")
    print("Verificado: initialize, tools/list, resources/list y resources/read")
    for case in ("texto", "palabra"):
        results = [(name, row) for name, row in calls if row["caso"] == case]
        if [name for name, _ in results] != ["guardar_codigo", "entrenar_numpy", "inferir"]:
            raise ValueError(f"Secuencia incorrecta para {case}")
        (_, source), (_, train), (_, inference) = results
        path = root / case
        if hashlib.sha256((path / "red_gpt.py").read_bytes()).hexdigest() != source["sha256_codigo"]:
            raise ValueError(f"El código del caso {case} no coincide")
        if hashlib.sha256((path / "modelo/pesos.npz").read_bytes()).hexdigest() != train["sha256_pesos"]:
            raise ValueError(f"Los pesos del caso {case} no coinciden")
        predictions = [row["clase"] for row in inference["predicciones"]]
        reference = expected[case]
        if len(reference) != len(predictions):
            raise ValueError(f"Consultas incompletas para {case}")
        correct = sum(y == t for y, t in zip(predictions, reference))
        accuracy = correct / len(reference)
        elapsed = sum(row["segundos_herramienta"] for _, row in results)
        summary["casos"][case] = {"aciertos": correct, "total": len(reference),
                                  "accuracy": accuracy, "segundos_herramientas": elapsed,
                                  "predicciones": predictions, "entrenamiento": train}
        print(f"\n{case.upper()}")
        print("guardar_codigo -> entrenar_numpy -> inferir")
        print(f"Pérdida: {train['perdida_inicial']:.6f} -> {train['perdida_final']:.6f}")
        print(f"Pesos: {case}/modelo/pesos.npz | Integridad: OK")
        print(f"Predicciones: {', '.join(predictions)}")
        print(f"Exactitud: {correct}/{len(reference)} | Herramientas locales: {elapsed:.4f} s")
    (root / "resumen.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(f"\nTraza y artefactos: {root.relative_to(BASE)}")


if __name__ == "__main__":
    main()
