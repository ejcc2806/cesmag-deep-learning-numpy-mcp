"""Cliente MCP stdio. Traduce operaciones de Codex/terminal a JSON-RPC."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
VERSION = "2025-11-25"


class Client:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.trace = directory / "traza_mcp.jsonl"
        self.session = uuid4().hex
        self.number = 0
        self.process = subprocess.Popen(
            [sys.executable, str(ROOT / "servidor_mcp.py"), "--salida", str(directory)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", bufsize=1,
        )

    def record(self, direction, message):
        entry = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "sesion": self.session,
                 "sentido": direction, "mensaje": message}
        with self.trace.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")

    def send(self, message):
        packet = {"jsonrpc": "2.0", **message}
        self.record("cliente_a_servidor", packet)
        self.process.stdin.write(json.dumps(packet, ensure_ascii=False, allow_nan=False) + "\n")
        self.process.stdin.flush()

    def call(self, method, params=None):
        self.number += 1
        self.send({"id": self.number, "method": method, "params": params or {}})
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("El servidor MCP cerró el canal sin responder")
        answer = json.loads(line)
        self.record("servidor_a_cliente", answer)
        if answer.get("jsonrpc") != "2.0" or answer.get("id") != self.number:
            raise RuntimeError("La versión JSON-RPC o el identificador no coincide")
        if "error" in answer:
            raise RuntimeError(answer["error"]["message"])
        return answer["result"]

    def start(self):
        result = self.call("initialize", {"protocolVersion": VERSION, "capabilities": {},
                           "clientInfo": {"name": "cesmag-codex-terminal", "version": "1.0.0"}})
        if result["protocolVersion"] != VERSION:
            raise RuntimeError("La versión negociada no es compatible")
        self.send({"method": "notifications/initialized"})
        return result

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


def operate(client, args):
    if args.operation == "descubrir":
        resources = client.call("resources/list")["resources"]
        tools = client.call("tools/list")["tools"]
        print("Recursos MCP: " + ", ".join(x["uri"] for x in resources))
        print("Herramientas MCP: " + ", ".join(x["name"] for x in tools))
        if args.completo:
            print(json.dumps({"recursos": resources, "herramientas": tools}, ensure_ascii=False, indent=2))
        return
    if args.operation == "leer":
        uri = ("cesmag://contrato/numpy" if args.caso == "contrato"
               else "cesmag://tareas/" + args.caso)
        result = client.call("resources/read", {"uri": uri})
        text = result["contents"][0]["text"]
        if args.completo or args.caso == "contrato":
            print(text)
        else:
            data = json.loads(text)
            print(f"{uri} | {len(data['entrenamiento'])} ejemplos | {len(data['consultas'])} consultas")
            print(data["tarea"])
        return
    tool = {"guardar": "guardar_codigo", "entrenar": "entrenar_numpy", "inferir": "inferir"}[args.operation]
    arguments = {"caso": args.caso}
    if args.operation == "guardar":
        arguments["codigo"] = args.archivo.read_text(encoding="utf-8")
    result = client.call("tools/call", {"name": tool, "arguments": arguments})
    if result.get("isError"):
        raise RuntimeError(result["content"][0]["text"])
    data = result["structuredContent"]
    print(f"tools/call {tool} | {data['caso']} | {data['estado']} | {data['segundos_herramienta']:.4f} s")
    if tool == "inferir":
        print("Predicciones: " + ", ".join(row["clase"] for row in data["predicciones"]))
    elif tool == "entrenar_numpy":
        print(f"Pérdida: {data['perdida_inicial']:.6f} -> {data['perdida_final']:.6f}")
        print(f"Pesos: {data['artefacto']}")
    else:
        print(f"SHA-256 del código: {data['sha256_codigo']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrida", default="prueba")
    sub = parser.add_subparsers(dest="operation", required=True)
    sub.add_parser("descubrir").add_argument("--completo", action="store_true")
    read = sub.add_parser("leer")
    read.add_argument("caso", choices=("texto", "palabra", "contrato"))
    read.add_argument("--completo", action="store_true")
    for cmd in ("guardar", "entrenar", "inferir"):
        step = sub.add_parser(cmd)
        step.add_argument("caso", choices=("texto", "palabra"))
        if cmd == "guardar":
            step.add_argument("archivo", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", args.corrida):
        parser.error("Identificador de corrida inválido")
    client = Client(ROOT / "resultados" / args.corrida)
    try:
        hello = client.start()
        print(f"MCP {hello['protocolVersion']} | {hello['serverInfo']['name']} | stdio")
        operate(client, args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Error MCP: {error}\n")
    finally:
        client.close()


if __name__ == "__main__":
    main()
