"""Servidor MCP stdio para generación y ejecución local de redes NumPy."""

import argparse
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parent
VERSION = "2025-11-25"
CASES = ("texto", "palabra")
RESOURCES = {
    "cesmag://tareas/texto": ("Clasificación de textos", ROOT / "tareas/texto.json", "application/json"),
    "cesmag://tareas/palabra": ("Inferencia de palabras", ROOT / "tareas/palabra.json", "application/json"),
    "cesmag://contrato/numpy": ("Contrato de la red NumPy", ROOT / "contrato.txt", "text/plain"),
}


def schema_tool(name, description, extras=None):
    properties = {"caso": {"type": "string", "enum": list(CASES)}}
    if extras:
        properties.update(extras)
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties,
                            "required": list(properties), "additionalProperties": False}}


TOOLS = [
    schema_tool("guardar_codigo", "Valida y guarda el código NumPy de la tarea.",
                {"codigo": {"type": "string", "minLength": 1, "maxLength": 16000}}),
    schema_tool("entrenar_numpy", "Entrena el código guardado y serializa sus pesos en NPZ."),
    schema_tool("inferir", "Carga los pesos aprendidos y predice para las consultas de la tarea."),
]


def sha(content):
    return hashlib.sha256(content).hexdigest()


def verify_code(source):
    if not isinstance(source, str) or not 1 <= len(source) <= 16000:
        raise ValueError("Código de 1 a 16000 caracteres requerido")
    tree = ast.parse(source)
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    required = {"preparar", "codificar", "fit", "predict_proba"}
    if not required <= functions:
        raise ValueError("Faltan funciones del contrato NumPy")
    blocked_attributes = {"load", "save", "savez", "savez_compressed", "loadtxt",
                          "savetxt", "fromfile", "tofile", "dump", "memmap", "ctypeslib",
                          "lib", "testing", "f2py"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(n.name not in ("numpy", "re") for n in node.names):
            raise ValueError("Se permiten numpy y re")
        if isinstance(node, ast.ImportFrom):
            raise ValueError("Usa import numpy as np o import re")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or
                                                node.attr in blocked_attributes):
            raise ValueError(f"Atributo fuera del perfil: {node.attr}")
        if isinstance(node, ast.Name) and (
                node.id.startswith("__") or node.id in
                {"open", "eval", "exec", "compile", "getattr", "globals", "locals", "input"}):
            raise ValueError(f"Nombre fuera del perfil: {node.id}")
    return compile(tree, "red_gpt.py", "exec")


def execute_tool(root, name, arguments):
    spec = next((x for x in TOOLS if x["name"] == name), None)
    if spec is None or not isinstance(arguments, dict):
        raise ValueError("Herramienta o argumentos no admitidos")
    if set(arguments) != set(spec["inputSchema"]["required"]) or arguments["caso"] not in CASES:
        raise ValueError("Argumentos incompatibles con el esquema de la herramienta")
    case = arguments["caso"]
    directory = root / case
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "red_gpt.py"
    begin = perf_counter()
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if name == "guardar_codigo":
            code = arguments["codigo"]
            verify_code(code)
            if source.exists() and source.read_text(encoding="utf-8") != code:
                raise ValueError("Usa una nueva corrida para guardar otra solución")
            if not source.exists():
                temp = source.with_suffix(".tmp")
                temp.write_text(code, encoding="utf-8")
                temp.replace(source)
            answer = {"caso": case, "estado": "guardado", "archivo": str(source),
                      "sha256_codigo": sha(code.encode())}
        else:
            if not source.exists():
                raise ValueError("Primero invoca guardar_codigo")
            data = ROOT / "tareas" / f"{case}.json"
            try:
                worker = subprocess.run(
                    [sys.executable, "-I", str(ROOT / "ejecutor.py"), name, str(directory), str(data)],
                    capture_output=True, encoding="utf-8", timeout=20,
                    env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                             MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1"),
                )
            except subprocess.TimeoutExpired as error:
                raise ValueError("El ejecutor llegó al límite de tiempo") from error
            if worker.returncode:
                raise ValueError(f"Falló el ejecutor: {worker.stderr[-500:].strip()}")
            answer = dict(json.loads(worker.stdout), caso=case)
    answer["segundos_herramienta"] = round(perf_counter() - begin, 6)
    return answer


def reply(identity, **body):
    print(json.dumps({"jsonrpc": "2.0", "id": identity, **body},
                     ensure_ascii=False, allow_nan=False), flush=True)


def rpc_error(identity, code, message):
    reply(identity, error={"code": code, "message": message})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=ROOT / "resultados/prueba")
    args = parser.parse_args()
    state = "nuevo"
    for line in sys.stdin:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            rpc_error(None, -32700, "JSON inválido")
            continue
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            rpc_error(None, -32600, "Solicitud JSON-RPC inválida")
            continue
        method, identity = message.get("method"), message.get("id")
        params = message.get("params", {})
        if "id" not in message:
            if method == "notifications/initialized" and state == "negociado":
                state = "listo"
            continue
        if not isinstance(params, dict):
            rpc_error(identity, -32602, "Los parámetros deben ser un objeto")
            continue
        if method == "initialize" and state == "nuevo":
            state = "negociado"
            reply(identity, result={"protocolVersion": VERSION,
                                    "capabilities": {"tools": {}, "resources": {}},
                                    "serverInfo": {"name": "cesmag-numpy", "version": "1.0.0"}})
        elif method == "ping":
            reply(identity, result={})
        elif state != "listo":
            rpc_error(identity, -32600, "Completa la inicialización")
        elif method == "tools/list":
            reply(identity, result={"tools": TOOLS})
        elif method == "resources/list":
            reply(identity, result={"resources": [
                {"uri": uri, "name": info[0], "mimeType": info[2]} for uri, info in RESOURCES.items()]})
        elif method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or uri not in RESOURCES:
                rpc_error(identity, -32002, "Recurso desconocido")
                continue
            _, path, mime = RESOURCES[uri]
            reply(identity, result={"contents": [
                  {"uri": uri, "mimeType": mime, "text": path.read_text(encoding="utf-8")}]})
        elif method == "tools/call":
            try:
                output = execute_tool(args.salida, params.get("name"), params.get("arguments", {}))
                block = {"type": "text", "text": json.dumps(output, ensure_ascii=False)}
                result = {"content": [block], "structuredContent": output}
            except (OSError, TypeError, ValueError, SyntaxError) as error:
                result = {"isError": True, "content": [{"type": "text", "text": str(error)}]}
            reply(identity, result=result)
        else:
            rpc_error(identity, -32601, "Método MCP no admitido")


if __name__ == "__main__":
    main()
