"""Importa y prueba los dos GGUF ajustados desde su carpeta en Ubuntu."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen


BASES = {
    "Tune_qwen2.5-coder-1.5b": "qwen2.5-coder:1.5b-instruct-q4_K_M",
    "Tune_deepseek-coder-1.3b": "deepseek-coder:1.3b-instruct-q4_K_M",
}


def generate(payload):
    request = Request("http://127.0.0.1:11434/api/generate",
                      json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as result:
        return json.load(result)


def import_one(folder, model, original):
    gguf = folder / f"{model}-Q4_K_M.gguf"
    metadata = folder / "exportacion.json"
    if not (gguf.is_file() and metadata.is_file()):
        raise FileNotFoundError(f"Se necesitan {gguf} y {metadata}")
    expected = json.loads(metadata.read_text())["sha256"]
    with gguf.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 inválido: {gguf}")
    template = subprocess.check_output(["ollama", "show", "--modelfile", original], text=True)
    lines = template.splitlines()
    positions = [i for i, line in enumerate(lines) if line.startswith("FROM ")]
    if len(positions) != 1:
        raise RuntimeError(f"No se pudo extraer el Modelfile de {original}")
    lines[positions[0]] = "FROM " + str(gguf.resolve())
    with TemporaryDirectory(prefix="modelfile-") as scratch:
        config = Path(scratch) / "Modelfile"
        config.write_text("\n".join(lines) + "\n")
        subprocess.run(["ollama", "create", model, "-f", str(config)], check=True)
    try:
        response = generate({"model": model, "stream": False, "keep_alive": "1m",
                             "prompt": "Escribe una función Python que calcule el cuadrado de un número.",
                             "options": {"num_ctx": 2048, "num_predict": 128, "temperature": 0}})
        if not response.get("done") or not response.get("response", "").strip():
            raise RuntimeError(f"El modelo no devolvió código: {model}")
        (folder / "prueba_ollama.json").write_text(json.dumps(response, ensure_ascii=False, indent=2) + "\n")
        print(f"Importado y probado en Ubuntu: {model}")
    finally:
        generate({"model": model, "keep_alive": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("carpeta", type=Path)
    args = parser.parse_args()
    for model, base in BASES.items():
        import_one(args.carpeta / model, model, base)
    subprocess.run(["ollama", "list"], check=True)
