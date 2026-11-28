"""Fusiona el adaptador y genera GGUF Q4_K_M en el entorno externo."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


REPO = "https://github.com/ggml-org/llama.cpp.git"
REVISION = "115deee8ecfbbacb1ab8a6137b62aac1f2f0724d"


def run(*args, cwd=None):
    subprocess.run([str(arg) for arg in args], cwd=cwd, check=True)


def prepare_llama(runtime):
    source = runtime / "llama.cpp"
    build = source / "build-cesmag"
    quantizer = build / "bin/llama-quantize"
    if not (source / ".git").is_dir():
        run("git", "init", source)
    if not (source / "convert_hf_to_gguf.py").is_file():
        run("git", "fetch", "--depth", "1", REPO, REVISION, cwd=source)
        run("git", "checkout", "--detach", "FETCH_HEAD", cwd=source)
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != REVISION:
        raise RuntimeError(f"Revisión imprevista de llama.cpp: {commit}")
    requirements = source / "requirements/requirements-convert_hf_to_gguf.txt"
    if not requirements.is_file():
        raise FileNotFoundError(requirements)
    venv = runtime / "gguf-venv"
    ready = venv / "dependencias-cesmag-ok"
    if not ready.is_file():
        run(sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", venv)
        run(sys.executable, "-m", "pip", "--python", venv / "bin/python", "install", "-r", requirements)
        ready.write_text(commit + "\n")
    if not quantizer.is_file():
        run("cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_CUDA=OFF", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_TOOLS=ON")
        run("cmake", "--build", build, "--target", "llama-quantize", "-j", "2")
    return source, venv / "bin/python", quantizer


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def export(folder, runtime):
    cfg = json.loads((folder / "metricas.json").read_text())
    final = folder / f"{cfg['nombre']}-Q4_K_M.gguf"
    metadata = folder / "exportacion.json"
    if final.exists() and metadata.exists():
        if sha256(final) != json.loads(metadata.read_text())["sha256"]:
            raise RuntimeError(f"GGUF existente con hash inválido: {final}")
        print(f"GGUF ya verificado: {final}")
        return
    source, interpreter, quantizer = prepare_llama(runtime)
    torch.set_num_threads(2)
    start = time.perf_counter()
    with TemporaryDirectory(prefix="fusion-", dir=runtime) as staging:
        scratch = Path(staging)
        merged_path = scratch / "fusionado"
        half = scratch / "modelo-f16.gguf"
        base = AutoModelForCausalLM.from_pretrained(
            cfg["repositorio"], revision=cfg["revision"], torch_dtype=torch.float16,
            device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=False, use_safetensors=True,
        )
        tuned = PeftModel.from_pretrained(base, folder / "adaptador", is_trainable=False)
        merged = tuned.merge_and_unload(safe_merge=True)
        merged.save_pretrained(merged_path, safe_serialization=True)
        tokenizer = AutoTokenizer.from_pretrained(folder / "adaptador", trust_remote_code=False)
        tokenizer.save_pretrained(merged_path)
        del base, tuned, merged, tokenizer
        gc.collect()
        run(interpreter, source / "convert_hf_to_gguf.py", merged_path,
            "--outfile", half, "--outtype", "f16")
        partial = scratch / "modelo-q4.gguf"
        run(quantizer, half, partial, "Q4_K_M", "2")
        with partial.open("rb") as handle:
            assert handle.read(4) == b"GGUF"
        if partial.stat().st_size < 100_000_000:
            raise RuntimeError("El modelo GGUF quedó incompleto")
        partial.replace(final)
    report = {"archivo": final.name, "sha256": sha256(final), "bytes": final.stat().st_size,
              "cuantizacion": "Q4_K_M", "llama_cpp_revision": REVISION,
              "segundos_exportacion": round(time.perf_counter() - start, 3)}
    metadata.write_text(json.dumps(report, indent=2) + "\n")
    print(f"GGUF LISTO {final.name} | {report['bytes']:,} bytes", flush=True)
    print(f"SHA-256 {report['sha256']}", flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("carpeta", type=Path)
    arg.add_argument("runtime", type=Path)
    options = arg.parse_args()
    options.runtime.mkdir(parents=True, exist_ok=True)
    export(options.carpeta, options.runtime)
