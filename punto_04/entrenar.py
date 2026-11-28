"""Ajuste supervisado del modelo de lenguaje en GPU externa."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import accelerate
import bitsandbytes
from huggingface_hub import HfApi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import peft
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint


MODELS = {
    "qwen": ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "Tune_qwen2.5-coder-1.5b"),
    "deepseek": ("deepseek-ai/deepseek-coder-1.3b-instruct", "Tune_deepseek-coder-1.3b"),
}
SEED = 42
MAX_LENGTH = 3072
EPOCHS = 2
ACCUMULATION = 4
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def save_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def dataset(path, tokenizer, expected):
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        messages = item["messages"]
        assert [message["role"] for message in messages] == ["user", "assistant"]
        prefix = tokenizer.apply_chat_template(
            messages[:1], tokenize=False, add_generation_prompt=True
        )
        full = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        if not full.startswith(prefix):
            raise ValueError(f"Plantilla de chat incompatible con el prefijo: {item['id']}")
        prompt_ids = tokenizer(prefix, add_special_tokens=False).input_ids
        target_ids = tokenizer(full[len(prefix):], add_special_tokens=False).input_ids
        eos = tokenizer.eos_token_id
        if eos not in target_ids:
            raise ValueError(f"Terminador EOS ausente: {item['id']}")
        target_ids = target_ids[:target_ids.index(eos) + 1]
        if len(target_ids) < 2 or len(prompt_ids) + len(target_ids) > MAX_LENGTH:
            raise ValueError(f"Longitud inválida, sin truncar solución ni pruebas: {item['id']}")
        entries.append({
            "input_ids": prompt_ids + target_ids,
            "labels": [-100] * len(prompt_ids) + target_ids,
        })
    if len(entries) != expected:
        raise ValueError(f"Se esperaban {expected} ejemplos en {path}, llegaron {len(entries)}")
    return entries


def collator(pad_id, examples):
    width = ((max(len(row["input_ids"]) for row in examples) + 7) // 8) * 8
    ids, labels, masks = [], [], []
    for row in examples:
        length = len(row["input_ids"])
        ids.append(row["input_ids"] + [pad_id] * (width - length))
        labels.append(row["labels"] + [-100] * (width - length))
        masks.append([1] * length + [0] * (width - length))
    return {"input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)}


def loss_plot(history, path, name):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, caption in (("loss", "Entrenamiento"), ("eval_loss", "Validación")):
        points = [(entry["step"], entry[key]) for entry in history if key in entry]
        if points:
            steps, values = zip(*points)
            ax.plot(steps, values, marker="o", label=caption)
    ax.set(xlabel="Paso del optimizador", ylabel="Pérdida de entropía cruzada", title=name)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_model(choice, data, output):
    if not torch.cuda.is_available():
        raise RuntimeError("Selecciona una GPU en el entorno externo de Colab")
    if torch.cuda.get_device_properties(0).total_memory < 12 * 1024**3:
        raise RuntimeError("Se requiere una GPU CUDA con al menos 12 GiB para esta configuración")
    set_seed(SEED)
    repo, name = MODELS[choice]
    dest = output / name
    dest.mkdir(parents=True, exist_ok=True)
    report_file = dest / "metricas.json"
    if report_file.exists() and (dest / "adaptador/adapter_model.safetensors").is_file():
        print(f"Modelo ya ajustado en esta sesión: {name}", flush=True)
        return
    run_file = dest / "configuracion.json"
    back = json.loads(run_file.read_text()) if run_file.exists() else None
    revision = back["revision"] if back else HfApi().model_info(repo).sha
    if not revision:
        raise RuntimeError(f"No se pudo resolver la revisión de {repo}")
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train = dataset(data / "train.jsonl", tokenizer, 64)
    val = dataset(data / "validation.jsonl", tokenizer, 16)
    cfg = {
        "nombre": name, "repositorio": repo, "revision": revision,
        "gpu": torch.cuda.get_device_name(0), "precision": str(dtype),
        "seed": SEED, "rank_lora": 16, "alpha_lora": 32, "dropout_lora": 0.05,
        "target_modules": TARGETS, "epochs": EPOCHS, "batch": 1,
        "acumulacion": ACCUMULATION, "aprendizaje": 2e-4, "scheduler": "cosine",
        "warmup_ratio": 0.1, "eval_cada_pasos": 8,
        "max_length": MAX_LENGTH, "longitud_maxima_real": max(len(row["input_ids"])
                                                            for row in train + val),
        "optim": "adamw_torch", "cuantizacion_entrenamiento": "NF4 con doble cuantización",
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "peft": peft.__version__,
        "accelerate": accelerate.__version__, "bitsandbytes": bitsandbytes.__version__,
    }
    if back and cfg != back:
        raise RuntimeError("La configuración cambió. Usa otra carpeta para evitar mezclar ejecuciones.")
    save_json(run_file, cfg)
    print(json.dumps(cfg, ensure_ascii=False, indent=2), flush=True)

    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, quantization_config=quant, torch_dtype=dtype,
        device_map={"": 0}, trust_remote_code=False, use_safetensors=True,
    )
    model.config.use_cache = False
    checkpointing = {"use_reentrant": False}
    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs=checkpointing)
    adapter = LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=TARGETS, bias="none",
    )
    model = get_peft_model(model, adapter)
    trainable, total = model.get_nb_trainable_parameters()
    model.print_trainable_parameters()

    checkpoint_dir = dest / "checkpoints"
    args = TrainingArguments(
        output_dir=str(checkpoint_dir), num_train_epochs=EPOCHS,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=ACCUMULATION, gradient_checkpointing=True,
        gradient_checkpointing_kwargs=checkpointing,
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.1,
        optim="adamw_torch", max_grad_norm=1.0, seed=SEED, data_seed=SEED,
        bf16=use_bf16, fp16=not use_bf16, prediction_loss_only=True,
        remove_unused_columns=False, label_names=["labels"], report_to=[],
        logging_steps=1, logging_first_step=True, logging_nan_inf_filter=False,
        eval_strategy="steps", eval_steps=8, save_strategy="steps", save_steps=8,
        save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train, eval_dataset=val,
        data_collator=lambda examples: collator(tokenizer.pad_token_id, examples),
        processing_class=tokenizer,
    )
    baseline_file = dest / "validacion_inicial.json"
    if baseline_file.exists():
        baseline = json.loads(baseline_file.read_text())
    else:
        baseline = trainer.evaluate()
        save_json(baseline_file, baseline)
    last = get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.exists() else None
    start = time.perf_counter()
    print(f"Inicia ajuste de {name} con 64 casos y validación con 16", flush=True)
    trainer.train(resume_from_checkpoint=last)
    torch.cuda.synchronize()
    current_elapsed = time.perf_counter() - start
    history = [{"step": 0, "epoch": 0, "eval_loss": baseline["eval_loss"]}]
    history.extend(entry for entry in trainer.state.log_history if entry.get("step", 0) > 0)
    selected = trainer.evaluate()
    for entry in history:
        for key in ("loss", "eval_loss"):
            if key in entry and not math.isfinite(entry[key]):
                raise RuntimeError(f"Pérdida no finita en el paso {entry['step']}")
    adapter_folder = dest / "adaptador"
    trainer.save_model(str(adapter_folder))
    tokenizer.save_pretrained(str(adapter_folder))
    if not (adapter_folder / "adapter_model.safetensors").is_file():
        raise RuntimeError("No se guardó el adaptador")

    loss_plot(history, dest / "curvas_perdida.png", name)
    report = {
        **cfg, "ejemplos_train": len(train), "ejemplos_validacion": len(val),
        "parametros_entrenables": trainable, "parametros_totales": total,
        "pasos_optimizador": trainer.state.global_step,
        "tiempo_entrenamiento_segundos": round(current_elapsed, 3),
        "reanudado": bool(last),
        "alcance_tiempo": "Tramo ejecutado en esta sesión hasta terminar el ajuste",
        "validacion_inicial": baseline["eval_loss"], "validacion_modelo_seleccionado": selected["eval_loss"],
        "checkpoint_seleccionado": trainer.state.best_model_checkpoint,
        "historial": history,
    }
    (dest / "historial.jsonl").write_text(
        "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in history),
        encoding="utf-8",
    )
    save_json(report_file, report)
    print(f"AJUSTE COMPLETO {name} | pasos {trainer.state.global_step} | "
          f"segundos {current_elapsed:.2f} | validación "
          f"{baseline['eval_loss']:.5f} -> {selected['eval_loss']:.5f}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = argparse.ArgumentParser()
    parser.add_argument("modelo", choices=MODELS)
    parser.add_argument("--datos", required=True, type=Path)
    parser.add_argument("--salida", required=True, type=Path)
    parsed = parser.parse_args()
    run_model(parsed.modelo, parsed.datos, parsed.salida)
