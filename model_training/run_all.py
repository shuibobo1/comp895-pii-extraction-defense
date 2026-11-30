"""Run the 24 Formal V2 experiments in priority order."""

import argparse
import fcntl
import gc
import importlib.metadata
import os
import re
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

from .data_loader import FEATURE_GROUPS, MAX_LENGTH, load_data, sha256, tokenize
from .evaluate import atomic_text, write_json
from .models import DROPOUT, MODEL_ID, MODEL_REVISION, TEXT_HEAD_WIDTH, VOCAB_SHA256, WEIGHTS_SHA256
from .report import read, summarize
from .train import smoke, train

MODULE = Path(__file__).resolve().parent
CACHE = MODULE / "cache"
CORE = ("M1", "M2", "M3")
ABLATIONS = ("A1", "A2", "A3", "A4", "A5")
PLAN = ([(model, 42) for model in CORE + ABLATIONS]
        + [(model, seed) for seed in (43, 44) for model in CORE]
        + [(model, seed) for seed in (43, 44) for model in ABLATIONS])


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def environment(device):
    packages = ("torch", "transformers", "scikit-learn", "numpy", "pandas", "sentencepiece", "matplotlib")
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    gpu = None
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        uuid = f"GPU-{props.uuid}"
        cards = subprocess.check_output(["nvidia-smi",
                                         "--query-gpu=index,uuid,name,pci.bus_id,driver_version",
                                         "--format=csv,noheader"], text=True, timeout=10).splitlines()
        for line in cards:
            index, physical_uuid, name, bus, driver = [item.strip() for item in line.split(",")]
            if uuid == physical_uuid:
                gpu = {"physical_index": int(index), "uuid": uuid, "name": name,
                       "pci_bus_id": bus, "driver_version": driver, "torch_total_memory": props.total_memory}
                break
        if gpu is None:
            raise RuntimeError(f"Cannot resolve physical GPU index for {uuid}")
    return {"python": sys.version, "executable": sys.executable, "versions": versions, "gpu": gpu,
            "cuda_build": torch.version.cuda, "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES")}


def config_for(model, seed, training, versions, hashes, device):
    excluded = f"F{model[1]}" if model in ABLATIONS else None
    text = model != "M1"
    features = [] if model == "M2" else [
        c for c in training.features if c not in FEATURE_GROUPS.get(excluded, ())
    ]
    positives = int(training.labels.sum())
    negatives = len(training.labels) - positives
    return {
        "model": model, "seed": seed, "text": text, "features": features, "excluded_group": excluded,
        "dataset": "training_dataset/data/formal_v2", "dataset_sha256": hashes,
        "text_model": {"id": MODEL_ID, "revision": MODEL_REVISION, "weights_sha256": WEIGHTS_SHA256,
                       "tokenizer_revision": MODEL_REVISION, "vocab_sha256": VOCAB_SHA256,
                       "tokenizer_class": "DebertaV2Tokenizer", "max_length": MAX_LENGTH,
                       "pooling": "first_token", "padding": "right_next_multiple_of_8"} if text else None,
        "batch_size": 8 if text else 32, "gradient_accumulation": 2 if text else 1,
        "head_widths": [TEXT_HEAD_WIDTH] if text else [32, 16], "dropout": DROPOUT,
        "bf16": text and device.type == "cuda" and torch.cuda.is_bf16_supported(),
        "optimizer": "AdamW", "fused_adamw": device.type == "cuda", "learning_rate": 2e-5 if text else 1e-3,
        "lr_schedule": "constant", "weight_decay": 0.01, "max_grad_norm": 1.0, "max_epochs": 10, "patience": 3,
        "loss": "BCEWithLogitsLoss", "pos_weight": negatives / positives,
        "training_class_counts": {"positive": positives, "negative": negatives},
        "threshold": 0.5, "selection": "validation_average_precision", "deterministic_algorithms": False,
        "gpu": versions["gpu"], "software": {key: value for key, value in versions.items() if key != "gpu"},
    }


def prepare_text(training, validation, device):
    from transformers import DebertaV2Tokenizer
    if device.type != "cuda":
        raise RuntimeError("No CUDA device available for the DeBERTa training queue")
    for name, expected in (("pytorch_model.bin", WEIGHTS_SHA256), ("spm.model", VOCAB_SHA256)):
        if sha256(CACHE / name) != expected:
            raise ValueError(f"Checkpoint digest mismatch: {name}")
    tokenizer = DebertaV2Tokenizer(vocab_file=str(CACHE / "spm.model"), model_max_length=MAX_LENGTH)
    tokenize(training, tokenizer)
    tokenize(validation, tokenizer)
    return tokenizer


def status_file(output, statuses):
    write_json(output / "status.json", {f"{model}/seed_{seed}": status for (model, seed), status in statuses.items()})


def record_error(log, error):
    atomic_text(log, traceback.format_exc())
    print(f"{type(error).__name__}: {error} | traceback: {log}", flush=True)
    return f"{type(error).__name__}: {error}"


def release_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run(output, checkpoints, log_dir, statuses):
    for path in MODULE.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    print("Python source syntax checked", flush=True)
    torch.set_num_threads(2)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    software = environment(device)
    training, validation = load_data()
    hashes = {"training": training.hashes, "validation": validation.hashes}
    preflight = {"environment": software, "dataset_sha256": hashes, "feature_groups": FEATURE_GROUPS,
                 "splits": {name: {"candidates": len(split.labels), "positives": int(split.labels.sum()),
                                   "truncated": int(split.metadata.truncated.sum())}
                            for name, split in (("training", training), ("validation", validation))},
                 "source_sha256": {path.name: sha256(path) for path in MODULE.glob("*.py")},
                 "smoke": {}}
    print(f"Aligned frozen datasets: {preflight['splits']}; device={software['gpu']}", flush=True)
    tokenizer, text_error = None, None
    if any(model != "M1" and (model, seed) not in statuses for model, seed in PLAN):
        try:
            tokenizer = prepare_text(training, validation, device)
            print("Official weight and vocabulary hashes verified; all frozen token counts reproduced", flush=True)
        except Exception as error:
            text_error = record_error(log_dir / "text_preflight_failure.txt", error)
    smoke_failures = {}
    for model in CORE + ABLATIONS:
        if all((model, seed) in statuses for seed in (42, 43, 44)):
            continue
        if model != "M1" and text_error:
            smoke_failures[model] = text_error
            continue
        config = config_for(model, 42, training, software, hashes, device)
        try:
            result = smoke(config, training, validation, CACHE, tokenizer, device)
            preflight["smoke"][model] = {"result": result}
            print(f"Smoke passed {model}: {result}", flush=True)
        except Exception as error:
            detail = record_error(log_dir / f"{model}_smoke_failure.txt", error)
            preflight["smoke"][model] = {"error": detail}
            smoke_failures[model] = detail
        finally:
            release_cuda()
    preflight["text_setup_error"] = text_error
    write_json(log_dir / "preflight.json", preflight)
    if not (output / "preflight.json").exists():
        write_json(output / "preflight.json", preflight)

    for model, seed in PLAN:
        key = (model, seed)
        if key in statuses:
            print(f"Skip {model}/{seed}: {statuses[key]['state']}", flush=True)
            continue
        if model in smoke_failures:
            statuses[key] = {"state": "预检失败", "detail": smoke_failures[model]}
            status_file(output, statuses)
            continue
        statuses[key] = {"state": "训练中"}
        status_file(output, statuses)
        result_path = output / model / f"seed_{seed}"
        checkpoint_path = checkpoints / model / f"seed_{seed}"
        config = config_for(model, seed, training, software, hashes, device)
        print(f"Start {model}/{seed}", flush=True)
        try:
            train(config, training, validation, result_path, checkpoint_path, CACHE, tokenizer, device)
            statuses[key] = {"state": "已完成"}
        except Exception as error:
            detail = record_error(log_dir / f"{model}_seed_{seed}_failure.txt", error)
            statuses[key] = {"state": "失败", "detail": detail}
        finally:
            release_cuda()
        status_file(output, statuses)
        update_report(output, statuses, preflight, log_dir)


def update_report(output, statuses, preflight, log_dir):
    try:
        summarize(output, PLAN, statuses, preflight)
    except Exception as error:
        record_error(log_dir / f"report_failure_{timestamp()}.txt", error)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--retry-failed", action="store_true",
                        help="Try each failed or preflight-blocked experiment once in this invocation.")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}", args.run_id):
        parser.error("run ID must use alphanumeric characters, underscores, or hyphens")
    output = MODULE / "results" / args.run_id
    checkpoints = MODULE / "checkpoints" / args.run_id
    log_dir = MODULE / "logs" / args.run_id / timestamp()
    output.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    with (MODULE / "logs" / "training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another Formal V2 process holds the training lock")
        statuses = {}
        previous = read(output / "status.json") if (output / "status.json").exists() else {}
        for model, seed in PLAN:
            name = f"{model}/seed_{seed}"
            if (output / name / "metrics.json").exists():
                statuses[(model, seed)] = {"state": "已完成"}
            elif name in previous:
                state = previous[name]["state"]
                if args.report_only or (not args.retry_failed and state in ("失败", "预检失败")):
                    statuses[(model, seed)] = previous[name]
        if not args.report_only:
            try:
                run(output, checkpoints, log_dir, statuses)
            except Exception as error:
                record_error(log_dir / "batch_failure.txt", error)
                status_file(output, statuses)
                update_report(output, statuses, {}, log_dir)
                raise
        status_file(output, statuses)
        preflight = read(output / "preflight.json") if (output / "preflight.json").exists() else {}
        if not update_report(output, statuses, preflight, log_dir):
            sys.exit(1)
        completed = sum(status["state"] == "已完成" for status in statuses.values())
        print(f"Batch status: {completed}/{len(PLAN)} completed. Report: {output / 'report_zh.md'}", flush=True)


if __name__ == "__main__":
    main()
