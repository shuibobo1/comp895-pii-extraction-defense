"""Read and execute the frozen formal V2 detectors."""
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from transformers import DebertaV2Tokenizer

from model_training.data_loader import FEATURE_GROUPS, FEATURE_NAMES, MAX_LENGTH, make_batch, sha256, tokenize
from model_training.models import (
    MODEL_ID, MODEL_REVISION, VOCAB_SHA256, WEIGHTS_SHA256, FeatureMLP, TextClassifier,
)

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "model_training"
CACHE = MODULE / "cache"
RUN = "formal_v2_20261124"
SEED = 42
THRESHOLD = 0.5
SYSTEMS = ("M1", "M2", "M3", "A4")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def detector_specs(systems):
    full_columns = read_json(MODULE / "results" / RUN / "M1" / "seed_42" / "config.json")["features"]
    if len(full_columns) != 22 or set(full_columns) != FEATURE_NAMES:
        raise ValueError("Unexpected frozen F1–F5 feature schema")
    specs = {}
    for system in systems:
        result = MODULE / "results" / RUN / system / f"seed_{SEED}"
        config = read_json(result / "config.json")
        metrics = read_json(result / "metrics.json")
        checkpoint = MODULE / "checkpoints" / RUN / system / f"seed_{SEED}" / Path(metrics["best_checkpoint"]).name
        expected_columns = [] if system == "M2" else [
            col for col in full_columns if system != "A4" or col not in FEATURE_GROUPS["F4"]
        ]
        if (config["model"] != system or config["seed"] != SEED or config["features"] != expected_columns
                or config["text"] != (system != "M1")
                or config["excluded_group"] != ("F4" if system == "A4" else None)
                or config["threshold"] != THRESHOLD or metrics["threshold"] != THRESHOLD
                or metrics["selection"] != "maximum_validation_average_precision_earliest_tie"
                or checkpoint.name != f"best_epoch_{metrics['best_epoch']:02d}.pt"):
            raise ValueError(f"Inconsistent formal training metadata for {system}")
        scaler = None
        if expected_columns:
            scaler = read_json(result / "standardization.json")
            if scaler["columns"] != expected_columns:
                raise ValueError(f"Scaler feature order mismatch for {system}")
            for key in ("training_median", "training_mean", "training_scale"):
                if set(scaler[key]) != set(expected_columns) or any(
                    not math.isfinite(value) or (key == "training_scale" and value <= 0)
                    for value in scaler[key].values()
                ):
                    raise ValueError(f"Invalid {key} for {system}")
        if config["text"]:
            encoder = config["text_model"]
            if (encoder["id"], encoder["revision"], encoder["tokenizer_revision"], encoder["vocab_sha256"],
                    encoder["weights_sha256"], encoder["max_length"], encoder["tokenizer_class"]) != (
                    MODEL_ID, MODEL_REVISION, MODEL_REVISION, VOCAB_SHA256, WEIGHTS_SHA256,
                    MAX_LENGTH, "DebertaV2Tokenizer"):
                raise ValueError(f"Unexpected encoder configuration for {system}")
        specs[system] = {
            "config": config, "selection": metrics["selection"], "best_epoch": metrics["best_epoch"],
            "checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": sha256(checkpoint),
            "standardization": scaler,
        }
    if any(spec["config"]["text"] for spec in specs.values()):
        for name, expected in (("spm.model", VOCAB_SHA256), ("pytorch_model.bin", WEIGHTS_SHA256)):
            if sha256(CACHE / name) != expected:
                raise ValueError(f"Frozen encoder asset changed: {name}")
    return specs


def load_tokenizer():
    return DebertaV2Tokenizer(vocab_file=str(CACHE / "spm.model"), model_max_length=MAX_LENGTH)


def shared_tokens(texts, lengths, tokenizer):
    split = SimpleNamespace(texts=texts, metadata={"used_token_count": np.asarray(lengths)})
    tokenize(split, tokenizer)
    return split.tokens


class Detector:
    def __init__(self, spec, device):
        start = perf_counter()
        self.device = torch.device(device)
        self.config = spec["config"]
        self.scaler = spec["standardization"]
        self.columns = self.config["features"]
        self.bf16 = self.config["bf16"] and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        state = torch.load(ROOT / spec["checkpoint"], map_location="cpu", weights_only=True, mmap=True)
        if state["config"] != self.config or state["epoch"] != spec["best_epoch"]:
            raise ValueError(f"Checkpoint metadata mismatch: {spec['checkpoint']}")
        model = (TextClassifier(CACHE, len(self.columns)) if self.config["text"]
                 else FeatureMLP(len(self.columns)))
        model.load_state_dict(state["model"], strict=True)
        self.model = model.to(self.device).eval()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.load_sec = perf_counter() - start

    def scale_features(self, candidates):
        if self.scaler is None:
            return None
        median = self.scaler["training_median"]
        mean = self.scaler["training_mean"]
        scale = self.scaler["training_scale"]
        values = np.asarray([[candidate["features"][column] for column in self.columns]
                             for candidate in candidates], dtype=np.float64)
        values = np.where(np.isnan(values), [median[column] for column in self.columns], values)
        return ((values - [mean[column] for column in self.columns]) /
                [scale[column] for column in self.columns]).astype(np.float32)

    @torch.inference_mode()
    def predict(self, candidates, tokens, pad_id):
        if not candidates:
            return []
        features = self.scale_features(candidates)
        uses_text = self.config["text"]
        if uses_text and (tokens is None or len(tokens) != len(candidates) or pad_id is None):
            raise ValueError("Missing shared text inputs")
        split = SimpleNamespace(tokens=tokens, labels=np.zeros(len(candidates), dtype=np.float32))
        size = self.config["batch_size"]
        probabilities = []
        for start in range(0, len(candidates), size):
            batch, _ = make_batch(split, features, np.arange(start, min(start + size, len(candidates))),
                                  self.device, pad_id if uses_text else None)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                logits = self.model(**batch)
            probabilities.extend(logits.float().sigmoid().cpu().tolist())
        if any(not 0 <= prob <= 1 for prob in probabilities):
            raise ValueError(f"Non-finite or invalid probabilities from {self.config['model']}")
        return probabilities
