"""Seeded model training and atomic epoch-boundary recovery."""

import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data_loader import make_batch, standardize
from .evaluate import evaluate, scores, write_csv, write_json
from .models import FeatureMLP, TextClassifier


def atomic_save(state, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def reset_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def model_and_optimizer(config, cache, device):
    reset_rng(config["seed"])
    n_features = len(config["features"])
    model = (TextClassifier(cache, n_features) if config["text"] else FeatureMLP(n_features)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"], fused=device.type == "cuda")
    return model, optimizer


def loss_function(config, device):
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(config["pos_weight"], device=device))


def forward(model, inputs, labels, criterion, config, device):
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=config["bf16"]):
        logits = model(**inputs)
        loss = criterion(logits.float(), labels)
    return logits, loss


def smoke(config, training, validation, cache, tokenizer, device):
    model, optimizer = model_and_optimizer(config, cache, device)
    train_features, _, _ = standardize(training, validation, config["features"])
    pad_id = tokenizer.pad_token_id if config["text"] else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if config["text"]:
        # Stress the longest valid shapes before formal training.
        indices = np.argsort(training.metadata["used_token_count"].to_numpy())[-config["batch_size"]:]
    else:
        indices = np.arange(config["batch_size"])
    inputs, labels = make_batch(training, train_features, indices, device, pad_id)
    logits, loss = forward(model, inputs, labels, loss_function(config, device), config, device)
    if logits.shape != labels.shape or not torch.isfinite(logits).all() or not torch.isfinite(loss):
        raise RuntimeError("Non-finite output or wrong output shape during smoke test")
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"], error_if_nonfinite=True)
    if float(norm) == 0:
        raise RuntimeError("Zero gradient during smoke test")
    optimizer.step()
    return {"shape": list(logits.shape), "loss": loss.item(), "gradient_norm": float(norm),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None}


def train_epoch(model, optimizer, training, features, criterion, config, device, pad_id, epoch):
    model.train()
    permutation = np.random.default_rng(np.random.SeedSequence([config["seed"], epoch])).permutation(
        len(training.labels)
    )
    micro = config["batch_size"]
    effective = micro * config["gradient_accumulation"]
    total_loss = torch.zeros((), device=device)
    for step, start in enumerate(range(0, len(permutation), effective), 1):
        group = permutation[start:start + effective]
        optimizer.zero_grad(set_to_none=True)
        for position in range(0, len(group), micro):
            indices = group[position:position + micro]
            inputs, labels = make_batch(training, features, indices, device, pad_id)
            _, loss = forward(model, inputs, labels, criterion, config, device)
            (loss * (len(indices) / len(group))).backward()
            total_loss.add_(loss.detach() * len(indices))
        nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        if config["text"] and (step == 1 or step % 25 == 0):
            print(f"{config['model']}/{config['seed']} epoch={epoch} step={step}/"
                  f"{math.ceil(len(permutation) / effective)} loss={float(loss):.5f}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    return float(total_loss / len(permutation))


@torch.inference_mode()
def validate(model, validation, features, criterion, config, device, pad_id):
    model.eval()
    all_probs, total_loss = [], torch.zeros((), device=device)
    batch_size = config["batch_size"]
    for start in range(0, len(validation.labels), batch_size):
        indices = np.arange(start, min(start + batch_size, len(validation.labels)))
        inputs, labels = make_batch(validation, features, indices, device, pad_id)
        logits, loss = forward(model, inputs, labels, criterion, config, device)
        all_probs.append(logits.float().sigmoid().cpu().numpy())
        total_loss.add_(loss * len(indices))
    probabilities = np.concatenate(all_probs)
    val_loss = float(total_loss / len(validation.labels))
    if not np.isfinite(probabilities).all() or not math.isfinite(val_loss):
        raise RuntimeError("Non-finite Validation predictions or loss")
    return val_loss, probabilities


def train(config, training, validation, output, checkpoints, cache, tokenizer, device):
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    latest = checkpoints / "latest.pt"
    configuration = output / "config.json"
    if configuration.exists() and json.loads(configuration.read_text(encoding="utf-8")) != config:
        raise ValueError(f"Configuration drift for {output}. Use a new run ID for a different configuration.")
    write_json(configuration, config)
    train_features, val_features, scaling = standardize(training, validation, config["features"])
    if scaling is not None:
        write_json(output / "standardization.json", scaling)
    pad_id = tokenizer.pad_token_id if config["text"] else None
    model, optimizer = model_and_optimizer(config, cache, device)
    criterion = loss_function(config, device)
    parameters = {"total": sum(p.numel() for p in model.parameters()),
                  "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
                  "head": sum(p.numel() for p in model.head.parameters())}
    write_json(output / "parameters.json", parameters)
    history, best_ap, best_epoch, elapsed, probabilities = [], -1.0, 0, 0.0, None
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        history = state["history"]
        best_ap, best_epoch, elapsed = state["best_ap"], state["best_epoch"], state["seconds"]
        probabilities = state["best_probs"].numpy()
        del state
        write_csv(output / "training_history.csv", pd.DataFrame(history))
        print(f"Resuming {config['model']}/{config['seed']} after epoch {len(history)}", flush=True)

    for epoch in range(len(history) + 1, config["max_epochs"] + 1):
        if epoch - 1 - best_epoch >= config["patience"]:
            break
        epoch_start = time.monotonic()
        train_loss = train_epoch(model, optimizer, training, train_features, criterion, config, device, pad_id, epoch)
        if not math.isfinite(train_loss):
            raise RuntimeError("Non-finite Training loss")
        val_loss, epoch_probs = validate(model, validation, val_features, criterion, config, device, pad_id)
        overall = scores(validation.labels, epoch_probs)
        val_ap = overall["average_precision"]
        improved = val_ap > best_ap
        if improved:
            best_ap, best_epoch, probabilities = val_ap, epoch, epoch_probs
            atomic_save({"model": model.state_dict(), "epoch": epoch, "config": config},
                        checkpoints / f"best_epoch_{epoch:02d}.pt")
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
                        **{f"validation_{key}": value for key, value in overall.items()
                           if key != "confusion_matrix"},
                        "new_best": improved, "epoch_seconds": time.monotonic() - epoch_start})
        write_csv(output / f"predictions_epoch_{epoch:02d}.csv",
                  pd.DataFrame({"candidate_id": validation.metadata.candidate_id, "probability": epoch_probs}))
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "cpu_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                     "history": history, "best_ap": best_ap, "best_epoch": best_epoch,
                     "best_probs": torch.from_numpy(probabilities), "seconds": elapsed + time.monotonic() - start},
                    latest)
        write_csv(output / "training_history.csv", pd.DataFrame(history))
        print(f"{config['model']}/{config['seed']} epoch={epoch} train_loss={train_loss:.5f} "
              f"val_loss={val_loss:.5f} val_AP={val_ap:.5f} val_F1={overall['f1']:.5f} "
              f"best_epoch={best_epoch}", flush=True)

    predictions, metrics = evaluate(validation.labels, probabilities, validation.metadata)
    write_csv(output / "validation_predictions.csv", predictions)
    best_path = checkpoints / f"best_epoch_{best_epoch:02d}.pt"
    if not best_path.is_file():
        raise RuntimeError(f"Missing best checkpoint: {best_path}")
    write_json(output / "metrics.json", {
        "selection": "maximum_validation_average_precision_earliest_tie",
        "threshold": 0.5, "parameters": parameters, "best_epoch": best_epoch,
        "epochs_run": len(history), "training_seconds": elapsed + time.monotonic() - start,
        "gpu": config["gpu"], "best_checkpoint": str(best_path), "subgroups": metrics,
    })
