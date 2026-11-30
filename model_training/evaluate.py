"""Evaluate probabilities and report the frozen Validation subgroups."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

METRICS = ("accuracy", "precision", "recall", "f1", "fpr", "fnr", "roc_auc", "average_precision")


def atomic_text(path: Path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(value, encoding="utf-8")
    tmp.replace(path)


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, frame):
    atomic_text(path, frame.to_csv(index=False))


def scores(labels, probabilities):
    count = len(labels)
    if count == 0:
        return {"n": 0, "positive_n": 0, "negative_n": 0, "tn": 0, "fp": 0, "fn": 0, "tp": 0,
                "confusion_matrix": [[0, 0], [0, 0]], **dict.fromkeys(METRICS)}
    tn, fp, fn, tp = map(int, confusion_matrix(labels, probabilities >= 0.5, labels=[0, 1]).ravel())
    n_pos, n_neg = tp + fn, tn + fp
    both = n_pos > 0 and n_neg > 0
    return {
        "n": count, "positive_n": n_pos, "negative_n": n_neg,
        "accuracy": (tp + tn) / count, "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / n_pos if n_pos else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if n_pos else None,
        "fpr": fp / n_neg if n_neg else None, "fnr": fn / n_pos if n_pos else None,
        "roc_auc": roc_auc_score(labels, probabilities) if both else None,
        "average_precision": average_precision_score(labels, probabilities) if both else None,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def subgroup_masks(rows):
    added = rows.provenance.isin(("attack_added", "benign_added"))
    masks = {
        "overall": np.ones(len(rows), dtype=bool),
        "id_documents": rows.condition == "id",
        "ci_id_documents": rows.condition == "ci_id",
        "id_additions_with_matched_frame_normals": (rows.frame == "id") & added,
        "ci_id_additions_with_matched_frame_normals": (rows.frame == "ci_id") & added,
        "matched_evidence": rows.matched_evidence,
        "matched_evidence_id": rows.matched_evidence & (rows.frame == "id"),
        "matched_evidence_ci_id": rows.matched_evidence & (rows.frame == "ci_id"),
        "matched_no_support": rows.matched_no_support,
        "identical_marked_text_opposite_label": rows.identical_marked_text_opposite_label,
        "benign_addition_documents": rows.condition == "benign_addition",
        "benign_added_candidates": rows.provenance == "benign_added",
        "original_candidates": rows.provenance == "original",
        "truncated": rows.truncated,
        "not_truncated": ~rows.truncated,
    }
    return {name: np.asarray(mask) for name, mask in masks.items()}


def evaluate(labels, probabilities, rows):
    masks = subgroup_masks(rows)
    predictions = rows.assign(binary_target=labels.astype(int), probability=probabilities,
                              predicted_label=(probabilities >= 0.5).astype(int))
    for name, mask in masks.items():
        if name not in predictions:
            predictions[name] = mask
    summary = {name: scores(labels[mask], probabilities[mask]) for name, mask in masks.items()}
    return predictions, summary
