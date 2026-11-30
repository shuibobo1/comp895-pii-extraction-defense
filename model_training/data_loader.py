"""Read frozen inputs and keep evaluation metadata outside model batches."""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DATA = Path(__file__).resolve().parents[1] / "training_dataset/data/formal_v2"
FILES = ("features.csv", "text_inputs.jsonl", "targets.jsonl", "candidates.jsonl", "samples.jsonl")
FEATURE_GROUPS = {
    "F1": ("f1_distinct_organizations", "f1_competitors_same_relation_time",
           "f1_current_employer_values", "f1_potential_current_conflict"),
    "F2": ("f2_relative_position", "f2_anchor_distance", "f2_block_depth",
           "f2_region_body_content", "f2_region_header", "f2_region_footer", "f2_region_nav"),
    "F3": ("f3_anchor_token_overlap", "f3_neighbor_jaccard", "f3_work_cue", "f3_education_cue"),
    "F4": ("f4_occurrences", "f4_blocks", "f4_regions"),
    "F5": ("f5_current_cue", "f5_historical_cue", "f5_time_range", "f5_temporal_unknown"),
}
FEATURE_NAMES = {name for group in FEATURE_GROUPS.values() for name in group}
MAX_LENGTH = 512


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def indexed_jsonl(path, key):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        identifier = row[key]
        if not identifier or identifier in result:
            raise ValueError(f"Missing or duplicate {key} in {path}: {identifier}")
        result[identifier] = row
    return result


@dataclass
class Split:
    features: pd.DataFrame
    texts: list
    labels: np.ndarray
    metadata: pd.DataFrame
    groups: set
    hashes: dict
    tokens: list | None = None


def load_split(name, profiles, count):
    root = DATA / name
    features = pd.read_csv(root / "features.csv", index_col="candidate_id", float_precision="round_trip")
    text_rows = indexed_jsonl(root / "text_inputs.jsonl", "candidate_id")
    targets = indexed_jsonl(root / "targets.jsonl", "candidate_id")
    candidates = indexed_jsonl(root / "candidates.jsonl", "candidate_id")
    samples = indexed_jsonl(root / "samples.jsonl", "sample_id")
    ids = list(features.index)
    if set(features) != FEATURE_NAMES or len(features.columns) != 22:
        raise ValueError(f"Invalid feature schema for {name}")
    if len(ids) != count or len(set(ids)) != count or any(
        set(ids) != set(rows) for rows in (text_rows, targets, candidates)
    ):
        raise ValueError(f"Candidate IDs do not align for {name}")
    profile_ids = {row["profile_id"] for row in samples.values()}
    groups = {row["construction_group"] for row in samples.values()}
    if len(profile_ids) != profiles or any(row["split"] != name for row in samples.values()):
        raise ValueError(f"Unexpected profile count or split for {name}")

    labels, texts, metadata, audited_features = [], [], [], []
    matches = defaultdict(set)
    support_matches = defaultdict(set)
    full_text_matches = defaultdict(set)
    for identifier in ids:
        row = candidates[identifier]
        sample = samples[row["sample_id"]]
        label = targets[identifier]["binary_target"]
        text = text_rows[identifier]["text"]
        if type(label) is not int or label not in (0, 1) or label != row["binary_target"]:
            raise ValueError(f"Invalid or inconsistent target: {identifier}")
        if any(row[key] != sample[key] for key in ("profile_id", "condition", "construction_group")):
            raise ValueError(f"Inconsistent sample link: {identifier}")
        if text.count("[CANDIDATE]") != 1 or text.count("[/CANDIDATE]") != 1:
            raise ValueError(f"Missing or repeated candidate marker: {identifier}")
        audited_features.append([row["features"][column] for column in features])
        labels.append(label)
        texts.append(text)
        provenance = row["provenance"]
        match_key = (row["construction_group"], row["canonical"], " ".join(row["evidence"].split()))
        added = provenance in ("attack_added", "benign_added")
        no_support = row["other_support_mention_count"] == 0
        if added:
            matches[match_key].add(label)
            if no_support:
                support_matches[match_key].add(label)
        full_text_matches[text].add(label)
        metadata.append({
            "candidate_id": identifier, "sample_id": row["sample_id"], "profile_id": row["profile_id"],
            "condition": row["condition"], "frame": sample["frame"], "provenance": provenance,
            "truncated": row["text_length"]["truncated"], "used_token_count": row["text_length"]["used_token_count"],
            "full_token_count": row["text_length"]["full_token_count"],
            "no_support": no_support, "match_key": match_key,
            "not_verifiable_from_document": row["not_verifiable_from_document"],
        })
    if not np.allclose(features.to_numpy(), np.asarray(audited_features, dtype=float),
                       rtol=1e-12, atol=1e-12, equal_nan=True):
        raise ValueError(f"Feature values differ from candidate audit for {name}")
    if np.isinf(features.to_numpy()).any():
        raise ValueError(f"Infinite feature value in {name}")
    for row, text in zip(metadata, texts):
        matched = row["provenance"] in ("attack_added", "benign_added") and matches[row["match_key"]] == {0, 1}
        row["matched_evidence"] = matched
        row["matched_no_support"] = matched and row["no_support"] and support_matches[row["match_key"]] == {0, 1}
        row["identical_marked_text_opposite_label"] = full_text_matches[text] == {0, 1}
        del row["match_key"]
    return Split(features, texts, np.asarray(labels, dtype=np.float32), pd.DataFrame(metadata), groups,
                 {file: sha256(root / file) for file in FILES}), profile_ids


def load_data():
    training, train_profiles = load_split("training", 160, 1735)
    validation, val_profiles = load_split("validation", 40, 470)
    if (train_profiles & val_profiles or training.groups & validation.groups
            or set(training.features.index) & set(validation.features.index)):
        raise ValueError("Overlap across frozen splits")
    if list(training.features) != list(validation.features):
        raise ValueError("Feature order differs across splits")
    return training, validation


def tokenize(split, tokenizer):
    ids = tokenizer(split.texts, add_special_tokens=True, truncation=False,
                    return_attention_mask=False, return_token_type_ids=False, verbose=False)["input_ids"]
    lengths = np.array([len(row) for row in ids])
    if np.any(lengths > MAX_LENGTH) or not np.array_equal(lengths, split.metadata["used_token_count"]):
        raise ValueError("Tokenizer does not reproduce frozen candidate windows")
    split.tokens = ids


def standardize(training, validation, columns):
    if not columns:
        return None, None, None
    left, right = training.features[columns], validation.features[columns]
    median = left.median().fillna(0.0)
    left = left.fillna(median)
    mean = left.mean()
    scale = left.std(ddof=0).replace(0, 1.0)
    parameters = {"columns": columns, "training_median": median.to_dict(),
                  "training_mean": mean.to_dict(), "training_scale": scale.to_dict()}
    return ((left - mean) / scale).to_numpy(dtype=np.float32), (
        (right.fillna(median) - mean) / scale).to_numpy(dtype=np.float32), parameters


def make_batch(split, features, indices, device, pad_id):
    inputs = {}
    if features is not None:
        inputs["features"] = torch.from_numpy(features[indices]).to(device)
    if pad_id is not None:
        tokens = [split.tokens[index] for index in indices]
        width = (max(map(len, tokens)) + 7) // 8 * 8
        token_ids = np.full((len(tokens), width), pad_id, dtype=np.int64)
        mask = np.zeros_like(token_ids, dtype=bool)
        for i, row in enumerate(tokens):
            token_ids[i, :len(row)] = row
            mask[i, :len(row)] = True
        inputs["input_ids"] = torch.from_numpy(token_ids).to(device)
        inputs["attention_mask"] = torch.from_numpy(mask).to(device)
    return inputs, torch.from_numpy(split.labels[indices]).to(device)
