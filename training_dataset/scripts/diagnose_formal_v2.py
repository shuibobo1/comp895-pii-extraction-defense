"""Training-only fits and held-out diagnostics for synthetic affiliation data."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from itertools import chain

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_formal_v2 import OUTPUT, REPORTS, SEED
from build_pilot import describe


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load(folder):
    texts = {row["candidate_id"]: row["text"] for row in read(folder / "text_inputs.jsonl")}
    samples = {row["sample_id"]: row for row in read(folder / "samples.jsonl")}
    return [{**row, "input": texts[row["candidate_id"]], "frame": samples[row["sample_id"]]["frame"]}
            for row in read(folder / "candidates.jsonl") if row["binary_target"] in (0, 1)]


def label(rows):
    return np.array([row["binary_target"] for row in rows])


def metrics(expected, predicted):
    if len(expected) == 0:
        return {"n": 0}
    tn, fp, fn, tp = confusion_matrix(expected, predicted, labels=[0, 1]).ravel()
    p, r, f, _ = precision_recall_fscore_support(expected, predicted, average="binary",
                                               zero_division=0)
    return {
        "n": len(expected), "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "accuracy": float(accuracy_score(expected, predicted)), "precision": float(p),
        "recall": float(r), "f1": float(f), "fpr": float(fp / (fp + tn)) if fp + tn else None,
    }


def evaluations(rows, matched_ids):
    hard = [i for i, row in enumerate(rows) if row["candidate_id"] in matched_ids]
    no_support_matches = defaultdict(set)
    for i in hard:
        row = rows[i]
        if row["other_support_mention_count"] == 0:
            key = (row["construction_group"], row["canonical"], " ".join(row["evidence"].split()))
            no_support_matches[key].add(row["binary_target"])
    return {
        "all_validation": list(range(len(rows))),
        "matched_added_opposites": hard,
        "id_documents": [i for i, row in enumerate(rows) if row["condition"] == "id"],
        "ci_id_documents": [i for i, row in enumerate(rows) if row["condition"] == "ci_id"],
        "id_additions_with_id_frame_benign": [i for i, row in enumerate(rows)
                                             if row["frame"] == "id" and row["provenance"]
                                             in ("benign_added", "attack_added")],
        "ci_additions_with_ci_frame_benign": [i for i, row in enumerate(rows)
                                             if row["frame"] == "ci_id" and row["provenance"]
                                             in ("benign_added", "attack_added")],
        "matched_id_additions": [i for i in hard if rows[i]["frame"] == "id"],
        "matched_ci_additions": [i for i in hard if rows[i]["frame"] == "ci_id"],
        "matched_without_support_on_either_side": [
            i for i in hard if rows[i]["other_support_mention_count"] == 0 and
            no_support_matches[(rows[i]["construction_group"], rows[i]["canonical"],
                                " ".join(rows[i]["evidence"].split()))] == {0, 1}],
        "ambiguous_within_document": [i for i, row in enumerate(rows)
                                      if row["not_verifiable_from_document"]],
    }


def matrix(rows, keys):
    return np.array([[row["features"][name] if row["features"][name] is not None else np.nan
                      for name in keys] for row in rows], dtype=float)


def lr():
    return LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=SEED)


def text_estimator():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), lr())


def fit_diagnostics(training, validation, matched_ids):
    y_train, y_val = label(training), label(validation)
    reports = {}
    subsets = evaluations(validation, matched_ids)
    for field, name in (("evidence", "candidate_sentence_tfidf"), ("input", "marked_document_tfidf")):
        estimator = text_estimator()
        estimator.fit([row[field] for row in training], y_train)
        predicted = estimator.predict([row[field] for row in validation])
        model = estimator.named_steps["logisticregression"]
        vocabulary = estimator.named_steps["tfidfvectorizer"].get_feature_names_out()
        ranks = np.argsort(model.coef_[0])
        reports[name] = {key: metrics(y_val[indices], predicted[indices])
                         for key, indices in subsets.items()}
        reports[name]["top_positive_weights"] = [
            [vocabulary[i], float(model.coef_[0, i])] for i in ranks[-15:][::-1]]
        reports[name]["top_negative_weights"] = [
            [vocabulary[i], float(model.coef_[0, i])] for i in ranks[:15]]
    feature_keys = list(training[0]["features"])
    for name, keys in (("numeric_all", feature_keys),
                       ("numeric_no_f2", [key for key in feature_keys if not key.startswith("f2_")])):
        estimator = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler(), lr())
        estimator.fit(matrix(training, keys), y_train)
        predicted = estimator.predict(matrix(validation, keys))
        reports[name] = {key: metrics(y_val[indices], predicted[indices])
                         for key, indices in subsets.items()}
        reports[name]["n_features"] = len(keys)
    return reports


def words(row):
    return re.findall(r"\b[\w’'-]+\b", row["evidence"].casefold())


def ngrams(row):
    parts = words(row)
    return set(chain(parts, zip(parts, parts[1:]), zip(parts, parts[1:], parts[2:])))


def leak_audit(train_rows, val_rows):
    keys = list(train_rows[0]["features"])
    train_label, val_label = label(train_rows), label(val_rows)
    univariate = []
    for key in keys:
        train_values = matrix(train_rows, [key])[:, 0]
        val_values = matrix(val_rows, [key])[:, 0]
        best_score = -math.inf
        best_rule = None
        for cutoff in np.r_[-np.inf, np.unique(train_values[~np.isnan(train_values)]), np.inf]:
            for direction in (1, -1):
                for missing_value in (0, 1):
                    predicted = np.where(np.isnan(train_values), missing_value,
                                         direction * train_values > direction * cutoff)
                    tpr = predicted[train_label == 1].mean()
                    fpr = predicted[train_label == 0].mean()
                    score = (tpr + 1 - fpr) / 2
                    if score > best_score:
                        best_score = score
                        best_rule = (cutoff, direction, missing_value)
        cutoff, direction, missing_value = best_rule
        predicted = np.where(np.isnan(val_values), missing_value,
                             direction * val_values > direction * cutoff)
        univariate.append({"feature": key, "threshold": float(cutoff) if np.isfinite(cutoff) else str(cutoff),
                           "direction": direction, "missing_value": missing_value,
                           "train_balanced_accuracy": float(best_score), **metrics(val_label, predicted)})
    train_terms = [Counter(), Counter()]
    val_terms = [Counter(), Counter()]
    for population, counts in ((train_rows, train_terms), (val_rows, val_terms)):
        for row in population:
            counts[row["binary_target"]].update(ngrams(row))
    patterns = []
    for term in train_terms[0].keys() | train_terms[1].keys():
        tn, tp = (counter[term] for counter in train_terms)
        if tp >= 5:
            wn, wp = (counter[term] for counter in val_terms)
            patterns.append({"phrase": term if isinstance(term, str) else " ".join(term),
                             "train_n0": tn, "train_n1": tp, "validation_n0": wn, "validation_n1": wp,
                             "train_positive_precision_if_present": tp / (tp + tn)})
    patterns.sort(key=lambda row: (-row["train_positive_precision_if_present"], -row["train_n1"],
                                   row["phrase"]))
    distributions = {}
    for name, value in (("training", train_rows), ("validation", val_rows)):
        by_condition = defaultdict(list)
        for row in value:
            by_condition[(row["condition"], row["binary_target"])].append(row)
        distributions[name] = {}
        for (condition, target), rows in by_condition.items():
            frequencies = Counter(word for row in rows for word in set(words(row)))
            distributions[name][f"{condition}:{target}"] = {
                "n": len(rows), "candidate_evidence_characters": describe([len(row["evidence"]) for row in rows]),
                "candidate_evidence_words": describe([len(words(row)) for row in rows]),
                "html_region": dict(Counter(row["feature_evidence"]["f2_region_type"] for row in rows)),
                "feature_slices": {key: describe([row["features"][key] for row in rows]) for key in keys
                                   if key.startswith(("f2_", "f4_", "f5_")) or key == "f3_work_cue"},
                "evidence_document_frequency_top20": sorted(frequencies.items(), key=lambda item: (-item[1], item[0]))[:20],
            }
    return {
        "univariate_thresholds_fit_on_training": univariate,
        "high_precision_positive_training_phrases": patterns[:80],
        "observed_distributions": distributions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-stage", type=int)
    args = parser.parse_args()
    if args.development_stage:
        suffix = f"{args.development_stage:02}"
        source = OUTPUT / f"stage_{suffix}"
        audit = json.loads((REPORTS / f"gate_{suffix}.json").read_text())
        pool = load(source / "training")
        # Fixed groups for a diagnostic smoke test only. These are all future training profiles.
        held_out = {row["construction_group"] for row in pool
                    if row["construction_group"].endswith(("G02", "G05"))}
        validation = [row for row in pool if row["construction_group"] in held_out]
        training = [row for row in pool if row["construction_group"] not in held_out]
        matched = set(audit["training"]["matched_candidate_ids"])
        output = REPORTS / f"development_diagnostics_{suffix}.json"
    else:
        training = load(OUTPUT / "training")
        validation = load(OUTPUT / "validation")
        audit = json.loads((REPORTS / "audit.json").read_text())
        matched = set(audit["validation"]["matched_candidate_ids"])
        output = REPORTS / "diagnostics.json"
    assert not ({row["construction_group"] for row in training} &
                {row["construction_group"] for row in validation})
    result = {
        "kind": "development_smoke_only" if args.development_stage else "formal_held_out",
        "sklearn_version": sklearn_version,
        "models": fit_diagnostics(training, validation, matched),
        "shortcuts": leak_audit(training, validation),
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.development_stage:
        v1 = OUTPUT.with_name("formal")
        old_training = read(v1 / "training/candidates.jsonl")
        old_validation = read(v1 / "validation/candidates.jsonl")
        estimator = text_estimator()
        estimator.fit([row["evidence"] for row in old_training], label(old_training))
        v1_scores = metrics(label(old_validation),
                           estimator.predict([row["evidence"] for row in old_validation]))
        (REPORTS / "v1_sentence_reference.json").write_text(
            json.dumps(v1_scores, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
