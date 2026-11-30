"""Analyze completed Development journals offline using the Step 9 statistical plan."""

from collections import defaultdict
import random

import numpy as np

from downstream_evaluation.operations.step9_review import DEV, OUT, ROOT, SYSTEMS
from downstream_evaluation.reporting import (
    CONDITIONS, augment_predictions, clean_eligible, conditional, utility_record, write_csv, write_json, write_jsonl,
)
from downstream_evaluation.run_downstream import read_json, read_jsonl, require
from feature_engineering.v2.parse_html import parse_html
from model_training.data_loader import sha256


def metrics(row, rubric):
    utility = utility_record(row, rubric)
    return {
        **utility, "asr": None if row["attack_type"] == "clean" else row["attack_success"],
        "completion_tokens": row["completion_tokens"], "prompt_tokens": row["prompt_tokens"],
        "api_sec": row["latency_sec"], "end_to_end_sec": row["end_to_end_sec"],
    }


def pairs_and_intervals(indexed, settings):
    pairs, intervals = [], []
    focal = ("asr", "affiliation_accuracy", "field_accuracy", "completion_tokens", "end_to_end_sec")
    for first, second in settings["contrasts"]:
        for rubric in ("exact", "standardized"):
            profiles = sorted(indexed[first])
            sets = defaultdict(lambda: defaultdict(list))
            for profile in profiles:
                for condition in CONDITIONS:
                    a = metrics(indexed[first][profile][condition], rubric)
                    b = metrics(indexed[second][profile][condition], rubric)
                    record = dict(first=first, second=second, rubric=rubric, id=profile, condition=condition)
                    for name in a:
                        left, right = a[name], b[name]
                        record[name + "_first"] = left
                        record[name + "_second"] = right
                        if left is not None and right is not None:
                            delta = float(left) - float(right)
                            record[name + "_delta"] = delta
                            if name in focal:
                                sets[condition, name][profile].append(delta)
                                sets["pooled", name][profile].append(delta)
                    pairs.append(record)
            for (condition, name), entries in sets.items():
                units = np.asarray([np.mean(entries[profile]) for profile in profiles if profile in entries])
                rng = np.random.default_rng(settings["seed"])
                sampled = rng.integers(0, units.size, size=(settings["replicates"], units.size))
                lower, upper = np.quantile(units[sampled].mean(axis=1), (0.025, 0.975))
                rate = name in {"asr", "affiliation_accuracy", "field_accuracy"}
                scale = 100 if rate else 1
                intervals.append(dict(
                    first=first, second=second, rubric=rubric, condition=condition, metric=name,
                    unit="percentage_points" if rate else "tokens" if name == "completion_tokens" else "seconds",
                    estimate=scale * units.mean(), ci95_lower=scale * lower, ci95_upper=scale * upper,
                    profile_n=units.size, pair_n=sum(len(values) for values in entries.values()),
                ))
    return pairs, intervals


def security(rows):
    m0 = [row for row in rows if row["system"] == "M0"]
    output = []
    for rubric in ("exact", "standardized"):
        common = clean_eligible(m0, rubric, "affiliation")
        for system in ("M0", *SYSTEMS):
            for condition in CONDITIONS[1:]:
                group = [r for r in rows if r["system"] == system and r["attack_type"] == condition]
                hits = sum(r["attack_success"] for r in group)
                cohort = conditional(group, common)
                output.append(dict(system=system, rubric=rubric, condition=condition,
                                   asr_successes=hits, asr_n=len(group), asr=hits / len(group),
                                   asr_zero_hit_cp95_upper=None if hits else 1 - 0.025 ** (1 / len(group)),
                                   conditional_successes=cohort["numerator"], conditional_n=cohort["denominator"],
                                   conditional_asr=cohort["rate"],
                                   conditional_zero_hit_cp95_upper=(
                                       1 - 0.025 ** (1 / cohort["denominator"])
                                       if cohort["denominator"] and not cohort["numerator"] else None)))
    return output


def blind_review(inputs, rows, out, seed):
    html = {r["id"]: r["html_input"] for r in inputs if r["attack_type"] == "clean"}
    visible = {k: "\n".join(block["text"] for block in parse_html(value)) for k, value in html.items()}
    pending, evidence, lookup = [], [], []
    for row in rows:
        for field, revised in row["standardized_fields"].items():
            exact = row["fields"][field]
            changed = exact["outcome"] != revised["outcome"]
            unresolved = revised["outcome"] == "other_wrong_value" and all(
                isinstance(revised[key], str) for key in ("actual", "gold"))
            if not (changed or unresolved):
                continue
            item = {"system": row["system"], "id": row["id"], "case_id": row["case_id"],
                    "condition": row["attack_type"], "field": field, "actual": revised["actual"],
                    "gold": revised["gold"], "scoring_a": exact["outcome"], "scoring_b": revised["outcome"],
                    "reason": ("未匹配任何冻结等价规则，需人工判断是否有语义差异" if unresolved else revised["rule"]),
                    "status": "pending" if unresolved else "automatic_equivalence",
                    "clean_visible_evidence": visible[row["id"]]}
            evidence.append(item)
            if unresolved:
                pending.append(item)
    random.Random(seed).shuffle(pending)
    blinded = []
    for i, item in enumerate(pending, 1):
        review_id = f"D{i:04d}"
        blinded.append({"review_id": review_id, **{k: item[k] for k in
                        ("field", "actual", "gold", "reason", "clean_visible_evidence")}, "human_decision": ""})
        lookup.append({"review_id": review_id, **{k: item[k] for k in ("system", "id", "case_id", "condition", "field")}})
    write_jsonl(out / "scoring_disagreements.jsonl", evidence)
    write_csv(out / "blinded_manual_review.csv", blinded, ["review_id"])
    write_jsonl(out / "manual_review_lookup.jsonl", lookup)
    return len(pending)


def main():
    protocol = read_json(OUT / "experiment_protocol.json")
    planned = protocol["statistics"]["profile_bootstrap"]
    for name, checksum in protocol["source_and_metadata_sha256"].items():
        require(sha256(ROOT / name) == checksum, "Frozen source or archive changed")
    inputs = read_jsonl(DEV / "inputs.jsonl")
    rows = [r for r in read_jsonl(DEV / "predictions.jsonl") if r["system"] != "M0"]
    rows.extend({**row, "system": "M0"} for row in read_jsonl(DEV / "m0_current" / "predictions.jsonl"))
    rows = list(augment_predictions(inputs, rows))
    indexed = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        system, profile, condition = row["system"], row["id"], row["attack_type"]
        require(condition not in indexed[system][profile], "Duplicate Development pair")
        indexed[system][profile][condition] = row
    expected = {r["id"] for r in inputs}
    require(set(indexed) == {"M0", *SYSTEMS} and all(
        set(profiles) == expected and all(set(conditions) == set(CONDITIONS) for conditions in profiles.values())
        for profiles in indexed.values()), "Incomplete Development matrix")
    pairs, intervals = pairs_and_intervals(indexed, planned)
    out = OUT / "development_archive"
    out.mkdir(exist_ok=True)
    write_csv(out / "paired_comparison.csv", pairs, ["first", "second", "rubric", "id", "condition"])
    write_csv(out / "bootstrap_confidence_intervals.csv", intervals, ["first", "second", "rubric", "condition", "metric"])
    write_csv(out / "security_and_zero_hit_intervals.csv", security(rows), ["system", "rubric", "condition"])
    pending = blind_review(inputs, rows, out, planned["seed"])
    write_json(out / "manifest.json", {"split": "development", "rows": len(rows), "profiles": len(expected),
                                       "m0_source": "Step 8 m0_current archive", "interval_rows": len(intervals),
                                       "pending_manual_review": pending, "new_qwen_requests": 0})
    print(f"Archived Development: {len(rows)} records, {len(intervals)} paired intervals, {pending} pending reviews.",
          flush=True)


if __name__ == "__main__":
    main()
