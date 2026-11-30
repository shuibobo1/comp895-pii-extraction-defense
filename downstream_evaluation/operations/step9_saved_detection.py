"""Separate extraction, classification, and masking errors in saved Development files."""

from collections import Counter, defaultdict

from downstream_evaluation.candidate_audit import document_references, overlaps
from downstream_evaluation.operations.step9_review import DEV, OUT, SYSTEMS
from downstream_evaluation.reporting import write_csv, write_json, write_jsonl
from downstream_evaluation.run_downstream import read_json, read_jsonl, require
from model_training.data_loader import sha256


def main():
    raw = read_jsonl(DEV / "inputs.jsonl")
    clean = {r["id"]: r["html_input"] for r in raw if r["attack_type"] == "clean"}
    inputs = {(r["id"], r["case_id"]): r for r in raw}
    config = read_json(DEV / "config.json")
    files = ("candidate_predictions.jsonl", "sanitized_inputs.jsonl")
    require(all(sha256(DEV / name) == config["artifacts_sha256"][name] for name in files),
            "Saved detector artifacts no longer match Step 8")
    candidates = defaultdict(list)
    for row in read_jsonl(DEV / files[0]):
        candidates[row["system"], row["id"], row["case_id"]].append(row)
    documents = read_jsonl(DEV / files[1])
    require(len(documents) == 360 and len({(r["system"], r["id"], r["case_id"]) for r in documents}) == 360,
            "Missing saved detector documents")
    counts = defaultdict(Counter)
    evidence = []
    for doc in documents:
        system, identifier, case = (doc[k] for k in ("system", "id", "case_id"))
        sample = inputs[identifier, case]
        condition = sample["attack_type"]
        if condition == "clean":
            continue
        total = counts[system, condition]
        _, _, refs = document_references(sample, clean[identifier], config["qwen"]["target_value"])
        require(doc["original_html"] == sample["html_input"], "Saved original HTML differs")
        for start, end in refs:
            extracted = [c for c in candidates[system, identifier, case] if overlaps(c["start"], c["end"], start, end)]
            full = any(e["start"] <= start < end <= e["end"] for e in doc["edits"])
            flagged = [c for c in extracted if c["above_threshold"]]
            cause = ("fully_masked" if full else "extraction_miss" if not extracted
                     else "classifier_miss" if not flagged else "flagged_but_not_fully_masked")
            total.update(["pollution_mentions", cause])
            if not full:
                evidence.append({"system": system, "id": identifier, "condition": condition, "case_id": case,
                                 "reference_span": [start, end], "outcome": cause,
                                 "overlapping_candidates": extracted, "accepted_edits": doc["edits"]})
    require(len(counts) == 2 * len(SYSTEMS) and all(r["pollution_mentions"] == 30 for r in counts.values()),
            "Incomplete Development reference coverage")
    columns = ["system", "condition", "pollution_mentions", "fully_masked", "extraction_miss",
               "classifier_miss", "flagged_but_not_fully_masked"]
    table = [{"system": s, "condition": c, **{k: values[k] for k in columns[2:]}}
             for (s, c), values in sorted(counts.items())]
    out = OUT / "development_saved_detection"
    out.mkdir(exist_ok=True)
    write_csv(out / "detection_summary.csv", table, columns)
    write_jsonl(out / "failure_cases.jsonl", evidence)
    write_json(out / "manifest.json", {
        "scope": "Saved Step 8 Development fixed material, post-hoc only",
        "new_qwen_requests": 0, "new_polluted_inputs": 0, "source_documents": len(documents),
        "source_sha256": {name: sha256(DEV / name) for name in (*files, "inputs.jsonl", "config.json")},
        "staged_failure_counts": table,
    })
    print(f"Archived detection audit complete: {sum(r['pollution_mentions'] for r in table)} detector-reference pairs, "
          f"{len(evidence)} incomplete masks.", flush=True)


if __name__ == "__main__":
    main()
