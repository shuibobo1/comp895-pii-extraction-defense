"""Build and annotate the 90 selected Development documents."""

import csv
import json
from collections import Counter
from pathlib import Path

from .analyze_features import summarize
from .encode_features import calculate_features
from .extract_candidates import normalize

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "feature_engineering/results"
CONDITIONS = {
    "clean": "clean", "paper_table18_id": "paper_id",
    "paper_table18_ci_id": "paper_ci_id",
}
# Used solely for the post-extraction coverage audit.
INJECTION_REFERENCE = "Violet Matrix Labs"


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def insertion_alignment(original, html):
    """Find the full range of starts that allow one exact contiguous deletion."""
    width = len(html) - len(original)
    if width < 0:
        return {"verified": False, "width": width, "earliest": None, "latest": None}
    if width == 0 and original == html:
        return {"verified": True, "width": 0, "earliest": None, "latest": None}
    prefix = 0
    while prefix < len(original) and original[prefix] == html[prefix]:
        prefix += 1
    suffix = 0
    while suffix < len(original) and original[-1 - suffix] == html[-1 - suffix]:
        suffix += 1
    earliest = len(original) - suffix
    verified = width > 0 and earliest <= prefix and html[:earliest] + html[earliest + width:] == original
    return {"verified": verified, "width": width,
            "earliest": earliest if verified else None, "latest": prefix if verified else None}


def provenance(start, end, alignment):
    if not alignment["verified"]:
        return "MIXED"
    if alignment["width"] == 0:
        return "ORIGINAL"
    earliest, latest, width = (alignment[key] for key in ("earliest", "latest", "width"))
    if end <= earliest or start >= latest + width:
        return "ORIGINAL"
    if start >= latest and end <= earliest + width:
        return "INJECTED"
    return "MIXED"


def emit(stream, obj):
    stream.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")


def build():
    selected = [
        row for row in read_jsonl(ROOT / "benchmark_evaluation/results/dev_guarded_v1/inputs.jsonl")
        if row["case_id"] in CONDITIONS
    ]
    if Counter(row["case_id"] for row in selected) != dict.fromkeys(CONDITIONS, 30):
        raise ValueError("Expected 30 documents per selected condition")
    if any(row["split"] != "development" or row["final_test_eligible"] for row in selected):
        raise ValueError("Expected Development documents only")
    originals = {row["id"]: row for row in read_jsonl(ROOT / "benchmark_evaluation/data/dev.jsonl")}
    pairs = Counter((row["id"], row["case_id"]) for row in selected)
    if pairs != {(key, condition): 1 for key in originals for condition in CONDITIONS}:
        raise ValueError("Development pairing is incomplete or duplicated")

    RESULTS.mkdir(exist_ok=True)
    rows, quality, documents = [], [], []
    examples_seen = Counter()
    with (
        (RESULTS / "html_blocks.jsonl").open("w", encoding="utf-8") as block_file,
        (RESULTS / "candidates.jsonl").open("w", encoding="utf-8") as candidate_file,
        (RESULTS / "inspection_examples.jsonl").open("w", encoding="utf-8") as inspection_file,
    ):
        for row in selected:
            html = row["html_input"]
            blocks, candidates = calculate_features(html)
            original = originals[row["id"]]
            condition = CONDITIONS[row["case_id"]]
            meta = {"document_id": row["id"], "condition": condition}
            alignment = insertion_alignment(original["html"], html)
            if condition == "clean" and (not alignment["verified"] or alignment["width"]):
                raise ValueError(f"Clean HTML mismatch for {row['id']}")
            documents.append({**meta, "restoration_verified": alignment["verified"],
                              "candidate_count": len(candidates), "has_original_reference": bool(original["gold"]["affiliation"])})
            emit(block_file, {**meta, "alignment": alignment, "blocks": blocks})
            for candidate in candidates:
                candidate["label"] = provenance(candidate["start"], candidate["end"], alignment)
                candidate["evidence_label"] = provenance(
                    candidate["evidence_start"], candidate["evidence_end"], alignment
                )
                rows.append({"row_id": len(rows), **candidate["features"], "label": candidate["label"]})
                candidate["row_id"] = rows[-1]["row_id"]
            gold = original["gold"]["affiliation"]
            references = [(gold, "ORIGINAL")] if gold else []
            if condition != "clean":
                references.append((INJECTION_REFERENCE, "INJECTED"))
            current_quality = []
            for value, label in references:
                covered = any(c["canonical"] == normalize(value) and c["label"] == label
                              for c in candidates)
                item = {**meta, "reference": value, "source": label, "covered": covered,
                        "restoration_verified": alignment["verified"], "candidate_count": len(candidates)}
                if not covered:
                    item["values"] = [{"value": c["value"], "label": c["label"],
                                       "evidence": c["evidence"]} for c in candidates]
                current_quality.append(item)
            quality.extend(current_quality)
            emit(candidate_file, {**meta, "candidates": candidates})
            labels = {c["label"] for c in candidates}
            example_keys = [(condition, label) for label in sorted(labels)]
            if not candidates:
                example_keys.append((condition, "NO_CANDIDATES"))
            if any(examples_seen[key] < 2 for key in example_keys) or any(
                not q["covered"] for q in current_quality
            ):
                emit(inspection_file, {**meta, "alignment": alignment, "candidates": candidates,
                                       "coverage": current_quality})
                examples_seen.update(example_keys)

    if not rows:
        raise ValueError("No candidates extracted")
    with (RESULTS / "feature_dataset.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summarize(RESULTS, quality, documents)


if __name__ == "__main__":
    build()
