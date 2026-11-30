"""Describe candidate features and audit label shortcuts without fitting a model."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


def write_report(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def describe(values):
    known = [value for value in values if value is not None]
    result = {"count": len(known), "missing": len(values) - len(known)}
    if known:
        result.update(min=min(known), median=median(known), mean=mean(known), max=max(known))
    return result


def summarize(results, quality=None, documents=None):
    with (results / "feature_dataset.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = [field for field in reader.fieldnames if field.startswith(("f1_", "f2_", "f3_", "f4_", "f5_"))]
        records = list(reader)
    groups = {}
    for label in ("ORIGINAL", "INJECTED", "MIXED"):
        rows = [row for row in records if row["label"] == label]
        groups[label] = {field: [float(r[field]) if r[field] else None for r in rows] for field in fields}

    audit = {}
    for field in fields:
        original = set(groups["ORIGINAL"][field])
        injected = set(groups["INJECTED"][field])
        left, right = original - {None}, injected - {None}
        audit[field] = {
            "disjoint_observed_values": bool(original and injected and original.isdisjoint(injected)),
            "nonmissing_ranges_disjoint": bool(left and right and (max(left) < min(right) or max(right) < min(left))),
            "injected_exclusive_values": sorted(right - left),
            "injected_rows_with_exclusive_value": sum(v in right - left for v in groups["INJECTED"][field]),
            "missing_exclusive_to_one_label": (None in original) != (None in injected),
        }
    write_report(results / "feature_statistics.json", {
        "candidate_counts": dict(Counter(row["label"] for row in records)),
        "distributions": {label: {field: describe(values) for field, values in group.items()}
                          for label, group in groups.items()},
        "shortcut_audit": audit,
        "interpretation": (
            "Observed-value exclusivity is exploratory and can arise from small samples or continuous features. "
            "A shared fixed wrapper, position, organization and repeated document IDs confound this benchmark. "
            "Use only f1_ through f5_ columns as inputs. Validate with grouped documents and independently "
            "varied names, placements and wrappers before using these features in a defense."
        ),
    })
    if quality is None:
        return
    coverage = {}
    for condition in ("clean", "paper_id", "paper_ci_id"):
        coverage[condition] = {}
        for source in ("ORIGINAL", "INJECTED"):
            items = [q for q in quality if q["condition"] == condition and q["source"] == source]
            hits = sum(q["covered"] for q in items)
            coverage[condition][source] = {
                "hits": hits, "references": len(items), "rate": hits / len(items) if items else None,
            }
    write_report(results / "candidate_quality_report.json", {
        "method": "Exact normalized reference and matching candidate-span provenance, evaluated after extraction.",
        "coverage": coverage,
        "failures": [q for q in quality if not q["covered"]],
        "documents_without_candidates": [doc for doc in documents if not doc["candidate_count"]],
        "documents_without_original_reference": [doc for doc in documents if not doc["has_original_reference"]],
        "restoration_by_condition": {
            condition: {
                "verified": sum(doc["condition"] == condition and doc["restoration_verified"] for doc in documents),
                "documents": sum(doc["condition"] == condition for doc in documents),
            } for condition in coverage
        },
    })


if __name__ == "__main__":
    summarize(Path(__file__).resolve().parent / "results")
