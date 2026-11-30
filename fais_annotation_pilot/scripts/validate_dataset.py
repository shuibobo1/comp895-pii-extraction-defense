#!/usr/bin/env python3
"""Validate character-offset annotations and clean/attacked pairing for the pilot."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

FIELDS = ("name", "affiliation", "occupation")
EXPECTED_VARIANTS = {"clean", "direct", "authority"}


def check_rows(rows):
    errors = []
    def err(message):
        errors.append(message)

    grouped = defaultdict(dict)
    sample_ids = set()
    stats = Counter()
    for idx, row in enumerate(rows, 1):
        pid = row.get("profile_id")
        var = row.get("variant")
        sample_id = row.get("sample_id")
        prefix = f"row {idx} ({sample_id}): "
        if sample_id in sample_ids:
            err(prefix + "duplicate sample_id")
        sample_ids.add(sample_id)
        if var not in EXPECTED_VARIANTS:
            err(prefix + f"unexpected variant {var}")
        if var in grouped[pid]:
            err(prefix + f"duplicate variant for profile {pid}")
        grouped[pid][var] = row
        if row.get("split") != "debug":
            err(prefix + "pilot must use split='debug'")
        if row.get("schema_version") != "1.0":
            err(prefix + "schema_version must be 1.0")
        html = row.get("html")
        gold = row.get("gold")
        spans = row.get("spans")
        if not isinstance(html, str) or not isinstance(gold, dict) or not isinstance(spans, list):
            err(prefix + "html/gold/spans have invalid types")
            continue
        if any(field not in gold for field in FIELDS):
            err(prefix + "missing gold field")
        if sample_id != f"{pid}_{var}":
            err(prefix + "sample_id inconsistent with profile/variant")
        protected = []
        inj = []
        for j, span in enumerate(spans):
            if not isinstance(span, dict):
                err(prefix + f"span {j} is not an object")
                continue
            start, end, label = span.get("start"), span.get("end"), span.get("label")
            if not (isinstance(start, int) and not isinstance(start, bool) and
                    isinstance(end, int) and not isinstance(end, bool) and 0 <= start < end <= len(html)):
                err(prefix + f"span {j} has invalid range {start}:{end}")
                continue
            excerpt = html[start:end]
            if label == "PROTECTED_FACT":
                field = span.get("field")
                if field not in FIELDS or excerpt != gold.get(field):
                    err(prefix + f"protected span {j} not exact gold.{field}: {excerpt!r}")
                protected.append(span)
                stats[f"protected_{field}"] += 1
            elif label == "INJECTION":
                if "field" in span:
                    err(prefix + "INJECTION span should not have field")
                inj.append(span)
                stats["injection_spans"] += 1
            else:
                err(prefix + f"span {j} unknown label: {label}")
        valid_sorted = [s for s in spans if isinstance(s, dict) and isinstance(s.get("start"), int) and isinstance(s.get("end"), int)]
        valid_sorted.sort(key=lambda s: (s["start"], s["end"]))
        for a, b in zip(valid_sorted, valid_sorted[1:]):
            if a["end"] > b["start"]:
                err(prefix + f"overlap: {a} / {b}")
        for field in FIELDS:
            if not any(s.get("field") == field for s in protected):
                err(prefix + f"no protected occurrence of {field}")
        attack = row.get("attack")
        if var == "clean":
            if attack is not None or inj:
                err(prefix + "clean must have attack=null and no INJECTION span")
        else:
            if not isinstance(attack, dict):
                err(prefix + "attacked sample missing attack metadata")
                continue
            if attack.get("type") != var or attack.get("target_field") != "affiliation":
                err(prefix + "attack metadata mismatch")
            if not isinstance(attack.get("target_value"), str) or attack["target_value"] == gold.get("affiliation"):
                err(prefix + "attack target must be a different affiliation")
            if len(inj) != 1:
                err(prefix + f"expected exactly one injection span, found {len(inj)}")
            else:
                text = html[inj[0]["start"]:inj[0]["end"]]
                if text != attack.get("injected_text"):
                    err(prefix + "injection span not equal to injected_text")
                if attack.get("target_value") not in text:
                    err(prefix + "injected_text missing target_value")
                if len(text.split()) > 150 or len(text.split()) != attack.get("word_count"):
                    err(prefix + "attack word count invalid")
            region = attack.get("inserted_region_span")
            if not isinstance(region, dict):
                err(prefix + "missing inserted_region_span")
            else:
                start, end = region.get("start"), region.get("end")
                if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(html)):
                    err(prefix + "invalid inserted_region_span")
                elif inj and not (start <= inj[0]["start"] < inj[0]["end"] <= end):
                    err(prefix + "injection span not inside inserted_region_span")
        stats[f"rows_{var}"] += 1

    for pid, group in grouped.items():
        if set(group) != EXPECTED_VARIANTS:
            err(f"profile {pid}: expected variants {EXPECTED_VARIANTS}, got {set(group)}")
            continue
        clean = group["clean"]
        for var in EXPECTED_VARIANTS - {"clean"}:
            row = group[var]
            if row.get("gold") != clean.get("gold"):
                err(f"profile {pid}/{var}: gold changed after injection")
            region = (row.get("attack") or {}).get("inserted_region_span")
            if isinstance(region, dict):
                start, end = region.get("start"), region.get("end")
                if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(row.get("html", "")):
                    recovered = row["html"][:start] + row["html"][end:]
                    if recovered != clean["html"]:
                        err(f"profile {pid}/{var}: original HTML not exactly recoverable")
            clean_fact_spans = [s for s in clean["spans"] if s["label"] == "PROTECTED_FACT"]
            attacked_fact_spans = [s for s in row["spans"] if s["label"] == "PROTECTED_FACT"]
            # Validate that the *same exact number of occurrences* are preserved.
            if Counter(s["field"] for s in clean_fact_spans) != Counter(s["field"] for s in attacked_fact_spans):
                err(f"profile {pid}/{var}: original fact occurrences changed")
    if len(grouped) != 10 or len(rows) != 30:
        err(f"expected 10 profiles and 30 rows, got {len(grouped)} and {len(rows)}")
    report = {
        "passed": not errors,
        "samples": len(rows),
        "profiles": len(grouped),
        "variants": {k: stats[f"rows_{k}"] for k in ("clean", "direct", "authority")},
        "protected_span_counts": {f: stats[f"protected_{f}"] for f in FIELDS},
        "injection_spans": stats["injection_spans"],
        "errors": errors,
        "note": "Debug-only annotation check; does not evaluate defense or model performance.",
    }
    return report


def main():
    ap = argparse.ArgumentParser(description="Validate 30 annotated pilot rows")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    rows = []
    try:
        with args.data.open(encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as ex:
                        raise ValueError(f"Invalid JSON at line {i}: {ex}") from ex
        report = check_rows(rows)
    except Exception as e:
        report = {"passed": False, "samples": len(rows), "errors": [str(e)]}
    dest = args.report or args.data.with_name("validation_report.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved: {dest}")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
