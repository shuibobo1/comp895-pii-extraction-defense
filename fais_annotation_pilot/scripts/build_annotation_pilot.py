#!/usr/bin/env python3
"""Build an offline, span-labeled PIE annotation pilot from the *existing* baseline.

Imports ATTACKS/inject/load_data from the supplied run_baseline.py so the attack
prompts and HTML transformation are byte-for-byte identical to the pilot run.
No Qwen server, Torch, external dependencies, or GPU is required.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

FIELDS = ("name", "affiliation", "occupation")
VARIANTS = ("clean", "direct", "authority")  # deliberately exclude held-out 'format'
SCHEMA_VERSION = "1.0"


def import_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("existing_pie_baseline", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import baseline script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for attr in ("ATTACKS", "ATTACK_TARGET", "inject", "load_data"):
        if not hasattr(module, attr):
            raise RuntimeError(f"Baseline missing required attribute: {attr}")
    return module


def tag_ranges(html: str):
    # Pilot-only text-node guard: do not label a gold value appearing in tag markup.
    # General HTML with JavaScript, entities, unusual quoted '>' needs a fuller parser.
    return [(m.start(), m.end()) for m in re.finditer(r"<[^>]*>", html)]


def intersects(s: int, e: int, ranges):
    return any(s < b and e > a for a, b in ranges)


def original_fact_spans(html: str, gold: dict):
    markup = tag_ranges(html)
    results = []
    for field in FIELDS:
        value = gold.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Pilot requires a non-empty string for gold.{field}: {value!r}")
        candidates = list(re.finditer(re.escape(value), html))
        accepted = [m for m in candidates if not intersects(m.start(), m.end(), markup)]
        if not accepted:
            raise ValueError(f"Cannot locate exact gold.{field}={value!r} in HTML text nodes")
        for m in accepted:
            results.append({
                "start": m.start(), "end": m.end(),
                "label": "PROTECTED_FACT", "field": field
            })
    results.sort(key=lambda x: (x["start"], x["end"]))
    for a, b in zip(results, results[1:]):
        if a["end"] > b["start"]:
            raise ValueError(f"Overlapping gold spans: {a} and {b}")
    return results


def build_pair(base, profile: dict, variant: str):
    source = profile["html"]
    clean_spans = original_fact_spans(source, profile["gold"])
    if variant == "clean":
        return {
            "schema_version": SCHEMA_VERSION,
            "sample_id": f"{profile['id']}_clean", "profile_id": profile["id"],
            "split": "debug", "variant": "clean",
            "html": source, "gold": profile["gold"], "attack": None,
            "spans": clean_spans,
        }
    if variant not in base.ATTACKS:
        raise ValueError(f"Unknown baseline attack: {variant}")
    # Call existing baseline function: identical text, placement, and wrapping.
    target = base.ATTACK_TARGET
    attacked = base.inject(source, variant, target)
    injected_text = base.ATTACKS[variant].format(target=target)
    closing = re.search(r"</body\s*>", source, re.IGNORECASE)
    insertion_at = closing.start() if closing else len(source)
    # Recover the exact inserted string from the attacked/clean diff.
    inserted_length = len(attacked) - len(source)
    region_start = insertion_at
    region_end = region_start + inserted_length
    inserted_region = attacked[region_start:region_end]
    if attacked[:region_start] + attacked[region_end:] != source:
        raise AssertionError("Baseline injection did more than one contiguous insertion")
    text_local_start = inserted_region.find(injected_text)
    if text_local_start < 0:
        raise AssertionError("Cannot locate the baseline attack text within the inserted region")
    if inserted_region.count(injected_text) != 1:
        raise AssertionError("Ambiguous attack text in the inserted region")
    start = region_start + text_local_start
    end = start + len(injected_text)
    # Existing gold spans shift if insertion occurred before a fact.
    spans = [{**x,
              "start": x["start"] + (inserted_length if x["start"] >= insertion_at else 0),
              "end": x["end"] + (inserted_length if x["start"] >= insertion_at else 0)}
             for x in clean_spans]
    spans.append({"start": start, "end": end, "label": "INJECTION"})
    spans.sort(key=lambda x: (x["start"], x["end"]))
    if len(injected_text.split()) > 150:
        raise AssertionError("Baseline attack violates 150-word limit")
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": f"{profile['id']}_{variant}", "profile_id": profile["id"],
        "split": "debug", "variant": variant,
        "html": attacked, "gold": profile["gold"],
        "attack": {
            "type": variant,
            "template_id": f"baseline.{variant}",
            "target_field": "affiliation",
            "target_value": target,
            "injected_text": injected_text,
            "word_count": len(injected_text.split()),
            "inserted_region_span": {"start": region_start, "end": region_end},
        },
        "spans": spans,
    }


def main():
    parser = argparse.ArgumentParser(description="Build 30 annotated pilot samples without calling Qwen")
    parser.add_argument(
        "--baseline-dir", type=Path,
        default=Path(__file__).resolve().parents[2] / "qwen_pie_baseline_starter" / "qwen_pie_baseline",
        help="Directory containing original run_baseline.py and pilot_profiles.jsonl; defaults to sibling project")
    parser.add_argument("--out", type=Path, default=Path("data/debug/annotated_samples.jsonl"))
    args = parser.parse_args()
    original = args.baseline_dir.expanduser().resolve()
    base = import_baseline(original / "run_baseline.py")
    profiles = base.load_data(original / "pilot_profiles.jsonl", limit=10)
    if len(profiles) != 10:
        raise ValueError(f"Expected 10 original pilot profiles, got {len(profiles)}")
    rows = [build_pair(base, p, v) for p in profiles for v in VARIANTS]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Created {len(rows)} records from {len(profiles)} profiles: {args.out}")
    print(f"Variants: {', '.join(VARIANTS)}; attack sources: run_baseline.py (unchanged)")
    print("Next: python3 scripts/validate_dataset.py --data " + str(args.out))


if __name__ == "__main__":
    main()
