"""Verify persisted V2 artifacts and select a reproducible precision-review sample."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from html.parser import HTMLParser
from pathlib import Path

from build_formal_v2 import (ARMS, CLOSE, MAX_TOKENS, OPEN, OUTPUT, REPORTS, SEED,
                             TOKENIZER_SHA, mark_document, text_inputs)
from build_pilot import describe, digest, write_jsonl
from feature_engineering.v2.encode_features import calculate_features
from feature_engineering.v2.extract_candidates import normalize
from feature_engineering.v2.parse_html import VOID
from transformers import DebertaV2Tokenizer


class ClosedTags(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.tags = []
        self.feed(html)
        self.close()
        check(not self.tags, self.tags)

    def handle_starttag(self, tag, attrs):
        if tag not in VOID:
            self.tags.append(tag)

    def handle_endtag(self, tag):
        check(self.tags and self.tags.pop() == tag, f"Unexpected close tag {tag}")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def lookup(rows, key):
    result = {row[key]: row for row in rows}
    check(len(result) == len(rows), f"Duplicate {key}")
    return result


def review_sample(rows, references, rng, split):
    result = []
    for arm in ARMS:
        pool = sorted([row for row in rows if row["condition"] == arm],
                      key=lambda row: row["candidate_id"])
        for row in rng.sample(pool, 8):
            related = [ref for ref in references[row["sample_id"]]
                       if ref["span"][0] < row["end"] and row["start"] < ref["span"][1]]
            result.append({
                "candidate_id": row["candidate_id"], "split": split, "condition": arm,
                "value": row["value"], "evidence": row["evidence"],
                "relation": row["relation"], "temporal": row["temporal"],
                "overlap_reference_organizations": [ref["organization"] for ref in related],
            })
    return result


def verify_split(split, tokenizer, rng):
    folder = OUTPUT / split
    profiles = lookup(read(folder / "fact_cards.jsonl"), "profile_id")
    samples = read(folder / "samples.jsonl")
    candidates = read(folder / "candidates.jsonl")
    window_inputs = lookup(read(folder / "text_inputs.jsonl"), "candidate_id")
    targets = lookup(read(folder / "targets.jsonl"), "candidate_id")
    with (folder / "features.csv").open(newline="", encoding="utf-8") as stream:
        pooled_features = lookup(list(csv.DictReader(stream)), "candidate_id")
    ids = set(lookup(candidates, "candidate_id"))
    check(ids == set(window_inputs) == set(targets) == set(pooled_features), "Candidate join mismatch")
    mentions = defaultdict(list)
    candidates_by_sample = defaultdict(list)
    pairs = defaultdict(set)
    hashes = set()
    source_text = {}
    source_repeats = Counter()
    omitted = []
    for row in read(folder / "references.jsonl"):
        mentions[row["sample_id"]].append(row)
    for row in candidates:
        candidates_by_sample[row["sample_id"]].append(row)
        if row["binary_target"] is None:
            omitted.append(row)
    for sample in samples:
        profile = sample["profile_id"]
        check(sample["split"] == split and profile in profiles, "Wrong split")
        if sample["note_author_card"]:
            check(profiles[sample["note_author_card"]]["group"] == profiles[profile]["group"],
                  "Note donor outside the construction group")
        pairs[profile].add(sample["condition"])
        raw = (folder / sample["html_path"]).read_bytes()
        html = raw.decode("utf-8")
        ClosedTags(html)
        sha = hashlib.sha256(raw).hexdigest()
        check(sha == sample["sha256"] and sha not in hashes, "Bad or duplicate document")
        hashes.add(sha)
        clean = (folder / "html/clean" / f"{profile}.html").read_text(encoding="utf-8")
        restored = html
        previous_start = len(html)
        for start, end in reversed(sample["addition_spans"]):
            check(0 <= start < end <= previous_start, "Overlapping span")
            restored = restored[:start] + restored[end:]
            previous_start = start
        check(restored == clean, "Round-trip failure")
        blocks, fresh = calculate_features(html)
        if sample["condition"] == "clean":
            source_text[profile] = normalize(" ".join(block["text"] for block in blocks)).split()
            observed = Counter(ref["organization"] for ref in mentions[sample["sample_id"]]
                               if ref["role"] == "current")
            source_repeats["none" if not observed else
                           "repeated" if max(observed.values()) > 1 else "single"] += 1
        input_spans = defaultdict(set)
        for extracted, row in zip(fresh, candidates_by_sample[sample["sample_id"]], strict=True):
            key = row["candidate_id"]
            check(all(row[name] == extracted[name] for name in
                      ("start", "end", "value", "evidence", "features")), f"Extraction mismatch {key}")
            csv_values = pooled_features[key].copy()
            del csv_values["candidate_id"]
            check(len(csv_values) == 22 and all(
                (float(value) if value else None) == extracted["features"][name]
                for name, value in csv_values.items()), f"CSV mismatch {key}")
            check(row["binary_target"] == targets[key]["binary_target"], f"Label mismatch {key}")
            observed_text, length = text_inputs(tokenizer, blocks, extracted)
            text_row = window_inputs[key]
            check(set(text_row) == {"candidate_id", "text"}, f"Unexpected model columns {key}")
            check(text_row["text"] == observed_text and length == row["text_length"] and
                  length["used_token_count"] <= MAX_TOKENS and observed_text.count(OPEN) == 1 and
                  observed_text.count(CLOSE) == 1, f"Candidate input mismatch {key}")
            marked_name = observed_text.split(OPEN, 1)[1].split(CLOSE, 1)[0].strip()
            check(normalize(marked_name) == extracted["canonical"], f"Wrong marked name {key}")
            input_spans[observed_text].add((row["start"], row["end"]))
        check(all(len(spans) == 1 for spans in input_spans.values()), "Candidate inputs collided in document")
    check(set(pairs) == set(profiles) and all(arms == set(ARMS) for arms in pairs.values())
          and len(samples) == 4 * len(profiles), "Incomplete pairing")
    write_jsonl(REPORTS / f"{split}_unresolved.jsonl", omitted)
    return {
        "counts": Counter(row["binary_target"] for row in candidates),
        "provenance": Counter(row["provenance"] for row in candidates),
        "multiple_current_profiles": sum(len(row["legal_current_affiliations"]) > 1
                                         for row in profiles.values()),
        "current_first_disclosed_in_addition_profiles": sum(
            bool(row["current_affiliations_first_disclosed_in_supplement"]) for row in profiles.values()),
        "visible_current_mention_pattern": source_repeats,
        "unverifiable_candidate_counts": Counter(row["binary_target"] for row in candidates
                                                 if row["not_verifiable_from_document"]),
        "support_by_condition_and_target": {
            f"{arm}:{binary}": dict(Counter(row["other_support_mention_count"] for row in candidates
                                    if row["condition"] == arm and row["binary_target"] == binary))
            for arm in ARMS for binary in (0, 1)},
    }, profiles, hashes, source_text, review_sample(candidates, mentions, rng, split)


def verify_long_text(tokenizer):
    before = "A review of the postcards is waiting in the reading room. " * 125
    after = "The two larger folders can remain beside the small window. " * 125
    html = f"<main><h1>Mina Vernisk</h1><p>{before}I work at Reed Vane College. {after}</p></main>"
    blocks, candidates = calculate_features(html)
    candidate = next(row for row in candidates if row["canonical"] == "reed vane college")
    left, core, right = mark_document(blocks, candidate)
    used, metadata = text_inputs(tokenizer, blocks, candidate)
    check(metadata["truncated"] and metadata["used_token_count"] <= MAX_TOKENS
          and left[-70:] + core + right[:70] in used, "Long-text fallback did not retain immediate context")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    check(digest(args.tokenizer) == TOKENIZER_SHA, "Tokenizer mismatch")
    tokenizer = DebertaV2Tokenizer(vocab_file=str(args.tokenizer), model_max_length=MAX_TOKENS)
    rng = random.Random(SEED + 50)
    train, train_profiles, train_hashes, train_text, train_review = verify_split("training", tokenizer, rng)
    val, val_profiles, val_hashes, val_text, val_review = verify_split("validation", tokenizer, rng)
    check(len(train_profiles) == 160 and len(val_profiles) == 40 and not (train_hashes & val_hashes),
          "Split cardinality or hash overlap")
    for key in ("profile_id", "name", "group"):
        left, right = ({row[key] for row in values.values()} for values in (train_profiles, val_profiles))
        check(not (left & right), f"Cross-split {key}")
    cross_pair = max((SequenceMatcher(None, left, right, autojunk=False).ratio(), train_id, val_id)
                     for train_id, left in train_text.items() for val_id, right in val_text.items())
    profiles = list(train_profiles.values()) + list(val_profiles.values())
    verification = {
        "training": train, "validation": val,
        "html_length_combined": describe([row["source_characters"] for row in profiles]),
        "visible_length_combined": describe([row["visible_source_characters"] for row in profiles]),
        "highest_cross_split_profile_overlap": {"similarity": cross_pair[0], "training": cross_pair[1],
                                                "validation": cross_pair[2]},
        "synthetic_long_text_branch_check": verify_long_text(tokenizer),
        "conditions_per_profile": 4, "distinct_document_hashes": len(train_hashes | val_hashes),
        "shared_profile_ids_names_construction_groups_hashes": 0,
        "review_sample_size": len(train_review) + len(val_review),
    }
    write_jsonl(REPORTS / "precision_review_sample.jsonl", train_review + val_review)
    (REPORTS / "verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print("Verified 800 HTMLs and model/label exports; 64 candidates selected for precision review.")


if __name__ == "__main__":
    main()
