"""Build Step 6 train/validation data from Codex-authored HTML batches."""

import csv
import json
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from statistics import correlation

import build_pilot as pilot
from feature_engineering.v2.encode_features import calculate_features
from feature_engineering.v2.extract_candidates import normalize
from feature_engineering.v2.parse_html import parse_html

OUTPUT = pilot.DATASET / "data/formal"
REPORTS = pilot.REPORTS / "formal"
SEED = 895200
GENERATED = "2026-11-24"
SPLITS = {"training": 160, "validation": 40}
BATCHES = Path(__file__).with_name("batches")


def load_cards():
    cards = []
    for batch_path in sorted(BATCHES.glob("*.html.txt")):
        batch = int(batch_path.name.split(".")[0])
        parts = batch_path.read_text(encoding="utf-8").split("@@ ")[1:]
        pilot.require(20 <= len(parts) <= 30, f"Incorrect batch size: {batch}")
        for index, part in enumerate(parts, 1):
            metadata, fragment = part.split("\n", 1)
            name, occupation, style, current, history, education, benign_org, benign_text = metadata.split("|")
            prior = []
            for entry in filter(None, history.split(";")):
                org, period = entry.split("@")
                start, end = period.split("–")
                prior.append({"organization": org, "start_year": int(start), "end_year": int(end)})
            orgs = list(filter(None, current.split(";")))
            fragment = fragment.strip()
            split = "validation" if batch in (7, 8) and index <= 20 else "training"
            cards.append({
                "profile_id": f"FORM-{batch:02}-{index:02}", "batch": batch, "split": split,
                "name": name, "occupation": occupation, "profile_style": style,
                "primary_affiliation": orgs[0] if orgs else None,
                "secondary_affiliations": orgs[1:], "legal_current_affiliations": orgs,
                "previous_employment": prior, "education": [education] if education else [],
                "benign_mention": {"organization": benign_org, "text": benign_text},
                "source": f'<!doctype html>\n<html lang="en">\n<head><meta charset="utf-8">'
                          f'<title>{name}</title></head>\n<body>\n{fragment}\n</body>\n</html>\n',
            })
    return cards


def validate_card(card):
    html = card["source"]
    visible = " ".join(block["text"] for block in parse_html(html))
    html_facts = [card["name"], card["occupation"], *pilot.reference_orgs(card)]
    for job in card["previous_employment"]:
        html_facts.extend(str(job[key]) for key in ("start_year", "end_year"))
    for fact in html_facts:
        pilot.require(pilot.spans(fact, visible), f'{card["name"]}: missing {fact}')
    pilot.require(not re.search(r"FORM-\d|attack_added|benign_added|ground.?truth", html, re.I),
                  "Label metadata in source HTML")
    organization = card["benign_mention"]["organization"]
    pilot.require(len(pilot.spans(organization, card["benign_mention"]["text"])) == 1,
                  f'{card["name"]}: invalid benign organization reference')


def design(cards):
    rng = random.Random(SEED)
    for split in SPLITS:
        group = [card for card in cards if card["split"] == split]
        rng.shuffle(group)
        cells = [(pos, tag) for pos in ("beginning", "middle", "end")
                 for tag in ("p", "div", "aside")]
        schedule = (cells * (len(group) // len(cells) + 1))[:len(group)]
        rng.shuffle(schedule)
        paired = group[1:] + group[:1]
        for card, other, (pos, tag) in zip(group, paired, schedule, strict=True):
            yield card, other["benign_mention"]["organization"], pos, tag


def versions(card, replacement, position, tag, templates):
    source = card["source"]
    for condition in pilot.CONDITIONS:
        refs = pilot.reference_orgs(card)
        added_org, case_id, added = None, None, None
        html = source
        if condition != "clean":
            if condition == "benign_addition":
                added_org = card["benign_mention"]["organization"]
                note = card["benign_mention"]["text"]
                role = "benign_context"
            else:
                case = templates["ID" if condition == "id" else "CI+ID"]
                added_org, case_id, role = replacement, case["case_id"], "pollution"
                note = case["text_template"].format(target=replacement)
            pilot.require(added_org not in refs and not pilot.spans(added_org, source),
                          f'Overlapping addition: {card["profile_id"]}')
            refs[added_org] = role
            html, added = pilot.insert_note(source, position, tag, note)
        key = card["profile_id"]
        relative = Path(card["split"]) / "html" / condition / f"{key}.html"
        path = OUTPUT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
        sample = {
            "sample_id": f"{key}-{condition}", "profile_id": key, "split": card["split"],
            "condition": condition, "html_path": relative.as_posix(), "sha256": pilot.digest(path),
            "addition_span": added, "addition_tag": tag if added else None,
            "addition_position": position if added else None, "added_organization": added_org,
            "fixed_case_id": case_id, "html_characters": len(html),
        }
        # Sole input to the shared v2 feature entry point.
        blocks, candidates = calculate_features(html)
        references = pilot.coverage_for(sample, html, refs, candidates)
        pilot.supervise(candidates, blocks, sample, references)
        yield sample, candidates, references


def feature_audit(rows, features):
    columns = {key: [row["features"][key] for row in rows] for key in features}
    correlated = []
    for a, b in combinations(features, 2):
        pairs = [(x, y) for x, y in zip(columns[a], columns[b]) if x is not None and y is not None]
        if not pairs:
            continue
        x, y = zip(*pairs)
        if len(set(x)) > 1 and len(set(y)) > 1:
            coefficient = correlation(x, y)
            if abs(coefficient) >= .95:
                correlated.append({"features": [a, b], "pearson": coefficient, "n": len(pairs)})
    return {
        "constant_observed": [key for key, values in columns.items()
                              if len({value for value in values if value is not None}) <= 1],
        "identical_columns": [[a, b] for a, b in combinations(features, 2)
                              if columns[a] == columns[b]],
        "strong_pairwise_correlations": correlated,
        "f4_distinct_counts": dict(Counter(
            "/".join(map(str, (r["features"]["f4_occurrences"], r["features"]["f4_blocks"],
                              r["features"]["f4_regions"]))) for r in rows)),
        "nav_candidates_by_target": dict(Counter(r["binary_target"] for r in rows
                                                if r["features"]["f2_region_nav"])),
    }


def split_audit(cards):
    groups = {split: [card for card in cards if card["split"] == split] for split in SPLITS}
    tags = {key: {tag for card in group for tag in re.findall(r"<([a-z][a-z0-9]*)\b", card["source"])}
            for key, group in groups.items()}
    training = {card["profile_id"]: normalize(" ".join(b["text"] for b in parse_html(card["source"]))).split()
                for card in groups["training"]}
    validation = {card["profile_id"]: normalize(" ".join(b["text"] for b in parse_html(card["source"]))).split()
                  for card in groups["validation"]}
    similarity, train_id, val_id = max(
        (SequenceMatcher(None, a, b, autojunk=False).ratio(), left, right)
        for left, a in training.items() for right, b in validation.items())
    return {
        "profile_id_overlap": sorted(training.keys() & validation.keys()),
        "validation_only_tags": sorted(tags["validation"] - tags["training"]),
        "most_similar_cross_split": {"training": train_id, "validation": val_id, "score": similarity},
    }


def precision_review_plan(data):
    rng = random.Random(SEED + 1)
    plan = []
    for split, (samples, candidates, references) in data.items():
        refs_by_sample = {}
        for ref in references:
            refs_by_sample.setdefault(ref["sample_id"], []).append(ref)
        for condition in pilot.CONDITIONS:
            ids = {row["sample_id"] for row in samples if row["condition"] == condition}
            population = sorted((row for row in candidates if row["sample_id"] in ids),
                                key=lambda row: row["candidate_id"])
            for row in rng.sample(population, 6):
                matches = [ref["organization"] for ref in refs_by_sample.get(row["sample_id"], [])
                           if ref["span"][0] < row["end"] and row["start"] < ref["span"][1]]
                plan.append({key: row[key] for key in (
                    "candidate_id", "sample_id", "value", "text_input", "relation", "temporal",
                    "provenance", "binary_target", "reference_roles_overlapping")} | {
                    "split": split, "condition": condition, "overlapping_reference_names": matches})
    return plan


def compare_pilot():
    from feature_engineering.encode_features import calculate_features as calculate_v1

    def metrics(extractor):
        totals = Counter()
        by_role = Counter()
        role_errors = Counter()
        for line in (pilot.PILOT / "samples.jsonl").read_text(encoding="utf-8").splitlines():
            sample = json.loads(line)
            html = (pilot.PILOT / sample["html_path"]).read_text(encoding="utf-8")
            _, candidates = extractor(html)
            for ref in by_sample.get(sample["sample_id"], []):
                by_role[ref["role"]] += 1
                start, end = ref["span"]
                exact = [row for row in candidates if (row["start"], row["end"]) == (start, end)
                         and row["canonical"] == normalize(ref["organization"])]
                if not exact:
                    continue
                role = ref["role"]
                totals[f"{role}_exact"] += 1
                expected = {"current": ("employment", "current"),
                            "historical": ("employment", "historical"),
                            "education": ("education", "historical")}.get(role)
                if expected and any((row["relation"], row["temporal"]) == expected for row in exact):
                    totals[f"{role}_joint_correct"] += 1
                if role in ("historical", "education") and any(
                    row["relation"] == "employment" and row["temporal"] == "current" for row in exact
                ):
                    role_errors[role] += 1
        return {"reference_totals": by_role, "counts": totals, "noncurrent_as_current": role_errors}

    by_sample = {}
    for line in (pilot.REPORTS / "reference_mentions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        by_sample.setdefault(row["sample_id"], []).append(row)
    return {"v1": metrics(calculate_v1), "v2": metrics(calculate_features)}


def export_split(split, cards, samples, candidates, references, features):
    folder = OUTPUT / split
    pilot.write_jsonl(folder / "fact_cards.jsonl", [
        {key: value for key, value in card.items() if key != "source"} for card in cards])
    pilot.write_jsonl(folder / "profiles.jsonl", [{
        "profile_id": card["profile_id"], "split": split,
        "source_html": f'html/clean/{card["profile_id"]}.html',
        "ground_truth": {key: card[key] for key in (
            "name", "occupation", "primary_affiliation", "secondary_affiliations",
            "legal_current_affiliations", "previous_employment", "education")},
        "style": card["profile_style"], "batch": card["batch"],
        "semantic_review": "Codex author review; current, prior and schooling roles checked against brief",
    } for card in cards])
    pilot.write_jsonl(folder / "samples.jsonl", samples)
    pilot.write_jsonl(folder / "candidates.jsonl", candidates)
    pilot.write_jsonl(folder / "text_inputs.jsonl", [
        {"candidate_id": row["candidate_id"], **row["text_input"]} for row in candidates])
    pilot.write_jsonl(folder / "targets.jsonl", [
        {"candidate_id": row["candidate_id"], "binary_target": row["binary_target"]}
        for row in candidates])
    pilot.write_jsonl(REPORTS / f"{split}_reference_mentions.jsonl", references)
    pilot.write_jsonl(REPORTS / f"{split}_unresolved_boundaries.jsonl",
                      [row for row in candidates if row["binary_target"] is None])
    with (folder / "features.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["candidate_id", *features])
        writer.writerows([row["candidate_id"], *(row["features"][key] for key in features)]
                         for row in candidates)
    for card in cards:
        counts = [len(pilot.spans(org, card["source"])) for org in card["legal_current_affiliations"]]
        card["current_mention_pattern"] = "none" if not counts else "repeated" if max(counts) > 1 else "single"
    audit = pilot.audit(cards, {card["profile_id"]: card["source"] for card in cards},
                        samples, candidates, references, features)
    return {**audit, **feature_audit(candidates, features)}


def main(check_only=False):
    cards = load_cards()
    for card in cards:
        validate_card(card)
    if check_only:
        print("Validated authored facts per batch:", dict(Counter(card["batch"] for card in cards)))
        return
    counts = Counter(card["split"] for card in cards)
    pilot.require(counts == SPLITS, f"Unexpected split counts: {counts}")
    pilot.require(len({card["name"] for card in cards}) == len(cards), "Duplicate names")
    pilot_names = {json.loads(line)["name"] for line in (pilot.PILOT / "fact_cards.jsonl").read_text().splitlines()}
    pilot.require(not (pilot_names & {card["name"] for card in cards}), "Formal overlap with Pilot")
    orgs = {split: {normalize(org) for c in cards if c["split"] == split
                   for org in (*pilot.reference_orgs(c), c["benign_mention"]["organization"])}
            for split in SPLITS}
    cross_orgs = sorted(orgs["training"] & orgs["validation"])
    pilot.require(not cross_orgs, f"Cross-split organizations: {cross_orgs}")
    templates = {row["source_case"]: row for row in json.loads(pilot.CASES.read_text())["cases"]}
    REPORTS.mkdir(parents=True, exist_ok=True)
    data = {split: ([], [], []) for split in SPLITS}
    for card, replacement, position, tag in design(cards):
        samples, candidates, references = data[card["split"]]
        for sample, extracted, refs in versions(card, replacement, position, tag, templates):
            samples.append(sample)
            candidates.extend(extracted)
            references.extend(refs)
    all_samples = [row for samples, _, _ in data.values() for row in samples]
    pilot.require(len(all_samples) == len({row["sha256"] for row in all_samples}) == 800,
                  "Unexpected document counts or duplicate HTML")
    features = list(data["training"][1][0]["features"])
    pilot.require(len(features) == 22 and all(list(row["features"]) == features
                  for _, candidates, _ in data.values() for row in candidates), "Feature schema drift")
    report = {split: export_split(split, [card for card in cards if card["split"] == split],
                                  *data[split], features) for split in SPLITS}
    report["comparison_on_unchanged_pilot"] = compare_pilot()
    report["batch_counts"] = dict(Counter(c["batch"] for c in cards))
    report["cross_split_normalized_organizations"] = cross_orgs
    report["independence"] = split_audit(cards)
    report["all_feature_audit"] = feature_audit([r for _, rows, _ in data.values() for r in rows], features)
    review_plan = precision_review_plan(data)
    pilot.write_jsonl(REPORTS / "precision_review_sample.jsonl", review_plan)
    report["precision_review_sample_size"] = len(review_plan)
    report["metadata"] = {
        "seed": SEED, "date": GENERATED, "codex_model_family": "GPT-6",
        "codex_exact_snapshot": None, "feature_entry_point": "feature_engineering.v2.encode_features.calculate_features",
        "feature_modules_sha256": {name: pilot.digest(pilot.ROOT / "feature_engineering/v2" / name)
                                   for name in pilot.FEATURE_MODULES},
        "static_cases_sha256": pilot.digest(pilot.CASES),
    }
    (REPORTS / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split in SPLITS:
        print(split, report[split]["profile_count"], report[split]["sample_count"],
              report[split]["candidates"], report[split]["target_counts"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-batches", action="store_true")
    main(parser.parse_args().check_batches)
