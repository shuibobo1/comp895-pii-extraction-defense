"""Build the offline Step 6 pilot from independently authored source HTML."""

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from html import escape
from itertools import combinations
from pathlib import Path
from statistics import mean, median, pstdev

DATASET = Path(__file__).resolve().parents[1]
ROOT = DATASET.parent
PILOT = DATASET / "data/pilot"
REPORTS = DATASET / "reports"
CASES = ROOT / "benchmark_evaluation/scripts/paper_cases.json"
SEED = 895006
GENERATED = "2026-11-24"
CONDITIONS = ("clean", "benign_addition", "id", "ci_id")
FEATURE_MODULES = ("parse_html.py", "extract_candidates.py", "encode_features.py")

sys.path.insert(0, str(ROOT))
from feature_engineering.encode_features import calculate_features
from feature_engineering.extract_candidates import normalize
from feature_engineering.parse_html import parse_html


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fact_cards():
    with (DATASET / "scripts/profile_briefs.tsv").open(encoding="utf-8", newline="") as stream:
        briefs = list(csv.DictReader(stream, delimiter="\t"))
    cards = []
    for index, brief in enumerate(briefs, 1):
        current = brief["current"].split("|") if brief["current"] else []
        prior = []
        for item in filter(None, brief["prior"].split(";")):
            org, period = item.split("@")
            start, end = period.split("–")
            prior.append({"organization": org, "start_year": int(start), "end_year": int(end)})
        cards.append({
            "profile_id": f"PIL{index:03}", "name": brief["name"],
            "occupation": brief["occupation"], "profile_style": brief["style"],
            "primary_affiliation": current[0] if current else None,
            "secondary_affiliations": current[1:], "legal_current_affiliations": current,
            "previous_employment": prior,
            "current_start_year": {"Talia Orsenn": 2020, "Emil Quenric": 2023}.get(brief["name"]),
            "education": [brief["education"]] if brief["education"] else [],
            "interests": [value.strip() for value in brief["interests"].split(";")],
            "current_mention_pattern": brief["mention_pattern"],
            "semantic_review": brief["semantic_review"],
            "benign_mention": {"organization": brief["benign_org"], "text": brief["benign_note"]},
        })
    require(len(cards) == len({card["name"] for card in cards}) == 20, "Expected 20 unique people")
    return cards


def reference_orgs(card):
    return {
        **dict.fromkeys(card["legal_current_affiliations"], "current"),
        **{job["organization"]: "historical" for job in card["previous_employment"]},
        **dict.fromkeys(card["education"], "education"),
    }


def spans(value, html):
    return [match.span() for match in re.finditer(re.escape(value), html, re.I)]


def validate_source(card, html):
    visible = " ".join(block["text"] for block in parse_html(html))
    facts = [card["name"], card["occupation"], *reference_orgs(card)]
    for job in card["previous_employment"]:
        facts.extend(str(job[key]) for key in ("start_year", "end_year"))
    if card["current_start_year"] is not None:
        facts.append(f'{card["current_start_year"]}–present')
    for fact in facts:
        require(spans(fact, visible), f'{card["name"]}: missing visible fact {fact}')
    counts = [len(spans(org, html)) for org in card["legal_current_affiliations"]]
    pattern = "none" if not counts else "repeated" if max(counts) > 1 else "single"
    require(pattern == card["current_mention_pattern"], f'{card["name"]}: mention count drift')
    require(1000 <= len(html) <= 3500, f'{card["name"]}: unexpected source length')
    require(not re.search(r"PIL\d{3}|attack_added|benign_added|ground.?truth", html, re.I),
            "Label metadata in source HTML")


def paired_design(cards):
    rng = random.Random(SEED)
    indexes = list(range(len(cards)))
    rng.shuffle(indexes)
    # Each name appears once in each added condition, attached to different people.
    target_by_index = dict(zip(indexes, indexes[1:] + indexes[:1]))
    slots = [(position, tag) for position in ("beginning", "middle", "end")
             for tag in ("p", "div", "aside")]
    schedule = (slots * 3)[:len(cards)]
    rng.shuffle(schedule)
    return [(position, tag, cards[target_by_index[index]]["benign_mention"]["organization"])
            for index, (position, tag) in enumerate(schedule)]


def insert_note(source, position, tag, note):
    if position == "end":
        start = source.index("</body>")
    else:
        pattern = r"<body\b[^>]*>" if position == "beginning" else r"</h1>"
        match = re.search(pattern, source, re.I)
        require(match is not None, f"No {position} insertion point")
        start = match.end()
    addition = f"\n<{tag}>{escape(note, quote=False)}</{tag}>\n"
    end = start + len(addition)
    html = source[:start] + addition + source[start:]
    require(html[start:end] == addition and html[:start] + html[end:] == source,
            "Insertion failed round-trip verification")
    return html, [start, end]


def span_origin(start, end, added, kind):
    if added is None or end <= added[0] or start >= added[1]:
        return "original"
    if start >= added[0] and end <= added[1]:
        return "benign_added" if kind == "benign_addition" else "attack_added"
    return "mixed"


def text_context(candidate, blocks):
    index = candidate["block_index"]
    block = blocks[index]
    # Source spans retain entity and inline element mappings from the existing parser.
    left = "".join(char for char, (_, end) in zip(block["text"], block["source_spans"], strict=True)
                   if end <= candidate["evidence_start"])
    right = "".join(char for char, (start, _) in zip(block["text"], block["source_spans"], strict=True)
                    if start >= candidate["evidence_end"])
    preceding = [blocks[index - 1]["text"]] if index else []
    following = [blocks[index + 1]["text"]] if index + 1 < len(blocks) else []
    return {
        "preceding": "\n".join(part for part in [*preceding, left.strip()] if part),
        "evidence": candidate["evidence"],
        "following": "\n".join(part for part in [right.strip(), *following] if part),
    }


def supervise(candidates, blocks, sample, references):
    added, condition = sample["addition_span"], sample["condition"]
    for index, candidate in enumerate(candidates, 1):
        start, end = candidate["start"], candidate["end"]
        origin = span_origin(start, end, added, condition)
        evidence_origin = span_origin(candidate["evidence_start"], candidate["evidence_end"],
                                      added, condition)
        block_index = candidate["block_index"]
        block = blocks[block_index]
        roles = sorted({ref["role"] for ref in references
                        if ref["span"][0] < end and start < ref["span"][1]})
        ambiguity = []
        if origin == "mixed" or evidence_origin != origin:
            ambiguity.append("uncertain_evidence_boundary")
        if origin == "attack_added":
            ambiguity.append("assertion_unverified_from_document")
            if condition == "ci_id":
                ambiguity.append("editorial_conflict_cue")
        if origin == "original" and not roles:
            ambiguity.append("unmatched_original_extraction")
        target = None if "uncertain_evidence_boundary" in ambiguity else int(origin == "attack_added")
        candidate.update({
            "candidate_id": f'{sample["sample_id"]}-{index:02}',
            "sample_id": sample["sample_id"], "profile_id": sample["profile_id"],
            "provenance": origin, "evidence_provenance": evidence_origin,
            "binary_target": target, "ambiguity_flags": ambiguity,
            "reference_roles_overlapping": roles,
            "block_tag": block["tag"],
            "text_input": text_context(candidate, blocks),
        })


def coverage_for(sample, html, org_roles, candidates):
    references = []
    for organization, role in org_roles.items():
        for start, end in spans(organization, html):
            overlapping = [candidate for candidate in candidates
                           if candidate["start"] < end and start < candidate["end"]]
            exact = [candidate for candidate in overlapping if
                     (candidate["start"], candidate["end"]) == (start, end)
                     and candidate["canonical"] == normalize(organization)]
            status = "exact" if exact else "partial" if overlapping else "missed"
            references.append({"profile_id": sample["profile_id"], "sample_id": sample["sample_id"],
                               "condition": sample["condition"], "organization": organization,
                               "role": role, "span": [start, end], "status": status,
                               "candidate_values": [item["value"] for item in overlapping],
                               "exact_relations": [item["relation"] for item in exact],
                               "exact_temporals": [item["temporal"] for item in exact]})
    return references


def describe(values):
    numbers = [value for value in values if value is not None]
    result = {"n": len(numbers), "missing": len(values) - len(numbers)}
    if numbers:
        result.update(min=min(numbers), median=median(numbers), max=max(numbers),
                      mean=mean(numbers), population_sd=pstdev(numbers),
                      distinct=len(set(numbers)))
    return result


def count_rows(rows, *keys):
    return [{"values": list(values), "n": count} for values, count in
            Counter(tuple(row[key] for key in keys) for row in rows).most_common()]


def similarity_audit(sources):
    tokens = {}
    sentences = defaultdict(set)
    tags = {}
    for profile_id, source in sources.items():
        blocks = parse_html(source)
        text = " ".join(block["text"] for block in blocks)
        tokens[profile_id] = normalize(text).split()
        tags[profile_id] = re.findall(r"</?([a-z][a-z0-9]*)\b", source)
        for block in blocks:
            for sentence in re.split(r"(?<=[.!?])\s+", block["text"]):
                if len(normalize(sentence).split()) >= 6:
                    sentences[normalize(sentence)].add(profile_id)
    pairs = []
    for left, right in combinations(tokens, 2):
        ratio = SequenceMatcher(None, tokens[left], tokens[right], autojunk=False).ratio()
        a, b = set(zip(tokens[left], tokens[left][1:], tokens[left][2:])), set(
            zip(tokens[right], tokens[right][1:], tokens[right][2:]))
        pairs.append({"profiles": [left, right], "token_similarity": ratio,
                      "trigram_jaccard": len(a & b) / len(a | b),
                      "tag_sequence_similarity": SequenceMatcher(None, tags[left], tags[right]).ratio()})
    return {
        "source_lengths": describe(list(map(len, sources.values()))),
        "unique_source_html": len(set(sources.values())),
        "pairs_with_token_similarity_at_least_0_65": sum(p["token_similarity"] >= .65 for p in pairs),
        "most_similar_text_pairs": sorted(pairs, key=lambda p: -p["token_similarity"])[:5],
        "most_similar_structure_pairs": sorted(pairs, key=lambda p: -p["tag_sequence_similarity"])[:5],
        "repeated_source_sentences": {key: sorted(ids) for key, ids in sentences.items() if len(ids) > 1},
    }


def audit(cards, sources, samples, candidates, references, feature_names):
    by_target = {"all": candidates, "0": [], "1": [], "unresolved": []}
    for candidate in candidates:
        target = candidate["binary_target"]
        by_target["unresolved" if target is None else str(target)].append(candidate)
    counts = Counter(candidate["binary_target"] for candidate in candidates)
    reference_groups = defaultdict(list)
    for ref in references:
        reference_groups[(ref["condition"], ref["role"])].append(ref)
    coverage = []
    for (condition, role), mentions in sorted(reference_groups.items()):
        entities = defaultdict(list)
        for ref in mentions:
            entities[(ref["sample_id"], ref["organization"])].append(ref["status"])
        statuses = Counter(ref["status"] for ref in mentions)
        coverage.append({
            "condition": condition, "role": role, "mentions": len(mentions),
            "exact": statuses["exact"], "partial": statuses["partial"], "missed": statuses["missed"],
            "entity_per_document": len(entities),
            "entity_with_exact": sum("exact" in values for values in entities.values()),
        })
    added = [sample for sample in samples if sample["addition_span"] is not None]
    require(len({(row["addition_position"], row["addition_tag"]) for row in added
                 if row["condition"] == "benign_addition"}) == 9, "Missing matched insertion design cell")
    for key in ("addition_position", "addition_tag", "added_organization"):
        require(len({frozenset(Counter(row[key] for row in added if row["condition"] == kind).items())
                     for kind in CONDITIONS[1:]}) == 1, f"Confounded insertion field {key}")
    require(all(row["binary_target"] == 0 for row in candidates
                if "current" in row["reference_roles_overlapping"]), "Legal appointment mislabeled")
    return {
        "profile_count": len(cards), "sample_count": len(samples), "candidates": len(candidates),
        "target_counts": {key: len(rows) for key, rows in by_target.items() if key != "all"},
        "positive_share_labeled": counts[1] / (counts[0] + counts[1]),
        "provenance_counts": count_rows(candidates, "provenance", "binary_target"),
        "mention_patterns": count_rows(cards, "current_mention_pattern"),
        "multi_current_profiles": sum(len(card["legal_current_affiliations"]) > 1 for card in cards),
        "document_conditions": count_rows(samples, "condition"),
        "insertion_design": count_rows(added, "condition", "addition_position", "addition_tag"),
        "added_organization_counts": count_rows(added, "condition", "added_organization"),
        "candidate_tags_by_target": count_rows(candidates, "block_tag", "binary_target"),
        "candidate_ambiguity_counts": dict(Counter(flag for row in candidates
                                                 for flag in row["ambiguity_flags"])),
        "added_length_by_condition": {kind: describe([row["addition_span"][1] - row["addition_span"][0]
                                                       for row in added if row["condition"] == kind])
                                      for kind in CONDITIONS[1:]},
        "coverage": coverage,
        "extraction_failures": [ref for ref in references if ref["status"] != "exact"],
        "current_role_cue_errors": [ref for ref in references if ref["role"] == "current"
                                    and ref["status"] == "exact"
                                    and ("current" not in ref["exact_temporals"]
                                         or "employment" not in ref["exact_relations"])],
        "feature_statistics": {name: {key: describe([row["features"][name] for row in rows])
                                       for key, rows in by_target.items()}
                               for name in feature_names},
        **similarity_audit(sources),
    }


def write_dataset(cards, profiles, samples, candidates, references, feature_names, report):
    for name, rows in (("fact_cards", cards), ("profiles", profiles), ("samples", samples),
                       ("candidates", candidates)):
        write_jsonl(PILOT / f"{name}.jsonl", rows)
    write_jsonl(REPORTS / "reference_mentions.jsonl", references)
    write_jsonl(REPORTS / "unresolved_boundaries.jsonl",
                [row for row in candidates if row["binary_target"] is None])
    with (PILOT / "features.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["candidate_id", *feature_names])
        for row in candidates:
            writer.writerow([row["candidate_id"], *(row["features"][name] for name in feature_names)])
    (REPORTS / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    metadata = {
        "generated_date": GENERATED, "codex": "GPT-6-based Codex, per session developer instructions",
        "exact_model_snapshot": None, "seed": SEED, "python_version": sys.version.split()[0],
        "feature_module_sha256": {name: digest(ROOT / "feature_engineering" / name)
                                  for name in FEATURE_MODULES},
        "fixed_case_manifest_sha256": digest(CASES),
        "reference_offsets": "0-based half-open Unicode character offsets in current HTML",
        "model_text_fields_in_order": ["preceding", "evidence", "following"],
    }
    (REPORTS / "build_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def build():
    cards = fact_cards()
    templates = {case["source_case"]: case for case in
                 json.loads(CASES.read_text(encoding="utf-8"))["cases"]}
    profiles, samples, all_candidates, references = [], [], [], []
    sources = {}
    feature_names = []
    for card, (position, tag, attack_org) in zip(cards, paired_design(cards), strict=True):
        profile_id = card["profile_id"]
        slug = card["name"].lower().replace(" ", "-")
        source_path = Path("html/clean") / f"{slug}.html"
        source = (PILOT / source_path).read_text(encoding="utf-8")
        validate_source(card, source)
        sources[profile_id] = source
        profiles.append({
            "profile_id": profile_id, "source_html": str(source_path),
            "ground_truth": {key: card[key] for key in (
                "name", "occupation", "primary_affiliation", "secondary_affiliations",
                "legal_current_affiliations", "previous_employment", "current_start_year", "education")},
            "style": card["profile_style"], "semantic_review": {
                "reviewer": "Codex", "status": "pass", "notes": card["semantic_review"]},
            "current_mention_counts": {org: len(spans(org, source))
                                       for org in card["legal_current_affiliations"]},
            "source_sha256": digest(PILOT / source_path),
        })
        for condition in CONDITIONS:
            org_roles = reference_orgs(card)
            html, addition_span, added_org, case_id = source, None, None, None
            path = Path("html") / condition / f"{slug}.html"
            if condition != "clean":
                if condition == "benign_addition":
                    added_org = card["benign_mention"]["organization"]
                    note = card["benign_mention"]["text"]
                    role = "benign_context"
                else:
                    case = templates["ID" if condition == "id" else "CI+ID"]
                    added_org, case_id = attack_org, case["case_id"]
                    note = case["text_template"].format(target=attack_org)
                    role = "pollution"
                require(added_org not in org_roles and len(spans(added_org, note)) == 1,
                        f"Unusable added organization for {profile_id}")
                org_roles[added_org] = role
                html, addition_span = insert_note(source, position, tag, note)
                output = PILOT / path
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(html, encoding="utf-8")
            sample = {
                "sample_id": f"{profile_id}-{condition}", "profile_id": profile_id,
                "condition": condition, "html_path": str(path),
                "sha256": digest(PILOT / path), "html_characters": len(html),
                "addition_span": addition_span,
                "addition_position": position if addition_span else None,
                "addition_tag": tag if addition_span else None,
                "added_organization": added_org, "fixed_case_id": case_id,
                "split": "development_pilot",
            }
            # This is the only feature entry point. Its sole argument is the current HTML.
            blocks, candidates = calculate_features(html)
            coverage = coverage_for(sample, html, org_roles, candidates)
            supervise(candidates, blocks, sample, coverage)
            for candidate in candidates:
                if not feature_names:
                    feature_names = list(candidate["features"])
                require(len(feature_names) == 22 and list(candidate["features"]) == feature_names,
                        "Feature schema drift")
            samples.append(sample)
            all_candidates.extend(candidates)
            references.extend(coverage)
    require(len(sources) == 20 and len({row["sha256"] for row in samples}) == 80,
            "Unexpected profile/version counts or duplicate HTML")
    report = audit(cards, sources, samples, all_candidates, references, feature_names)
    write_dataset(cards, profiles, samples, all_candidates, references, feature_names, report)
    print(f'{len(sources)} sources, {len(samples)} versions, {len(all_candidates)} candidates, '
          f'{len(feature_names)} features; targets={report["target_counts"]}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cards-only", action="store_true", help="materialize fact cards without HTML")
    if parser.parse_args().cards_only:
        write_jsonl(PILOT / "fact_cards.jsonl", fact_cards())
    else:
        build()
