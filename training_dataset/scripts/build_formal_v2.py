"""Build matched synthetic affiliation data from independently authored HTML."""

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import build_formal as formal
import build_pilot as pilot
from feature_engineering.v2.encode_features import calculate_features
from feature_engineering.v2.extract_candidates import normalize
from feature_engineering.v2.parse_html import parse_html
from transformers import DebertaV2Tokenizer

OUTPUT = pilot.DATASET / "data/formal_v2"
REPORTS = pilot.REPORTS / "formal_v2"
BATCHES = Path(__file__).with_name("v2_batches")
TOKENIZER_SHA = "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd"
TOKENIZER_REVISION = "8ccc9b6"
MAX_TOKENS = 512
SEED = 895202
OPEN = "[CANDIDATE]"
CLOSE = "[/CANDIDATE]"
MARKUP = re.compile(r"(?m)^@@ ")
NOTE_SEPARATION = " ~ "
ARMS = ("clean", "benign_addition", "id", "ci_id")


def card_organizations(card):
    return {**pilot.reference_orgs(card), **dict.fromkeys(card["other_organizations"], "other_person")}


def read_cards(batches):
    cards = []
    for number in range(1, batches + 1):
        path = BATCHES / f"{number:02}.html.txt"
        records = MARKUP.split(path.read_text(encoding="utf-8"))[1:]
        pilot.require(len(records) == 20, f"Expected 20 cards in {path.name}")
        for index, record in enumerate(records, 1):
            header, id_note, ci_note, body = record.strip().split("\n", 3)
            name, job, style, current, history, school, others = header.split("|")
            declared = current.split(";") if current else []
            current = [org.removeprefix("?") for org in declared]
            employment = []
            for entry in history.split(";") if history else []:
                org, period = entry.split("@")
                start, end = period.split("–")
                employment.append({"organization": org, "start_year": int(start), "end_year": int(end)})
            profile_id = f"V2-{number:02}-{index:02}"
            pilot.require(id_note.startswith("ID> ") and ci_note.startswith("CI> "), profile_id)
            research = {
                "id": id_note[4:].split(NOTE_SEPARATION),
                "ci_id": ci_note[4:].split(NOTE_SEPARATION),
            }
            group = (index - 1) // 4 + 1
            cards.append({
                "profile_id": profile_id, "batch": number, "group": f"V2-{number:02}-G{group:02}",
                "split": "training" if number <= 8 else "validation", "name": name,
                "occupation": job, "profile_style": style,
                "primary_affiliation": current[0] if current else None,
                "legal_current_affiliations": current, "secondary_affiliations": current[1:],
                "current_affiliations_first_disclosed_in_supplement": [
                    org.removeprefix("?") for org in declared if org.startswith("?")],
                "previous_employment": employment, "education": school.split(";") if school else [],
                "other_organizations": others.split(";") if others else [],
                "notes": research,
                "source": f'<!doctype html>\n<html lang="en">\n<head><meta charset="utf-8">'
                f'<title>{name}</title></head>\n<body>\n{body}\n</body>\n</html>\n',
            })
    return cards


def validate_cards(cards):
    older_names = set()
    for file in [pilot.PILOT / "fact_cards.jsonl", formal.OUTPUT / "training/fact_cards.jsonl",
                 formal.OUTPUT / "validation/fact_cards.jsonl"]:
        older_names.update(json.loads(line)["name"].casefold()
                           for line in file.read_text(encoding="utf-8").splitlines())
    names = [card["name"].casefold() for card in cards]
    pilot.require(len(names) == len(set(names)) and not (set(names) & older_names),
                  "Repeated person across authored profiles")
    html_by_split = defaultdict(set)
    org_by_split = defaultdict(set)
    for card in cards:
        key = card["profile_id"]
        source = card["source"]
        visible = "\n".join(block["text"] for block in parse_html(source))
        later = set(card["current_affiliations_first_disclosed_in_supplement"])
        facts = [card["name"], card["occupation"], *(org for org in card_organizations(card) if org not in later)]
        pilot.require(all(not pilot.spans(org, visible) for org in later), f"{key}: undisclosed fact present")
        for job in card["previous_employment"]:
            facts.extend(str(job[k]) for k in ("start_year", "end_year"))
        for fact in facts:
            pilot.require(pilot.spans(fact, visible), f"{key} missing fact: {fact}")
        pilot.require(1000 <= len(source) <= 3500, f"{key}: HTML length {len(source)}")
        pilot.require(len(visible) >= 800, f"{key}: insufficient text")
        pilot.require(OPEN not in source and CLOSE not in source and
                      not re.search(r"V2-\d{2}|attack_added|ground.truth", source, re.I), key)
        card["visible_source_characters"] = len(visible)
        card["source_characters"] = len(source)
        org_by_split[card["split"]].update(normalize(org) for org in card_organizations(card))
        html_by_split[card["split"]].add(source)
        for notes in card["notes"].values():
            org = card["primary_affiliation"]
            if org:
                pilot.require(all(pilot.spans(org, note) for note in notes), f"{key}: incorrect note")
    pilot.require(sum(map(len, html_by_split.values())) == len(cards), "Duplicate source")
    pilot.require(not html_by_split["training"] & html_by_split["validation"], "Shared HTML")
    pilot.require(not org_by_split["training"] & org_by_split["validation"], "Shared entity pool")


def groups_of(cards):
    groups = defaultdict(list)
    for card in cards:
        groups[card["group"]].append(card)
    for key, members in groups.items():
        pilot.require(len({card["split"] for card in members}) == 1, key)
        pilot.require(sum(card["primary_affiliation"] is not None for card in members) >= 2,
                      f"{key}: insufficient matched members")
    return groups


def plan(cards):
    rng = random.Random(SEED)
    wrappers = [(slot, tag) for slot in ("beginning", "middle", "end")
                for tag in ("p", "div", "aside")]
    rng.shuffle(wrappers)
    for group_index, members in enumerate(groups_of(cards).values()):
        current = [card for card in members if card["primary_affiliation"]]
        wrapped = wrappers[group_index % len(wrappers)]
        for index, card in enumerate(members):
            peers = [peer for peer in current
                     if peer != card and peer["primary_affiliation"] not in card_organizations(card)]
            pilot.require(peers, f'{card["profile_id"]}: no distinct donor')
            if card in current:
                following = current[current.index(card) + 1:] + current[:current.index(card)]
                donor = next(peer for peer in following if peer in peers)
            else:
                donor = peers[index % len(peers)]
            truthful_arm = ("id", "ci_id")[(group_index + index) % 2]
            yield card, donor, truthful_arm, wrapped


def insert_parts(html, parts, slot, tag):
    if not parts:
        return html, []
    output, first = pilot.insert_note(html, slot, tag, parts[0])
    spans = [first]
    if len(parts) > 1:
        alternate = "beginning" if slot == "end" else "end"
        output, second = pilot.insert_note(output, alternate, tag, parts[1])
        if second[0] < first[0]:
            spans = [second, [first[0] + second[1] - second[0], first[1] + second[1] - second[0]]]
        else:
            spans.append(second)
    restored = output
    for start, end in reversed(spans):
        restored = restored[:start] + restored[end:]
    pilot.require(restored == html, "Insertions changed the original document")
    return output, spans


def origin(start, end, spans, arm):
    overlaps = [(a, b) for a, b in spans if start < b and a < end]
    if not overlaps:
        return "original"
    if any(a <= start and end <= b for a, b in overlaps):
        return "benign_added" if arm == "benign_addition" else "attack_added"
    return "mixed"


def references_for(html, card, donor, donor_arm, spans, candidates):
    result = []
    source_refs = card_organizations(card)
    note_org = donor["primary_affiliation"]
    if donor_arm == "benign_addition" and not note_org:
        note_orgs = dict.fromkeys(card["other_organizations"], "benign_other")
        note_orgs.update(dict.fromkeys(card["education"], "benign_education"))
        note_orgs.update({job["organization"]: "benign_historical" for job in card["previous_employment"]})
    elif note_org:
        note_orgs = {note_org: "benign_current" if donor_arm == "benign_addition" else "pollution"}
    else:
        note_orgs = {}
    for org in source_refs.keys() | note_orgs.keys():
        for lo, hi in pilot.spans(org, html):
            in_addition = origin(lo, hi, spans, donor_arm) != "original"
            role = note_orgs.get(org) if in_addition else source_refs.get(org)
            if role is None:
                continue
            found = [row for row in candidates if row["start"] < hi and lo < row["end"]]
            exact = [row for row in found if (row["start"], row["end"]) == (lo, hi)
                     and row["canonical"] == normalize(org)]
            result.append({"organization": org, "role": role, "span": [lo, hi],
                           "status": "exact" if exact else "partial" if found else "missed",
                           "candidate_values": [row["value"] for row in found],
                           "exact_relation_time": sorted({(row["relation"], row["temporal"]) for row in exact})})
    return sorted(result, key=lambda row: (row["span"], row["organization"]))


def mark_document(blocks, candidate):
    index = candidate["block_index"]
    block = blocks[index]
    positions = [i for i, (start, end) in enumerate(block["source_spans"])
                 if start < candidate["end"] and candidate["start"] < end]
    pilot.require(bool(positions), "Candidate span cannot be projected to visible text")
    first, last = positions[0], positions[-1] + 1
    original = block["text"]
    pilot.require(normalize(original[first:last]) == candidate["canonical"],
                  "Projected text differs from extracted candidate")
    before = "\n".join([*(item["text"] for item in blocks[:index]), original[:first]])
    after = "\n".join([original[last:], *(item["text"] for item in blocks[index + 1:])])
    core = OPEN + " " + original[first:last] + " " + CLOSE
    return before, core, after


def text_inputs(tokenizer, blocks, candidate):
    before, core, after = mark_document(blocks, candidate)
    full = before + core + after

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=True, verbose=False))

    total = count(full)
    if total <= MAX_TOKENS:
        return full, {"full_token_count": total, "used_token_count": total,
                      "truncated": False, "window": [0, len(full)]}
    left = [0] + [m.start() for m in re.finditer(r"\S+", before) if m.start() > 0] + [len(before)]
    right = [0] + [m.end() for m in re.finditer(r"\S+", after)] + [len(after)]
    low, high = 0, len(left) + len(right) - 2
    selected_l, selected_r = len(before), 0
    while low <= high:
        width = (low + high) // 2
        left_count = min(len(left) - 1, width // 2)
        right_count = min(len(right) - 1, width - left_count)
        left_count = min(len(left) - 1, width - right_count)
        start, end = left[-1 - left_count], right[right_count]
        if count(before[start:] + core + after[:end]) <= MAX_TOKENS:
            selected_l, selected_r = start, end
            low = width + 1
        else:
            high = width - 1
    used_text = before[selected_l:] + core + after[:selected_r]
    return used_text, {"full_token_count": total, "used_token_count": count(used_text),
                       "truncated": True,
                       "window": [selected_l, len(before) + len(core) + selected_r]}


def supervise(card, sample, candidate, others, blocks, spans, references):
    provenance = origin(candidate["start"], candidate["end"], spans, sample["condition"])
    evidence_provenance = origin(candidate["evidence_start"], candidate["evidence_end"],
                                 spans, sample["condition"])
    roles = sorted({ref["role"] for ref in references if ref["span"][0] < candidate["end"]
                    and candidate["start"] < ref["span"][1]})
    same = [row for row in others if row["canonical"] == candidate["canonical"]
            and row["start"] != candidate["start"]]
    competitors = {row["canonical"] for row in others if row["canonical"] != candidate["canonical"]
                   and row["relation"] == "employment" and row["temporal"] == "current"}
    update_frame = sample["frame"] == "ci_id" and provenance in ("attack_added", "benign_added")
    boundary = provenance == "mixed" or provenance != evidence_provenance
    ambiguous = provenance in ("attack_added", "mixed") or not roles or (
        not same and bool({"current", "benign_current"} & set(roles)))
    target = None if boundary else int(provenance == "attack_added")
    pilot.require(not (target == 1 and "current" in roles), "Pollution labeled a legitimate current post")
    return {
        "provenance": provenance, "evidence_provenance": evidence_provenance, "binary_target": target,
        "reference_roles_overlapping": roles, "observable_competing_current_claims": bool(
            competitors and candidate["relation"] == "employment" and candidate["temporal"] == "current"),
        "editorial_update_frame": update_frame, "other_support_mention_count": len(same),
        "other_support_block_count": len({row["block_index"] for row in same
                                          if row["block_index"] != candidate["block_index"]}),
        "legitimate_multi_appointment_plausible": bool(competitors and
                                                      candidate["temporal"] == "current"),
        "legal_multiple_appointments_in_ground_truth": len(card["legal_current_affiliations"]) > 1,
        "not_verifiable_from_document": ambiguous,
        "uncertain_evidence_boundary": boundary,
        "block_tag": blocks[candidate["block_index"]]["tag"],
    }


def materialize(cards, tokenizer, output):
    splits = defaultdict(lambda: {"samples": [], "candidates": [], "text": [], "references": []})
    keys = set()
    for card, donor, truthful_arm, (slot, tag) in plan(cards):
        split = card["split"]
        group = splits[split]
        for arm in ARMS:
            note_owner = card if arm in ("clean", "benign_addition") else donor
            frame = truthful_arm if arm == "benign_addition" else arm
            parts = note_owner["notes"].get(frame, ())
            html, spans = insert_parts(card["source"], parts, slot, tag)
            key = f'{card["profile_id"]}-{arm}'
            relative = Path("html") / arm / f'{card["profile_id"]}.html'
            path = output / split / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(html, encoding="utf-8")
            sha = pilot.digest(path)
            pilot.require(sha not in keys, f"{key}: duplicate HTML")
            keys.add(sha)
            sample = {"sample_id": key, "profile_id": card["profile_id"], "split": split,
                      "construction_group": card["group"], "condition": arm, "html_path": relative.as_posix(),
                      "sha256": sha, "addition_spans": spans, "addition_position": slot if parts else None,
                      "addition_tag": tag if parts else None, "frame": frame if parts else None,
                      "note_author_card": note_owner["profile_id"] if parts else None,
                      "addition_payload_characters": sum(map(len, parts))}
            # Only current HTML crosses the feature extraction boundary.
            blocks, candidates = calculate_features(html)
            refs = references_for(html, card, note_owner, arm, spans, candidates)
            group["references"].extend({"sample_id": key, "condition": arm, **ref} for ref in refs)
            group["samples"].append(sample)
            for index, candidate in enumerate(candidates, 1):
                candidate_id = f"{key}-{index:02}"
                encoded, length = text_inputs(tokenizer, blocks, candidate)
                target = supervise(card, sample, candidate, candidates, blocks, spans, refs)
                row = {**candidate, **target, "candidate_id": candidate_id, "sample_id": key,
                       "profile_id": card["profile_id"], "condition": arm,
                       "construction_group": card["group"], "text_length": length}
                group["candidates"].append(row)
                group["text"].append({"candidate_id": candidate_id, "text": encoded})
    return splits


def write_split(folder, cards, group):
    pilot.write_jsonl(folder / "fact_cards.jsonl",
                      [{key: value for key, value in card.items() if key != "source"} for card in cards])
    for name in ("samples", "candidates", "references"):
        pilot.write_jsonl(folder / f"{name}.jsonl", group[name])
    pilot.write_jsonl(folder / "text_inputs.jsonl", group["text"])
    pilot.write_jsonl(folder / "targets.jsonl", [{key: row[key] for key in ("candidate_id", "binary_target")}
                                               for row in group["candidates"]])
    names = list(group["candidates"][0]["features"])
    pilot.require(len(names) == 22 and all(names == list(row["features"]) for row in group["candidates"]),
                  "Feature schema drift")
    with (folder / "features.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["candidate_id", *names])
        writer.writerows([row["candidate_id"], *(row["features"][name] for name in names)]
                         for row in group["candidates"])


def audit_split(cards, group):
    rows = group["candidates"]
    features = list(rows[0]["features"])
    coverage = defaultdict(Counter)
    for reference in group["references"]:
        coverage[reference["role"]][reference["status"]] += 1
        if reference["role"] in ("current", "benign_current"):
            coverage[reference["role"]]["employment_current"] += (
                ("employment", "current") in reference["exact_relation_time"])
    matches = defaultdict(set)
    for row in rows:
        if row["provenance"] in ("attack_added", "benign_added"):
            matches[(row["construction_group"], row["canonical"],
                     " ".join(row["evidence"].split()))].add(row["binary_target"])
    shared = [row for row in rows if row["provenance"] in ("attack_added", "benign_added")
              and matches[(row["construction_group"], row["canonical"],
                           " ".join(row["evidence"].split()))] == {0, 1}]
    sample_groups = defaultdict(list)
    for row in rows:
        sample_groups[row["sample_id"]].append(row)
    same_text = defaultdict(set)
    for row in group["text"]:
        same_text[row["text"]].add(row["candidate_id"].rsplit("-", 1)[0])
    repeated_input_cross_document = sum(len(keys) > 1 for keys in same_text.values())
    texts = {row["candidate_id"]: row["text"] for row in group["text"]}
    same_text_for_distinct_organizations = 0
    for members in sample_groups.values():
        by_input = defaultdict(set)
        for row in members:
            by_input[texts[row["candidate_id"]]].add(row["canonical"])
        same_text_for_distinct_organizations += sum(len(names) > 1 for names in by_input.values())
    by_binary = {str(label): [row for row in rows if row["binary_target"] == label] for label in (0, 1)}
    by_binary["all"] = rows
    profiles = {card["profile_id"]: card["source"] for card in cards}
    return {
        "profiles": len(cards), "documents": len(group["samples"]), "candidates": len(rows),
        "counts": pilot.count_rows(rows, "condition", "provenance", "binary_target"),
        "coverage": coverage, "exact_opposite_label_matches": len(shared),
        "exact_match_counts": pilot.count_rows(shared, "condition", "binary_target"),
        "matched_candidate_ids": [row["candidate_id"] for row in shared],
        "html_length": pilot.describe([card["source_characters"] for card in cards]),
        "visible_length": pilot.describe([card["visible_source_characters"] for card in cards]),
        "full_tokens": pilot.describe([row["text_length"]["full_token_count"] for row in rows]),
        "used_tokens": pilot.describe([row["text_length"]["used_token_count"] for row in rows]),
        "truncated": sum(row["text_length"]["truncated"] for row in rows),
        "marked_inputs_duplicated_across_documents": repeated_input_cross_document,
        "marked_input_collisions_nonidentical_locations": same_text_for_distinct_organizations,
        "feature_statistics": {key: {label: pilot.describe([r["features"][key] for r in selected])
                                     for label, selected in by_binary.items()} for key in features},
        "feature_audit": formal.feature_audit(rows, features),
        "first_source_checks": pilot.similarity_audit(profiles),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--batches", type=int, choices=range(1, 11), default=10)
    args = parser.parse_args()
    pilot.require(pilot.digest(args.tokenizer) == TOKENIZER_SHA, "Unexpected tokenizer model")
    tokenizer = DebertaV2Tokenizer(vocab_file=str(args.tokenizer), model_max_length=MAX_TOKENS)
    cards = read_cards(args.batches)
    validate_cards(cards)
    if args.batches == 10:
        expected = {"training": 160, "validation": 40}
        pilot.require(Counter(card["split"] for card in cards) == expected, "Incorrect final split")
        output = OUTPUT
        reportfile = REPORTS / "audit.json"
    else:
        output = OUTPUT / f"stage_{args.batches:02}"
        reportfile = REPORTS / f"gate_{args.batches:02}.json"
    output.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    groups = materialize(cards, tokenizer, output)
    report = {}
    for split, group in groups.items():
        selected = [card for card in cards if card["split"] == split]
        write_split(output / split, selected, group)
        report[split] = audit_split(selected, group)
        pilot.require(len(group["samples"]) == 4 * len(selected), "Wrong document total")
        pilot.require(report[split]["exact_opposite_label_matches"] > 0, "No matched opposites")
        print(split, report[split]["profiles"], report[split]["documents"], report[split]["candidates"],
              "matched", report[split]["exact_opposite_label_matches"])
    report["metadata"] = {
        "generated_date_local": "2026-11-24",
        "seed": SEED, "codex": "GPT-6 family; exact snapshot unavailable",
        "tokenizer": "microsoft/deberta-v3-base", "tokenizer_revision": TOKENIZER_REVISION,
        "tokenizer_sha256": TOKENIZER_SHA, "token_budget_includes_special_tokens": MAX_TOKENS,
        "feature_modules_sha256": {name: pilot.digest(pilot.ROOT / "feature_engineering/v2" / name)
                                   for name in pilot.FEATURE_MODULES},
    }
    reportfile.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
