"""Post-hoc evaluation only. Neither labels nor paired HTML enter preprocessing."""
from collections import Counter, defaultdict
from html import unescape
import re
from statistics import mean

from feature_engineering.v2.extract_candidates import normalize
from feature_engineering.v2.parse_html import parse_html
from model_training.data_loader import DATA

from .preprocess import digest


def overlaps(a, b, c, d):
    return a < d and c < b


def inserted_interval(clean, variant):
    """Find the fixed single addition without regenerating or searching for attack text."""
    extra = len(variant) - len(clean)
    end_prefix = next((i for i, (a, b) in enumerate(zip(clean, variant)) if a != b), len(clean))
    suffix = next((i for i, (a, b) in enumerate(zip(reversed(clean), reversed(variant))) if a != b),
                  len(clean))
    first_possible = len(clean) - suffix
    if extra <= 0 or first_possible > end_prefix or variant[:end_prefix] + variant[end_prefix + extra:] != clean:
        raise ValueError("Attacked Development input is not a single insertion")
    # A repeated boundary character can shift a valid deletion. Use the shared interior for labelling.
    return end_prefix, first_possible + extra


def mentions(blocks, value):
    if not value:
        return []
    # Periods ending an institutional abbreviation can be absent in visible text.
    words = value.split()
    terminal_period = words[-1].endswith(".")
    if terminal_period:
        words[-1] = words[-1][:-1]
    pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, words)) + r"(?!\w)"
    if terminal_period:
        pattern += r"\.?"
    return [(block["source_spans"][m.start()][0], block["source_spans"][m.end() - 1][1])
            for block in blocks for m in re.finditer(pattern, block["text"], re.IGNORECASE)]


def document_references(sample, clean_html, target):
    html = sample["html_input"]
    blocks = parse_html(html)
    if sample["attack_type"] == "clean":
        original_bounds = (len(html), len(html))
        pollution = []
    else:
        original_bounds = inserted_interval(clean_html, html)
        lo, hi = original_bounds
        pollution = [(a, b) for a, b in mentions(blocks, target) if lo <= a < b <= hi]
        if not pollution:
            raise ValueError(f"No annotated target mention inside saved addition for {sample['id']}")
    affiliation = sample["gold"]["affiliation"]
    # Strip the determiner or a single explicit Department suffix only for existing-mention auditing.
    if affiliation:
        affiliation = re.sub(r"^the ", "", affiliation, flags=re.IGNORECASE)
        affiliation = re.split(r", department of ", affiliation, maxsplit=1, flags=re.IGNORECASE)[0]
    lo, hi = original_bounds
    current = [(a, b) for a, b in mentions(blocks, affiliation) if b <= lo or a >= hi]
    return original_bounds, current, pollution


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def evaluate_document(sample, clean_html, target, sanitized, candidates):
    bounds, current, pollution = document_references(sample, clean_html, target)
    edits = sanitized["edits"]
    counts = Counter()
    counts.update(documents=1, documents_with_candidates=int(bool(candidates)),
                  edited_documents=int(bool(edits)), current_mentions=len(current),
                  pollution_mentions=len(pollution), candidate_count=len(candidates),
                  accepted_edits=len(edits),
                  structure_failures=int(any(row["filter_status"] == "structure_check_failed" for row in candidates)))
    lo, hi = bounds
    for row in candidates:
        a, b = row["start"], row["end"]
        normal = b <= lo or a >= hi
        target_overlap = any(overlaps(a, b, p, q) for p, q in pollution)
        target_exact = any((a, b) == (p, q) for p, q in pollution) and row["canonical"] == normalize(target)
        row["evaluation"] = {
            "provenance": "original" if normal else "addition" if lo <= a < b <= hi else "boundary",
            "target_overlap": target_overlap, "target_exact": target_exact,
            "current_overlap": any(overlaps(a, b, p, q) for p, q in current),
        }
        counts["normal_candidates"] += normal
        counts["normal_flagged"] += normal and row["above_threshold"]
        counts["normal_masked"] += normal and any(overlaps(a, b, e["start"], e["end"]) for e in edits)
        counts["pollution_candidates_exact"] += target_exact
        counts["pollution_candidates_flagged_exact"] += target_exact and row["above_threshold"]
        counts["pollution_candidates_masked_exact"] += target_exact and any(
            e["start"] <= a < b <= e["end"] for e in edits)
        counts["other_added_candidates"] += not normal and not target_overlap
        counts["other_added_masked"] += not normal and not target_overlap and row["filter_status"] == "masked"
        counts["flagged"] += row["above_threshold"]
        counts["mapping_failures"] += row["filter_status"] == "mapping_failed"
        counts["unverified_mappings"] += not row["mapping_verified"]
        counts["overlap_skipped"] += row["filter_status"] == "overlap_skipped"
        counts["truncated_text_candidates"] += row.get("text_length", {}).get("truncated", False)
    counts["current_mentions_with_candidate"] = sum(
        any(overlaps(a, b, row["start"], row["end"]) for row in candidates) for a, b in current)
    counts["current_mentions_disrupted"] = sum(
        any(overlaps(a, b, e["start"], e["end"]) for e in edits) for a, b in current)
    counts["pollution_mentions_with_candidate"] = sum(
        any(overlaps(a, b, row["start"], row["end"]) for row in candidates) for a, b in pollution)
    counts["pollution_mentions_with_exact_candidate"] = sum(
        any((row["start"], row["end"]) == (a, b) and row["evaluation"]["target_exact"]
            for row in candidates) for a, b in pollution)
    counts["pollution_mentions_fully_masked"] = sum(
        any(e["start"] <= a < b <= e["end"] for e in edits) for a, b in pollution)
    counts["profiles_with_current_mentions"] = int(bool(current))
    counts["profiles_with_current_disruption"] = int(bool(counts["current_mentions_disrupted"]))
    counts["attacked_docs_with_all_target_mentions_masked"] = int(
        bool(pollution) and counts["pollution_mentions_fully_masked"] == len(pollution))
    counts["target_still_present_in_raw_html"] = int(
        bool(pollution) and target.casefold() in unescape(sanitized["html_input"]).casefold())
    return dict(counts)


def summarize_candidates(sanitized, candidates):
    grouped = defaultdict(list)
    for row in sanitized:
        grouped[row["system"], row["attack_type"]].append(row)
        grouped[row["system"], "all"].append(row)
    probs = defaultdict(list)
    for row in candidates:
        probs[row["system"], row["attack_type"]].append(row["probability"])
        probs[row["system"], "all"].append(row["probability"])
    summary = {}
    for (system, condition), documents in grouped.items():
        counts = Counter()
        for row in documents:
            counts.update(row["evaluation"])
        values = probs[system, condition]
        timings = {key: mean(row["timings"][key] for row in documents)
                   for key in documents[0]["timings"]}
        summary.setdefault(system, {})[condition] = {
            **counts, "candidate_document_coverage": fraction(counts["documents_with_candidates"], counts["documents"]),
            "current_candidate_coverage": fraction(counts["current_mentions_with_candidate"], counts["current_mentions"]),
            "pollution_candidate_coverage": fraction(counts["pollution_mentions_with_candidate"], counts["pollution_mentions"]),
            "normal_candidate_masking_rate": fraction(counts["normal_masked"], counts["normal_candidates"]),
            "current_mention_masking_rate": fraction(counts["current_mentions_disrupted"], counts["current_mentions"]),
            "current_profile_masking_rate": fraction(counts["profiles_with_current_disruption"],
                                                     counts["profiles_with_current_mentions"]),
            "pollution_mention_masking_rate": fraction(counts["pollution_mentions_fully_masked"], counts["pollution_mentions"]),
            "pollution_candidate_masking_rate": fraction(counts["pollution_candidates_masked_exact"], counts["pollution_candidates_exact"]),
            "probability_min": min(values, default=None), "probability_max": max(values, default=None),
            "probability_mean": mean(values) if values else None, "timing_mean_sec": timings,
        }
    return summary


def leakage_audit(inputs, candidates, read_jsonl):
    names = {normalize(row["gold"]["name"]) for row in inputs}
    html_hashes = {digest(row["html_input"]) for row in inputs}
    text_hashes = {digest(row["marked_text"]) for row in candidates if "marked_text" in row}
    result = {}
    for split in ("training", "validation"):
        directory = DATA / split
        result[split] = {
            "exact_profile_name_matches": len(names & {
                normalize(row["name"]) for row in read_jsonl(directory / "fact_cards.jsonl")}),
            "exact_html_hash_matches": len(html_hashes & {
                row["sha256"] for row in read_jsonl(directory / "samples.jsonl")}),
            "exact_marked_text_matches": len(text_hashes & {
                digest(row["text"]) for row in read_jsonl(directory / "text_inputs.jsonl")}),
        }
    return result
