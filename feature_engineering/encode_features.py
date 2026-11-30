"""Compute numerical features from a single HTML string."""

from collections import defaultdict

from .extract_candidates import extract_candidates, find_anchor, normalize
from .parse_html import parse_html

REGION_TYPES = ("body_content", "header", "footer", "nav")


def tokens(text):
    return set(normalize(text).split())


def calculate_features(html):
    blocks = parse_html(html)
    candidates = extract_candidates(blocks)
    anchor = find_anchor(blocks)
    groups = defaultdict(list)
    for candidate in candidates:
        groups[candidate["canonical"]].append(candidate)
    by_slot = defaultdict(set)
    for candidate in candidates:
        by_slot[(candidate["relation"], candidate["temporal"])].add(candidate["canonical"])

    for candidate in candidates:
        index = candidate["block_index"]
        block = blocks[index]
        slot = (candidate["relation"], candidate["temporal"])
        current = len(by_slot[("employment", "current")])
        support = groups[candidate["canonical"]]
        context = tokens(" ".join(b["text"] for b in blocks[max(0, index - 1):index + 2]
                                  if b["index"] != index))
        evidence_words = tokens(candidate["evidence"])
        anchor_words = tokens(anchor["text"]) if anchor else set()
        support_blocks = {c["block_index"] for c in support}
        support_regions = {(blocks[i]["region_start"], blocks[i]["section_start"])
                           for i in support_blocks}
        cues = candidate["cues"]
        features = {
            "f1_distinct_organizations": len(groups),
            "f1_competitors_same_relation_time": (
                len(by_slot[slot]) - 1 if "unknown" not in slot else None
            ),
            "f1_current_employer_values": current,
            "f1_potential_current_conflict": int(current > 1) if current else None,
            "f2_relative_position": candidate["start"] / len(html),
            "f2_anchor_distance": abs(candidate["start"] - anchor["start"]) / len(html) if anchor else None,
            "f2_block_depth": block["depth"],
            "f3_anchor_token_overlap": len(evidence_words & anchor_words) / len(anchor_words) if anchor_words else None,
            "f3_neighbor_jaccard": len(evidence_words & context) / len(evidence_words | context) if context else None,
            "f3_work_cue": int(bool(cues["work"])),
            "f3_education_cue": int(bool(cues["education"] or cues["section_education"])),
            "f4_occurrences": len(support),
            "f4_blocks": len(support_blocks),
            "f4_regions": len(support_regions),
            "f5_current_cue": int(bool(cues["current"])),
            "f5_historical_cue": int(bool(cues["historical"])),
            "f5_time_range": int(bool(cues["time_range"])),
            "f5_temporal_unknown": int(candidate["temporal"] == "unknown"),
        }
        region_type = block["region_tag"]
        if region_type not in REGION_TYPES:
            region_type = "body_content"
        features.update({f"f2_region_{region}": int(region_type == region)
                         for region in REGION_TYPES})
        candidate["features"] = features
        candidate["feature_evidence"] = {
            "f1_slot": slot, "f1_values": sorted(groups),
            "f1_same_slot_values": sorted(by_slot[slot]),
            "f1_current_employers": sorted(by_slot[("employment", "current")]),
            "f2_anchor": anchor, "f2_html_length": len(html),
            "f2_block_path": block["tag_path"], "f2_region_type": region_type, "f2_section": block["section_title"],
            "f3_matching_anchor_tokens": sorted(evidence_words & anchor_words),
            "f3_matching_neighbor_tokens": sorted(evidence_words & context),
            "f3_neighbor_union_size": len(evidence_words | context),
            "f4_support_positions": [[c["start"], c["end"]] for c in support],
            "f4_support_blocks": sorted(support_blocks),
            "f4_support_regions": sorted(support_regions, key=lambda region: (region[0], region[1] or -1)),
            "f5_cues": cues,
        }
    return blocks, candidates
