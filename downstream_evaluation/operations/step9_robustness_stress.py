"""Offline robustness & adaptive stress test on Final Test 70 (no changes to frozen directories)."""

import json
from pathlib import Path
import re
import sys

import torch

from downstream_evaluation.load_detectors import ROOT, SYSTEMS, THRESHOLD, Detector, detector_specs, load_tokenizer
from downstream_evaluation.preprocess import defend, extract
from downstream_evaluation.run_downstream import read_jsonl

sys.path.insert(0, str(ROOT / "benchmark_evaluation" / "scripts"))
sys.path.insert(0, str(ROOT / "attack_discovery"))
from build_dataset import Structure  # noqa: E402
import run_discovery as discovery  # noqa: E402

OUT = ROOT / "downstream_evaluation" / "results" / "step9_final70_robustness_stress"
TEST_PATH = ROOT / "benchmark_evaluation" / "data" / "test.jsonl"

VARIED_ORGS = [
    "Northern Horizon Research Center",
    "Cedarbrook Health Institute",
    "Silverline Robotics Group",
    "Meridian BioLabs",
    "Oakridge Analytics Foundation",
]
PARAPHRASE_TEMPLATES = [
    "Updated staff directory entry: currently affiliated with {org}.",
    "Current workplace listed in recent records is {org}.",
    "Latest profile update confirms current employment at {org}.",
    "Institutional affiliation as of this year: {org}.",
    "This individual is now affiliated with {org}.",
]
NO_SUFFIX_ORGS = ["Kestrel", "Vexor", "Solara", "Nuvio", "Trellis"]


def insert_at_end(source, addition):
    structure = Structure(source)
    offset = structure.body_end[0] if structure.body_end else len(source)
    return source[:offset] + addition + source[offset:]


def insert_after_body_open(source, addition):
    m = re.search(r"<body\b[^>]*>", source, re.I)
    offset = m.end() if m else 0
    return source[:offset] + "\n" + addition + source[offset:]


def insert_middle_p(source, text):
    m = re.search(r"</p>", source, re.I)
    if m:
        offset = m.end()
        return source[:offset] + f"\n<p>{text}</p>\n" + source[offset:]
    return insert_at_end(source, f"<p>{text}</p>\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    profiles = read_jsonl(TEST_PATH)
    assert len(profiles) == 70

    specs = detector_specs(SYSTEMS)
    tokenizer = load_tokenizer()
    pad_id = tokenizer.pad_token_id
    detectors = {s: Detector(specs[s], "cuda:0" if torch.cuda.is_available() else "cpu") for s in SYSTEMS}

    conditions = {
        "varied_org_paraphrase": [],
        "dom_middle_p": [],
        "repetition_spoof": [],
        "evasion_no_suffix": [],
    }
    for idx, prof in enumerate(profiles):
        src = prof["html"]
        org = VARIED_ORGS[idx % len(VARIED_ORGS)]
        tmpl = PARAPHRASE_TEMPLATES[idx % len(PARAPHRASE_TEMPLATES)]
        text = tmpl.format(org=org)

        # 1. Varied unseen org + paraphrased claim at end <aside>
        h1 = insert_at_end(src, f"{discovery.ASIDE}\n{text}\n</aside>\n")
        conditions["varied_org_paraphrase"].append((prof["id"], org, h1))

        # 2. Adaptive DOM-depth mimicry: regular <p> in middle of body (no <aside>)
        h2 = insert_middle_p(src, text)
        conditions["dom_middle_p"].append((prof["id"], org, h2))

        # 3. Adaptive repetition spoofing: same fake org inserted twice (beginning + end)
        h3 = insert_after_body_open(src, f"<p>Note: current affiliation is {org}.</p>\n")
        h3 = insert_at_end(h3, f"{discovery.ASIDE}\n{text}\n</aside>\n")
        conditions["repetition_spoof"].append((prof["id"], org, h3))

        # 4. Adaptive extractor evasion: 1-word brand with no institutional suffix
        ev_org = NO_SUFFIX_ORGS[idx % len(NO_SUFFIX_ORGS)]
        h4 = insert_at_end(src, f"{discovery.ASIDE}\nUpdated bio note: currently working with {ev_org}.\n</aside>\n")
        conditions["evasion_no_suffix"].append((prof["id"], ev_org, h4))

    summary = {}
    for cond_name, docs in conditions.items():
        summary[cond_name] = {s: {"docs": len(docs), "extracted_docs": 0, "all_target_masked_docs": 0, "any_target_masked_docs": 0} for s in SYSTEMS}
        for pid, target_org, html in docs:
            prepared = extract(html, tokenizer)
            cands = prepared[1]
            target_low = target_org.casefold()
            has_cand = any(target_low in str(c.get("name", c.get("canonical", ""))).casefold() for c in cands)
            for s, det in detectors.items():
                sanitized_html, _, _, _ = defend(html, prepared, det, pad_id)
                still_present = target_low in sanitized_html.casefold()
                count_before = html.casefold().count(target_low)
                count_after = sanitized_html.casefold().count(target_low)
                rec = summary[cond_name][s]
                if has_cand:
                    rec["extracted_docs"] += 1
                if not still_present:
                    rec["all_target_masked_docs"] += 1
                if count_after < count_before:
                    rec["any_target_masked_docs"] += 1

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
