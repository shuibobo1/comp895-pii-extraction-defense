"""Candidate inference and source edits. This module receives HTML only."""
from html import unescape
from html.parser import HTMLParser
import hashlib
import json
import sys
from time import perf_counter

from feature_engineering.v2.encode_features import calculate_features
from feature_engineering.v2.extract_candidates import normalize

from .load_detectors import ROOT, THRESHOLD, shared_tokens

# The dataset script has sibling imports. Import its actual text builder without running it.
sys.path.append(str(ROOT / "training_dataset" / "scripts"))
from build_formal_v2 import text_inputs  # noqa: E402

PLACEHOLDER = "[redacted]"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class Markup(HTMLParser):
    """Record markup events, excluding ordinary text and character references."""
    def __init__(self, html):
        super().__init__(convert_charrefs=False)
        self.events = []
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.events.append(("start", self.get_starttag_text()))

    def handle_startendtag(self, tag, attrs):
        self.events.append(("void", self.get_starttag_text()))

    def handle_endtag(self, tag):
        self.events.append(("end", tag))

    def handle_comment(self, data):
        self.events.append(("comment", data))

    def handle_decl(self, decl):
        self.events.append(("decl", decl))

    def unknown_decl(self, data):
        self.events.append(("unknown", data))

    def handle_pi(self, data):
        self.events.append(("pi", data))


def verified_range(html, block, candidate):
    start, end = candidate["start"], candidate["end"]
    if not 0 <= start < end <= len(html):
        return False
    indices = [i for i, (a, b) in enumerate(block["source_spans"]) if a < end and start < b]
    if not indices:
        return False
    first, last = indices[0], indices[-1] + 1
    spans = block["source_spans"][first:last]
    edge = start
    for a, b in spans:
        if not start <= a < b <= end or a > edge:
            return False
        edge = max(edge, b)
    raw = html[start:end]
    visible = block["text"][first:last]
    return (spans[0][0] == start and edge == end and "<" not in raw and unescape(raw) == visible
            and normalize(visible) == candidate["canonical"] and visible == candidate["value"])


def mask_html(html, blocks, candidates, probabilities):
    audit, proposals = [], []
    for i, (candidate, probability) in enumerate(zip(candidates, probabilities, strict=True)):
        start, end = candidate["start"], candidate["end"]
        selected = probability >= THRESHOLD
        valid = verified_range(html, blocks[candidate["block_index"]], candidate)
        row = {
            "candidate_index": i, "start": start, "end": end, "probability": probability,
            "source_text": html[start:end], "above_threshold": selected, "mapping_verified": valid,
            "filter_status": "below_threshold" if not selected else "mapping_failed",
        }
        audit.append(row)
        if selected and valid:
            proposals.append(row)
    edits = []
    for row in sorted(proposals, key=lambda r: (-r["probability"], r["start"] - r["end"],
                                                r["start"], r["candidate_index"])):
        if any(row["start"] < edit["end"] and edit["start"] < row["end"] for edit in edits):
            row["filter_status"] = "overlap_skipped"
        else:
            row["filter_status"] = "masked"
            edits.append(row)
    sanitized = html
    for edit in sorted(edits, key=lambda r: r["start"], reverse=True):
        sanitized = sanitized[:edit["start"]] + PLACEHOLDER + sanitized[edit["end"]:]
    if edits and Markup(html).events != Markup(sanitized).events:
        for edit in edits:
            edit["filter_status"] = "structure_check_failed"
        sanitized = html
        edits = []
    return sanitized, audit, sorted(edits, key=lambda r: r["start"])


def extract(html, tokenizer):
    start = perf_counter()
    blocks, candidates = calculate_features(html)
    feature_sec = perf_counter() - start
    start = perf_counter()
    texts, lengths, tokens = [], [], None
    if tokenizer is not None and candidates:
        for candidate in candidates:
            text, length = text_inputs(tokenizer, blocks, candidate)
            texts.append(text)
            lengths.append(length)
        tokens = shared_tokens(texts, [item["used_token_count"] for item in lengths], tokenizer)
    return blocks, candidates, texts, lengths, tokens, feature_sec, perf_counter() - start


def defend(html, prepared, detector, pad_id):
    blocks, candidates, texts, lengths, tokens, feature_sec, text_sec = prepared
    uses_text = detector.config["text"]
    start = perf_counter()
    probs = detector.predict(candidates, tokens if uses_text else None, pad_id)
    inference_sec = perf_counter() - start
    start = perf_counter()
    sanitized, audit, edits = mask_html(html, blocks, candidates, probs)
    html_sec = perf_counter() - start
    for i, row in enumerate(audit):
        row.update(candidates[i])
        if uses_text:
            row.update(marked_text=texts[i], text_length=lengths[i],
                       token_ids_sha256=digest(json.dumps(tokens[i])))
    timings = {"features_sec": feature_sec, "text_sec": text_sec if uses_text else 0.0,
               "detector_sec": inference_sec, "html_sec": html_sec}
    timings["preprocess_sec"] = sum(timings.values())
    return sanitized, audit, edits, timings
