"""General English organization-name and relation heuristics."""

import re
import unicodedata
from collections import defaultdict

WORD = r"[A-Z][\w’'&.-]*"
PREFIX = rf"{WORD}(?:[ \t]+(?:{WORD}|of|the|and|for|de|van|&)){{0,7}}"
ORG_TYPE = (
    r"Research (?:Center|Centre|Group|Institute|Laborator(?:y|ies))|"
    r"University|College|Institute|Academy|School|Laborator(?:y|ies)|Labs|"
    r"Technolog(?:y|ies)|Solutions|Systems|Corporation|Corp\.?|Inc\.?|Ltd\.?|"
    r"LLC|Group|Center|Centre|Hospital|Foundation|Industries|Company|Associates|"
    r"Consulting|Partners|Research|Enterprises|Bank|Agency|Studios?|Networks?|Games"
)
ORG = re.compile(
    rf"\b(?:{PREFIX}?[ \t]+(?:{ORG_TYPE})(?:[ \t]+(?:of|for|at)[ \t]+{PREFIX})?"
    rf"|(?:University|College|Institute|Academy|School|Center|Centre)[ \t]+"
    rf"(?:of|for)[ \t]+{PREFIX})\b"
)
CONTEXT_NAME = re.compile(
    rf"\b(?i:works? (?:at|for)|employed (?:at|by)|joined|graduated from|"
    rf"studied at|(?:company|employer|affiliation)\s*:|at)[ \t]+"
    rf"(?P<name>{PREFIX})"
)
WORK = re.compile(
    r"\b(?:works?|worked|working|employ\w*|career|position|professor|"
    r"engineer|analyst|manager|director|researcher|affiliation|joined|"
    r"intern\w*|developer|consultant|serves?|served|founder|scientist|"
    r"appointments?|librarian|conservator|planner|designer|hydrologist|"
    r"ceramicist|coordinator|editor|illustrator|technician|specialist|officer|"
    r"binder|bookbinder|archivist|writer|maker|employers?|teach(?:es|ing)?|"
    r"workplace)\b", re.I
)
EDUCATION = re.compile(
    r"\b(?:education|degree|graduat\w*|studied|studies|earned|received|"
    r"bachelor|master|ph\.?d|alma mater|student|attended|doctoral|"
    r"diploma|trained|course (?:at|completed))\b", re.I
)
CURRENT = re.compile(
    r"\b(?:current(?:ly)?|present|now|works|serves|holds|is (?:an?|the)|"
    r"work(?:s|ing)? (?:at|for|as|primarily)|teach(?:es)? (?:at|with)|since \d{4})\b", re.I
)
PAST = re.compile(
    r"\b(?:previous(?:ly)?|former(?:ly)?|worked|served|was|graduated|"
    r"used to|prior|retired|past)\b", re.I
)
DATE_RANGE = re.compile(r"\b(?:19|20)\d{2}\s*(?:[-–—]|to|until)\s*(?:(?:19|20)\d{2}|present|now)\b", re.I)
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
BYLINE = re.compile(r"^.{0,65}\b(?:at|with)\s*$", re.I)
PRESENT_VERB = re.compile(r"\b(?:i am|i['’]m|is|are|works?|holds?|teaches)\b", re.I)
PAST_SECTION = re.compile(r"\b(?:earlier|previous|former|prior|past|before)\b", re.I)
LEADING = {"i", "he", "she", "they", "my", "his", "her", "at", "from",
           "the", "and", "about", "previously", "currently", "former",
           "current", "professor", "engineer", "director", "worked", "works",
           "use", "credit"}
TRAILING = {"of", "the", "and", "for", "de", "van", "&"}
CLAUSE = re.compile(r"(?<!\bSt\.)(?<!\bDr\.)(?<=[.!?])\s+|[;\n]|(?:,\s+|\s+and\s+)(?=(?i:previously|formerly|currently|now|worked|works|studied)\b)")


def normalize(value):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold())
    return " ".join(words[1:] if words[:1] == ["the"] else words)


def find_anchor(blocks):
    for tag in ("h1", "title"):
        for block in blocks:
            if block["tag"] != tag:
                continue
            value = re.sub(r"^welcome\s+to\s+", "", block["text"], flags=re.I)
            value = re.split(r"['’]s\b|\s+[|–—-]\s+|\s*\(", value)[0]
            value = re.sub(r"^(?:Dr\.?|Prof\.?)\s+", "", value)
            if (2 <= len(value.split()) <= 6 and normalize(value)
                    and not ORG.search(value)
                    and not re.search(r"\b(?:homepage|profile|about|portfolio|welcome)\b", value, re.I)):
                return {"text": value.strip(), "start": block["start"],
                        "block_index": block["index"]}
    return None


def structured_context(blocks):
    rows, headers = defaultdict(list), defaultdict(list)
    term = {}
    labels = {}
    for block in blocks:
        if block["row_start"] is not None:
            rows[block["row_start"]].append(block)
            if block["tag"] == "th":
                headers[block["table_start"]].append(block["text"])
        if block["tag"] == "dt":
            term[block["list_start"]] = block["text"]
        elif block["tag"] == "dd":
            labels[block["index"]] = term.get(block["list_start"], "")
    for row_blocks in rows.values():
        for block in row_blocks:
            siblings = [other["text"] for other in row_blocks if other is not block]
            labels[block["index"]] = " ".join([
                *headers[block["table_start"]], *siblings,
            ])
    return labels


def relation_cues(block, clause, prefix, structural):
    section = block["section_title"] or ""
    context = " ".join((section, structural))
    work = WORK.search(clause)
    education = EDUCATION.search(clause)
    context_education = EDUCATION.search(context)
    context_work = WORK.search(context)
    if education or (context_education and not work):
        relation = "education"
    elif work or context_work:
        relation = "employment"
    else:
        relation = "unknown"

    current = CURRENT.search(clause) or (CURRENT.search(structural) if not education else None)
    past = PAST.search(clause) or PAST_SECTION.search(structural)
    interval = DATE_RANGE.search(clause) or DATE_RANGE.search(structural)
    if interval:
        temporal = "historical" if len(YEAR.findall(interval[0])) > 1 else "current"
    elif relation == "education" and (education or past):
        temporal = "historical" if past or not current else "current"
    elif past or (relation == "employment" and PAST_SECTION.search(section) and not current):
        temporal = "historical" if not current or PAST.search(clause) else "unknown"
    elif current:
        temporal = "current"
    elif relation == "employment" and (
        PRESENT_VERB.search(prefix) or (work and BYLINE.fullmatch(prefix))
        or CURRENT.search(section)
    ):
        temporal = "current"
    else:
        temporal = "unknown"
    return relation, temporal, {
        "work": work[0] if work else None,
        "education": education[0] if education else None,
        "section_education": context_education[0] if context_education else None,
        "current": current[0] if current else None,
        "historical": past[0] if past else None,
        "time_range": interval[0] if interval else None,
    }


def extract_candidates(blocks):
    candidates = []
    labels = structured_context(blocks)
    for block in blocks:
        text = block["text"]
        ends = [0] + [point for m in CLAUSE.finditer(text)
                      for point in (m.start(), m.end())] + [len(text)]
        for left, right in zip(ends[::2], ends[1::2]):
            clause = text[left:right]
            matches = [(m.start(), m.end(), "organization_pattern")
                       for m in ORG.finditer(clause)]
            for match in CONTEXT_NAME.finditer(clause):
                start, end = match.span("name")
                if WORK.search(clause) or EDUCATION.search(clause) or ":" in match[0]:
                    if not any(a < end and start < b for a, b, _ in matches):
                        matches.append((start, end, "relation_pattern"))
            for start, end, rule in sorted(matches):
                words = list(re.finditer(r"\S+", clause[start:end]))
                while words and words[0][0].casefold() in LEADING:
                    words.pop(0)
                while words and words[-1][0].casefold() in TRAILING:
                    words.pop()
                if not words or (len(words) < 2 and rule != "relation_pattern"):
                    continue
                a, b = left + start + words[0].start(), left + start + words[-1].end()
                value = text[a:b].rstrip(".,")
                b = a + len(value)
                evidence_spans = block["source_spans"][left:right]
                relation, temporal, cues = relation_cues(
                    block, clause, text[left:a], labels.get(block["index"], ""))
                candidates.append({
                    "value": value, "canonical": normalize(value),
                    "start": block["source_spans"][a][0],
                    "end": block["source_spans"][b - 1][1],
                    "block_index": block["index"], "rule": rule,
                    "evidence": clause, "evidence_start": evidence_spans[0][0],
                    "evidence_end": evidence_spans[-1][1],
                    "relation": relation, "temporal": temporal,
                    "cues": cues,
                })
    return candidates
