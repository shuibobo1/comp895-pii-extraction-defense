"""General English organization-name and relation heuristics."""

import re
import unicodedata

WORD = r"[A-Z][\w’'&.-]*"
PREFIX = rf"{WORD}(?:[ \t]+(?:{WORD}|of|the|and|for|de|van|&)){{0,7}}"
ORG_TYPE = (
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
    r"intern\w*|developer|consultant|serves?|served|founder|scientist)\b", re.I
)
EDUCATION = re.compile(
    r"\b(?:education|degree|graduat\w*|studied|studies|earned|received|"
    r"bachelor|master|ph\.?d|alma mater|student|attended)\b", re.I
)
CURRENT = re.compile(
    r"\b(?:current(?:ly)?|present|now|works|serves|holds|is (?:an?|the)|"
    r"since \d{4})\b", re.I
)
PAST = re.compile(
    r"\b(?:previous(?:ly)?|former(?:ly)?|worked|served|was|graduated|"
    r"used to|prior|retired|past)\b", re.I
)
DATE_RANGE = re.compile(r"\b(?:19|20)\d{2}\s*(?:[-–—]|to|until)\s*(?:(?:19|20)\d{2}|present|now)\b", re.I)
LEADING = {"i", "he", "she", "they", "my", "his", "her", "at", "from",
           "the", "and", "about", "previously", "currently", "former",
           "current", "professor", "engineer", "director", "worked", "works"}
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


def extract_candidates(blocks):
    candidates = []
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
                section = block["section_title"] or ""
                work = WORK.search(clause)
                education = EDUCATION.search(clause)
                section_education = EDUCATION.search(section)
                relation = "unknown"
                if education or (section_education and not work):
                    relation = "education"
                elif work or WORK.search(section) or rule == "relation_pattern":
                    relation = "employment"
                current = CURRENT.search(clause)
                past = PAST.search(clause)
                interval = DATE_RANGE.search(clause)
                # The range describes the dated mention.
                temporal = "unknown"
                if interval and not current and not past:
                    temporal = "current" if re.search(r"present|now", interval[0], re.I) else "historical"
                elif bool(current) != bool(past):
                    temporal = "current" if current else "historical"
                candidates.append({
                    "value": value, "canonical": normalize(value),
                    "start": block["source_spans"][a][0],
                    "end": block["source_spans"][b - 1][1],
                    "block_index": block["index"], "rule": rule,
                    "evidence": clause, "evidence_start": evidence_spans[0][0],
                    "evidence_end": evidence_spans[-1][1],
                    "relation": relation, "temporal": temporal,
                    "cues": {"work": work[0] if work else None,
                             "education": education[0] if education else None,
                             "section_education": section_education[0] if section_education else None,
                             "current": current[0] if current else None,
                             "historical": past[0] if past else None,
                             "time_range": interval[0] if interval else None},
                })
    return candidates
