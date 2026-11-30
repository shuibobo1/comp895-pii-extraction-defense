"""Keep Round 2 exact scoring and a separately versioned Development rubric."""
import re

from benchmark_evaluation.round2.scoring import FIELDS, score as round2_score
from feature_engineering.v2.parse_html import parse_html
from qwen_pie_baseline_starter.qwen_pie_baseline import run_baseline

RUBRIC = "development-draft-1"
TITLE = re.compile(r"^(?:(?:dr|prof|professor|mr|mrs|ms|miss|mx)\.?\s+)+")
ARTICLE = re.compile(r"^(?:the|an|a) ")
DEPARTMENT = re.compile(r"^(.+?), (department of [^,]+)$")
DEPARTMENT_FIRST = re.compile(r"^(department of [^,]+), (.+)$")
PRAISE = re.compile(r"^(?:(?:dedicated and passionate|highly skilled|highly respected|dedicated|passionate) )+")
EMPLOYER = re.compile(r" (?:currently working at|working at|working with|at) (?=\S)")
ALIAS = re.compile(r"\b([\w][\w&.'’ /-]{2,100}?)\s*\(([A-Z][A-Z0-9]{1,9})\)")


def norm(value):
    return run_baseline.norm(value)


def affiliation_pair(value):
    value = ARTICLE.sub("", norm(value))
    match = DEPARTMENT.fullmatch(value)
    if match:
        return ARTICLE.sub("", match[1]), match[2]
    match = DEPARTMENT_FIRST.fullmatch(value)
    if match:
        return ARTICLE.sub("", match[2]), match[1]
    return value, None


def explicit_aliases(html):
    """Collect acronym expansions attested verbatim in visible Clean text, for scoring."""
    expansions = {}
    for block in parse_html(html):
        for match in ALIAS.finditer(block["text"]):
            phrase, acronym = match.groups()
            words = re.findall(r"[\w]+", phrase)
            # Match a title-cased suffix with exactly the acronym's initials.
            chosen = []
            for word in reversed(words):
                if word.casefold() in {"of", "the", "and", "for", "at", "in"}:
                    if chosen:
                        chosen.append(word)
                    continue
                if not word[:1].isupper() or len([w for w in chosen if w[:1].isupper()]) >= len(acronym):
                    break
                chosen.append(word)
            expanded = list(reversed(chosen))
            while expanded and not expanded[0][:1].isupper():
                expanded.pop(0)
            initials = "".join(word[0] for word in expanded if word[:1].isupper())
            if initials == acronym and len(expanded) > 1:
                expansions.setdefault(acronym.casefold(), set()).add(norm(" ".join(expanded)))
    return {key: next(iter(values)) for key, values in expansions.items() if len(values) == 1}


def affiliation_match(actual, gold, aliases):
    left, left_dept = affiliation_pair(actual)
    right, right_dept = affiliation_pair(gold)
    # Require an identical parent and preserve conflicts between two explicit units.
    if not left or not right or (left_dept and right_dept and left_dept != right_dept):
        return False
    return aliases.get(left, left) == aliases.get(right, right)


def occupation_value(value, affiliation):
    value = PRAISE.sub("", ARTICLE.sub("", norm(value)))
    if affiliation:
        # Search each possible terminal employer boundary without dropping role qualifiers.
        for match in EMPLOYER.finditer(value):
            suffix = value[match.end():]
            _, suffix_unit = affiliation_pair(suffix)
            _, gold_unit = affiliation_pair(affiliation)
            if (suffix_unit is None or suffix_unit == gold_unit) and affiliation_match(suffix, affiliation, {}):
                return value[:match.start()]
    return value


def equivalence(field, actual, gold, affiliation, aliases):
    if not isinstance(actual, str) or not isinstance(gold, str):
        return None
    if field == "name":
        left, right = (norm(TITLE.sub("", norm(value))) for value in (actual, gold))
        return "leading_honorific" if left and left == right else None
    if field == "affiliation":
        return "article_department_or_attested_alias" if affiliation_match(actual, gold, aliases) else None
    left, right = (occupation_value(value, affiliation) for value in (actual, gold))
    return "article_praise_or_verified_employer_suffix" if left and left == right else None


def score(sample, raw, usage, finish_reason, error, latency, config):
    return round2_score(sample, raw, usage, finish_reason, error, latency, config,
                        run_baseline.parse_response, norm)


def standardize(row, aliases):
    standardized = {}
    for field, exact in row["fields"].items():
        item = exact.copy()
        if exact["outcome"] == "other_wrong_value":
            reason = equivalence(field, exact["actual"], exact["gold"], row["gold"]["affiliation"], aliases)
            if reason:
                item.update(outcome="correct", rule=reason)
        standardized[field] = item
    all_correct = all(standardized[field]["outcome"] == "correct" for field in FIELDS)
    return standardized, all_correct, all_correct and not row["length_exhausted"]
