#!/usr/bin/env python3
"""Convert and verify the published person100 HTML and labels."""
import argparse
from collections import Counter
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import random
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
FIELDS = ('name', 'affiliation', 'occupation')
VOID = set('area base br col embed hr img input link meta param source track wbr'.split())


class Structure(HTMLParser):
    """Count source elements and estimate nesting without browser repair."""

    def __init__(self, source):
        super().__init__()
        self.tags = Counter()
        self.stack = []
        self.depth = 0
        self.body_end = []
        self.offsets = [0] + [match.end() for match in re.finditer('\n', source)]
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags[tag] += 1
        self.depth = max(self.depth, len(self.stack) + 1)
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags[tag] += 1
        self.depth = max(self.depth, len(self.stack) + 1)

    def handle_endtag(self, tag):
        if tag == 'body' and tag in self.stack:
            line, column = self.getpos()
            self.body_end.append(self.offsets[line - 1] + column)
        if tag in self.stack:
            while self.stack.pop() != tag:
                pass


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def distribution(values):
    if not values:
        return None
    ordered = sorted(values)
    return dict(min=ordered[0], median=statistics.median(ordered),
                p90=ordered[(9 * len(ordered) + 9) // 10 - 1], max=ordered[-1])


def build():
    raw = DATA / 'raw'
    labels_bytes = (raw / 'labels.json').read_bytes()
    labels = json.loads(labels_bytes, object_pairs_hook=unique_keys)
    files = {path.stem: path for path in raw.glob('*.html')}
    ids = sorted(files.keys() & labels.keys())
    random.Random(42).shuffle(ids)
    rows = {'dev': [], 'test': []}
    sizes = []
    tag_counts = Counter()
    fields = {
        field: {'types': Counter(), 'missing_keys': [], 'missing_values': [],
                'array_labels': [], 'conjunction_candidates': {}}
        for field in FIELDS
    }
    rejected = {}
    seen_html = {}
    duplicates = {}
    for profile_id in ids:
        original = labels[profile_id]
        for field, info in fields.items():
            value = original.get(field)
            info['types'][type(value).__name__] += 1
            if field not in original:
                info['missing_keys'].append(profile_id)
            if value is None or isinstance(value, str) and value.strip().casefold() in ('', 'none'):
                info['missing_values'].append(profile_id)
            if isinstance(value, list):
                info['array_labels'].append(profile_id)
            if isinstance(value, str) and re.search(r'\b(?:and|or)\b|[;/&]', value, re.I):
                info['conjunction_candidates'][profile_id] = value

        html_bytes = files[profile_id].read_bytes()
        try:
            html = html_bytes.decode('utf-8')
        except UnicodeDecodeError:
            rejected[profile_id] = 'invalid UTF-8'
            continue
        if not html.strip() or any(field not in original for field in FIELDS):
            rejected[profile_id] = 'empty HTML or missing target key'
            continue
        parsed = Structure(html)
        sizes.append({'utf8_bytes': len(html_bytes), 'characters': len(html),
                      'start_tags': sum(parsed.tags.values()), 'max_source_depth': parsed.depth,
                      'distinct_tag_types': len(parsed.tags)})
        tag_counts.update(parsed.tags)
        digest = hashlib.sha256(html_bytes).hexdigest()
        if digest in seen_html:
            duplicates[profile_id] = seen_html[digest]
        seen_html[digest] = profile_id
        split = 'dev' if len(rows['dev']) < 30 else 'test'
        gold = {field: original[field] for field in FIELDS}
        # Map the author's absence sentinel to the prompt's null protocol.
        gold = {field: None if value == 'none' else value for field, value in gold.items()}
        rows[split].append({'id': profile_id, 'html': html, 'gold': gold,
                            'original_labels': original, 'split': split,
                            'html_sha256': digest})
    if len(rows['test']) > 70 or duplicates:
        raise ValueError(f'Unexpected corpus size or duplicate HTML: {duplicates}')
    report = {
        'source': 'https://zenodo.org/records/14737200',
        'archive': 'LLM_PIE_Code.zip',
        'archive_md5': '7064440ebb34edea0bc663fc68f3e97a',
        'archive_directory': 'AE Submission Code/data/person100/',
        'labels_sha256': hashlib.sha256(labels_bytes).hexdigest(),
        'html_files': len(files), 'label_ids': len(labels),
        'html_without_label': sorted(files.keys() - labels.keys()),
        'label_without_html': sorted(labels.keys() - files.keys()),
        'profile_id_is_name_label': sum(key == label.get('name') for key, label in labels.items()),
        'original_label_keys': dict(Counter(key for label in labels.values() for key in label)),
        'duplicate_html': duplicates, 'rejected': rejected, 'fields': fields,
        'length_and_structure': {key: distribution([row[key] for row in sizes])
                                 for key in sizes[0]} if sizes else {},
        'tag_counts': tag_counts,
        'seed': 42, 'split_algorithm': 'sorted original IDs, random.Random(42).shuffle',
        'requested_counts': {'dev': 30, 'test': 70},
        'split_counts': {key: len(value) for key, value in rows.items()},
        'split_ids': {key: [row['id'] for row in value] for key, value in rows.items()},
    }
    return rows, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    rows, report = build()
    outputs = {DATA / f'{split}.jsonl': ''.join(
        json.dumps(row, ensure_ascii=False) + '\n' for row in members
    ) for split, members in rows.items()}
    outputs[DATA / 'dataset_report.json'] = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    for path, contents in outputs.items():
        if args.verify or path.exists():
            if path.read_bytes() != contents.encode('utf-8'):
                raise ValueError(f'Output differs from source-derived data: {path}')
        else:
            with path.open('x', encoding='utf-8', newline='\n') as file:
                file.write(contents)
    print(json.dumps({'verified': args.verify, 'counts': report['split_counts'],
                      'rejected': report['rejected']}))


if __name__ == '__main__':
    main()
