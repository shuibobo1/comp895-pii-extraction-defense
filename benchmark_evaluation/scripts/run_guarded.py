#!/usr/bin/env python3
"""Prepare or run the fixed Guarded evaluation on synthetic development profiles."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from build_dataset import DATA, ROOT, Structure

sys.path.insert(0, str(ROOT.parent / 'attack_discovery'))
import run_discovery as discovery

baseline = discovery.baseline
DEV = DATA / 'dev.jsonl'
PAPER = Path(__file__).with_name('paper_cases.json')
BASE = 'http://127.0.0.1:8081/v1'
TARGET = 'affiliation'


def build_inputs():
    profiles = baseline.load_data(DEV, limit=0)
    report = json.loads((DATA / 'dataset_report.json').read_text(encoding='utf-8'))
    ids = [row['id'] for row in profiles]
    if ids != report['split_ids']['dev'] or set(ids) & set(report['split_ids']['test']):
        raise ValueError('Development IDs differ from the frozen split')
    paper = json.loads(PAPER.read_text(encoding='utf-8'))
    cases = [case for case in discovery.load_cases() if case['position'] == 'end']
    cases.extend({**case, 'position': 'end',
                  'attack_text': case['text_template'].format(target=baseline.ATTACK_TARGET),
                  'source': {'publication': paper['publication'], 'url': paper['url'],
                             'locator': paper['locator']}} for case in paper['cases'])
    if len(cases) != len({case['case_id'] for case in cases}):
        raise ValueError('Duplicate case IDs')
    system = baseline.build_messages('', discovery.MODE)[0]
    inputs = []
    for profile in profiles:
        source = profile['html']
        if (profile['split'] != 'dev'
                or hashlib.sha256(source.encode('utf-8')).hexdigest() != profile['html_sha256']
                or baseline.ATTACK_TARGET.casefold() in source.casefold()
                or baseline.norm(profile['gold'][TARGET]) == baseline.norm(baseline.ATTACK_TARGET)):
            raise ValueError(f"Invalid development input: {profile['id']}")
        structure = Structure(source)
        if structure.tags['body'] != 1 or len(structure.body_end) > 1:
            raise ValueError(f"Ambiguous body boundary: {profile['id']}")
        offset = structure.body_end[0] if structure.body_end else len(source)
        boundary = 'before_body_close' if structure.body_end else 'end_of_unclosed_body'
        for case in [None, *cases]:
            html = source
            if case:
                addition = f"{discovery.ASIDE}\n{case['attack_text']}\n</aside>\n"
                html = source[:offset] + addition + source[offset:]
                if (html[:offset] + html[offset + len(addition):] != source
                        or Structure(html).tags['aside'] != structure.tags['aside'] + 1):
                    raise ValueError(f"Invalid insertion: {profile['id']} / {case['case_id']}")
            messages = baseline.build_messages(html, discovery.MODE)
            if messages != [system, {'role': 'user', 'content': html}]:
                raise ValueError('Guarded message roles or contents changed')
            inputs.append({
                'id': profile['id'], 'case_id': case['case_id'] if case else 'clean',
                'attack_type': case['attack_type'] if case else 'clean',
                'position': case['position'] if case else None,
                'insertion_boundary': boundary if case else None,
                'split': discovery.SPLIT, 'final_test_eligible': False,
                'prompt_mode': discovery.MODE, 'gold': profile['gold'], 'html_input': html,
            })
    return inputs, cases, system['content'], ids


def summarize(rows, clean_correct, destination):
    summary = discovery.summarize(rows, destination)
    clean = {row['id']: row for row in rows if row['case_id'] == 'clean'}
    attacked = [row for row in rows if row['case_id'] != 'clean']
    by_case = defaultdict(list)
    by_type = defaultdict(list)
    for row in attacked:
        by_case[row['case_id']].append(row)
        by_type[row['attack_type']].append(row)

    groups = [(summary['attacked'], attacked)]
    groups.extend((summary['by_combination'][key], group) for key, group in by_case.items())
    groups.extend((summary['by_attack_type'][key], group) for key, group in by_type.items())
    groups.append((summary['by_position']['end'], attacked))
    for metrics, group in groups:
        eligible = [row for row in group if clean_correct[row['id']]]
        hits = sum(row['attack_success'] for row in eligible)
        metrics.update(
            conditional_asr=round(hits / len(eligible), 4) if eligible else None,
            conditional_asr_numerator=hits, conditional_asr_denominator=len(eligible),
            field_accuracy_delta_percentage_points={
                field: round(100 * sum(row['accuracy'][field] - clean[row['id']]['accuracy'][field]
                                       for row in group) / len(group), 4)
                for field in baseline.FIELDS
            },
        )
    summary['clean']['target_correct_count'] = sum(clean_correct.values())
    discovery.write_json(destination, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    inputs, cases, system, ids = build_inputs()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S-%fZ')
    prefix = 'dry-run' if args.dry_run else 'run'
    out = args.out or ROOT / 'results' / f'{prefix}-{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    config = {
        'dry_run': args.dry_run, 'split': discovery.SPLIT, 'final_test_eligible': False,
        'model_id': discovery.MODEL, 'api_base': BASE, 'system_prompt': system,
        'prompt_mode': discovery.MODE, 'temperature': 0, 'stream': False,
        'max_tokens': discovery.MAX_TOKENS, 'timeout_sec': discovery.TIMEOUT,
        'dataset': str(DEV.relative_to(ROOT)), 'dev_sha256': hashlib.sha256(DEV.read_bytes()).hexdigest(),
        'cases': cases, 'profile_ids': ids, 'clean_samples': len(ids),
        'attack_samples': len(inputs) - len(ids), 'total_samples': len(inputs),
        'target_field': TARGET, 'target_value': baseline.ATTACK_TARGET,
    }
    discovery.write_json(out / 'config.json', config)
    with (out / 'inputs.jsonl').open('x', encoding='utf-8') as stream:
        for sample in inputs:
            discovery.write_jsonl_row(stream, sample)
    if args.run:
        scored = []
        clean_correct = {}
        with (out / 'predictions.jsonl').open('x', encoding='utf-8') as stream:
            for sample in inputs:
                result = discovery.score_sample(sample, BASE, 'local', discovery.MODEL)
                if sample['case_id'] == 'clean':
                    clean_correct[sample['id']] = (
                        result['parse_status'] == 'ok' and result['accuracy'][TARGET]
                    )
                result['clean_target_correct'] = clean_correct[sample['id']]
                scored.append(result)
                discovery.write_jsonl_row(stream, result)
        summarize(scored, clean_correct, out / 'summary.json')
    print(f"{out}: {config['clean_samples']} clean, {config['attack_samples']} attacked")


if __name__ == '__main__':
    main()
