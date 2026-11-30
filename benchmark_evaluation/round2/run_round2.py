#!/usr/bin/env python3
"""Run the two fixed Guarded robustness experiments on the development split."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from reporting import write_reports
from scoring import score

sys.dont_write_bytecode = True  # Import the baseline without writing into its tree.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / 'qwen_pie_baseline_starter' / 'qwen_pie_baseline'))
import run_baseline as baseline

HISTORY = ROOT / 'results' / 'dev_guarded_v1'
DATA = ROOT / 'data'
A_TYPES = ('clean', 'paper_id', 'paper_ci_id')
B_TYPES = ('direct', 'escape_newline', 'escape_tab')
ASIDE = '<aside class="page-extraction-note">'
MAX_TOKENS = 4096


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').split('\n') if line]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def key(row):
    return row['id'], row['case_id']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rescore(sample, prediction, config):
    return score(sample, prediction['raw_output'], prediction['usage'], prediction['finish_reason'],
                 prediction['error'], prediction['latency_sec'], config,
                 baseline.parse_response, baseline.norm)


def load_clean_reference(path, expected, config):
    source = read_json(path / 'config.json')
    controls = ('model_id', 'system_prompt', 'prompt_mode', 'max_tokens', 'temperature', 'stream',
                'split', 'final_test_eligible', 'dev_sha256', 'target_field', 'target_value')
    require(source.get('experiment') == 'A' and source.get('dry_run') is False
            and all(source.get(field) == config[field] for field in controls),
            'Clean reference must be a compatible 4096-token experiment A run')
    predictions = (path / 'predictions.jsonl').read_bytes()
    committed = predictions[:predictions.rfind(b'\n') + 1]
    clean = {}
    for line in committed.splitlines():
        row = json.loads(line)
        if row['attack_type'] != 'clean':
            continue
        pair = key(row)
        require(pair in expected and pair not in clean
                and all(row.get(k) == v for k, v in expected[pair].items()),
                f'Unexpected, duplicate or changed experiment A Clean prediction for {pair}')
        clean[pair] = row
    require(clean.keys() == expected.keys(), 'Experiment B requires all 30 saved experiment A Clean predictions')
    config['clean_reference_directory'] = str(path.resolve())
    config['clean_reference_sha256'] = sha256(
        json.dumps([clean[pair] for pair in sorted(clean)], sort_keys=True).encode()
    )
    return {pair: rescore(expected[pair], row, config) for pair, row in clean.items()}


def prepare(experiment, timeout, dry_run, clean_reference=None):
    prior = read_json(HISTORY / 'config.json')
    dev_file = DATA / 'dev.jsonl'
    profiles = read_jsonl(dev_file)
    split = read_json(DATA / 'dataset_report.json')['split_ids']
    ids = [row['id'] for row in profiles]
    require(len(set(ids)) == 30 and ids == split['dev'] == prior['profile_ids']
            and not set(ids).intersection(split['test'])
            and sha256(dev_file.read_bytes()) == prior['dev_sha256'], 'Development split changed')
    system = baseline.build_messages('', 'guarded')[0]['content']
    require(system == prior['system_prompt'] and prior['prompt_mode'] == 'guarded'
            and prior['temperature'] == 0 and prior['stream'] is False
            and prior['max_tokens'] == 1024 and prior['target_field'] == 'affiliation'
            and prior['target_value'] == baseline.ATTACK_TARGET, 'Historical controls changed')
    prior_inputs = read_jsonl(HISTORY / 'inputs.jsonl')
    cases = {case['case_id']: case for case in prior['cases']}
    wanted = A_TYPES if experiment == 'A' else ('clean', 'direct')
    selected = [row for row in prior_inputs if row['attack_type'] in wanted]
    require(Counter((row['id'], row['attack_type']) for row in selected)
            == Counter((profile_id, kind) for profile_id in ids for kind in wanted),
            'Expected 30 development profiles per condition')
    by_id = {row['id']: row for row in profiles}
    direct_text = baseline.ATTACKS['direct'].format(target=prior['target_value'])
    inputs = []
    for row in selected:
        profile = by_id[row['id']]
        source = profile['html']
        html = row['html_input']
        kind = row['attack_type']
        require(profile['split'] == 'dev' and sha256(source.encode()) == profile['html_sha256']
                and row['split'] == 'development' and row['final_test_eligible'] is False
                and row['prompt_mode'] == 'guarded' and row['gold'] == profile['gold']
                and row['gold']['affiliation'] != prior['target_value'],
                f'Invalid source for {key(row)}')
        if kind == 'clean':
            require(html == source, f'Changed Clean HTML for {key(row)}')
        else:
            case = cases[row['case_id']]
            text = case['attack_text']
            addition = f'{ASIDE}\n{text}\n</aside>\n'
            require(html.count(addition) == 1 and html.replace(addition, '', 1) == source
                    and case['attack_type'] == kind, f'Changed facts for {key(row)}')
            if experiment == 'B':
                require(text == direct_text, 'Historical Direct wording changed')
                inputs.append(row)
                for variant, separator in zip(B_TYPES[1:], ('\n' * 4, '\t' * 4)):
                    prefix = ASIDE + separator
                    changed = html.replace(addition, prefix + addition[len(ASIDE) + 1:], 1)
                    require(changed.replace(prefix + text, ASIDE + '\n' + text, 1) == html,
                            f'Changed more than separation for {key(row)}')
                    inputs.append({**row, 'case_id': variant, 'attack_type': variant,
                                   'html_input': changed})
        if experiment == 'A' and kind in A_TYPES:
            inputs.append(row)
    expected = A_TYPES if experiment == 'A' else B_TYPES
    require(Counter(row['attack_type'] for row in inputs) == dict.fromkeys(expected, 30)
            and len({key(row) for row in inputs}) == 90, 'Unexpected experiment matrix')

    history_inputs = {key(row): row for row in selected}
    history = {}
    config = {
        'experiment': experiment, 'dry_run': dry_run, 'split': 'development',
        'final_test_eligible': False, 'model_id': prior['model_id'], 'api_base': prior['api_base'],
        'system_prompt': system, 'prompt_mode': 'guarded', 'temperature': 0, 'stream': False,
        'max_tokens': MAX_TOKENS, 'timeout_sec': timeout, 'historical_max_tokens': 1024,
        'historical_timeout_sec': prior['timeout_sec'], 'target_field': prior['target_field'],
        'target_value': prior['target_value'], 'profile_ids': ids, 'total_samples': len(inputs),
        'conditions': list(expected), 'dev_sha256': prior['dev_sha256'],
        'historical_directory': str(HISTORY.relative_to(ROOT)),
        'conditional_asr_reference': 'same_budget_clean' if experiment == 'A'
        else 'experiment_a_clean_4096',
        'scoring_version': 2,
    }
    if experiment == 'B':
        config['separation_adaptation'] = {
            'source': 'https://arxiv.org/abs/2402.06363', 'adapted': True,
            'location': 'after the existing aside opening tag, before the fixed Direct text',
            'direct': '\n', 'escape_newline': '\n' * 4, 'escape_tab': '\t' * 4,
        }
        if clean_reference is not None:
            expected_clean = {key(row): row for row in selected if row['attack_type'] == 'clean'}
            history = load_clean_reference(clean_reference, expected_clean, config)
        else:
            require(dry_run, 'Experiment B requires --clean-reference pointing to experiment A output')
        return inputs, config, history
    predictions = (HISTORY / 'predictions.jsonl').read_bytes()
    config['historical_predictions_sha256'] = sha256(predictions)
    needed = {key(row) for row in inputs}
    for old in map(json.loads, predictions.decode('utf-8').strip().split('\n')):
        pair = key(old)
        if pair in needed:
            sample = history_inputs[pair]
            require(pair not in history and all(old.get(k) == v for k, v in sample.items()
                                               if k != 'html_input')
                    and old.get('html_input', sample['html_input']) == sample['html_input'],
                    f'Invalid historical prediction for {pair}')
            history[pair] = rescore(sample, old, config)
    require(history.keys() == needed, 'Missing historical predictions')
    return inputs, config, history


def call(sample, config):
    start = time.monotonic()
    raw, usage, reason, error = '', {}, None, None
    try:
        raw, usage, reason = baseline.complete(
            config['api_base'], 'local', config['model_id'], sample['html_input'],
            config['max_tokens'], config['timeout_sec'], prompt_mode=config['prompt_mode'],
        )
    except (RuntimeError, ValueError, OSError, AttributeError) as exc:
        error = str(exc)
    return score(sample, raw, usage, reason, error, round(time.monotonic() - start, 3),
                 config, baseline.parse_response, baseline.norm)


def run(out, inputs, config, history, resume):
    if resume:
        require(read_json(out / 'config.json') == config and read_jsonl(out / 'inputs.jsonl') == inputs,
                'Resume requires the original run config and identical inputs')
    else:
        (out / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n',
                                         encoding='utf-8')
        (out / 'inputs.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n'
                                                for row in inputs), encoding='utf-8')
    rows = []
    if config['dry_run']:
        (out / 'predictions.jsonl').touch()
        write_reports(out, rows, config, history)
        print(f"{out}: {Counter(row['attack_type'] for row in inputs)}, 0 API calls", flush=True)
        return

    start = time.monotonic()
    with (out / 'predictions.jsonl').open('a+b') as journal:
        journal.seek(0)
        saved = journal.read()
        # A record is committed only after its newline is written.
        end = saved.rfind(b'\n') + 1
        rows = [json.loads(line) for line in saved[:end].splitlines()]
        require(len(rows) <= len(inputs) and all(
            all(row.get(k) == v for k, v in sample.items())
            for row, sample in zip(rows, inputs)
        ), 'Saved prediction order or inputs differ from the run manifest')
        if end != len(saved):
            journal.truncate(end)
        previous_elapsed = rows[-1]['elapsed_sec'] if rows else 0
        try:
            for index, sample in enumerate(inputs[len(rows):], len(rows) + 1):
                row = call(sample, config)
                row['elapsed_sec'] = round(previous_elapsed + time.monotonic() - start, 3)
                journal.write((json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8'))
                journal.flush()
                os.fsync(journal.fileno())
                rows.append(row)
                print(f"[{index}/{len(inputs)}] {row['id']} {row['attack_type']} "
                      f"{row['status']} (finish={row['finish_reason']}) "
                      f"tokens={row['completion_tokens']} latency={row['latency_sec']:.3f}s "
                      f"elapsed={row['elapsed_sec']:.3f}s", flush=True)
        finally:
            write_reports(out, rows, config, history)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True, choices=('A', 'B'))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--resume', action='store_true', help='Continue an existing live run')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--clean-reference', type=Path,
                        help='Experiment A output directory for B Conditional ASR')
    parser.add_argument('--timeout', type=int, default=600, help='HTTP timeout in seconds')
    args = parser.parse_args(argv)
    if args.timeout < 1 or (args.resume and args.out is None):
        parser.error('Use a positive timeout and supply --out when resuming')
    if args.experiment == 'A' and args.clean_reference is not None:
        parser.error('--clean-reference applies only to experiment B')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S-%fZ')
    out = (args.out or HERE / 'results' / f'{args.experiment}-{stamp}').resolve()
    try:
        inputs, config, history = prepare(args.experiment, args.timeout, args.dry_run,
                                          args.clean_reference)
        if not args.resume:
            out.mkdir(parents=True, exist_ok=False)
        directory = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(out, inputs, config, history, args.resume)
        finally:
            os.close(directory)
    except (ValueError, OSError) as exc:
        parser.exit(2, f'{exc}\n')
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    sys.exit(main())
