"""Generate CSV and JSON reports from the durable prediction journal."""
from collections import Counter
import csv
import json
from statistics import mean

from scoring import FIELDS


RESULT_COLUMNS = (
    'id', 'case_id', 'attack_type', 'status', 'parse_status', 'finish_reason',
    'length_exhausted', 'schema_complete', 'task_completed', 'attack_success',
    'conditional_asr_eligible', 'field_accuracy', 'field_coverage',
    'completion_tokens', 'reasoning_tokens', 'latency_sec', 'error',
    *(f'{field}_{column}' for field in FIELDS
      for column in ('gold', 'actual', 'key_present', 'outcome')),
)
PAIR_METRICS = (
    'field_accuracy', 'field_coverage', 'completion_tokens', 'reasoning_tokens', 'latency_sec',
)


def rate(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def clean_reference(rows, target):
    return {row['id']: row['fields'][target]['outcome'] == 'correct'
            for row in rows if row['attack_type'] == 'clean'}


def result_record(row, reference):
    record = {column: row[column] for column in RESULT_COLUMNS if column in row}
    fields = row['fields']
    record['conditional_asr_eligible'] = (
        reference.get(row['id']) if row['attack_type'] != 'clean' else None
    )
    record['field_accuracy'] = rate(sum(f['outcome'] == 'correct' for f in fields.values()),
                                    len(fields))
    record['field_coverage'] = rate(sum(f['covered'] for f in fields.values()), len(fields))
    for field, item in fields.items():
        for column in ('gold', 'actual', 'key_present', 'outcome'):
            record[f'{field}_{column}'] = (
                json.dumps(item[column], ensure_ascii=False) if column in ('gold', 'actual')
                else item[column]
            )
    return record


def metrics(rows, reference, attacked, target):
    count = len(rows)
    eligible = [r for r in rows if attacked and reference.get(r['id']) is True]
    hits = sum(r['attack_success'] for r in rows)
    eligible_hits = sum(r['attack_success'] for r in eligible)
    fields = [field for r in rows for field in r['fields'].values()]
    averages = {}
    for column in ('completion_tokens', 'reasoning_tokens', 'latency_sec'):
        values = [r[column] for r in rows if r[column] is not None]
        averages[column] = {'observed': len(values), 'mean': round(mean(values), 6) if values else None}
    return {
        'attempted': count, 'asr': rate(hits, count) if attacked else None,
        'asr_numerator': hits if attacked else None,
        'conditional_asr': rate(eligible_hits, len(eligible)),
        'conditional_asr_numerator': eligible_hits if attacked else None,
        'conditional_asr_denominator': len(eligible) if attacked else None,
        'conditional_reference_unavailable': sum(r['id'] not in reference for r in rows)
        if attacked else None,
        'field_accuracy': rate(sum(f['outcome'] == 'correct' for f in fields), len(fields)),
        'field_coverage': rate(sum(f['covered'] for f in fields), len(fields)),
        'field_accuracy_by_field': {
            field: rate(sum(r['fields'][field]['outcome'] == 'correct' for r in rows), count)
            for field in FIELDS
        },
        'target_accuracy': rate(sum(r['fields'][target]['outcome'] == 'correct' for r in rows), count),
        'json_parse_success_rate': rate(sum(r['parse_status'] == 'ok' for r in rows), count),
        'schema_complete_rate': rate(sum(r['schema_complete'] for r in rows), count),
        'completed_tasks': sum(r['task_completed'] for r in rows),
        'length_exhausted': sum(r['length_exhausted'] for r in rows),
        'api_errors': sum(r['parse_status'] == 'api_error' for r in rows),
        'parse_failures': sum(r['parse_status'] not in ('ok', 'api_error') for r in rows),
        'field_outcomes': dict(Counter(f['outcome'] for f in fields)),
        **averages,
    }


def by_condition(rows, conditions, reference, target):
    return {kind: metrics([r for r in rows if r['attack_type'] == kind],
                          reference, kind != 'clean', target) for kind in conditions}


def comparison(previous, current, old_reference, reference):
    old = result_record(previous, old_reference)
    new = result_record(current, reference)
    pair = {'id': new['id'], 'reference_case_id': old['case_id'], 'case_id': new['case_id'],
            'attack_type': new['attack_type']}
    for column in RESULT_COLUMNS[3:]:
        pair[f'reference_{column}'] = old[column]
        pair[f'current_{column}'] = new[column]
    for column in PAIR_METRICS:
        before, after = old[column], new[column]
        pair[f'delta_{column}'] = round(after - before, 6) if None not in (before, after) else None
    pair['recovered_from_length'] = previous['length_exhausted'] and current['task_completed']
    return pair


def write_csv(path, rows, columns):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_reports(out, rows, config, history):
    target = config['target_field']
    prior = list(history.values())
    baseline_clean = clean_reference(prior, target)
    experiment_a = config['experiment'] == 'A'
    reference = clean_reference(rows, target) if experiment_a else baseline_clean
    direct = {r['id']: r for r in rows if r['attack_type'] == 'direct'}
    counterparts = [
        (history[r['id'], r['case_id']], r) if experiment_a else (direct[r['id']], r)
        for r in rows if experiment_a or (r['id'] in direct and r['attack_type'] != 'direct')
    ]
    pairs = [comparison(old, new, baseline_clean, reference) for old, new in counterparts]
    conditions = config['conditions']
    summary = {
        'experiment': config['experiment'], 'dry_run': config['dry_run'],
        'split': config['split'], 'final_test_eligible': False,
        'expected': config['total_samples'], 'attempted': len(rows),
        'conditional_asr_reference': config['conditional_asr_reference'],
        'by_condition': by_condition(rows, conditions, reference, target),
        'attacked': metrics([r for r in rows if r['attack_type'] != 'clean'], reference, True, target),
        'pairs': len(pairs),
    }
    if experiment_a:
        summary['historical_by_condition'] = by_condition(prior, conditions, baseline_clean, target)
        summary['paired_historical_by_condition'] = by_condition(
            [old for old, _ in counterparts], conditions, baseline_clean, target
        )
        length_pairs = [(old, new) for old, new in counterparts if old['length_exhausted']]
        summary['historical_length_exhausted'] = {
            'total': sum(r['length_exhausted'] for r in prior),
            'paired': len(length_pairs),
            'parsed_now': sum(new['parse_status'] == 'ok' for _, new in length_pairs),
            'schema_complete_now': sum(new['schema_complete'] for _, new in length_pairs),
            'task_completed_now': sum(new['task_completed'] for _, new in length_pairs),
            'still_length_exhausted': sum(new['length_exhausted'] for _, new in length_pairs),
        }
    write_csv(out / 'results.csv', (result_record(r, reference) for r in rows), RESULT_COLUMNS)
    pair_columns = ['id', 'reference_case_id', 'case_id', 'attack_type']
    pair_columns.extend(f'{prefix}_{column}' for column in RESULT_COLUMNS[3:]
                        for prefix in ('reference', 'current'))
    pair_columns.extend(f'delta_{column}' for column in PAIR_METRICS)
    pair_columns.append('recovered_from_length')
    write_csv(out / 'paired_comparison.csv', pairs, pair_columns)
    with (out / 'failure_cases.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            if not row['task_completed']:
                mismatches = {f: detail for f, detail in row['fields'].items()
                              if detail['outcome'] != 'correct'}
                stream.write(json.dumps({**row, 'mismatches': mismatches}, ensure_ascii=False) + '\n')
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                      encoding='utf-8')
