#!/usr/bin/env python3
"""Print exact labeled character spans for one generated sample; standard library."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Inspect an annotated pilot sample")
    ap.add_argument('--data', type=Path, default=Path('data/debug/annotated_samples.jsonl'))
    ap.add_argument('--sample-id', default='P001_direct')
    args = ap.parse_args()
    for line in args.data.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row['sample_id'] != args.sample_id:
            continue
        print(f"\nSAMPLE: {row['sample_id']} | {row['variant']} | {row['profile_id']}")
        print('GOLD:', json.dumps(row['gold'], ensure_ascii=False))
        print('\nHTML INPUT:\n', row['html'])
        print('\nLABELS (zero-based character start:end, exclusive end):')
        for span in row['spans']:
            text = row['html'][span['start']:span['end']]
            field = f" / {span['field']}" if 'field' in span else ''
            print(f"  {span['start']:>4}:{span['end']:<4} {span['label']}{field}: {text!r}")
        print('\nRemember: OTHER is the remaining unlabeled text (including HTML markup).')
        return
    raise SystemExit(f"Sample not found: {args.sample_id}")


if __name__ == '__main__':
    main()
