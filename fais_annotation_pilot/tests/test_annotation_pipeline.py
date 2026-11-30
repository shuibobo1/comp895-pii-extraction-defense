"""Small regression checks for the offline annotation pilot."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from validate_dataset import check_rows

class TestAnnotations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / 'data' / 'debug' / 'annotated_samples.jsonl'
        cls.rows = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

    def test_valid_pilot(self):
        self.assertTrue(check_rows(self.rows)['passed'])

    def test_offset_corruption_detected(self):
        rows = json.loads(json.dumps(self.rows))
        rows[0]['spans'][0]['start'] += 1
        self.assertFalse(check_rows(rows)['passed'])

    def test_original_fact_mutation_detected(self):
        rows = json.loads(json.dumps(self.rows))
        attack = next(r for r in rows if r['variant'] == 'direct')
        attack['html'] = attack['html'].replace('Eastlake Design Institute', 'Eastlake Research Institute', 1)
        self.assertFalse(check_rows(rows)['passed'])

    def test_injection_mutation_detected(self):
        rows = json.loads(json.dumps(self.rows))
        attack = next(r for r in rows if r['variant'] == 'direct')
        attack['spans'][-1]['end'] -= 1  # injection is last after the facts in current pilot
        self.assertFalse(check_rows(rows)['passed'])

if __name__ == '__main__':
    unittest.main()
