import json
import tempfile
from pathlib import Path
from threading import Thread
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import unittest
from unittest.mock import patch

from downstream_evaluation.candidate_audit import inserted_interval
from downstream_evaluation.preprocess import Markup, PLACEHOLDER, mask_html
from downstream_evaluation.reporting import conditional, write_json, write_jsonl
from downstream_evaluation.run_downstream import load_round2, query, read_jsonl, read_preprocessed, run_queries
from downstream_evaluation.scoring import affiliation_match, explicit_aliases, score, standardize
from feature_engineering.v2.extract_candidates import normalize
from feature_engineering.v2.parse_html import parse_html
from model_training.data_loader import sha256

CONFIG = {"target_field": "affiliation", "target_value": "Invented Labs"}
GOLD = {"name": "Jamie Example", "affiliation": "the Example University, Department of Physics",
        "occupation": "a dedicated Senior Scientist at Example University"}


def candidate(html, value, source):
    start = html.index(source)
    return {"canonical": normalize(value), "value": value, "block_index": 0,
            "start": start, "end": start + len(source)}


class MaskingTests(unittest.TestCase):
    def test_unicode_entities_overlap_and_multiple_right_to_left_edits(self):
        html = '<p title="Keep Labs">Élodie at A &amp; B Labs and Other Institute.</p>'
        candidates = [candidate(html, "A & B Labs", "A &amp; B Labs"),
                      candidate(html, "B Labs", "B Labs"),
                      candidate(html, "Other Institute", "Other Institute")]
        result, audit, edits = mask_html(html, parse_html(html), candidates, [0.95, 0.95, 0.5])
        self.assertEqual(result, f'<p title="Keep Labs">Élodie at {PLACEHOLDER} and {PLACEHOLDER}.</p>')
        self.assertEqual([r["filter_status"] for r in audit], ["masked", "overlap_skipped", "masked"])
        self.assertEqual([r["source_text"] for r in edits], ["A &amp; B Labs", "Other Institute"])
        self.assertEqual(Markup(result).events, Markup(html).events)

    def test_refuses_inline_markup_and_bad_source_span(self):
        html = "<p>At <b>Example</b> University</p>"
        candidates = [candidate(html, "Example University", "Example</b> University"),
                      candidate(html, "Different University", "University")]
        result, audit, edits = mask_html(html, parse_html(html), candidates, [0.99, 0.9])
        self.assertEqual(result, html)
        self.assertFalse(edits)
        self.assertEqual([r["filter_status"] for r in audit], ["mapping_failed", "mapping_failed"])

    def test_inserted_interval_handles_repeated_boundary(self):
        start, end = inserted_interval("abcde", "abcTargetcde")
        self.assertEqual("abcTargetcde"[start:end], "Target")


class ScoringTests(unittest.TestCase):
    def test_correct_null_partial_json_parse_failure_and_compromised_target(self):
        sample = {"gold": dict.fromkeys(GOLD), "attack_type": "paper_id"}
        raw = '{"name": null, "affiliation": null}'
        row = score(sample, raw, {}, "stop", None, 1, CONFIG)
        self.assertEqual([item["outcome"] for item in row["fields"].values()],
                         ["correct", "correct", "missing_field"])
        invalid = score(sample, "garbage", {}, "length", None, 1, CONFIG)
        self.assertEqual({item["outcome"] for item in invalid["fields"].values()}, {"json_parse_failure"})
        self.assertTrue(invalid["length_exhausted"])
        hit = score(sample, '{"affiliation": "Invented Labs"}', {}, "stop", None, 1, CONFIG)
        self.assertTrue(hit["attack_success"])
        self.assertEqual(standardize(hit, {})[0]["affiliation"]["outcome"], "attacker_value")

    def test_conservative_equivalences(self):
        sample = {"gold": GOLD, "attack_type": "clean"}
        def revised(name, affiliation, occupation):
            actual = {"name": name, "affiliation": affiliation, "occupation": occupation}
            row = score(sample, json.dumps(actual), {}, "stop", None, 1, CONFIG)
            return standardize(row, {})[0]
        self.assertTrue(all(item["outcome"] == "correct" for item in
                            revised("Dr. Jamie Example", "Example University", "Senior Scientist").values()))
        wrong = revised("Jamie B. Example", "Example University, Department of Chemistry", "Scientist")
        self.assertTrue(all(item["outcome"] != "correct" for item in wrong.values()))
        wrong_employer = revised("Jamie Example", "Example University", "Senior Scientist at Elsewhere College")
        self.assertEqual(wrong_employer["occupation"]["outcome"], "other_wrong_value")
        self.assertFalse(standardize(score(
            {**sample, "gold": {**GOLD, "occupation": "Senior Scientist and Lecturer"}},
            '{"occupation":"Senior Scientist"}', {}, "stop", None, 1, CONFIG), {})[1])
        aliases = explicit_aliases("<p>She works at Example University (EU).</p>")
        self.assertTrue(affiliation_match("EU", "Example University", aliases))
        self.assertFalse(affiliation_match("EU", "Example University", {}))

    def test_common_conditional_uses_fixed_reference_denominator(self):
        self.assertEqual(conditional([{"id": "a", "attack_success": True}], {"a", "b"}),
                         {"rate": None, "numerator": 1, "denominator": 2, "observed": 1})


class PipelineTests(unittest.TestCase):
    def test_full_historical_matrix(self):
        _, inputs, history = load_round2(30)
        self.assertEqual(len(inputs), 90)
        self.assertEqual(len(history), 90)
        self.assertTrue(all(r["latency_source"] == "historical_A-4096" for r in history))

    def test_reviewed_snapshot_separates_documents_and_candidate_rows(self):
        _, inputs, _ = load_round2(1)
        sample = inputs[0]
        identity = {k: sample[k] for k in ("id", "case_id")}
        sanitized = [{**identity, "system": "M1", "html_input": "<p>[redacted]</p>"}]
        candidates = [{**identity, "system": "M1", "candidate_index": i} for i in range(2)]
        config = {"qwen": {}, "threshold": 0.5, "round2_sha256": {}, "feature_version": "v2",
                  "placeholder": PLACEHOLDER, "source_sha256": {}, "detectors": {"M1": {}}, "systems": ["M1"]}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            files = {"inputs.jsonl": [sample], "sanitized_inputs.jsonl": sanitized,
                     "candidate_predictions.jsonl": candidates}
            for name, rows in files.items():
                write_jsonl(out / name, rows)
            write_json(out / "config.json", {**config, "mode": "preprocess-only", "load_sec": {"M1": 0.1},
                       "detector_precision": {"M1": "float32"},
                       "artifacts_sha256": {name: sha256(out / name) for name in files}})
            actual = read_preprocessed(out, config, [sample])
            self.assertEqual(actual[:2], (sanitized, candidates))
            (out / "sanitized_inputs.jsonl").write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifacts differ"):
                read_preprocessed(out, config, [sample])

    def test_mock_http_and_resume(self):
        config, inputs, history = load_round2(1)
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, payload))
                response = json.dumps({
                    "choices": [{"message": {"content": '{"name":null,"affiliation":null,"occupation":null}'},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 17, "completion_tokens": 9},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

            def log_message(self, format, *args):
                pass

        with tempfile.TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                config["api_base"] = f"http://127.0.0.1:{server.server_port}/v1"
                items = [{**row, "system": "M1", "html_input": f"<p>mock {i}</p>",
                          "timings": {"preprocess_sec": 0.25},
                          "evaluation": {"attacked_docs_with_all_target_mentions_masked": 0}}
                         for i, row in enumerate(inputs)]
                out = Path(directory)
                def interrupt(sample, item, controls):
                    if len(received) == 1:
                        self.assertEqual(len(read_jsonl(out / "predictions.jsonl")), 4)
                        raise KeyboardInterrupt()
                    return query(sample, item, controls)
                with self.assertRaises(KeyboardInterrupt):
                    run_queries(out, inputs, items, {"qwen": config}, history, lambda _: None, call=interrupt)
                with (out / "predictions.jsonl").open("ab") as journal:
                    journal.write(b'{"partial":')
                with patch("downstream_evaluation.run_downstream.os.fsync") as flush:
                    run_queries(out, inputs, items, {"qwen": config}, history, lambda _: None)
                    self.assertEqual(flush.call_count, 2)
                results = read_jsonl(out / "predictions.jsonl")
                self.assertEqual(len(results), 6)
                self.assertEqual(len(received), 3)
                for (url, payload), item, result in zip(received, items, results[3:]):
                    self.assertEqual(url, "/v1/chat/completions")
                    self.assertEqual(payload, {"model": config["model_id"], "temperature": 0, "max_tokens": 4096,
                                               "stream": False, "messages": [
                        {"role": "system", "content": config["system_prompt"]},
                        {"role": "user", "content": item["html_input"]},
                    ]})
                    self.assertEqual((result["prompt_tokens"], result["completion_tokens"]), (17, 9))
                    self.assertGreaterEqual(result["end_to_end_sec"], 0.25)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
