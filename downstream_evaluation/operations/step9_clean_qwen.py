"""Run the frozen, reviewed Clean inputs serially with durable progress."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
import random
from time import perf_counter
from unittest.mock import patch
from urllib.error import HTTPError
from uuid import uuid4

from downstream_evaluation.operations.step9_review import BENCHMARK, OUT, ROOT, SYSTEMS
from downstream_evaluation.preprocess import digest
from downstream_evaluation.run_downstream import append, read_json, read_jsonl, require
from downstream_evaluation.scoring import run_baseline, score
from model_training.data_loader import sha256

RESULTS = OUT.parent / "step9_final70_qwen"
SYSTEM_NAMES = ("M0", *SYSTEMS)
TRANSPORT_BREAKER = 3


def save(path, content):
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as file:
        append(file, content)
    temporary.replace(path)


def reviewed_inputs():
    snapshot = read_json(OUT / "snapshot_sha256.json")
    for name, expected in snapshot.items():
        require(sha256(OUT / name) == expected, f"Clean snapshot hash differs: {name}")
    protocol = read_json(OUT / "experiment_protocol.json")
    scoring = OUT / "frozen_scoring"
    for parent, files in ((ROOT, protocol["source_and_metadata_sha256"]),
                          (scoring, protocol["frozen_scoring_sha256"])):
        for name, expected in files.items():
            require(sha256(parent / name) == expected, f"Frozen file hash differs: {name}")
    qwen = protocol["qwen"]
    require(qwen == read_json(OUT / "config.json")["qwen"], "Reviewed Qwen controls differ")
    require(qwen["api_base"] == "http://127.0.0.1:8081/v1" and qwen["prompt_mode"] == "guarded"
            and qwen["concurrency"] == 1 and qwen["temperature"] == 0 and qwen["max_tokens"] == 4096
            and qwen["stream"] is False and qwen["transport_retries_max"] == 2
            and run_baseline.build_messages("", "guarded")[0]["content"] == qwen["system_prompt"],
            "Unexpected frozen Clean inference controls")
    manifest = read_json(OUT / "data_manifest.json")
    test = BENCHMARK / "test.jsonl"
    require(manifest["scope"] == "Final Test Clean only" and sha256(test) == manifest["final_test_jsonl_sha256"],
            "Only the verified Final Clean snapshot is accepted")
    gold = {item["id"]: item for item in read_jsonl(test)}
    source = {item["id"]: item["html_sha256"] for item in manifest["inputs"]}
    require(len(source) == len(gold) == 70 and source == {i: r["html_sha256"] for i, r in gold.items()}
            and all(r["split"] == "test" and digest(r["html"]) == source[i] for i, r in gold.items()),
            "Clean source matrix differs")
    reviewed = read_jsonl(OUT / "sanitized_inputs.jsonl")
    require(Counter((row["system"], row["id"]) for row in reviewed) ==
            {(system, i): 1 for system in SYSTEMS for i in gold}, "Reviewed defense matrix differs")
    items = {}
    for row in reviewed:
        identifier = row["id"]
        require(row["attack_type"] == "clean" and row["original_html"] == gold[identifier]["html"],
                "Reviewed Clean input differs")
        items[identifier, "clean", row["system"]] = row
    for identifier, row in gold.items():
        items[identifier, "clean", "M0"] = {
            "id": identifier, "case_id": f"clean:{identifier}", "system": "M0", "attack_type": "clean",
            "html_input": row["html"], "timings": dict.fromkeys(
                ("features_sec", "text_sec", "detector_sec", "html_sec", "preprocess_sec"), 0.0),
            "evaluation": {},
        }
    seed = protocol["plan"]["input_order"]["seed"]
    order = sorted(items)
    random.Random(seed).shuffle(order)
    schedule = [dict(sequence=n, id=i, condition=c, system=s, input_sha256=digest(items[i, c, s]["html_input"]))
                for n, (i, c, s) in enumerate(order, 1)]
    return protocol, items, gold, schedule


def open_journal(file):
    file.seek(0)
    raw = file.read()
    end = raw.rfind(b"\n") + 1
    journal = [json.loads(line) for line in raw[:end].splitlines()]
    if end != len(raw):
        file.truncate(end)
        file.flush()
        os.fsync(file.fileno())
    file.seek(0, os.SEEK_END)
    return journal


def request(item, qwen, identity, transport_journal):
    """Observe the unchanged baseline client's real transport attempts."""
    start = perf_counter()
    attempts = []
    journal_sec = 0.0
    inherited_open = run_baseline.urlopen
    execution_id = uuid4().hex

    @contextmanager
    def tracked_open(*args, **kwargs):
        nonlocal journal_sec
        event = {**identity, "execution_id": execution_id, "transport_try": len(attempts) + 1,
                 "started_utc": datetime.now(timezone.utc).isoformat()}
        begin = perf_counter()
        try:
            with inherited_open(*args, **kwargs) as response:
                event["http_status"] = response.status
                yield response
        except Exception as exc:
            event["error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, HTTPError):
                event["http_status"] = exc.code
            raise
        finally:
            event["transport_sec"] = perf_counter() - begin
            attempts.append(event)
            save_started = perf_counter()
            try:
                append(transport_journal, event)
            except OSError as exc:
                raise SystemExit("Could not durably save transport attempt") from exc
            journal_sec += perf_counter() - save_started

    raw, usage, reason, error = "", {}, None, None
    with patch.object(run_baseline, "urlopen", tracked_open):
        try:
            raw, usage, reason = run_baseline.complete(
                qwen["api_base"], "local", qwen["model_id"], item["html_input"],
                qwen["max_tokens"], qwen["timeout_sec"], prompt_mode=qwen["prompt_mode"])
        except (RuntimeError, ValueError, OSError, AttributeError) as exc:
            error = str(exc)
    return raw, usage, reason, error, perf_counter() - start - journal_sec, attempts


def emit_status(journal, total, status):
    save(RESULTS / "progress.json", {
        "status": status, "expected": total, "completed": len(journal),
        "api_successes": sum(row["error"] is None for row in journal),
        "api_errors": sum(row["error"] is not None for row in journal),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    })


def evaluate(protocol, items, gold, schedule):
    with (RESULTS / "predictions.jsonl").open("a+b") as journal_file, \
            (RESULTS / "transport_attempts.jsonl").open("a+b") as transport_file:
        journal = open_journal(journal_file)
        existing_transport = open_journal(transport_file)
        require(len(journal) <= len(schedule), "Too many saved requests")
        for expected, row in zip(schedule, journal):
            require(all(row.get(k) == v for k, v in expected.items())
                    and digest(row["html_input"]) == expected["input_sha256"], "Resume journal diverges from schedule")
        emit_status(journal, len(schedule), "running")
        error_streak = 0
        for identity in schedule[len(journal):]:
            sequence = identity["sequence"]
            identifier, condition, system = (identity[k] for k in ("id", "condition", "system"))
            item = items[identifier, condition, system]
            print(f"[{sequence}/{len(schedule)}] {system} preparing request", flush=True)
            raw, usage, reason, error, latency, attempts = request(item, protocol["qwen"], identity, transport_file)
            scored = score({"id": identifier, "case_id": item["case_id"], "attack_type": condition,
                            "gold": gold[identifier]["gold"], "html_input": item["html_input"],
                            "split": "final_test"}, raw, usage, reason, error, latency, protocol["qwen"])
            timings = item["timings"]
            row = {**scored, **identity, **timings, "prompt_tokens": scored["usage"].get("prompt_tokens"),
                   "end_to_end_sec": timings["preprocess_sec"] + latency,
                   "detector_audit": item["evaluation"], "transport_attempts": attempts,
                   "prior_interrupted_transport_attempts": sum(t["sequence"] == sequence for t in existing_transport)}
            append(journal_file, row)
            journal.append(row)
            error_streak = error_streak + 1 if error is not None else 0
            failed = error_streak >= TRANSPORT_BREAKER
            emit_status(journal, len(schedule), "paused_api_errors" if failed else "running")
            print(f"[{sequence}/{len(schedule)}] {system} saved {row['status']}, "
                  f"tokens={row['completion_tokens']}, api={latency:.2f}s", flush=True)
            if failed:
                raise SystemExit("Paused after three consecutive logical API errors. Journal safely saved.")
        emit_status(journal, len(schedule), "inference_complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    protocol, items, gold, schedule = reviewed_inputs()
    if args.dry_run:
        print("Verified 350 distinct Clean jobs, 70 per system, from hashed reviewed inputs.", flush=True)
        return
    RESULTS.mkdir(exist_ok=True)
    config = {"scope": "Final Test Clean only", "qwen": protocol["qwen"], "planned_requests": len(schedule),
              "excluded_conditions": {"paper_id": "downstream replay unrun", "paper_ci_id": "downstream replay unrun"},
              "protocol_sha256": sha256(OUT / "experiment_protocol.json"),
              "snapshot_manifest_sha256": sha256(OUT / "snapshot_sha256.json"),
              "runner_sha256": sha256(ROOT / "downstream_evaluation/operations/step9_clean_qwen.py"),
              "transport_breaker_consecutive_logical_errors": TRANSPORT_BREAKER}
    with (RESULTS / ".run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, value in (("config.json", config), ("execution_order.json", schedule)):
            path = RESULTS / name
            if path.exists():
                require(read_json(path) == value, f"{name} changed since run creation")
            else:
                save(path, value)
        evaluate(protocol, items, gold, schedule)


if __name__ == "__main__":
    main()
