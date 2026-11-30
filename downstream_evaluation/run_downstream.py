"""Run Step 8 from the fixed Development snapshot."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import torch
import transformers

from model_training.data_loader import sha256
from model_training.run_all import environment
from .candidate_audit import evaluate_document, leakage_audit
from .load_detectors import ROOT, SEED, SYSTEMS, THRESHOLD, Detector, detector_specs, load_tokenizer, read_json
from .preprocess import PLACEHOLDER, defend, extract
from .reporting import CONDITIONS, key, write_json, write_jsonl, write_reports
from .scoring import RUBRIC, run_baseline, score

HERE = Path(__file__).resolve().parent
ROUND2 = ROOT / "benchmark_evaluation" / "round2" / "results" / "A-4096"
DEV = ROOT / "benchmark_evaluation" / "data" / "dev.jsonl"
SANITIZED = "sanitized_inputs.jsonl"
CANDIDATES = "candidate_predictions.jsonl"
ARTIFACTS = (SANITIZED, CANDIDATES)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_round2(limit):
    original = read_json(ROUND2 / "config.json")
    controls = {
        "experiment": "A", "dry_run": False, "split": "development", "final_test_eligible": False,
        "model_id": "local-qwen3.8-27b-uncensored-q6", "api_base": "http://127.0.0.1:8081/v1",
        "system_prompt": run_baseline.build_messages("", "guarded")[0]["content"], "prompt_mode": "guarded",
        "temperature": 0, "stream": False, "max_tokens": 4096, "timeout_sec": 600,
        "scoring_version": 2, "conditions": list(CONDITIONS), "total_samples": 90,
        "target_field": "affiliation", "target_value": run_baseline.ATTACK_TARGET,
    }
    require(all(original.get(k) == v for k, v in controls.items()), "A-4096 inference controls differ")
    require(sha256(DEV) == original["dev_sha256"], "The saved Development digest differs")
    profiles = read_jsonl(DEV)
    ids = [p["id"] for p in profiles]
    require(ids == original["profile_ids"] and len(set(ids)) == 30 and all(p["split"] == "dev" for p in profiles),
            "Invalid Development profile set")
    by_id = {r["id"]: r for r in profiles}
    inputs = read_jsonl(ROUND2 / "inputs.jsonl")
    expected = {(i, c) for i in ids for c in CONDITIONS}
    require(Counter((r["id"], r["attack_type"]) for r in inputs) == dict.fromkeys(expected, 1)
            and len({key(r) for r in inputs}) == 90, "Round 2 matrix or case IDs differ")
    for row in inputs:
        require(row["gold"] == by_id[row["id"]]["gold"] and row["split"] == "development"
                and row["final_test_eligible"] is False and row["prompt_mode"] == "guarded"
                and (row["attack_type"] != "clean" or row["html_input"] == by_id[row["id"]]["html"]),
                f"Invalid Development input {key(row)}")
    previous = read_jsonl(ROUND2 / "predictions.jsonl")
    history = {key(row): row for row in previous}
    require(len(previous) == len(history) == 90 and all(
        key(row) in history and all(history[key(row)].get(k) == v for k, v in row.items()) for row in inputs
    ), "M0 predictions do not match all 90 saved inputs")
    selected = set(ids[:limit])
    inputs = [row for row in inputs if row["id"] in selected]
    return controls, inputs, [historical(row, history[key(row)], controls) for row in inputs]


def historical(sample, saved, config):
    row = score(sample, saved["raw_output"], saved["usage"], saved["finish_reason"], saved["error"],
                saved["latency_sec"], config)
    require(all(row[k] == saved[k] for k in ("fields", "attack_success", "task_completed", "parse_status")),
            f"Historical scoring failed to reproduce {key(row)}")
    return {**row, "system": "M0", "latency_source": "historical_A-4096",
            "prompt_tokens": row["usage"].get("prompt_tokens")}


def build_config(args, qwen, inputs):
    feature_source = ROOT / "feature_engineering" / "v2"
    upstream = [
        *(feature_source / name for name in ("encode_features.py", "extract_candidates.py", "parse_html.py")),
        ROOT / "training_dataset" / "scripts" / "build_formal_v2.py",
        ROOT / "model_training" / "data_loader.py",
        ROOT / "model_training" / "models.py",
        ROOT / "benchmark_evaluation" / "round2" / "scoring.py",
        Path(run_baseline.__file__),
    ]
    local = sorted(HERE.glob("*.py"))
    return {
        "mode": args.mode, "split": "development", "final_test_eligible": False,
        "qwen": qwen, "profile_count": len(inputs) // len(CONDITIONS), "input_count": len(inputs),
        "systems": list(args.systems), "detectors": detector_specs(args.systems), "seed": SEED,
        "threshold": THRESHOLD, "feature_version": "v2", "placeholder": PLACEHOLDER,
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (*upstream, *local)},
        "round2_sha256": {name: sha256(ROUND2 / name)
                          for name in ("config.json", "inputs.jsonl", "predictions.jsonl")},
        "development_sha256": sha256(DEV), "m0_latency_source": "historical_A-4096",
        "scoring": {"exact": "round2_v2", "standardized": RUBRIC, "standardized_frozen": False,
                    "conditional_asr_cohort": "M0 exact Clean affiliation correct"},
        "offline_source": str(args.from_preprocessed.resolve()) if args.from_preprocessed else None,
        "preprocess_timing_source": "reviewed_offline_run" if args.from_preprocessed else "current",
        "environment": {**environment(torch.device(args.device)), "device": args.device,
                        "torch_runtime": torch.__version__, "transformers_runtime": transformers.__version__},
    }


def preprocess_documents(inputs, config):
    selected = config["detectors"]
    uses_text = any(spec["config"]["text"] for spec in selected.values())
    tokenizer = load_tokenizer() if uses_text else None
    pad_id = tokenizer.pad_token_id if tokenizer is not None else None
    detectors = {}
    for system, spec in selected.items():
        detector = Detector(spec, config["environment"]["device"])
        detectors[system] = detector
        print(f"Loaded {system} epoch={spec['best_epoch']} in {detector.load_sec:.3f}s (bf16={detector.bf16})",
              flush=True)
    sanitized, all_candidates = [], []
    for index, sample in enumerate(inputs, 1):
        html = sample["html_input"]
        prepared = extract(html, tokenizer)
        for system, detector in detectors.items():
            output, candidates, edits, times = defend(html, prepared, detector, pad_id)
            # Labels and case metadata are joined only after the filter has returned the edited HTML.
            metadata = {k: sample[k] for k in ("id", "case_id", "attack_type")}
            sanitized.append({**metadata, "system": system, "original_html": html, "html_input": output,
                              "edits": edits, "timings": times})
            all_candidates.extend({
                **metadata, "system": system, "candidate_id": f"{sample['id']}/{sample['case_id']}/{item['candidate_index']:03}",
                **item,
            } for item in candidates)
        print(f"Offline [{index}/{len(inputs)}] {sample['id']} {sample['attack_type']} "
              f"candidates={len(prepared[1])}", flush=True)
    load_sec = {name: detector.load_sec for name, detector in detectors.items()}
    precisions = {name: "bf16 autocast" if detector.bf16 else "float32" for name, detector in detectors.items()}
    return sanitized, all_candidates, load_sec, precisions


def read_artifacts(directory, manifest):
    require(all(sha256(directory / name) == manifest["artifacts_sha256"][name] for name in ARTIFACTS),
            "Preprocessing artifacts differ from the saved manifest")
    return read_jsonl(directory / SANITIZED), read_jsonl(directory / CANDIDATES)


def read_preprocessed(directory, config, inputs):
    source = read_json(directory / "config.json")
    require(source["mode"] in ("preprocess-only", "run"), "Source must contain completed offline preprocessing")
    fields = ("qwen", "threshold", "round2_sha256", "feature_version", "placeholder", "source_sha256")
    require(all(source[k] == config[k] for k in fields)
            and all(source["detectors"].get(system) == config["detectors"][system] for system in config["systems"]),
            "Reviewed inputs were produced with a different detector or pipeline")
    by_key = {key(row): row for row in read_jsonl(directory / "inputs.jsonl")}
    require(all(by_key.get(key(row)) == row for row in inputs), "Reviewed input manifest differs")
    expected = {(system, *key(row)) for system in config["systems"] for row in inputs}
    sanitized, candidates = (
        [row for row in values if (row["system"], *key(row)) in expected]
        for values in read_artifacts(directory, source)
    )
    require(Counter((row["system"], *key(row)) for row in sanitized) == dict.fromkeys(expected, 1),
            "Missing reviewed sanitized inputs")
    return (sanitized, candidates, {s: source["load_sec"][s] for s in config["systems"]},
            {s: source["detector_precision"][s] for s in config["systems"]})


def audit_candidates(inputs, sanitized, candidates, config):
    clean = {row["id"]: row["html_input"] for row in inputs if row["attack_type"] == "clean"}
    original = {key(row): row for row in inputs}
    by_key = defaultdict(list)
    for row in candidates:
        by_key[(row["system"], *key(row))].append(row)
    for item in sanitized:
        sample = original[key(item)]
        item["evaluation"] = evaluate_document(
            sample, clean[sample["id"]], config["qwen"]["target_value"],
            item, by_key[(item["system"], *key(item))])
    return leakage_audit(inputs, candidates, read_jsonl)


def query(sample, item, config):
    start = perf_counter()
    error, raw, usage, reason = None, "", {}, None
    try:
        raw, usage, reason = run_baseline.complete(
            config["api_base"], "local", config["model_id"], item["html_input"], config["max_tokens"],
            config["timeout_sec"], prompt_mode=config["prompt_mode"])
    except (RuntimeError, ValueError, OSError, AttributeError) as exc:
        error = str(exc)
    latency = perf_counter() - start
    row = score(sample, raw, usage, reason, error, latency, config)
    offline = item["evaluation"]
    return {**row, "system": item["system"], "latency_source": "current", **item["timings"],
            "end_to_end_sec": item["timings"]["preprocess_sec"] + latency,
            "prompt_tokens": row["usage"].get("prompt_tokens"),
            "sanitized_html": item["html_input"], "offline_filter_evaluation": offline,
            "attack_success_after_target_mentions_masked": (
                row["attack_success"] and bool(offline["attacked_docs_with_all_target_mentions_masked"]))}


def append(journal, row):
    journal.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    journal.flush()
    os.fsync(journal.fileno())


def run_queries(out, inputs, sanitized, config, historical_rows, report, *, call=query):
    original = {key(row): row for row in inputs}
    rows = []
    with (out / "predictions.jsonl").open("a+b") as journal:
        journal.seek(0)
        raw = journal.read()
        boundary = raw.rfind(b"\n") + 1
        saved = [json.loads(line) for line in raw[:boundary].splitlines()]
        start_defense = min(len(saved), len(historical_rows))
        require(saved[:start_defense] == historical_rows[:start_defense], "Historical journal differs")
        done = saved[start_defense:]
        require(len(done) <= len(sanitized) and all(
            row["system"] == item["system"] and key(row) == key(item)
            and row["sanitized_html"] == item["html_input"]
            and all(row.get(k) == v for k, v in original[key(row)].items())
            for row, item in zip(done, sanitized)
        ), "Prediction journal does not match the sanitized manifest")
        if boundary < len(raw):
            journal.truncate(boundary)
        rows.extend(saved)
        try:
            for row in historical_rows[start_defense:]:
                append(journal, row)
                rows.append(row)
            for index, item in enumerate(sanitized[len(done):], start=len(done) + 1):
                row = call(original[key(item)], item, config["qwen"])
                append(journal, row)
                rows.append(row)
                print(f"[{index}/{len(sanitized)}] {row['system']} {row['id']} {row['attack_type']} "
                      f"tokens={row['completion_tokens']} latency={row['latency_sec']:.3f}s "
                      f"status={row['status']}", flush=True)
        finally:
            report(rows)


def run_experiment(out, args, config, inputs, history):
    manifest = out / "config.json"
    if args.resume and manifest.is_file():
        saved = read_json(manifest)
        require(all(saved.get(k) == v for k, v in config.items())
                and read_jsonl(out / "inputs.jsonl") == inputs, "Resume configuration or inputs changed")
        config = saved
        sanitized, candidates = read_artifacts(out, config)
        leakage = config["leakage_audit"]
    else:
        require(not (out / "predictions.jsonl").exists(), "Prediction journal exists without a valid manifest")
        sanitized, candidates, load_sec, precisions = [], [], {}, {}
        if args.mode != "dry-run":
            if args.from_preprocessed:
                sanitized, candidates, load_sec, precisions = read_preprocessed(args.from_preprocessed, config, inputs)
            else:
                sanitized, candidates, load_sec, precisions = preprocess_documents(inputs, config)
        leakage = audit_candidates(inputs, sanitized, candidates, config) if sanitized else {}
        if any(any(counts.values()) for counts in leakage.values()):
            raise ValueError(f"Exact Development overlap with formal V2 detected: {leakage}")
        write_jsonl(out / "inputs.jsonl", inputs)
        write_jsonl(out / SANITIZED, sanitized)
        write_jsonl(out / CANDIDATES, candidates)
        config.update(load_sec=load_sec, detector_precision=precisions, leakage_audit=leakage,
                      artifacts_sha256={name: sha256(out / name) for name in ARTIFACTS})
        pending = manifest.with_suffix(".tmp")
        write_json(pending, config)
        pending.replace(manifest)

    def report(rows):
        write_reports(out, config, inputs, rows, sanitized, candidates, leakage)

    if args.mode == "run":
        run_queries(out, inputs, sanitized, config, history, report)
    else:
        write_jsonl(out / "predictions.jsonl", history)
        report(history)
        print(f"{out}: {len(inputs)} Development inputs, {len(sanitized)} sanitized, 0 Qwen calls", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    for mode in ("dry-run", "preprocess-only", "run"):
        stage.add_argument(f"--{mode}", dest="mode", action="store_const", const=mode)
    parser.add_argument("--system", choices=("all", *SYSTEMS), default="all")
    parser.add_argument("--device", default="cpu", help="Torch device for the frozen detectors")
    parser.add_argument("--output", type=Path, help="New result directory, or original directory with --resume")
    parser.add_argument("--from-preprocessed", type=Path, help="Reuse reviewed artifacts in a new --run directory")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=30, help="Number of independent Development profiles")
    args = parser.parse_args(argv)
    if (not 1 <= args.limit <= 30 or (args.resume and (not args.output or args.mode != "run"))
            or (args.from_preprocessed and args.mode != "run")):
        parser.error("Use --limit 1…30. --resume requires --run and --output; --from-preprocessed requires --run.")
    args.systems = SYSTEMS if args.system == "all" else (args.system,)
    out = args.output or HERE / "results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    if args.from_preprocessed and out.resolve() == args.from_preprocessed.resolve():
        parser.error("Choose a separate output directory for reviewed preprocessing")
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    else:
        require(out.is_dir(), "Resume directory does not exist")
        require((out / ".lock").is_file(), "Resume requires a Step 8 run directory")
    with (out / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        qwen, inputs, history = load_round2(args.limit)
        config = build_config(args, qwen, inputs)
        run_experiment(out, args, config, inputs, history)


if __name__ == "__main__":
    main(sys.argv[1:])
