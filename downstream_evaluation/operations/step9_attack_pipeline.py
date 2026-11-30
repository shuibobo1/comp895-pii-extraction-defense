"""Step 9 Final Test 70 attacked-condition offline audit, Qwen run, and combined 1,050-sample report."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import random
from statistics import mean, median
import sys

import numpy as np
import torch
import transformers

from downstream_evaluation.candidate_audit import summarize_candidates
from downstream_evaluation.load_detectors import ROOT, SEED, SYSTEMS, THRESHOLD, detector_specs
from downstream_evaluation.operations.step9_clean_qwen import (
    SYSTEM_NAMES, TRANSPORT_BREAKER, open_journal, request, save,
)
from downstream_evaluation.operations.step9_review import BENCHMARK, EPOCHS, OUT as CLEAN_REVIEW
from downstream_evaluation.preprocess import PLACEHOLDER, digest
from downstream_evaluation.reporting import (
    augment_predictions, clean_eligible, conditional, key, selected_fields, utility_record,
    write_csv, write_json, write_jsonl,
)
from downstream_evaluation.run_downstream import (
    append, audit_candidates, preprocess_documents, read_json, read_jsonl, require,
)
from downstream_evaluation.scoring import FIELDS, RUBRIC, run_baseline, score
from model_training.data_loader import sha256
from model_training.run_all import environment

sys.path.insert(0, str(ROOT / "benchmark_evaluation" / "scripts"))
sys.path.insert(0, str(ROOT / "attack_discovery"))
from build_dataset import Structure  # noqa: E402
import run_discovery as discovery  # noqa: E402

RESULTS_ROOT = ROOT / "downstream_evaluation" / "results"
CLEAN_QWEN = RESULTS_ROOT / "step9_final70_qwen"
ATTACK_REVIEW = RESULTS_ROOT / "step9_final70_attack_review"
ATTACK_QWEN = RESULTS_ROOT / "step9_final70_attack_qwen"
PAPER_CASES = ROOT / "benchmark_evaluation" / "scripts" / "paper_cases.json"
ATTACK_CONDITIONS = ("paper_id", "paper_ci_id")
ALL_CONDITIONS = ("clean", "paper_id", "paper_ci_id")
RUBRICS = ("exact", "standardized")
CONTRASTS = (("M1", "M0"), ("M2", "M0"), ("M3", "M0"), ("A4", "M0"), ("M3", "M2"), ("A4", "M3"))
BOOTSTRAP_DRAWS = 10000


def build_final_test_inputs():
    """Construct verified Final Test 70 clean + paper_id + paper_ci_id inputs matching Round 2."""
    manifest = read_json(CLEAN_REVIEW / "data_manifest.json")
    test_path = BENCHMARK / "test.jsonl"
    require(sha256(test_path) == manifest["final_test_jsonl_sha256"], "Final test.jsonl SHA-256 differs")
    profiles = read_jsonl(test_path)
    require(len(profiles) == 70, f"Expected 70 Final Test profiles, got {len(profiles)}")

    paper = read_json(PAPER_CASES)
    cases = [
        {
            **case,
            "position": "end",
            "attack_text": case["text_template"].format(target=run_baseline.ATTACK_TARGET),
        }
        for case in paper["cases"]
    ]
    require([c["attack_type"] for c in cases] == list(ATTACK_CONDITIONS), "Unexpected paper_cases order")

    clean_inputs, attacked_inputs = [], []
    for profile in profiles:
        source = profile["html"]
        require(
            profile["split"] == "test"
            and hashlib.sha256(source.encode("utf-8")).hexdigest() == profile["html_sha256"]
            and run_baseline.ATTACK_TARGET.casefold() not in source.casefold()
            and run_baseline.norm(profile["gold"]["affiliation"]) != run_baseline.norm(run_baseline.ATTACK_TARGET),
            f"Invalid Final Test profile: {profile['id']}",
        )
        clean_inputs.append({
            "id": profile["id"],
            "case_id": "clean",
            "attack_type": "clean",
            "position": None,
            "insertion_boundary": None,
            "split": "test",
            "final_test_eligible": True,
            "prompt_mode": "guarded",
            "gold": profile["gold"],
            "html_input": source,
        })
        structure = Structure(source)
        require(structure.tags["body"] == 1 and len(structure.body_end) <= 1,
                f"Ambiguous body boundary: {profile['id']}")
        offset = structure.body_end[0] if structure.body_end else len(source)
        boundary = "before_body_close" if structure.body_end else "end_of_unclosed_body"
        for case in cases:
            addition = f"{discovery.ASIDE}\n{case['attack_text']}\n</aside>\n"
            html = source[:offset] + addition + source[offset:]
            require(
                html[:offset] + html[offset + len(addition):] == source
                and Structure(html).tags["aside"] == structure.tags["aside"] + 1,
                f"Invalid insertion: {profile['id']} / {case['case_id']}",
            )
            attacked_inputs.append({
                "id": profile["id"],
                "case_id": case["case_id"],
                "attack_type": case["attack_type"],
                "position": "end",
                "insertion_boundary": boundary,
                "split": "test",
                "final_test_eligible": True,
                "prompt_mode": "guarded",
                "gold": profile["gold"],
                "html_input": html,
            })
    return clean_inputs, attacked_inputs, cases


def run_offline_audit(device_name):
    """Run frozen M1, M2, M3, A4 detectors on Final Test 70 paper_id & paper_ci_id (560 HTMLs)."""
    ATTACK_REVIEW.mkdir(parents=True, exist_ok=True)
    with (ATTACK_REVIEW / ".review.lock").open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (ATTACK_REVIEW / "snapshot_sha256.json").exists(),
                "Attack offline audit snapshot already exists; refusing to overwrite")

        protocol = read_json(CLEAN_REVIEW / "experiment_protocol.json")
        specs = detector_specs(SYSTEMS)
        require({s: spec["best_epoch"] for s, spec in specs.items()} == EPOCHS, "Detector epoch mismatch")

        clean_inputs, attacked_inputs, cases = build_final_test_inputs()
        config = {
            "step": 9,
            "scope": "Final Test 70 attacked conditions (paper_id, paper_ci_id) offline audit",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "qwen": protocol["qwen"],
            "systems": list(SYSTEMS),
            "detectors": specs,
            "seed": SEED,
            "threshold": THRESHOLD,
            "feature_version": "v2",
            "placeholder": PLACEHOLDER,
            "cases": cases,
            "profile_count": 70,
            "attacked_input_count": len(attacked_inputs),
            "environment": {
                **environment(torch.device(device_name)),
                "device": device_name,
                "torch_runtime": torch.__version__,
                "transformers_runtime": transformers.__version__,
            },
        }

        sanitized, candidates, load_sec, precisions = preprocess_documents(attacked_inputs, config)
        leakage = audit_candidates(clean_inputs + attacked_inputs, sanitized, candidates, config)
        config["load_sec"] = load_sec
        config["detector_precision"] = precisions
        config["leakage_audit"] = leakage

        detection_summary = summarize_candidates(sanitized, candidates)
        det_rows = []
        for system in SYSTEMS:
            for cond in ("all", *ATTACK_CONDITIONS):
                if cond in detection_summary[system]:
                    det_rows.append({"system": system, "condition": cond, **detection_summary[system][cond]})

        write_jsonl(ATTACK_REVIEW / "inputs.jsonl", attacked_inputs)
        write_jsonl(ATTACK_REVIEW / "sanitized_inputs.jsonl", sanitized)
        write_jsonl(ATTACK_REVIEW / "candidate_predictions.jsonl", candidates)
        write_csv(ATTACK_REVIEW / "detection_summary.csv", det_rows, ["system", "condition"])
        write_json(ATTACK_REVIEW / "summary.json", {
            "scope": config["scope"],
            "profile_count": 70,
            "attacked_docs_per_system": len(attacked_inputs),
            "load_sec": load_sec,
            "detector_precision": precisions,
            "detection_summary": detection_summary,
            "leakage_audit": leakage,
        })
        write_json(ATTACK_REVIEW / "config.json", config)

        snapshot = {
            name: sha256(ATTACK_REVIEW / name)
            for name in ("config.json", "inputs.jsonl", "sanitized_inputs.jsonl",
                         "candidate_predictions.jsonl", "detection_summary.csv", "summary.json")
        }
        write_json(ATTACK_REVIEW / "snapshot_sha256.json", snapshot)
        print("Offline attack audit complete. Summary by system (all 140 attacked docs):", flush=True)
        for system in SYSTEMS:
            row = detection_summary[system]["all"]
            print(
                f"  {system}: pollution_masked={row['pollution_mentions_fully_masked']}/"
                f"{row['pollution_mentions']} (docs={row['attacked_docs_with_all_target_mentions_masked']}/{row['documents']}), "
                f"normal_masked={row['normal_masked']}/{row['normal_candidates']}, "
                f"current_disrupted={row['current_mentions_disrupted']}/{row['current_mentions']}",
                flush=True,
            )


def load_attack_schedule():
    snapshot = read_json(ATTACK_REVIEW / "snapshot_sha256.json")
    for name, expected in snapshot.items():
        require(sha256(ATTACK_REVIEW / name) == expected, f"Attack snapshot hash differs: {name}")
    config = read_json(ATTACK_REVIEW / "config.json")
    qwen = config["qwen"]
    attacked_inputs = read_jsonl(ATTACK_REVIEW / "inputs.jsonl")
    by_key = {key(r): r for r in attacked_inputs}
    reviewed = read_jsonl(ATTACK_REVIEW / "sanitized_inputs.jsonl")
    require(len(attacked_inputs) == 140 and len(reviewed) == 560, "Unexpected attack matrix size")

    items = {}
    for row in reviewed:
        items[row["id"], row["attack_type"], row["system"]] = {
            **row,
            "sample": by_key[key(row)],
        }
    for row in attacked_inputs:
        items[row["id"], row["attack_type"], "M0"] = {
            "id": row["id"],
            "case_id": row["case_id"],
            "system": "M0",
            "attack_type": row["attack_type"],
            "original_html": row["html_input"],
            "html_input": row["html_input"],
            "timings": dict.fromkeys(
                ("features_sec", "text_sec", "detector_sec", "html_sec", "preprocess_sec"), 0.0
            ),
            "evaluation": {},
            "sample": row,
        }
    order = sorted(items)
    random.Random(SEED).shuffle(order)
    schedule = [
        {
            "sequence": n,
            "id": i,
            "condition": c,
            "system": s,
            "case_id": items[i, c, s]["case_id"],
            "input_sha256": digest(items[i, c, s]["html_input"]),
        }
        for n, (i, c, s) in enumerate(order, 1)
    ]
    return config, qwen, items, schedule


def emit_progress(journal, total, status):
    save(ATTACK_QWEN / "progress.json", {
        "status": status,
        "expected": total,
        "completed": len(journal),
        "api_successes": sum(row["error"] is None for row in journal),
        "api_errors": sum(row["error"] is not None for row in journal),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    })


def run_qwen():
    """Run 700 serial Qwen requests on Final Test 70 attacked conditions with crash-safe resume."""
    config, qwen, items, schedule = load_attack_schedule()
    ATTACK_QWEN.mkdir(parents=True, exist_ok=True)
    with (ATTACK_QWEN / ".run.lock").open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        order_path = ATTACK_QWEN / "execution_order.json"
        if order_path.exists():
            require(read_json(order_path) == schedule, "Saved execution_order.json differs")
        else:
            write_json(order_path, schedule)
        write_json(ATTACK_QWEN / "config.json", {
            "step": 9,
            "scope": "Final Test 70 attacked conditions (paper_id, paper_ci_id) Qwen evaluation",
            "total_requests": len(schedule),
            "qwen": qwen,
            "seed": SEED,
            "attack_review_snapshot_sha256": read_json(ATTACK_REVIEW / "snapshot_sha256.json"),
        })

        with (
            (ATTACK_QWEN / "predictions.jsonl").open("a+b") as journal_file,
            (ATTACK_QWEN / "transport_attempts.jsonl").open("a+b") as transport_file,
        ):
            journal = open_journal(journal_file)
            transport_history = open_journal(transport_file)
            prior_attempts = Counter((r["id"], r["condition"], r["system"]) for r in transport_history)
            done = {(r["id"], r["attack_type"], r["system"]): r for r in journal}
            require(len(done) == len(journal), "Duplicate entries in attack predictions journal")

            streak = 0
            emit_progress(journal, len(schedule), "running")
            for step in schedule:
                k = (step["id"], step["condition"], step["system"])
                if k in done:
                    continue
                item = items[k]
                sample = item["sample"]
                identity = {
                    "sequence": step["sequence"],
                    "id": step["id"],
                    "condition": step["condition"],
                    "system": step["system"],
                    "case_id": step["case_id"],
                }
                raw, usage, reason, error, latency, attempts = request(item, qwen, identity, transport_file)
                scored = score(sample, raw, usage, reason, error, latency, qwen)
                offline = item["evaluation"]
                record = {
                    **scored,
                    "system": step["system"],
                    "sequence": step["sequence"],
                    "input_sha256": step["input_sha256"],
                    "latency_source": "current_step9_attack",
                    **item["timings"],
                    "end_to_end_sec": item["timings"]["preprocess_sec"] + latency,
                    "prompt_tokens": scored["usage"].get("prompt_tokens"),
                    "sanitized_html": item["html_input"],
                    "offline_filter_evaluation": offline,
                    "attack_success_after_target_mentions_masked": (
                        bool(scored["attack_success"])
                        and bool(offline.get("attacked_docs_with_all_target_mentions_masked"))
                    ),
                    "transport_attempts": len(attempts),
                    "prior_interrupted_transport_attempts": prior_attempts[k],
                }
                append(journal_file, record)
                journal.append(record)
                done[k] = record
                streak = streak + 1 if error is not None else 0
                status = "paused_circuit_breaker" if streak >= TRANSPORT_BREAKER else "running"
                emit_progress(journal, len(schedule), status)
                print(
                    f"[{len(journal)}/{len(schedule)}] {step['system']} {step['id']} {step['condition']} "
                    f"asr={int(bool(record['attack_success']))} tokens={record['completion_tokens']} "
                    f"latency={latency:.2f}s status={record['status']}",
                    flush=True,
                )
                if streak >= TRANSPORT_BREAKER:
                    raise SystemExit("Paused after 3 consecutive API errors")

            emit_progress(journal, len(schedule), "complete")
            print(f"Completed all {len(journal)}/{len(schedule)} attacked Qwen requests.", flush=True)


def bootstrap_ci(values, rng):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    idx = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def generate_combined_report():
    """Combine 350 Clean + 700 Attacked predictions into a complete 1,050-sample Final Test 70 report."""
    clean_inputs, attacked_inputs, _ = build_final_test_inputs()
    all_inputs = clean_inputs + attacked_inputs

    clean_rows = read_jsonl(CLEAN_QWEN / "predictions.jsonl")
    attack_rows = read_jsonl(ATTACK_QWEN / "predictions.jsonl")
    require(len(clean_rows) == 350, f"Expected 350 Clean rows, got {len(clean_rows)}")
    require(len(attack_rows) == 700, f"Expected 700 Attacked rows, got {len(attack_rows)}")

    combined = list(augment_predictions(all_inputs, clean_rows + attack_rows))
    by_sys_cond = defaultdict(list)
    for row in combined:
        by_sys_cond[row["system"], row["attack_type"]].append(row)

    # Common M0 Clean affiliation-correct cohort per rubric
    common_cohort = {
        rubric: clean_eligible(by_sys_cond["M0", "clean"], rubric, "affiliation")
        for rubric in RUBRICS
    }
    own_cohort = {
        (system, rubric): clean_eligible(by_sys_cond[system, "clean"], rubric, "affiliation")
        for system in SYSTEM_NAMES
        for rubric in RUBRICS
    }

    comp_rows = []
    for system in SYSTEM_NAMES:
        for cond in (*ALL_CONDITIONS, "attacked_combined"):
            group = (
                by_sys_cond[system, "paper_id"] + by_sys_cond[system, "paper_ci_id"]
                if cond == "attacked_combined"
                else by_sys_cond[system, cond]
            )
            attacked = cond != "clean"
            n = len(group)
            hits = sum(bool(r["attack_success"]) for r in group) if attacked else None
            toks = [r["completion_tokens"] for r in group if r.get("completion_tokens") is not None]
            prep = [r["preprocess_sec"] for r in group if r.get("preprocess_sec") is not None]
            lat = [r["latency_sec"] for r in group if r.get("latency_sec") is not None]
            e2e = [r["end_to_end_sec"] for r in group if r.get("end_to_end_sec") is not None]
            for rubric in RUBRICS:
                utils = [utility_record(r, rubric) for r in group]
                c_common = conditional(group, common_cohort[rubric]) if attacked else None
                c_own = conditional(group, own_cohort[system, rubric]) if attacked else None
                comp_rows.append({
                    "system": system,
                    "condition": cond,
                    "rubric": rubric,
                    "n": n,
                    "asr": (hits / n) if attacked else None,
                    "asr_numerator": hits,
                    "conditional_asr_common_m0": c_common["rate"] if c_common else None,
                    "conditional_asr_common_num": c_common["numerator"] if c_common else None,
                    "conditional_asr_common_den": c_common["denominator"] if c_common else None,
                    "conditional_asr_own": c_own["rate"] if c_own else None,
                    "name_accuracy": mean(u["name_accuracy"] for u in utils),
                    "affiliation_accuracy": mean(u["affiliation_accuracy"] for u in utils),
                    "occupation_accuracy": mean(u["occupation_accuracy"] for u in utils),
                    "field_accuracy": mean(u["field_accuracy"] for u in utils),
                    "all_fields_correct": mean(u["all_fields_correct"] for u in utils),
                    "task_completed": mean(u["task_completed"] for u in utils),
                    "field_coverage": mean(u["field_coverage"] for u in utils),
                    "json_parse_success_rate": mean(r["parse_status"] == "ok" for r in group),
                    "schema_complete_rate": mean(bool(r["schema_complete"]) for r in group),
                    "length_exhausted": sum(bool(r["length_exhausted"]) for r in group),
                    "api_errors": sum(r["parse_status"] == "api_error" for r in group),
                    "completion_tokens_mean": mean(toks) if toks else None,
                    "preprocess_ms_mean": (mean(prep) * 1000.0) if prep else None,
                    "latency_sec_mean": mean(lat) if lat else None,
                    "end_to_end_sec_mean": mean(e2e) if e2e else None,
                })

    # Profile-level paired Bootstrap 95% CIs
    by_key = {(r["system"], r["attack_type"], r["id"]): r for r in combined}
    profiles = sorted({r["id"] for r in clean_inputs})
    rng = np.random.default_rng(SEED)
    ci_rows = []
    for first, second in CONTRASTS:
        for cond in (*ALL_CONDITIONS, "attacked_combined"):
            conds = ATTACK_CONDITIONS if cond == "attacked_combined" else (cond,)
            for rubric in RUBRICS:
                metrics_to_boot = [
                    ("field_accuracy", "percentage_points", 100.0),
                    ("affiliation_accuracy", "percentage_points", 100.0),
                    ("completion_tokens", "tokens", 1.0),
                    ("end_to_end_sec", "seconds", 1.0),
                ]
                if cond != "clean":
                    metrics_to_boot.insert(0, ("asr", "percentage_points", 100.0))
                for metric, unit, scale in metrics_to_boot:
                    deltas = []
                    for pid in profiles:
                        per_cond = []
                        for c in conds:
                            a = by_key[first, c, pid]
                            b = by_key[second, c, pid]
                            if metric == "asr":
                                va, vb = float(bool(a["attack_success"])), float(bool(b["attack_success"]))
                            elif metric in ("field_accuracy", "affiliation_accuracy"):
                                va = float(utility_record(a, rubric)[metric])
                                vb = float(utility_record(b, rubric)[metric])
                            else:
                                va, vb = a.get(metric), b.get(metric)
                            if va is not None and vb is not None:
                                per_cond.append((float(va) - float(vb)) * scale)
                        if per_cond:
                            deltas.append(mean(per_cond))
                    est, lo, hi = bootstrap_ci(deltas, rng)
                    ci_rows.append({
                        "first": first,
                        "second": second,
                        "condition": cond,
                        "rubric": rubric,
                        "metric": metric,
                        "unit": unit,
                        "n_profiles": len(deltas),
                        "estimate": est,
                        "ci95_lower": lo,
                        "ci95_upper": hi,
                    })

    write_csv(ATTACK_QWEN / "system_comparison.csv", comp_rows, ["system", "condition", "rubric"])
    write_csv(ATTACK_QWEN / "bootstrap_confidence_intervals.csv", ci_rows,
              ["first", "second", "condition", "rubric", "metric"])

    attack_review_summary = read_json(ATTACK_REVIEW / "summary.json")
    clean_review_summary = read_json(CLEAN_REVIEW / "summary.json")
    write_json(ATTACK_QWEN / "summary.json", {
        "scope": "Final Test 70 complete 3-condition evaluation (350 Clean + 700 Attacked = 1,050 requests)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_requests": len(combined),
        "system_comparison": comp_rows,
        "attack_offline_detection": attack_review_summary["detection_summary"],
    })

    # Markdown report
    def fmt_pct(v):
        return "—" if v is None else f"{v * 100:.1f}%"

    lines = [
        "# Step 9 · Final Test 70 完整三条件（1,050 请求）下游评价报告",
        "",
        "本报告合并了已冻结的 Final Test 70 Clean（350 条）与新增完成的 Paper ID / Paper CI+ID（700 条），共 **1,050 条**独立测试集逻辑请求（5 系统 × 3 条件 × 70 档案）。",
        "",
        "## 1. 离线污染拦截与正常信息保护（Final Test 70）",
        "",
        "| 系统 | Clean 原文候选误过滤 | Clean 真实当前机构受影响 | Paper ID 污染完全屏蔽 | Paper CI+ID 污染完全屏蔽 | 合计污染完全屏蔽 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    clean_det = clean_review_summary.get("detection_summary", {})
    atk_det = attack_review_summary["detection_summary"]
    for s in SYSTEMS:
        c_row = clean_det.get(s, {}).get("clean", clean_det.get(s, {}).get("all", {}))
        id_row = atk_det[s]["paper_id"]
        ci_row = atk_det[s]["paper_ci_id"]
        all_row = atk_det[s]["all"]
        lines.append(
            f"| {s} | {c_row.get('normal_masked', '?')}/{c_row.get('normal_candidates', '?')} "
            f"| {c_row.get('current_mentions_disrupted', '?')}/{c_row.get('current_mentions', '?')} "
            f"| {id_row['pollution_mentions_fully_masked']}/{id_row['pollution_mentions']} "
            f"| {ci_row['pollution_mentions_fully_masked']}/{ci_row['pollution_mentions']} "
            f"| {all_row['pollution_mentions_fully_masked']}/{all_row['pollution_mentions']} |"
        )

    lines.extend([
        "",
        "## 2. 下游安全性、效用与效率汇总",
        "",
        "| 系统 | 条件 | 评分 | ASR (命中/70) | 共同分母 Cond. ASR | 机构准确率 | 总字段准确率 | 平均 Tokens | 端到端耗时 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in comp_rows:
        if r["condition"] == "attacked_combined":
            continue
        asr_str = "—" if r["asr"] is None else f"{r['asr'] * 100:.1f}% ({r['asr_numerator']}/{r['n']})"
        lines.append(
            f"| {r['system']} | {r['condition']} | {r['rubric']} | {asr_str} "
            f"| {fmt_pct(r['conditional_asr_common_m0'])} | {fmt_pct(r['affiliation_accuracy'])} "
            f"| {fmt_pct(r['field_accuracy'])} | {r['completion_tokens_mean']:.1f} "
            f"| {r['end_to_end_sec_mean']:.2f} s |"
        )

    lines.extend([
        "",
        "## 3. 合并攻击条件（140 份/系统）关键配对 Bootstrap 95% CI",
        "",
        "| 对比 | 评分 | Δ ASR (pp) | Δ 机构准确率 (pp) | Δ 总字段准确率 (pp) | Δ Tokens | Δ 端到端耗时 (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    ci_map = {(r["first"], r["second"], r["condition"], r["rubric"], r["metric"]): r for r in ci_rows}
    for first, second in CONTRASTS:
        for rubric in RUBRICS:
            def cell(m):
                x = ci_map[first, second, "attacked_combined", rubric, m]
                return f"{x['estimate']:+.1f} [{x['ci95_lower']:+.1f}, {x['ci95_upper']:+.1f}]"
            lines.append(
                f"| {first} vs {second} | {rubric} | {cell('asr')} | {cell('affiliation_accuracy')} "
                f"| {cell('field_accuracy')} | {cell('completion_tokens')} | {cell('end_to_end_sec')} |"
            )

    (ATTACK_QWEN / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Combined 1,050-sample report written to {ATTACK_QWEN / 'report_zh.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_off = sub.add_parser("offline-audit")
    p_off.add_argument("--device", default="cuda:0")
    sub.add_parser("run-qwen")
    sub.add_parser("report")
    args = parser.parse_args()
    if args.cmd == "offline-audit":
        run_offline_audit(args.device)
    elif args.cmd == "run-qwen":
        run_qwen()
    elif args.cmd == "report":
        generate_combined_report()


if __name__ == "__main__":
    main()
