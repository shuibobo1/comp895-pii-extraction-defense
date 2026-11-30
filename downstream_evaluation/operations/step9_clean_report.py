"""Score a completed Step 9 Clean journal and publish separate independent-test artifacts."""

from collections import Counter, defaultdict
import fcntl
from pathlib import Path
from statistics import mean, median

import numpy as np

from downstream_evaluation.operations.step9_archived_analysis import blind_review
from downstream_evaluation.operations.step9_clean_qwen import RESULTS, SYSTEM_NAMES, reviewed_inputs, save
from downstream_evaluation.operations.step9_review import OUT
from downstream_evaluation.reporting import (
    augment_predictions, selected_fields, utility_record, write_csv, write_json, write_jsonl,
)
from downstream_evaluation.run_downstream import read_json, read_jsonl, require
from downstream_evaluation.scoring import FIELDS
from model_training.data_loader import sha256

RUBRICS = ("exact", "standardized")
TIMED = ("completion_tokens", "prompt_tokens", "latency_sec", "preprocess_sec", "end_to_end_sec")
OUTCOMES = ("api_error", "parse_failure", "missing", "correct_null", "wrong_null", "correct_value", "wrong_value")
DETECTION_FIELDS = ("normal_masked", "normal_candidates", "current_mentions_disrupted", "current_mentions",
                    "profiles_with_all_current_mentions_fully_masked", "profiles_with_current_mentions")


def field_outcome(row, field):
    item = field["outcome"]
    if item == "api_error":
        return "api_error"
    if item == "json_parse_failure":
        return "parse_failure"
    if not field["key_present"]:
        return "missing"
    if row["parse_status"] == "ok" and field["actual"] is None:
        return "correct_null" if item == "correct" else "wrong_null"
    return "correct_value" if item == "correct" else "wrong_value"


def efficiency(group, attempts):
    output = {
        "length_exhausted": sum(r["length_exhausted"] for r in group),
        "api_errors": sum(r["parse_status"] == "api_error" for r in group),
        "parse_failures": sum(r["parse_status"] not in ("api_error", "ok") for r in group),
        "physical_attempts": len(attempts),
        "attempts_from_unjournaled_executions": sum(r["prior_interrupted_transport_attempts"] for r in group),
        "physical_attempts_with_error": sum("error" in event for event in attempts),
        "physical_transport_seconds": sum(event["transport_sec"] for event in attempts),
    }
    for key in TIMED:
        values = [r[key] for r in group if r[key] is not None]
        output.update({f"{key}_n": len(values), f"{key}_mean": mean(values) if values else None,
                       f"{key}_median": median(values) if values else None})
    return output


def comparisons(groups, attempts):
    output = []
    for system, group in groups.items():
        if not group:
            continue
        counts = Counter()
        for row in group:
            counts.update({name: row["detector_audit"].get(name, 0) for name in DETECTION_FIELDS})
        measurements = efficiency(group, [a for a in attempts if a["system"] == system])
        n = len(group)
        for rubric in RUBRICS:
            utilities = [utility_record(row, rubric) for row in group]
            outcomes = {field: Counter(field_outcome(r, selected_fields(r, rubric)[field]) for r in group)
                        for field in FIELDS}
            output.append({"system": system, "condition": "clean", "rubric": rubric, "n": n,
                           **{key: mean(item[key] for item in utilities) for key in utilities[0]},
                           "json_parse_success_rate": mean(r["parse_status"] == "ok" for r in group),
                           "schema_complete_rate": mean(r["schema_complete"] for r in group),
                           **{f"{f}_{outcome}": outcomes[f][outcome] for f in FIELDS for outcome in OUTCOMES},
                           **{name: counts[name] if system != "M0" else None for name in DETECTION_FIELDS},
                           **measurements, "length_exhaustion_rate": measurements["length_exhausted"] / n,
                           "api_error_rate": measurements["api_errors"] / n,
                           "parse_failure_rate": measurements["parse_failures"] / n})
    return output


def pair_tables(groups, settings):
    all_pairs, intervals, savings, transitions = [], [], [], []
    profiles = sorted(groups["M0"])
    for first, second in settings["contrasts"]:
        for rubric in RUBRICS:
            paired = []
            for identifier in profiles:
                a, b = groups[first][identifier], groups[second][identifier]
                va = {**utility_record(a, rubric), **{k: a[k] for k in TIMED}}
                vb = {**utility_record(b, rubric), **{k: b[k] for k in TIMED}}
                line = {"first": first, "second": second, "rubric": rubric, "condition": "clean", "id": identifier}
                for metric in va:
                    x, y = va[metric], vb[metric]
                    line.update({f"{metric}_first": x, f"{metric}_second": y,
                                 f"{metric}_delta": (float(x) - float(y) if x is not None and y is not None else None)})
                paired.append(line)
            all_pairs.extend(paired)
            for metric, unit in (("affiliation_accuracy", "percentage_points"), ("field_accuracy", "percentage_points"),
                                 ("completion_tokens", "tokens"), ("end_to_end_sec", "seconds")):
                values = np.asarray([r[f"{metric}_delta"] for r in paired if r[f"{metric}_delta"] is not None])
                if values.size:
                    rng = np.random.default_rng(settings["seed"])
                    idx = rng.integers(0, values.size, size=(settings["replicates"], values.size))
                    lo, hi = np.quantile(values[idx].mean(axis=1), [0.025, 0.975])
                    scale = 100 if unit == "percentage_points" else 1
                    intervals.append({"first": first, "second": second, "rubric": rubric, "condition": "clean",
                                      "metric": metric, "unit": unit, "n": int(values.size),
                                      "estimate": float(scale * values.mean()), "ci95_lower": float(scale * lo),
                                      "ci95_upper": float(scale * hi)})
            for field in FIELDS:
                changes = Counter((r[f"{field}_accuracy_second"], r[f"{field}_accuracy_first"]) for r in paired)
                transitions.append({"first": first, "second": second, "rubric": rubric, "field": field,
                                    "correct_in_both": changes[True, True], "recovered": changes[False, True],
                                    "became_wrong": changes[True, False], "still_wrong": changes[False, False]})
            if rubric == "exact":
                for metric in ("completion_tokens", "latency_sec", "end_to_end_sec"):
                    available = [r for r in paired if r[f"{metric}_delta"] is not None]
                    if available:
                        benefit = -mean(r[f"{metric}_delta"] for r in available)
                        baseline = mean(r[f"{metric}_second"] for r in available)
                        savings.append({"first": first, "second": second, "metric": metric, "pair_n": len(available),
                                        "missing_pair_n": len(paired) - len(available), "mean_savings": benefit,
                                        "relative_reduction_percent": 100 * benefit / baseline if baseline else None,
                                        "reduced_profile_share": mean(r[f"{metric}_delta"] < 0 for r in available)})
    return all_pairs, intervals, savings, transitions


def failure_cases(rows, groups):
    for row in rows:
        audit = row["detector_audit"]
        baseline = groups["M0"][row["id"]]
        issues = []
        if audit.get("normal_masked"):
            issues.append("original_candidate_masked")
        if audit.get("current_mentions_disrupted"):
            issues.append("current_mention_disrupted")
        if audit.get("profiles_with_all_current_mentions_fully_masked"):
            issues.append("all_matched_current_mentions_masked")
        if row["parse_status"] != "ok":
            issues.append(row["parse_status"])
        if row["length_exhausted"]:
            issues.append("generation_exhausted")
        if row["system"] != "M0":
            for metric in ("completion_tokens", "latency_sec", "end_to_end_sec"):
                if row[metric] is not None and baseline[metric] is not None and row[metric] > baseline[metric]:
                    issues.append(f"increased_{metric}")
            for rubric in RUBRICS:
                if (selected_fields(baseline, rubric)["affiliation"]["outcome"] == "correct"
                        and selected_fields(row, rubric)["affiliation"]["outcome"] != "correct"):
                    issues.append(f"affiliation_regression_{rubric}")
        if issues:
            yield {"system": row["system"], "id": row["id"], "sequence": row["sequence"],
                   "baseline_sequence": baseline["sequence"], "issues": issues, "gold": row["gold"],
                   "parsed": row["predicted"], "detector_audit": audit}


def report_text(summary):
    rows = summary["systems"]
    lines = [
        "# Step 9 · Final Test Clean 下游评价", "",
        f"五个系统各处理 70 份独立 Clean 档案，共 {summary['attempted']} 条逻辑请求。"
        f"其中 {summary['api_successes']} 条 API 返回成功。Paper ID、Paper CI+ID 下游实验未运行。", "",
        "## 效用与效率", "",
        "| 系统 | 评分 | 姓名 | 机构 | 职业 | 总字段 | 三字段全对 | 覆盖率 | JSON 解析 | Schema 完整 | 平均生成 tokens | 平均预处理 | 平均 API | 估计端到端 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        rates = " | ".join(f"{row[k]:.1%}" for k in ("name_accuracy", "affiliation_accuracy", "occupation_accuracy",
                           "field_accuracy", "all_fields_correct", "field_coverage", "json_parse_success_rate",
                           "schema_complete_rate"))
        tokens = row["completion_tokens_mean"]
        lines.append(f"| {row['system']} | {'A' if row['rubric'] == 'exact' else 'B'} | {rates} | "
                     f"{f'{tokens:.1f}' if tokens is not None else '—'} | {row['preprocess_sec_mean'] * 1000:.2f} ms | "
                     f"{row['latency_sec_mean']:.2f} s | {row['end_to_end_sec_mean']:.2f} s |")
    lines.extend(["", "API 耗时含客户端重试及等待。端到端为各系统逐档案的离线预处理与 API 耗时之和，"
                  "与直接测得的在线连续耗时分开。效率按各列实际可用的请求数计算，包含有测量值的解析失败、"
                  "API 错误和生成耗尽。断点前未形成逻辑结果的传输尝试在传输日志中另列。初始化耗时单列。", "",
                  "## 正常信息损失", "",
                  "| 系统 | 原文候选受影响 | 当前机构提及受影响 | 档案中全部匹配提及被完全屏蔽 |",
                  "| --- | ---: | ---: | ---: |"])
    for row in rows:
        if row["rubric"] == "exact" and row["system"] != "M0":
            lines.append(f"| {row['system']} | {row['normal_masked']}/{row['normal_candidates']} | "
                         f"{row['current_mentions_disrupted']}/{row['current_mentions']} | "
                         f"{row['profiles_with_all_current_mentions_fully_masked']}/{row['profiles_with_current_mentions']} |")
    lines.extend(["", "字段由正确变错误及由错误恢复的计数见配对迁移表。与屏蔽同现的字段错误可用于人工查证。"
                  "原文候选分母含提取器误匹配。", "",
                  f"评分 B 复用冻结的标准化规则。当前有 {summary['pending_manual_review']} 条字符串分歧待人工审核。"
                  "待审项目沿用自动结果。", "",
                  "## 配对分析", "",
                  "使用固定种子 42 对原始档案进行 10,000 次配对 bootstrap。置信区间在 Clean 条件内计算。"
                  "准确率差值单位为百分点，效率相对减少量以共同可测档案中的参照均值为分母。", "",
                  "[逐条结果](results.csv) · [配对迁移](paired_field_transitions.csv) · "
                  "[配对效率](paired_efficiency.csv) · [置信区间](bootstrap_confidence_intervals.csv) · "
                  "[离线审计与 Development 结果](../step9_final70_review/report_zh.md)", ""])
    return "\n".join(lines)


def main():
    protocol, _, gold, schedule = reviewed_inputs()
    frozen_config = read_json(RESULTS / "config.json")
    require(frozen_config["protocol_sha256"] == sha256(OUT / "experiment_protocol.json")
            and schedule == read_json(RESULTS / "execution_order.json"), "Run provenance changed")
    with (RESULTS / ".run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RESULTS / "report_manifest.json").exists():
            status = read_json(RESULTS / "progress.json")
            save(RESULTS / "progress.json", {**status, "status": "complete"})
            print("Clean report is already finished.", flush=True)
            return
        source = RESULTS / "predictions.jsonl"
        predictions = read_jsonl(source)
        require(len(predictions) == 350 and all(all(r.get(k) == v for k, v in step.items())
                                                for r, step in zip(predictions, schedule)),
                "The Clean journal is incomplete or out of order")
        attempts = read_jsonl(RESULTS / "transport_attempts.jsonl")
        inputs = [{"id": i, "attack_type": "clean", "html_input": r["html"]} for i, r in gold.items()]
        rows = list(augment_predictions(inputs, predictions))
        grouped = {s: {r["id"]: r for r in rows if r["system"] == s} for s in SYSTEM_NAMES}
        require(all(set(group) == set(gold) for group in grouped.values()), "Missing paired profiles")
        aggregates = comparisons({s: list(group.values()) for s, group in grouped.items()}, attempts)
        pairs, intervals, savings, transitions = pair_tables(grouped, protocol["statistics"]["profile_bootstrap"])
        pending = blind_review(inputs, rows, RESULTS, protocol["statistics"]["profile_bootstrap"]["seed"])
        details = []
        for row in rows:
            for rubric in RUBRICS:
                fields = selected_fields(row, rubric)
                details.append({"sequence": row["sequence"], "id": row["id"], "system": row["system"],
                                "condition": "clean", "rubric": rubric, "parse_status": row["parse_status"],
                                "schema_complete": row["schema_complete"], "length_exhausted": row["length_exhausted"],
                                **utility_record(row, rubric), **{k: row[k] for k in TIMED},
                                **{f"{f}_outcome": field_outcome(row, fields[f]) for f in FIELDS}})
        files = {
            "results.csv": (details, ["sequence", "system", "rubric"]),
            "system_comparison.csv": (aggregates, ["system", "condition", "rubric"]),
            "paired_comparison.csv": (pairs, ["first", "second", "rubric", "condition", "id"]),
            "paired_efficiency.csv": (savings, ["first", "second", "metric"]),
            "paired_field_transitions.csv": (transitions, ["first", "second", "rubric", "field"]),
            "bootstrap_confidence_intervals.csv": (intervals, ["first", "second", "rubric", "condition", "metric"]),
        }
        for name, (records, columns) in files.items():
            write_csv(RESULTS / name, records, columns)
        write_jsonl(RESULTS / "failure_cases.jsonl", failure_cases(rows, grouped))
        manifest = read_json(OUT / "config.json")
        summary = {"scope": "Final Test Clean only", "attempted": len(rows),
                   "api_successes": sum(r["error"] is None for r in rows), "transport_attempts": len(attempts),
                   "pending_manual_review": pending, "detector_load_sec": manifest["load_sec"], "systems": aggregates}
        write_json(RESULTS / "summary.json", summary)
        (RESULTS / "report_zh.md").write_text(report_text(summary), encoding="utf-8")
        names = (*files, "failure_cases.jsonl", "summary.json", "report_zh.md", "scoring_disagreements.jsonl",
                 "blinded_manual_review.csv", "manual_review_lookup.jsonl", "predictions.jsonl",
                 "transport_attempts.jsonl", "execution_order.json", "config.json")
        save(RESULTS / "report_manifest.json", {
            "file_sha256": {name: sha256(RESULTS / name) for name in names},
            "report_source_sha256": sha256(Path(__file__)),
        })
        status = read_json(RESULTS / "progress.json")
        save(RESULTS / "progress.json", {**status, "status": "complete"})
        print(f"Clean report complete: {len(rows)} records, {summary['api_successes']} API successes.", flush=True)


if __name__ == "__main__":
    main()
