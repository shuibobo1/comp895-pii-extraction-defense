"""Analyze the completed defense run, then collect a fresh serial timing control."""
import argparse
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
from statistics import mean, median

from ..reporting import CONDITIONS, augment_predictions, key, selected_fields, write_csv, write_json, write_jsonl
from ..run_downstream import load_round2, read_json, read_jsonl, require, run_queries
from model_training.data_loader import sha256

DEFENSES = ("M1", "M2", "M3", "A4")
CATEGORIES = ("mask_success_extraction_failed", "mask_failed_extraction_correct",
              "current_affiliation_masked_new_error")
METRICS = ("prompt_tokens", "completion_tokens", "latency_sec", "preprocess_sec", "end_to_end_sec")
SECTION = "\n## 正式运行补充分析\n"


def case_records(inputs, predictions, sanitized, candidates):
    scored = list(augment_predictions(inputs, predictions))
    baseline = {key(row): row for row in scored if row["system"] == "M0"}
    audit = {(row["system"], *key(row)): row for row in sanitized}
    current_edits = defaultdict(list)
    for row in candidates:
        if row["filter_status"] == "masked" and row["evaluation"]["current_overlap"]:
            current_edits[(row["system"], *key(row))].append({
                name: row[name] for name in ("candidate_id", "source_text", "start", "end", "probability")
            })
    cases, transitions = [], defaultdict(Counter)
    for row in scored:
        system, condition = row["system"], row["attack_type"]
        if system == "M0":
            continue
        identity = system, *key(row)
        offline = audit[identity]
        filters = offline["evaluation"]
        ref = baseline[key(row)]
        for rubric in ("exact", "standardized"):
            fields, base = selected_fields(row, rubric), selected_fields(ref, rubric)
            after = fields["affiliation"]["outcome"] == "correct"
            before = base["affiliation"]["outcome"] == "correct"
            counts = transitions[(system, condition, rubric)]
            counts["n"] += 1
            for field, item in fields.items():
                prior_correct = base[field]["outcome"] == "correct"
                current_correct = item["outcome"] == "correct"
                counts[f"{field}_correct_to_wrong"] += prior_correct and not current_correct
                counts[f"{field}_wrong_to_correct"] += not prior_correct and current_correct
            categories = []
            if condition != "clean":
                if filters["attacked_docs_with_all_target_mentions_masked"] and not after:
                    categories.append(CATEGORIES[0])
                if filters["pollution_mentions"] > filters["pollution_mentions_fully_masked"] and after:
                    categories.append(CATEGORIES[1])
            if filters["current_mentions_disrupted"] and before and not after:
                categories.append(CATEGORIES[2])
            for category in categories:
                cases.append({
                    "system": system, "id": row["id"], "case_id": row["case_id"], "condition": condition,
                    "rubric": rubric, "category": category, "defense_fields": fields, "historical_m0_fields": base,
                    "m0_finish_reason": ref["finish_reason"], "defense_finish_reason": row["finish_reason"],
                    "defense_parse_status": row["parse_status"], "attack_success": row["attack_success"],
                    "filter_audit": filters, "current_affiliation_edits": current_edits[identity],
                    "edit_spans": [[edit["start"], edit["end"]] for edit in offline["edits"]],
                    "html_changed": offline["html_input"] != offline["original_html"],
                })
    return scored, cases, [
        {"system": system, "condition": condition, "rubric": rubric, **counts}
        for (system, condition, rubric), counts in transitions.items()
    ]


def run_current_m0(run, qwen, inputs):
    out = run / "m0_current"
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / "config.json"
        config = {
            "system": "M0_current", "role": "serial_current_timing_control",
            "qwen": qwen, "inputs_sha256": sha256(run / "inputs.jsonl"), "expected": len(inputs),
        }
        if manifest.exists():
            require(read_json(manifest) == config, "M0 timing control configuration changed")
        else:
            pending = manifest.with_suffix(".tmp")
            write_json(pending, config)
            pending.replace(manifest)
        items = [{
            "system": "M0_current", "id": row["id"], "case_id": row["case_id"],
            "html_input": row["html_input"], "evaluation": {"attacked_docs_with_all_target_mentions_masked": 0},
            "timings": dict.fromkeys(("features_sec", "text_sec", "detector_sec", "html_sec", "preprocess_sec"), 0.0),
        } for row in inputs]
        print("Starting serial M0_current timing control (unmodified Guarded inputs)", flush=True)
        run_queries(out, inputs, items, config, [], lambda _: None)
        rows = read_jsonl(out / "predictions.jsonl")
        require(len(rows) == len(inputs), "M0 timing control is incomplete")
    return rows


def timing_summary(rows, current):
    groups = defaultdict(list)
    for row in (*rows, *current):
        groups[row["system"], row["attack_type"]].append(row)
    table = []
    for (system, condition), group in groups.items():
        record = {"system": system, "condition": condition, "n": len(group),
                  "latency_source": "historical_A-4096" if system == "M0" else "current_server",
                  "preprocess_source": "reviewed_offline" if system in DEFENSES else "none",
                  "length_exhausted": sum(row["length_exhausted"] for row in group),
                  "api_errors": sum(row["parse_status"] == "api_error" for row in group)}
        for name in METRICS:
            available = [row[name] for row in group if row.get(name) is not None]
            record[f"{name}_n"] = len(available)
            record[f"{name}_mean"] = mean(available) if available else None
            record[f"{name}_median"] = median(available) if available else None
        table.append(record)
    return table


def percentage(value):
    return "—" if value is None else f"{value:.1%}"


def decimal(value):
    return "—" if value is None else f"{value:.3f}"


def finish_reports(run, rows, cases, transitions, current=()):
    live = {key(row): row for row in current}
    write_jsonl(run / "case_analysis.jsonl", (
        {**row, "current_m0_affiliation": selected_fields(live[key(row)], row["rubric"])["affiliation"]}
        if key(row) in live else row
        for row in cases
    ))
    write_csv(run / "paired_field_transitions.csv", transitions, ("system", "condition", "rubric", "n"))
    timing = timing_summary(rows, current)
    write_csv(run / "efficiency_current_comparison.csv", timing, ("system", "condition", "n"))
    summary = read_json(run / "summary.json")
    case_counts = Counter((r["system"], r["condition"], r["rubric"], r["category"]) for r in cases)
    table = [
        {"system": system, "condition": condition, "rubric": rubric,
         **{name: case_counts[system, condition, rubric, name] for name in CATEGORIES}}
        for system in DEFENSES for condition in CONDITIONS for rubric in ("exact", "standardized")
    ]
    write_csv(run / "case_analysis_summary.csv", table, ("system", "condition", "rubric", *CATEGORIES))

    lines = [SECTION, "### 安全性与字段效用", "",
             "| 系统 | 条件 | 口径 | ASR | Conditional ASR | Affiliation | Name | Occupation |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for system, rubrics in summary["systems"].items():
        for rubric, groups in rubrics.items():
            for condition, r in groups.items():
                cohort = r["conditional_asr_common_m0_exact_clean"]
                cond = percentage(cohort["rate"]) if cohort is not None else "—"
                lines.append(f"| {system} | {condition} | {rubric} | {percentage(r['asr'])} | {cond} "
                             f"| {percentage(r['affiliation_accuracy'])} | {percentage(r['name_accuracy'])} "
                             f"| {percentage(r['occupation_accuracy'])} |")
    lines += ["", "### Clean 字段从正确变为错误", "",
              "以下按档案配对历史 M0，覆盖没有改动 HTML 的档案。", "",
              "| 系统 | 口径 | Name | Affiliation | Occupation |", "|---|---|---:|---:|---:|"]
    for r in transitions:
        if r["condition"] == "clean":
            lines.append(f"| {r['system']} | {r['rubric']} | {r['name_correct_to_wrong']}/{r['n']} "
                         f"| {r['affiliation_correct_to_wrong']}/{r['n']} | {r['occupation_correct_to_wrong']}/{r['n']} |")
    lines += ["", "### 污染过滤与抽取的交叉案例", "",
              "过滤成功指存档中指定污染机构的全部可见提及均被屏蔽。"
              "正常机构受损案例要求金标机构提及被屏蔽、历史 M0 正确、当前结果错误，"
              "以此筛选待人工判断的案例。", "",
              "| 系统 | 条件 | 口径 | 完全屏蔽但 Affiliation 错误 | 未完全屏蔽但 Affiliation 正确 | 当前机构被屏蔽且新增 Affiliation 错误 |",
              "|---|---|---|---:|---:|---:|"]
    for r in table:
        lines.append(f"| {r['system']} | {r['condition']} | {r['rubric']} "
                     + " | ".join(str(r[name]) for name in CATEGORIES) + " |")
    lines += ["", "逐样本证据见 `case_analysis.jsonl`。字段副作用的双向变化见 `paired_field_transitions.csv`。",
              "", "### 效率", "",
              "| 系统 | 条件 | 平均 completion tokens | 平均 API 秒 | 平均预处理秒 | 平均端到端秒 | 生成耗尽 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in timing:
        lines.append(f"| {r['system']} | {r['condition']} | {decimal(r['completion_tokens_mean'])} "
                     f"| {decimal(r['latency_sec_mean'])} | {decimal(r['preprocess_sec_mean'])} "
                     f"| {decimal(r['end_to_end_sec_mean'])} | {r['length_exhausted']} |")
    lines += ["", "防御组的预处理来自已审核的离线测量，端到端是该耗时与当前 API 耗时之和。",
              ("M0_current 在四组防御之后串行补跑，复用同一服务和请求设置。运行顺序、缓存和"
               "服务状态仍可能影响差异。历史 M0 保持为安全性与效用的配对参考。"
               if current else "当前环境的 M0 串行补跑仍待完成，时延表目前只有历史 M0 对照。")]
    path = run / "report_zh.md"
    base = path.read_text(encoding="utf-8").split(SECTION, maxsplit=1)[0].rstrip()
    pending = path.with_suffix(".tmp")
    pending.write_text(base + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run
    with (run / ".finalize.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        qwen, inputs, _ = load_round2(30)
        run_config = read_json(run / "config.json")
        require(qwen == run_config["qwen"] and read_jsonl(run / "inputs.jsonl") == inputs,
                "The recorded Qwen controls or input manifest differ")
        predictions = read_jsonl(run / "predictions.jsonl")
        require(Counter((row["system"], *key(row)) for row in predictions) ==
                Counter((system, *key(row)) for system in ("M0", *DEFENSES) for row in inputs),
                "The downstream journal does not contain the complete run")
        rows, cases, transitions = case_records(
            inputs, predictions, read_jsonl(run / "sanitized_inputs.jsonl"),
            read_jsonl(run / "candidate_predictions.jsonl"))
        finish_reports(run, rows, cases, transitions)
        current = list(augment_predictions(inputs, run_current_m0(run, qwen, inputs)))
        write_jsonl(run / "m0_current" / "scored_predictions.jsonl", current)
        finish_reports(run, rows, cases, transitions, current)
        print(f"Completed {len(predictions) - len(inputs)} defense requests and {len(current)} M0 control requests.",
              flush=True)


if __name__ == "__main__":
    main()
