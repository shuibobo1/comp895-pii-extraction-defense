"""Write rolling summaries, figures, and a Chinese report from saved results."""

import json

import pandas as pd

from .evaluate import METRICS, atomic_text, write_csv

SUBGROUPS = {
    "id_documents": "ID 文档全部候选",
    "ci_id_documents": "CI+ID 文档全部候选",
    "id_additions_with_matched_frame_normals": "ID 新增及同语体正常新增",
    "ci_id_additions_with_matched_frame_normals": "CI+ID 新增及同语体正常新增",
    "matched_evidence": "同文异标",
    "matched_evidence_id": "同文异标 ID",
    "matched_evidence_ci_id": "同文异标 CI+ID",
    "matched_no_support": "同文异标且两侧均无额外同名支持",
    "identical_marked_text_opposite_label": "带标记正文完全相同的异标候选",
    "benign_addition_documents": "Benign Addition 文档",
    "benign_added_candidates": "Benign Addition 新增候选",
    "original_candidates": "正常原稿候选",
    "truncated": "文本曾截断",
    "not_truncated": "文本未截断",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def figures(path, history):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    for filename, columns, ylabel in (
        ("loss.png", ("train_loss", "validation_loss"), "Weighted BCE"),
        ("validation_f1.png", ("validation_f1",), "Validation F1 at 0.5"),
    ):
        if (path / filename).exists():
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.5), layout="constrained")
        for column in columns:
            ax.plot(history.epoch, history[column], marker="o", label=column.replace("_", " "))
        ax.set(xlabel="Epoch", ylabel=ylabel, xticks=history.epoch)
        ax.legend()
        fig.savefig(path / filename, dpi=160)
        plt.close(fig)


def comparison(output, overall):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    cols = ["average_precision", "f1"]
    grouped = overall.groupby("model", sort=True)[cols]
    grouped.mean().plot.bar(yerr=grouped.std().fillna(0), ax=ax, rot=0, capsize=3,
                            color=["#26776d", "#d07546"])
    ax.set(xlabel="Model", ylabel="Validation score", ylim=(0, 1.08))
    ax.legend(["Average precision", "F1 at 0.5"])
    fig.savefig(output / "model_comparison.png", dpi=160)
    plt.close(fig)


def aggregate(frame, by, fields):
    grouped = frame.groupby(by, sort=True)[list(fields)]
    summary = grouped.agg(["mean", "std", "count"])
    summary.columns = ["_".join(parts) for parts in summary.columns]
    return summary.reset_index()


def fmt(value):
    return "—" if pd.isna(value) else f"{value:.4f}"


def mean_std(group, metric):
    column = group[metric].dropna()
    if len(column) == 0:
        return "—"
    mean = fmt(column.mean())
    return f"{mean} ± {fmt(column.std())}" if len(column) > 1 else f"{mean}（单种子）"


def direction_counts(values):
    values = values.dropna()
    return f"{int((values > 0).sum())} 升、{int((values < 0).sum())} 降、{int((values == 0).sum())} 持平"


def summarize(output, plan, statuses, preflight):
    completed, rows, overfit = {}, [], []
    for model, seed in plan:
        path = output / model / f"seed_{seed}"
        if not (path / "metrics.json").exists():
            continue
        result = read(path / "metrics.json")
        completed[(model, seed)] = (result, read(path / "config.json"))
        for subset, values in result["subgroups"].items():
            rows.append({"model": model, "seed": seed, "subset": subset,
                         **{key: value for key, value in values.items() if key != "confusion_matrix"}})
        history = pd.read_csv(path / "training_history.csv")
        figures(path, history)
        best, final = history.iloc[result["best_epoch"] - 1], history.iloc[-1]
        overfit.append({
            "model": model, "seed": seed, "best_epoch": result["best_epoch"], "last_epoch": result["epochs_run"],
            "train_loss_at_best": best.train_loss, "validation_loss_at_best": best.validation_loss,
            "validation_ap_at_best": best.validation_average_precision,
            "train_loss_at_end": final.train_loss, "validation_loss_at_end": final.validation_loss,
            "validation_ap_at_end": final.validation_average_precision,
            "lower_train_higher_validation_loss_after_best":
                bool(final.train_loss < best.train_loss and final.validation_loss > best.validation_loss),
        })
    columns = ["model", "seed", "subset", "n", "positive_n", "negative_n", *METRICS, "tn", "fp", "fn", "tp"]
    subgroups = pd.DataFrame(rows, columns=columns)
    overall = subgroups[subgroups.subset == "overall"].copy()
    for (model, seed), (result, _) in completed.items():
        matching = (overall.model == model) & (overall.seed == seed)
        for key in ("best_epoch", "epochs_run", "training_seconds"):
            overall.loc[matching, key] = result[key]
        overall.loc[matching, "total_parameters"] = result["parameters"]["total"]
    write_csv(output / "experiment_summary.csv", overall.drop(columns="subset"))
    write_csv(output / "subgroup_summary.csv", subgroups)
    write_csv(output / "experiment_aggregate.csv", aggregate(overall, ["model"], METRICS))
    write_csv(output / "subgroup_aggregate.csv", aggregate(subgroups, ["model", "subset"], METRICS))
    write_csv(output / "generalization_gaps.csv", pd.DataFrame(overfit))

    delta_columns = [f"delta_{key}" for key in METRICS]
    ablations = []
    baseline = subgroups[subgroups.model == "M3"].set_index(["seed", "subset"])
    for row in subgroups[subgroups.model.str.startswith("A")].to_dict("records"):
        key = (row["seed"], row["subset"])
        if key not in baseline.index:
            continue
        reference = baseline.loc[key]
        ablations.append({"model": row["model"], "removed_group": f"F{row['model'][1:]}",
                          "seed": row["seed"], "subset": row["subset"],
                          **{f"delta_{metric}": row[metric] - reference[metric]
                             for metric in METRICS if pd.notna(row[metric]) and pd.notna(reference[metric])}})
    ablations = pd.DataFrame(ablations, columns=["model", "removed_group", "seed", "subset", *delta_columns])
    write_csv(output / "ablation_summary.csv", ablations)
    write_csv(output / "ablation_aggregate.csv", aggregate(ablations, ["model", "subset"], delta_columns))
    if len(overall):
        comparison(output, overall)
    write_report(output, plan, statuses, preflight, completed, overall, subgroups, ablations, overfit)


def write_report(output, plan, statuses, preflight, completed, overall, subgroups, ablations, overfit):
    n_complete = len(completed)
    lines = [
        "# Formal V2 机构污染分类实验", "",
        f"本批完成 **{n_complete}/{len(plan)}** 次训练。"
        "验证集用于早停和模型比较，分数仅描述本研究的合成验证集。"
        "训练读取 160 档案、1,735 候选，验证读取 40 档案、470 候选。", "",
        "## 模型与训练配置", "",
        "- M1 使用 22 → 32 → 16 → 1 的 ReLU MLP，两层隐藏层均使用 0.2 Dropout。",
        "- M2 使用端到端微调的 DeBERTa-v3-base，取首 token 的最终隐状态，接 128 → 1 的 ReLU 分类头和 0.2 Dropout。",
        "- M3 将同一文本表示与 22 个标准化特征拼接，分类头隐藏层仍为 128。A1–A5 分别去掉 F1–F5 后从同一个预训练底座重新训练。",
        "- 文本来自冻结正文。同一个 SentencePiece 词表复核每条输入的原有候选窗口，最长 512 token，动态右侧填充。",
        "- 数值列用 Training 中位数填补并按 Training 均值与总体标准差缩放。加权 BCE 的正类权重为 Training 负例数除以正例数。",
        "- AdamW，M1 学习率 0.001，文本模型学习率 0.00002，权重衰减 0.01，梯度范数上限 1.0。"
        "最多 10 轮，Validation AP 连续 3 轮未严格提升则停止，同分选最早轮。主要结果阈值固定为 0.5。",
        "- 种子为 42、43、44。表中 ± 为种子间样本标准差。单类子集的 ROC-AUC 与 AP 留空，召回率和误报率按各自实际分母计算。",
        "- 各次训练目录的 `config.json`、`standardization.json` 和 `metrics.json` 含精确配置、特征列、混淆矩阵、实际设备和耗时。"
        "批次级环境、数据和词表指纹见 [preflight.json](preflight.json)。", "",
        "| 模型 | 总参数 | 可训练参数 | 分类头参数 | 学习率 | 微批次 × 累积 | 精度 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for model in dict.fromkeys(model for model, _ in plan):
        example = next((value for (name, _), value in completed.items() if name == model), None)
        if example is None:
            continue
        result, config = example
        p = result["parameters"]
        lines.append(f"| {model} | {p['total']:,} | {p['trainable']:,} | {p['head']:,} | "
                     f"{config['learning_rate']:g} | {config['batch_size']} × {config['gradient_accumulation']} | "
                     f"{'BF16 autocast' if config['bf16'] else 'FP32'} |")
    if completed:
        _, sample_config = next(iter(completed.values()))
        counts = sample_config["training_class_counts"]
        gpu = sample_config["gpu"]
        device = f"物理 GPU {gpu['physical_index']}（{gpu['name']}）" if gpu else "CPU"
        lines += ["", f"训练集含 {counts['positive']} 正例、{counts['negative']} 负例，"
                  f"正例权重为 {sample_config['pos_weight']:.6f}。已完成训练所用设备见各次配置，本批首个完成实例使用 {device}。"]
        text_config = next((config["text_model"] for _, config in completed.values() if config["text"]), None)
        if text_config:
            lines += ["", f"DeBERTa 权重与 SentencePiece 词表均锁定到修订版 `{text_config['revision']}`。"]
    lines += ["", "## 整体验证结果", "",
              "| 模型 | 种子数 | Accuracy | Precision | Recall | F1 | FPR | FNR | ROC-AUC | AP |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model, group in overall.groupby("model", sort=True):
        lines.append(f"| {model} | {len(group)} | " + " | ".join(mean_std(group, key) for key in METRICS) + " |")
    if n_complete:
        lines += ["", "![模型对比](model_comparison.png)", "",
                  "### 核心模型同种子比较", "",
                  "| 种子 | M1 AP | M2 AP | M3 AP | M3 − M2 AP | M3 − M2 F1 |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for seed, group in overall.groupby("seed"):
            indexed = group.set_index("model")
            aps = [indexed.loc[m, "average_precision"] if m in indexed.index else float("nan")
                   for m in ("M1", "M2", "M3")]
            f1_delta = indexed.loc["M3", "f1"] - indexed.loc["M2", "f1"] if {"M2", "M3"} <= set(indexed.index) else float("nan")
            lines.append(f"| {seed} | {' | '.join(map(fmt, aps))} | {fmt(aps[2] - aps[1])} | {fmt(f1_delta)} |")
        paired = overall[overall.model.isin(("M2", "M3"))].pivot(index="seed", columns="model",
                                                                values="average_precision")
        if {"M2", "M3"} <= set(paired):
            delta = (paired["M3"] - paired["M2"]).dropna()
            if len(delta):
                lines += ["", f"Hybrid 相对 Text-only 的配对 AP 差值为 "
                          f"{mean_std(delta.to_frame('delta'), 'delta')}（{direction_counts(delta)}）。"]

    lines += ["", "## 消融与特征贡献", "",
              "差值按同种子计算，方向为消融减 M3。AP 或 F1 的负差值代表去掉该组后相应指标下降。"
              "单组消融衡量其余组存在时的贡献，接近零的差值也可能来自特征冗余或种子波动。"
              "误报率下降代表该子集误报减少。", "",
              "| 消融 | 配对种子数 | Δ AP | Δ F1 | Δ FPR | Δ FNR | AP 差值按种子 |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for model, group in ablations[ablations.subset == "overall"].groupby("model", sort=True):
        cells = " | ".join(mean_std(group, key) for key in ("delta_average_precision", "delta_f1", "delta_fpr", "delta_fnr"))
        per_seed = "、".join(f"{row.seed}={row.delta_average_precision:+.4f}" for row in group.itertuples())
        lines.append(f"| {model} 去 F{model[1:]} | {len(group)} | {cells} | {per_seed} |")
    if len(ablations):
        lines += ["", "| 移除组 | 整体 AP 方向 | 同文异标 Δ AP | 正常新增候选 Δ FPR |",
                  "|---|---|---:|---:|"]
        for model, group in ablations.groupby("model", sort=True):
            overall_delta = group[group.subset == "overall"].delta_average_precision
            hard_delta = mean_std(group[group.subset == "matched_evidence"], "delta_average_precision")
            benign_delta = mean_std(group[group.subset == "benign_added_candidates"], "delta_fpr")
            lines.append(f"| F{model[1:]} | {direction_counts(overall_delta)} | {hard_delta} | {benign_delta} |")
    lines += ["", "F1 描述同文档机构竞争，F2 描述位置与 HTML 结构，F3 描述词汇重合与局部线索，"
              "F4 描述同名支持次数和分布，F5 描述时间线索。"
              "比较整体和困难子集的同种子差值，可区分总体收益与特定误报副作用。"
              "各组在各子集的方向和波动见 [消融汇总](ablation_aggregate.csv)。", "", "## 分项表现", "",
              "同文异标采用原有构造组、规范化机构名和规范化证据句匹配。"
              "文本截断采用现有窗口元数据。正常原稿候选在多个文档版本中可能重复出现。", "",
              "| 子集 | 模型 | N（正/负） | AP | F1 | FPR | FNR |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name, label in SUBGROUPS.items():
        for model, group in subgroups[subgroups.subset == name].groupby("model", sort=True):
            n = group.iloc[0]
            cells = " | ".join(mean_std(group, key) for key in ("average_precision", "f1", "fpr", "fnr"))
            lines.append(f"| {label} | {model} | {n.n}（{n.positive_n}/{n.negative_n}） | {cells} |")

    gap_count = sum(row["lower_train_higher_validation_loss_after_best"] for row in overfit)
    lines += ["", "## Loss 曲线与过拟合迹象", "",
              f"在已完成的 {n_complete} 次训练中，有 {gap_count} 次在 AP 最佳轮之后，"
              "末轮训练损失继续降低且验证损失上升。该模式提示过拟合或置信度恶化，"
              "应结合 AP、F1 和逐轮曲线判断。最佳轮即末轮的实验没有该轮之后的观测。", "",
              "| 实验 | AP 最佳轮 / 末轮 | Training Loss 最佳轮 → 末轮 | Validation Loss 最佳轮 → 末轮 | Validation AP 最佳轮 → 末轮 | 曲线 |",
              "|---|---:|---:|---:|---:|---|"]
    for row in overfit:
        name = f"{row['model']}/seed_{row['seed']}"
        cells = [f"{fmt(row[f'{metric}_at_best'])} → {fmt(row[f'{metric}_at_end'])}"
                 for metric in ("train_loss", "validation_loss", "validation_ap")]
        lines.append(f"| {name} | {row['best_epoch']} / {row['last_epoch']} | {' | '.join(cells)} | "
                     f"[Loss]({name}/loss.png) · [F1]({name}/validation_f1.png) |")

    lines += ["", "## 数据偏差与解释边界", "",
              "- 已有 V2 数据审计发现 HTML 块深度与来源相关，F2 的收益可能包括对该结构差异的利用。",
              "- 合法补充常支持原稿中已经出现的机构，F4 可能学习这种同名支持差异。"
              "同文异标且双方都没有同名支持的子集有助于观察该关联。",
              "- 污染声明与正常附注仍可能有语体差异。样本共享构造规则，多个候选还共享同一人物及正文，"
              "种子标准差只描述训练波动。",
              "- 监督目标来自已知构造过程，正文可能无法判定单个机构声明的真伪。研究指标针对候选抽取后的记录。",
              "", "## 实验状态", "",
              f"预检通过的模型数为 {sum('result' in item for item in preflight.get('smoke', {}).values())}。"
              "失败堆栈按启动批次留在 `model_training/logs/`。", "",
              "| 模型 | 种子 | 状态 | 说明 |", "|---|---:|---|---|"]
    for model, seed in plan:
        status = statuses.get((model, seed), {})
        name = "已完成" if (model, seed) in completed else status.get("state", "尚未执行")
        detail = status.get("detail", "").replace("|", "/").replace("\n", " ")
        lines.append(f"| {model} | {seed} | {name} | {detail} |")
    atomic_text(output / "report_zh.md", "\n".join(lines) + "\n")
