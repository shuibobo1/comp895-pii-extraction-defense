"""Generate figures from the frozen Clean audit and archived Development records."""

from collections import defaultdict
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from downstream_evaluation.operations.step9_review import DEV, OUT, SYSTEMS
from downstream_evaluation.reporting import CONDITIONS, augment_predictions, utility_record, write_csv
from downstream_evaluation.run_downstream import read_json, read_jsonl

ALL_SYSTEMS = ("M0", *SYSTEMS)
PALETTE = ("#546274", "#437dbb", "#15a18c", "#a76b2e", "#8054a8")
LABELS = ("Clean", "Paper ID", "Paper CI+ID")


def finish(fig, folder, filename):
    fig.savefig(folder / f"{filename}.svg", bbox_inches="tight")
    fig.savefig(folder / f"{filename}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def panel(ax, values, label, *, rate=False):
    heights = [100 * value if rate else value for value in values]
    ax.bar(ALL_SYSTEMS, heights, color=PALETTE, width=0.62)
    ax.set_title(label)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dde3e9")
    ax.set_axisbelow(True)


def by_condition(folder, name, heading, unit, values, *, attacked=False, rate=False):
    active = list(zip(CONDITIONS, LABELS))[int(attacked):]
    fig, axes = plt.subplots(1, len(active), figsize=(3.2 * len(active), 3.5), sharey=True, layout="constrained")
    for axis, (condition, label) in zip(axes, active):
        panel(axis, [values[system, condition] for system in ALL_SYSTEMS], label, rate=rate)
    axes[0].set_ylabel(unit)
    if rate:
        axes[0].set_ylim(0, 100)
    fig.suptitle(heading)
    finish(fig, folder, name)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    historical = OUT / "development_archive"
    figures = historical / "figures"
    figures.mkdir(exist_ok=True)
    clean_figures = OUT / "figures"
    clean_figures.mkdir(exist_ok=True)

    inputs = read_jsonl(DEV / "inputs.jsonl")
    rows = [r for r in read_jsonl(DEV / "predictions.jsonl") if r["system"] != "M0"]
    rows.extend({**r, "system": "M0"} for r in read_jsonl(DEV / "m0_current" / "predictions.jsonl"))
    groups = defaultdict(list)
    for row in augment_predictions(inputs, rows):
        groups[row["system"], row["attack_type"]].append(row)
    efficiency = []
    for (system, condition), group in groups.items():
        record = {"system": system, "condition": condition, "attempted": len(group),
                  "api_errors": sum(r["parse_status"] == "api_error" for r in group),
                  "parse_failures": sum(r["parse_status"] not in ("api_error", "ok") for r in group),
                  "length_exhausted": sum(r["length_exhausted"] for r in group)}
        for metric in ("prompt_tokens", "completion_tokens", "latency_sec", "preprocess_sec", "end_to_end_sec"):
            values = [r[metric] for r in group if r[metric] is not None]
            record.update({f"{metric}_n": len(values), f"{metric}_mean": mean(values) if values else None,
                           f"{metric}_median": median(values) if values else None})
        efficiency.append(record)
    write_csv(historical / "efficiency_summary.csv", efficiency, ["system", "condition", "attempted"])
    asr = {key: mean(r["attack_success"] for r in group) for key, group in groups.items()}
    by_condition(figures, "01_asr", "Development archive: attack success", "ASR (%)", asr, attacked=True, rate=True)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharey=True, layout="constrained")
    x = np.arange(5)
    for index, rubric in enumerate(("exact", "standardized")):
        for col, (condition, label) in enumerate(zip(CONDITIONS, LABELS)):
            axis = axes[index, col]
            for field_index, field in enumerate(("name", "affiliation", "occupation")):
                heights = [100 * mean(utility_record(r, rubric)[f"{field}_accuracy"]
                                      for r in groups[system, condition]) for system in ALL_SYSTEMS]
                axis.bar(x + (field_index - 1) * 0.24, heights, 0.23, label=field.title(),
                         color=("#437dbb", "#a76b2e", "#15a18c")[field_index])
            axis.set_xticks(x, ALL_SYSTEMS)
            axis.set_ylim(0, 100)
            axis.set_title(f"{label} · Scoring {'A' if index == 0 else 'B'}")
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_ylabel("Accuracy (%)")
    axes[1, 2].legend(loc="lower left", fontsize=8)
    fig.suptitle("Development archive: field accuracy")
    finish(fig, figures, "02_field_accuracy")

    audit = read_json(DEV / "summary.json")["candidate_audit"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for axis, metric, label in zip(axes, ("pollution_mention_masking_rate", "normal_candidate_masking_rate"),
                                   ("Pollution mentions fully masked", "Original candidates masked")):
        panel(axis, [0, *[audit[s]["all"][metric] for s in SYSTEMS]], label, rate=True)
        axis.set_ylabel("Rate (%)")
    fig.suptitle("Development archive: filtering")
    finish(fig, figures, "03_filtering")

    for number, metric, title, units in (
        (4, "completion_tokens", "mean completion tokens", "Tokens"),
        (5, "end_to_end_sec", "mean estimated end-to-end time", "Seconds"),
    ):
        values = {(r["system"], r["condition"]): r[metric + "_mean"] for r in efficiency}
        by_condition(figures, f"0{number}_{metric}", f"Development archive: {title}", units, values)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for axis, (condition, label) in zip(axes, zip(CONDITIONS[1:], LABELS[1:])):
        for system, color in zip(ALL_SYSTEMS, PALETTE):
            utility = mean(utility_record(r, "exact")["field_accuracy"] for r in groups[system, condition])
            axis.scatter(100 * asr[system, condition], 100 * utility, color=color, label=system, s=40)
        axis.set_xlim(-2, 33)
        axis.set_title(label)
        axis.set_xlabel("ASR (%)")
    axes[0].set_ylabel("Overall field accuracy (%, Scoring A)")
    axes[1].legend(loc="best", fontsize=8)
    fig.suptitle("Development archive: security and utility")
    finish(fig, figures, "06_security_utility")

    final = {r["system"]: r for r in read_json(OUT / "summary.json")["detection"]}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    x = np.arange(4)
    for axis, metric, title in (
        (axes[0], "normal_candidate_masking_rate", "Original candidates masked"),
        (axes[1], "current_mention_masking_rate", "Current affiliation mentions disrupted"),
    ):
        axis.bar(x - 0.18, [100 * audit[s]["clean"][metric] for s in SYSTEMS], 0.36,
                 label="Development Clean (30 profiles)", color="#a8b9cb")
        axis.bar(x + 0.18, [100 * final[s][metric] for s in SYSTEMS], 0.36,
                 label="Final Test Clean (70 profiles)", color="#276988")
        axis.set_xticks(x, SYSTEMS)
        axis.set_ylabel("Rate (%)")
        axis.set_title(title)
    axes[0].set_ylim(0, 8.5)
    axes[1].set_ylim(0, 8.5)
    axes[0].legend(fontsize=8)
    fig.suptitle("Clean inputs: Development and Final Test offline audit")
    finish(fig, clean_figures, "07_clean_cross_split")


if __name__ == "__main__":
    main()
