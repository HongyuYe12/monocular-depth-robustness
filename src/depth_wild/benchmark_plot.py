from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def plot_benchmark(summary_path: Path, output_dir: Path) -> list[Path]:
    """按数据集、退化类型和指标生成不同强度下的模型对比曲线。"""
    with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["variant"] != "original":
            grouped[(row["dataset"], row["variant"])].append(row)

    metric_labels = {
        "abs_rel": "AbsRel (lower is better)",
        "rmse": "RMSE (lower is better)",
        "delta1": "delta1 (higher is better)",
        "edge_f1": "Depth edge F1 (higher is better)",
        "runtime_seconds": "Runtime / image (s)",
        "abs_rel_degradation_pct": "AbsRel degradation (%)",
    }
    written: list[Path] = []
    for (dataset, variant), items in sorted(grouped.items()):
        series_names = sorted(
            {
                (row["model_id"], row.get("method", "direct"))
                for row in items
            }
        )
        for metric, ylabel in metric_labels.items():
            figure, axis = plt.subplots(figsize=(7.2, 4.5))
            for model_id, method in series_names:
                model_rows = sorted(
                    (
                        row
                        for row in items
                        if row["model_id"] == model_id
                        and row.get("method", "direct") == method
                    ),
                    key=lambda row: float(row["severity"]),
                )
                axis.plot(
                    [float(row["severity"]) for row in model_rows],
                    [float(row[metric]) for row in model_rows],
                    marker="o",
                    linewidth=2,
                    label=f"{model_id} / {method}",
                )
            axis.set_title(f"{dataset.upper()} - {variant}")
            axis.set_xlabel("Corruption severity")
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.3)
            axis.legend()
            figure.tight_layout()
            path = output_dir / f"{dataset}-{variant}-{metric}.png"
            figure.savefig(path, dpi=160)
            plt.close(figure)
            written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot ground-truth robustness benchmark curves.")
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path in plot_benchmark(args.summary, args.output):
        print(path)


if __name__ == "__main__":
    main()
