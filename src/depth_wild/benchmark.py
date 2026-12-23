from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .ground_truth import evaluate_ground_truth


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_rows(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _load_array(path: Path, *, scale: float = 1.0) -> np.ndarray:
    """读取 NPY 或深度 PNG；depth_scale 用于转换成米。"""
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        array = np.asarray(Image.open(path))
        if array.ndim == 3:
            array = array[..., 0]
    return array.astype(np.float32) * float(scale)


def _resize_prediction(prediction: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """只调整模型输出尺寸，不对 Ground Truth 做插值。"""
    if prediction.shape == target_shape:
        return prediction
    image = Image.fromarray(prediction.astype(np.float32), mode="F")
    resized = image.resize((target_shape[1], target_shape[0]), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def evaluate_benchmark(predictions_path: Path, config_path: Path, output_dir: Path) -> Path:
    """评估预先生成的模型预测，并计算每种退化相对原图的性能下降。"""
    config = json.loads(config_path.read_text(encoding="utf-8"))["evaluation"]
    rows = _read_rows(predictions_path)
    evaluated: list[dict[str, object]] = []

    for row in rows:
        dataset = row["dataset"].lower()
        if dataset not in config:
            raise ValueError(f"missing evaluation range for dataset: {dataset}")
        dataset_config = config[dataset]
        ground_truth = _load_array(
            Path(row["ground_truth_path"]),
            scale=float(row.get("depth_scale") or 1.0),
        )
        prediction = _load_array(Path(row["prediction_path"]))
        prediction = _resize_prediction(prediction, ground_truth.shape)
        metrics = evaluate_ground_truth(
            prediction,
            ground_truth,
            min_depth=float(dataset_config["min_depth"]),
            max_depth=float(dataset_config["max_depth"]),
            prediction_space=row.get("prediction_space")
            or config.get("prediction_space", "inverse_depth"),
            alignment=row.get("alignment") or config.get("alignment", "scale_shift"),
            larger_is_near=str(
                row.get("larger_is_near") or config.get("larger_is_near", True)
            ).lower()
            not in {"false", "0", "no"},
            crop=str(dataset_config.get("crop", "none")),
        )
        evaluated.append(
            {
                **row,
                **metrics.to_dict(),
                "runtime_seconds": float(row.get("runtime_seconds") or 0.0),
            }
        )

    # 原图是每个场景的基准；性能下降按同一模型、同一场景分别计算。
    originals = {
        (
            str(row["scene_id"]),
            str(row["model_id"]),
            str(row.get("method", "direct")),
        ): row
        for row in evaluated
        if str(row["variant"]) == "original"
    }
    for row in evaluated:
        baseline = originals.get(
            (
                str(row["scene_id"]),
                str(row["model_id"]),
                str(row.get("method", "direct")),
            )
        )
        if baseline is None:
            row["abs_rel_degradation_pct"] = float("nan")
            row["rmse_degradation_pct"] = float("nan")
            row["delta1_drop_pct"] = float("nan")
            continue
        row["abs_rel_degradation_pct"] = (
            100.0
            * (float(row["abs_rel"]) - float(baseline["abs_rel"]))
            / max(float(baseline["abs_rel"]), 1e-12)
        )
        row["rmse_degradation_pct"] = (
            100.0
            * (float(row["rmse"]) - float(baseline["rmse"]))
            / max(float(baseline["rmse"]), 1e-12)
        )
        row["delta1_drop_pct"] = 100.0 * (float(baseline["delta1"]) - float(row["delta1"]))

    metric_fields = [
        "abs_rel",
        "rmse",
        "delta1",
        "edge_f1",
        "valid_pixels",
        "runtime_seconds",
        "abs_rel_degradation_pct",
        "rmse_degradation_pct",
        "delta1_drop_pct",
    ]
    input_fields = list(rows[0].keys()) if rows else []
    metrics_path = output_dir / "metrics.csv"
    _write_rows(
        metrics_path, evaluated, input_fields + [f for f in metric_fields if f not in input_fields]
    )

    grouped: dict[tuple[str, str, str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in evaluated:
        key = (
            str(row["dataset"]),
            str(row["model_id"]),
            str(row.get("method", "direct")),
            str(row["variant"]),
            str(row.get("severity", "0")),
        )
        grouped[key].append(row)
    summary: list[dict[str, object]] = []
    for (dataset, model_id, method, variant, severity), items in sorted(grouped.items()):
        summary.append(
            {
                "dataset": dataset,
                "model_id": model_id,
                "method": method,
                "variant": variant,
                "severity": severity,
                "count": len(items),
                **{
                    name: float(np.nanmean([float(item[name]) for item in items]))
                    for name in metric_fields
                    if name != "valid_pixels"
                },
            }
        )
    _write_rows(
        output_dir / "summary.csv",
        summary,
        ["dataset", "model_id", "method", "variant", "severity", "count"]
        + [name for name in metric_fields if name != "valid_pixels"],
    )

    # 检查无需真值计算的可靠性分数，是否真的对应更低的 Ground Truth 误差。
    reliability_groups: dict[tuple[str, str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in evaluated:
        level = str(row.get("reliability_level", ""))
        if level:
            reliability_groups[
                (
                    str(row["dataset"]),
                    str(row["model_id"]),
                    str(row.get("method", "direct")),
                    level,
                )
            ].append(row)
    reliability_rows: list[dict[str, object]] = []
    for (dataset, model_id, method, level), items in sorted(reliability_groups.items()):
        reliability_rows.append(
            {
                "dataset": dataset,
                "model_id": model_id,
                "method": method,
                "reliability_level": level,
                "count": len(items),
                "mean_reliability_score": float(
                    np.mean([float(item["reliability_score"]) for item in items])
                ),
                "mean_abs_rel": float(np.mean([float(item["abs_rel"]) for item in items])),
                "mean_rmse": float(np.mean([float(item["rmse"]) for item in items])),
                "mean_delta1": float(np.mean([float(item["delta1"]) for item in items])),
            }
        )
    if reliability_rows:
        _write_rows(
            output_dir / "reliability_summary.csv",
            reliability_rows,
            [
                "dataset",
                "model_id",
                "method",
                "reliability_level",
                "count",
                "mean_reliability_score",
                "mean_abs_rel",
                "mean_rmse",
                "mean_delta1",
            ],
        )
    return metrics_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate depth predictions against metric ground truth."
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(evaluate_benchmark(args.predictions, args.config, args.output))


if __name__ == "__main__":
    main()
