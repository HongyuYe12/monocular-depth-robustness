from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image, ImageOps

from .fusion import (
    adaptive_fuse_with_flip,
    enhance_low_light,
    estimate_input_quality,
    fixed_average_predictions,
)
from .infer import colorize_depth
from .io import read_csv, write_csv
from .model import DepthEstimator


class DepthPredictor(Protocol):
    """允许测试使用轻量假模型，真实运行则使用公开预训练模型。"""

    device: str

    def predict(self, image: Image.Image) -> np.ndarray: ...


ABLATION_METHODS = (
    "direct",
    "enhanced",
    "enhanced_fusion",
    "flip_fusion",
    "adaptive_fusion",
)

PREDICTION_FIELDS = [
    "scene_id",
    "dataset",
    "split",
    "model_id",
    "method",
    "variant",
    "severity",
    "value",
    "image_path",
    "prediction_path",
    "visualization_path",
    "ground_truth_path",
    "depth_scale",
    "prediction_space",
    "alignment",
    "larger_is_near",
    "runtime_seconds",
    "input_quality",
    "enhanced_quality",
    "reliability_score",
    "reliability_level",
    "enhanced_consistency",
    "flip_consistency",
    "original_weight",
    "enhanced_weight",
    "flip_weight",
]


def _timed_prediction(estimator: DepthPredictor, image: Image.Image) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    depth = estimator.predict(image)
    return depth, time.perf_counter() - started


def predict_ablation_variants(
    image: Image.Image,
    estimator: DepthPredictor,
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, float | str]]:
    """一次完成三次模型推理，并构造五种消融方案。

    所有方法共用同一模型和同一输入尺寸。融合只对相对深度做尺度/偏移对齐，
    不使用 Ground Truth，因此测试阶段不存在真值泄漏。
    """
    image = image.convert("RGB")
    original_quality = estimate_input_quality(image)
    enhanced_image = enhance_low_light(image)
    enhanced_quality = estimate_input_quality(enhanced_image)
    flipped_image = ImageOps.mirror(image)

    direct_depth, direct_time = _timed_prediction(estimator, image)
    enhanced_depth, enhanced_time = _timed_prediction(estimator, enhanced_image)
    flipped_raw, flip_time = _timed_prediction(estimator, flipped_image)
    # 模型看到的是翻转图；预测完成后必须翻回原坐标再比较。
    flip_depth = np.fliplr(flipped_raw).copy()

    enhanced_fusion = fixed_average_predictions(direct_depth, enhanced_depth)
    flip_fusion = fixed_average_predictions(direct_depth, flip_depth)
    adaptive_fusion, details = adaptive_fuse_with_flip(
        direct_depth,
        enhanced_depth,
        flip_depth,
        original_quality=original_quality.overall,
        enhanced_quality=enhanced_quality.overall,
    )
    predictions = {
        "direct": direct_depth,
        "enhanced": enhanced_depth,
        "enhanced_fusion": enhanced_fusion,
        "flip_fusion": flip_fusion,
        "adaptive_fusion": adaptive_fusion,
    }
    runtimes = {
        "direct": direct_time,
        "enhanced": enhanced_time,
        "enhanced_fusion": direct_time + enhanced_time,
        "flip_fusion": direct_time + flip_time,
        "adaptive_fusion": direct_time + enhanced_time + flip_time,
    }
    details = {
        **details,
        "input_quality": original_quality.overall,
        "enhanced_quality": enhanced_quality.overall,
    }
    return predictions, runtimes, details


def run_ablation_inference(
    manifest_path: Path,
    output_dir: Path,
    *,
    model_id: str,
    model_name: str,
    device: str,
    prediction_space: str = "inverse_depth",
    alignment: str = "scale_shift",
    larger_is_near: bool = True,
    limit: int | None = None,
    estimator: DepthPredictor | None = None,
    methods: tuple[str, ...] = ABLATION_METHODS,
) -> Path:
    """对统一退化清单运行五种方案，并生成 Ground Truth 评测所需清单。"""
    rows = read_csv(manifest_path)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("manifest contains no rows")
    unknown_methods = set(methods) - set(ABLATION_METHODS)
    if unknown_methods:
        raise ValueError(f"unsupported ablation methods: {sorted(unknown_methods)}")
    predictor = estimator or DepthEstimator(model_id=model_id, device=device)
    raw_dir = output_dir / "raw"
    preview_dir = output_dir / "visualizations"
    raw_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.csv"
    existing: dict[tuple[str, str, str, str, str], dict[str, str]] = {}
    if predictions_path.is_file():
        for record in read_csv(predictions_path):
            key = (
                record["scene_id"],
                record["variant"],
                record["severity"],
                record["model_id"],
                record["method"],
            )
            if (
                Path(record["prediction_path"]).is_file()
                and Path(record["visualization_path"]).is_file()
            ):
                existing[key] = record

    for index, row in enumerate(rows, start=1):
        row_keys = [
            (
                row["scene_id"],
                row["variant"],
                row["severity"],
                model_name,
                method,
            )
            for method in methods
        ]
        if all(key in existing for key in row_keys):
            print(f"[{index}/{len(rows)}] reused {row['scene_id']} {row['variant']}-{row['severity']}")
            continue
        image = Image.open(row["image_path"]).convert("RGB")
        predictions, runtimes, details = predict_ablation_variants(image, predictor)
        identifier = f"{row['scene_id']}__{row['variant']}-{row['severity']}"
        for method in methods:
            depth = predictions[method]
            depth_path = (raw_dir / f"{identifier}__{method}.npy").resolve()
            preview_path = (preview_dir / f"{identifier}__{method}.png").resolve()
            np.save(depth_path, depth, allow_pickle=False)
            colorize_depth(depth).save(preview_path)
            record = {
                    "scene_id": row["scene_id"],
                    "dataset": row["dataset"],
                    "split": row.get("split", "test"),
                    "model_id": model_name,
                    "method": method,
                    "variant": row["variant"],
                    "severity": row["severity"],
                    "value": row.get("value", ""),
                    "image_path": row["image_path"],
                    "prediction_path": str(depth_path),
                    "visualization_path": str(preview_path),
                    "ground_truth_path": row["ground_truth_path"],
                    "depth_scale": row.get("depth_scale", "1.0"),
                    "prediction_space": prediction_space,
                    "alignment": alignment,
                    "larger_is_near": str(bool(larger_is_near)).lower(),
                    "runtime_seconds": f"{runtimes[method]:.6f}",
                    "input_quality": f"{float(details['input_quality']):.6f}",
                    "enhanced_quality": f"{float(details['enhanced_quality']):.6f}",
                    "reliability_score": f"{float(details['score']):.6f}",
                    "reliability_level": details["level"],
                    "enhanced_consistency": f"{float(details['enhanced_consistency']):.6f}",
                    "flip_consistency": f"{float(details['flip_consistency']):.6f}",
                    "original_weight": f"{float(details['original_weight']):.6f}",
                    "enhanced_weight": f"{float(details['enhanced_weight']):.6f}",
                    "flip_weight": f"{float(details['flip_weight']):.6f}",
                }
            key = (
                row["scene_id"],
                row["variant"],
                row["severity"],
                model_name,
                method,
            )
            existing[key] = record
        # 每处理一张图片就保存，CPU 长时间运行中断后仍能保留已有结果。
        ordered_records = [existing[key] for key in sorted(existing)]
        write_csv(predictions_path, ordered_records, PREDICTION_FIELDS)
        print(f"[{index}/{len(rows)}] {identifier}: wrote {len(methods)} methods")
    return predictions_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the five-method depth ablation experiment.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="depth-anything/Depth-Anything-V2-Small-hf")
    parser.add_argument("--model-name", default="depth-anything-v2-small")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--prediction-space", default="inverse_depth")
    parser.add_argument("--alignment", default="scale_shift")
    parser.add_argument("--larger-is-near", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--methods", nargs="+", choices=ABLATION_METHODS, default=ABLATION_METHODS)
    args = parser.parse_args()
    print(
        run_ablation_inference(
            args.manifest,
            args.output,
            model_id=args.model,
            model_name=args.model_name,
            device=args.device,
            prediction_space=args.prediction_space,
            alignment=args.alignment,
            larger_is_near=args.larger_is_near,
            limit=args.limit,
            methods=tuple(args.methods),
        )
    )


if __name__ == "__main__":
    main()
