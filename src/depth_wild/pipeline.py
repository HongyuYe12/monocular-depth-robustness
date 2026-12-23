from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from .ablation import PREDICTION_FIELDS, DepthPredictor, run_ablation_inference
from .benchmark import evaluate_benchmark
from .benchmark_plot import plot_benchmark
from .corruptions import build_ground_truth_corruption_dataset
from .io import read_csv, write_csv


def run_research_pipeline(
    ground_truth_manifest: Path,
    output_dir: Path,
    config_path: Path,
    *,
    device: str = "auto",
    limit: int | None = None,
    estimator_factory: Callable[[dict[str, object]], DepthPredictor] | None = None,
) -> Path:
    """运行完整研究流程：数据退化、两模型消融、真值评测和曲线生成。"""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    models = list(config.get("models", []))
    methods = tuple(config.get("ablation_methods", []))
    if len(models) < 2:
        raise ValueError("benchmark config must define at least two models")
    if not methods:
        raise ValueError("benchmark config must define ablation_methods")

    dataset_dir = output_dir / "dataset"
    manifest_path = build_ground_truth_corruption_dataset(
        ground_truth_manifest,
        dataset_dir,
        config_path,
    )
    combined_rows: list[dict[str, str]] = []
    evaluation = dict(config["evaluation"])
    for model in models:
        model_name = str(model["name"])
        estimator = estimator_factory(model) if estimator_factory else None
        predictions_path = run_ablation_inference(
            manifest_path,
            output_dir / "predictions" / model_name,
            model_id=str(model["model_id"]),
            model_name=model_name,
            device=device,
            prediction_space=str(model.get("prediction_space", evaluation["prediction_space"])),
            alignment=str(model.get("alignment", evaluation["alignment"])),
            larger_is_near=bool(model.get("larger_is_near", evaluation["larger_is_near"])),
            limit=limit,
            methods=methods,
            estimator=estimator,
        )
        combined_rows.extend(read_csv(predictions_path))

    combined_predictions = output_dir / "predictions.csv"
    write_csv(combined_predictions, combined_rows, PREDICTION_FIELDS)
    analysis_dir = output_dir / "analysis"
    evaluate_benchmark(combined_predictions, config_path, analysis_dir)
    plot_benchmark(analysis_dir / "summary.csv", analysis_dir / "figures")
    # 保存顶层配置快照，记录模型名称和对齐协议。
    (output_dir / "research.snapshot.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return analysis_dir / "summary.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete reproducible robustness study.")
    parser.add_argument("--ground-truth-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.json"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument(
        "--limit", type=int, help="Smoke-test only: limit corrupted inputs per model"
    )
    args = parser.parse_args()
    print(
        run_research_pipeline(
            args.ground_truth_manifest,
            args.output,
            args.config,
            device=args.device,
            limit=args.limit,
        )
    )


if __name__ == "__main__":
    main()
