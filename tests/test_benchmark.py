import csv
import json
from pathlib import Path

import numpy as np

from depth_wild.benchmark import evaluate_benchmark
from depth_wild.benchmark_plot import plot_benchmark


def test_ground_truth_benchmark_writes_metrics_and_summary(tmp_path: Path):
    ground_truth = np.linspace(0.5, 8.0, 100, dtype=np.float32).reshape(10, 10)
    original = 2.0 / ground_truth + 0.3
    corrupted = original.copy()
    corrupted[:, 5:] += 0.4
    gt_path = tmp_path / "gt.npy"
    original_path = tmp_path / "original.npy"
    corrupted_path = tmp_path / "corrupted.npy"
    np.save(gt_path, ground_truth)
    np.save(original_path, original)
    np.save(corrupted_path, corrupted)

    predictions_path = tmp_path / "predictions.csv"
    fields = [
        "scene_id",
        "dataset",
        "model_id",
        "variant",
        "severity",
        "prediction_path",
        "ground_truth_path",
        "depth_scale",
        "prediction_space",
        "alignment",
        "larger_is_near",
        "runtime_seconds",
    ]
    with predictions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for variant, severity, prediction_path in [
            ("original", 0, original_path),
            ("low_light", 1, corrupted_path),
        ]:
            writer.writerow(
                {
                    "scene_id": "scene-1",
                    "dataset": "nyu",
                    "model_id": "fake-model",
                    "variant": variant,
                    "severity": severity,
                    "prediction_path": prediction_path,
                    "ground_truth_path": gt_path,
                    "depth_scale": 1.0,
                    "prediction_space": "inverse_depth",
                    "alignment": "scale_shift",
                    "larger_is_near": "true",
                    "runtime_seconds": 0.01,
                }
            )

    config_path = tmp_path / "benchmark.json"
    config_path.write_text(
        json.dumps(
            {
                "evaluation": {
                    "prediction_space": "inverse_depth",
                    "alignment": "scale_shift",
                    "larger_is_near": True,
                    "nyu": {"min_depth": 0.1, "max_depth": 10.0},
                }
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "analysis"
    metrics_path = evaluate_benchmark(predictions_path, config_path, output_dir)
    assert metrics_path.is_file()
    assert (output_dir / "summary.csv").is_file()
    with metrics_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert float(rows[0]["delta1"]) == 1.0
    assert float(rows[1]["abs_rel"]) > float(rows[0]["abs_rel"])
    figures = plot_benchmark(output_dir / "summary.csv", output_dir / "figures")
    assert figures
    assert all(path.is_file() for path in figures)
