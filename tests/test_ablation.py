import csv
from pathlib import Path

import numpy as np
from PIL import Image

from depth_wild.ablation import ABLATION_METHODS, run_ablation_inference


class FakeDepthEstimator:
    """不下载模型的测试替身，输出与亮度和水平位置有关的相对深度。"""

    device = "cpu"

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, image: Image.Image) -> np.ndarray:
        self.calls += 1
        gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        horizontal = np.linspace(0, 1, image.width, dtype=np.float32)[None, :]
        return gray + horizontal


def test_ablation_writes_five_methods(tmp_path: Path):
    image_path = tmp_path / "image.png"
    ground_truth_path = tmp_path / "depth.npy"
    pixels = np.tile(np.arange(16, dtype=np.uint8), (12, 1)) * 16
    Image.fromarray(np.repeat(pixels[..., None], 3, axis=2)).save(image_path)
    np.save(ground_truth_path, np.ones((12, 16), dtype=np.float32))
    manifest_path = tmp_path / "manifest.csv"
    fields = [
        "scene_id",
        "dataset",
        "split",
        "variant",
        "severity",
        "value",
        "image_path",
        "ground_truth_path",
        "depth_scale",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "scene_id": "scene-1",
                "dataset": "nyu",
                "split": "test",
                "variant": "original",
                "severity": 0,
                "value": 0,
                "image_path": image_path,
                "ground_truth_path": ground_truth_path,
                "depth_scale": 1.0,
            }
        )

    estimator = FakeDepthEstimator()
    predictions_path = run_ablation_inference(
        manifest_path,
        tmp_path / "predictions",
        model_id="fake/model",
        model_name="fake-model",
        device="cpu",
        estimator=estimator,
    )
    with predictions_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(ABLATION_METHODS)
    assert {row["method"] for row in rows} == set(ABLATION_METHODS)
    assert all(Path(row["prediction_path"]).is_file() for row in rows)
    assert all(0.0 <= float(row["reliability_score"]) <= 1.0 for row in rows)
    assert estimator.calls == 3

    # 第二次运行应复用已有五种结果，不再执行模型前向过程。
    run_ablation_inference(
        manifest_path,
        tmp_path / "predictions",
        model_id="fake/model",
        model_name="fake-model",
        device="cpu",
        estimator=estimator,
    )
    assert estimator.calls == 3
