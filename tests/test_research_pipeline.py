import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from depth_wild.pipeline import run_research_pipeline


class FakeEstimator:
    device = "cpu"

    def __init__(self, offset: float) -> None:
        self.offset = offset

    def predict(self, image: Image.Image) -> np.ndarray:
        gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        return gray + self.offset + np.linspace(0, 1, image.width, dtype=np.float32)[None, :]


def test_complete_pipeline_smoke_run_without_model_download(tmp_path: Path):
    rgb_path = tmp_path / "rgb.png"
    gt_path = tmp_path / "depth.npy"
    gradient = np.tile(np.arange(16, dtype=np.uint8), (12, 1)) * 16
    Image.fromarray(np.repeat(gradient[..., None], 3, axis=2)).save(rgb_path)
    np.save(gt_path, np.linspace(0.5, 8.0, 192, dtype=np.float32).reshape(12, 16))
    manifest = tmp_path / "ground-truth.csv"
    manifest.write_text(
        "scene_id,dataset,split,source_relpath,rgb_path,ground_truth_path,depth_scale,license\n"
        f"scene-1,nyu,test,scene.png,{rgb_path},{gt_path},1.0,test-license\n",
        encoding="utf-8",
    )
    config = {
        "seed": 17,
        "models": [
            {"name": "model-a", "model_id": "fake/a"},
            {"name": "model-b", "model_id": "fake/b"},
        ],
        "ablation_methods": [
            "direct",
            "enhanced",
            "enhanced_fusion",
            "flip_fusion",
            "adaptive_fusion",
        ],
        "evaluation": {
            "prediction_space": "inverse_depth",
            "alignment": "scale_shift",
            "larger_is_near": True,
            "nyu": {"min_depth": 0.1, "max_depth": 10.0, "crop": "none"},
        },
        "corruptions": {
            "low_light": [0.6, 0.35, 0.18],
            "gaussian_noise": [5, 15, 30],
            "motion_blur": [5, 11, 21],
            "jpeg": [70, 40, 20],
            "resolution": [0.75, 0.5, 0.25],
            "shadow_highlight_clip": [0.05, 0.1, 0.2],
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    summary_path = run_research_pipeline(
        manifest,
        tmp_path / "research",
        config_path,
        device="cpu",
        limit=1,
        estimator_factory=lambda model: FakeEstimator(
            0.1 if model["name"] == "model-a" else 0.2
        ),
    )
    assert summary_path.is_file()
    assert (tmp_path / "research" / "analysis" / "metrics.csv").is_file()
    assert (tmp_path / "research" / "analysis" / "reliability_summary.csv").is_file()
    with (tmp_path / "research" / "predictions.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 10
    assert {row["model_id"] for row in rows} == {"model-a", "model-b"}
