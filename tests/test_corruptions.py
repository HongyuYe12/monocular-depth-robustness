import numpy as np
from PIL import Image

from depth_wild.corruptions import apply_corruption, build_ground_truth_corruption_dataset
from depth_wild.io import read_csv


def _image() -> Image.Image:
    pixels = np.tile(np.arange(32, dtype=np.uint8), (24, 1)) * 8
    return Image.fromarray(np.repeat(pixels[..., None], 3, axis=2))


def test_all_six_corruptions_preserve_size():
    cases = {
        "low_light": 0.35,
        "gaussian_noise": 15,
        "motion_blur": 5,
        "jpeg": 40,
        "resolution": 0.5,
        "shadow_highlight_clip": 0.1,
    }
    for name, value in cases.items():
        result = apply_corruption(_image(), name, value, seed=7)
        assert result.size == (32, 24)
        assert result.mode == "RGB"


def test_noise_is_reproducible():
    first = np.asarray(apply_corruption(_image(), "gaussian_noise", 15, seed=7))
    second = np.asarray(apply_corruption(_image(), "gaussian_noise", 15, seed=7))
    assert np.array_equal(first, second)


def test_ground_truth_manifest_generates_nineteen_versions(tmp_path):
    rgb_path = tmp_path / "rgb.png"
    gt_path = tmp_path / "depth.npy"
    _image().save(rgb_path)
    np.save(gt_path, np.ones((24, 32), dtype=np.float32))
    manifest = tmp_path / "ground-truth.csv"
    manifest.write_text(
        "scene_id,dataset,split,source_relpath,rgb_path,ground_truth_path,depth_scale,license\n"
        f"scene-1,nyu,test,scene-1.png,{rgb_path},{gt_path},1.0,test-license\n",
        encoding="utf-8",
    )
    config = tmp_path / "config.json"
    config.write_text(
        """{
          "seed": 17,
          "corruptions": {
            "low_light": [0.6, 0.35, 0.18],
            "gaussian_noise": [5, 15, 30],
            "motion_blur": [5, 11, 21],
            "jpeg": [70, 40, 20],
            "resolution": [0.75, 0.5, 0.25],
            "shadow_highlight_clip": [0.05, 0.1, 0.2]
          }
        }""",
        encoding="utf-8",
    )
    result = build_ground_truth_corruption_dataset(manifest, tmp_path / "dataset", config)
    rows = read_csv(result)
    assert len(rows) == 19
    assert {row["variant"] for row in rows} == {
        "original",
        "low_light",
        "gaussian_noise",
        "motion_blur",
        "jpeg",
        "resolution",
        "shadow_highlight_clip",
    }
    assert (tmp_path / "dataset" / "benchmark.snapshot.json").is_file()
