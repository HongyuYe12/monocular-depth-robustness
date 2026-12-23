from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from .io import read_csv, write_csv

GROUND_TRUTH_CORRUPTION_FIELDS = [
    "scene_id",
    "dataset",
    "split",
    "source_relpath",
    "variant",
    "severity",
    "value",
    "image_path",
    "ground_truth_path",
    "depth_scale",
    "license",
]


def _motion_blur(image: Image.Image, kernel_size: int) -> Image.Image:
    """使用水平滑动平均模拟相机运动模糊，不依赖 OpenCV。"""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("motion blur kernel must be a positive odd number")
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    radius = kernel_size // 2
    padded = np.pad(pixels, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    cumulative = np.cumsum(padded, axis=1, dtype=np.float64)
    cumulative = np.concatenate([np.zeros_like(cumulative[:, :1]), cumulative], axis=1)
    blurred = (cumulative[:, kernel_size:] - cumulative[:, :-kernel_size]) / kernel_size
    return Image.fromarray(np.clip(blurred, 0, 255).astype(np.uint8))


def apply_corruption(
    image: Image.Image,
    corruption: str,
    value: float,
    *,
    seed: int = 0,
) -> Image.Image:
    """对图片施加一种确定性的退化，便于不同模型公平比较。"""
    image = image.convert("RGB")
    if corruption == "low_light":
        return ImageEnhance.Brightness(image).enhance(float(value))
    if corruption == "gaussian_noise":
        rng = np.random.default_rng(seed)
        pixels = np.asarray(image, dtype=np.float32)
        noisy = pixels + rng.normal(0.0, float(value), size=pixels.shape)
        return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
    if corruption == "motion_blur":
        return _motion_blur(image, int(value))
    if corruption == "jpeg":
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(value), optimize=False)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")
    if corruption == "resolution":
        width, height = image.size
        small = image.resize(
            (max(1, round(width * value)), max(1, round(height * value))),
            Image.Resampling.BICUBIC,
        )
        return small.resize((width, height), Image.Resampling.BICUBIC)
    if corruption == "shadow_highlight_clip":
        pixels = np.asarray(image, dtype=np.uint8).copy()
        lower = round(255 * value)
        upper = round(255 * (1.0 - value))
        pixels[pixels <= lower] = 0
        pixels[pixels >= upper] = 255
        return Image.fromarray(pixels)
    raise ValueError(f"unsupported corruption: {corruption}")


def build_corruption_dataset(input_dir: Path, output_dir: Path, config_path: Path) -> Path:
    """生成六类退化数据并记录 manifest，原图只复制到输出目录。"""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(config.get("seed", 17))
    rows: list[dict[str, object]] = []
    extensions = {".jpg", ".jpeg", ".png"}
    for source in sorted(
        path for path in input_dir.rglob("*") if path.suffix.lower() in extensions
    ):
        relative = source.relative_to(input_dir)
        scene_id = hashlib.sha1(str(relative).encode("utf-8")).hexdigest()[:12]
        image = Image.open(source).convert("RGB")
        original_path = output_dir / scene_id / "original.png"
        original_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(original_path)
        rows.append(
            {
                "scene_id": scene_id,
                "source_relpath": str(relative),
                "variant": "original",
                "severity": 0,
                "value": 0,
                "image_path": str(original_path),
            }
        )
        for corruption, values in dict(config["corruptions"]).items():
            for severity, value in enumerate(values, start=1):
                variant = apply_corruption(
                    image,
                    corruption,
                    float(value),
                    seed=seed + int(scene_id[:8], 16) + severity,
                )
                variant_path = output_dir / scene_id / f"{corruption}-{severity}.png"
                variant.save(variant_path)
                rows.append(
                    {
                        "scene_id": scene_id,
                        "source_relpath": str(relative),
                        "variant": corruption,
                        "severity": severity,
                        "value": value,
                        "image_path": str(variant_path),
                    }
                )
    manifest = output_dir / "manifest.csv"
    write_csv(
        manifest,
        rows,
        ["scene_id", "source_relpath", "variant", "severity", "value", "image_path"],
    )
    return manifest


def build_ground_truth_corruption_dataset(
    ground_truth_manifest: Path,
    output_dir: Path,
    config_path: Path,
) -> Path:
    """从 NYU/KITTI 清单生成统一退化集，并保留真实深度路径。

    公开数据不复制进 Git。输出清单只记录本机路径，便于两个模型和所有消融
    方法复用完全相同的输入，避免人工拼接实验结果。
    """
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(config.get("seed", 17))
    rows: list[dict[str, object]] = []
    for source_row in read_csv(ground_truth_manifest):
        scene_id = source_row["scene_id"]
        image_path = Path(source_row["rgb_path"])
        if not image_path.is_file():
            raise FileNotFoundError(f"missing RGB image: {image_path}")
        ground_truth_path = Path(source_row["ground_truth_path"])
        if not ground_truth_path.is_file():
            raise FileNotFoundError(f"missing ground truth: {ground_truth_path}")
        image = Image.open(image_path).convert("RGB")
        scene_dir = output_dir / scene_id
        scene_dir.mkdir(parents=True, exist_ok=True)
        original_path = (scene_dir / "original.png").resolve()
        image.save(original_path)

        common = {
            "scene_id": scene_id,
            "dataset": source_row["dataset"].lower(),
            "split": source_row.get("split", "test"),
            "source_relpath": source_row.get("source_relpath", image_path.name),
            "ground_truth_path": str(ground_truth_path.resolve()),
            "depth_scale": source_row.get("depth_scale", "1.0"),
            "license": source_row.get("license", "official-dataset-terms"),
        }
        rows.append(
            {
                **common,
                "variant": "original",
                "severity": 0,
                "value": 0,
                "image_path": str(original_path),
            }
        )
        scene_seed = seed + int(hashlib.sha1(scene_id.encode("utf-8")).hexdigest()[:8], 16)
        for corruption, values in dict(config["corruptions"]).items():
            for severity, value in enumerate(values, start=1):
                variant = apply_corruption(
                    image,
                    corruption,
                    float(value),
                    seed=scene_seed + severity,
                )
                variant_path = (scene_dir / f"{corruption}-{severity}.png").resolve()
                variant.save(variant_path)
                rows.append(
                    {
                        **common,
                        "variant": corruption,
                        "severity": severity,
                        "value": value,
                        "image_path": str(variant_path),
                    }
                )

    manifest = output_dir / "manifest.csv"
    write_csv(manifest, rows, GROUND_TRUTH_CORRUPTION_FIELDS)
    # 保存配置快照，保证未来修改配置后仍能追溯本次实验。
    (output_dir / "benchmark.snapshot.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the six-corruption benchmark dataset.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Folder of unlabelled RGB images")
    source.add_argument(
        "--ground-truth-manifest",
        type=Path,
        help="CSV containing RGB and metric ground-truth paths",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.json"))
    args = parser.parse_args()
    if args.ground_truth_manifest:
        print(
            build_ground_truth_corruption_dataset(
                args.ground_truth_manifest,
                args.output,
                args.config,
            )
        )
    else:
        print(build_corruption_dataset(args.input, args.output, args.config))


if __name__ == "__main__":
    main()
