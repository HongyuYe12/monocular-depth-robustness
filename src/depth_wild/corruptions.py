from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from .io import write_csv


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
    for source in sorted(path for path in input_dir.rglob("*") if path.suffix.lower() in extensions):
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the six-corruption benchmark dataset.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.json"))
    args = parser.parse_args()
    print(build_corruption_dataset(args.input, args.output, args.config))


if __name__ == "__main__":
    main()
