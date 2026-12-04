from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


@dataclass(frozen=True)
class InputQuality:
    """轻量输入质量特征，数值只用于同一项目内的相对比较。"""

    brightness: float
    contrast: float
    clipping_ratio: float
    sharpness: float
    overall: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def estimate_input_quality(image: Image.Image) -> InputQuality:
    """从亮度、对比度、剪切比例和边缘清晰度估计输入质量。"""
    gray = np.asarray(image.convert("L"), dtype=np.float64) / 255.0
    brightness = float(np.mean(gray))
    contrast = float(np.clip(np.std(gray) / 0.25, 0.0, 1.0))
    clipping_ratio = float(np.mean((gray <= 0.02) | (gray >= 0.98)))
    gradient = np.hypot(*np.gradient(gray))
    sharpness = float(np.clip(np.percentile(gradient, 90) / 0.20, 0.0, 1.0))
    exposure_score = float(np.clip(1.0 - abs(brightness - 0.5) / 0.5, 0.0, 1.0))
    overall = float(
        np.clip(
            0.35 * exposure_score
            + 0.20 * contrast
            + 0.25 * sharpness
            + 0.20 * (1.0 - clipping_ratio),
            0.0,
            1.0,
        )
    )
    return InputQuality(brightness, contrast, clipping_ratio, sharpness, overall)


def enhance_low_light(image: Image.Image) -> Image.Image:
    """轻量低光增强基线：亮度补偿、适度对比度与轻微锐化。"""
    quality = estimate_input_quality(image)
    brightness_factor = float(np.clip(0.5 / max(quality.brightness, 0.08), 1.0, 3.0))
    enhanced = ImageEnhance.Brightness(image.convert("RGB")).enhance(brightness_factor)
    enhanced = ImageEnhance.Contrast(enhanced).enhance(1.08)
    return enhanced.filter(ImageFilter.UnsharpMask(radius=1.0, percent=60, threshold=3))


def _affine_align(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    valid = np.isfinite(source) & np.isfinite(reference)
    if int(valid.sum()) < 2:
        raise ValueError("too few finite pixels for prediction alignment")
    design = np.stack([source[valid], np.ones(int(valid.sum()))], axis=1)
    scale, shift = np.linalg.lstsq(design, reference[valid], rcond=None)[0]
    return scale * source + shift


def prediction_consistency(reference: np.ndarray, candidate: np.ndarray) -> float:
    """对齐尺度后计算预测一致性，1 表示非常一致，0 表示差异很大。"""
    aligned = _affine_align(candidate.astype(np.float64), reference.astype(np.float64))
    valid = np.isfinite(aligned) & np.isfinite(reference)
    reference_range = np.percentile(reference[valid], 98) - np.percentile(reference[valid], 2)
    nrmse = np.sqrt(np.mean((aligned[valid] - reference[valid]) ** 2)) / max(reference_range, 1e-12)
    return float(np.exp(-4.0 * nrmse))


def adaptive_fuse_predictions(
    original_depth: np.ndarray,
    enhanced_depth: np.ndarray,
    *,
    original_quality: float,
    enhanced_quality: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """根据输入质量与预测一致性，自适应融合原图和增强图预测。"""
    if original_depth.shape != enhanced_depth.shape:
        raise ValueError("predictions must have the same shape")
    aligned_enhanced = _affine_align(
        enhanced_depth.astype(np.float64),
        original_depth.astype(np.float64),
    )
    consistency = prediction_consistency(original_depth, enhanced_depth)
    quality_gain = max(0.0, float(enhanced_quality) - float(original_quality))
    # 增强图只有在质量更好且两次预测相互一致时才获得较高权重。
    enhanced_weight = float(np.clip(0.10 + 0.80 * quality_gain * consistency, 0.05, 0.65))
    fused = (1.0 - enhanced_weight) * original_depth + enhanced_weight * aligned_enhanced
    return fused.astype(np.float32), {
        "consistency": consistency,
        "enhanced_weight": enhanced_weight,
        "original_quality": float(original_quality),
        "enhanced_quality": float(enhanced_quality),
    }
