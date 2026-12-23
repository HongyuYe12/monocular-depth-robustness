from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class GroundTruthMetrics:
    """带真实深度标注时使用的核心评价指标。"""

    abs_rel: float
    rmse: float
    delta1: float
    edge_f1: float
    valid_pixels: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def valid_depth_mask(
    ground_truth: np.ndarray,
    *,
    min_depth: float,
    max_depth: float,
    crop: str = "none",
) -> np.ndarray:
    """按照数据集协议过滤无效、过近和过远的深度像素。"""
    mask = (
        np.isfinite(ground_truth)
        & (ground_truth > min_depth)
        & (ground_truth <= max_depth)
    )
    return mask & evaluation_crop_mask(ground_truth.shape, crop)


def evaluation_crop_mask(shape: tuple[int, int], crop: str) -> np.ndarray:
    """生成常见单目深度评测裁剪区域。

    裁剪比例来自公开的 Eigen/Garg 评测协议。项目必须在结果中记录具体选项，
    因为不同裁剪方式产生的指标不能直接比较。
    """
    height, width = shape
    crop = crop.lower()
    if crop == "none":
        return np.ones(shape, dtype=bool)
    ratios = {
        "nyu_eigen": (45 / 480, 471 / 480, 41 / 640, 601 / 640),
        "kitti_eigen": (0.3324324, 0.91351351, 0.0359477, 0.96405229),
        "kitti_garg": (0.40810811, 0.99189189, 0.03594771, 0.96405229),
    }
    if crop not in ratios:
        raise ValueError(f"unsupported evaluation crop: {crop}")
    top_ratio, bottom_ratio, left_ratio, right_ratio = ratios[crop]
    top = int(round(top_ratio * height))
    bottom = int(round(bottom_ratio * height))
    left = int(round(left_ratio * width))
    right = int(round(right_ratio * width))
    mask = np.zeros(shape, dtype=bool)
    mask[max(0, top):min(height, bottom), max(0, left):min(width, right)] = True
    return mask


def _fit_scale_shift(source: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """用最小二乘把相对预测对齐到目标空间。"""
    design = np.stack([source, np.ones_like(source)], axis=1)
    scale, shift = np.linalg.lstsq(design, target, rcond=None)[0]
    return float(scale), float(shift)


def align_relative_prediction(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray,
    *,
    prediction_space: str = "inverse_depth",
    alignment: str = "scale_shift",
    larger_is_near: bool = True,
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
) -> np.ndarray:
    """把相对深度输出转换为可与米制真值比较的深度。

    Depth Anything V2 relative 与 MiDaS 的输出通常更接近逆深度：数值越大，
    物体越靠近相机。评测时先在逆深度空间做尺度/偏移对齐，再转换回深度。
    这不会把模型变成真正的米制模型，因此报告中必须注明对齐协议。
    """
    if prediction.shape != ground_truth.shape:
        raise ValueError("prediction and ground truth must have the same shape")
    if prediction_space not in {"inverse_depth", "depth", "metric_depth"}:
        raise ValueError(f"unsupported prediction_space: {prediction_space}")
    if alignment not in {"scale_shift", "scale", "none"}:
        raise ValueError(f"unsupported alignment: {alignment}")

    prediction = prediction.astype(np.float64)
    ground_truth = ground_truth.astype(np.float64)
    valid = mask & np.isfinite(prediction)
    if int(valid.sum()) < 2:
        raise ValueError("too few valid pixels for depth alignment")

    if prediction_space == "metric_depth":
        aligned_depth = prediction
    else:
        source = prediction if larger_is_near else -prediction
        target = 1.0 / ground_truth if prediction_space == "inverse_depth" else ground_truth
        source_valid = source[valid]
        target_valid = target[valid]

        if alignment == "scale_shift":
            scale, shift = _fit_scale_shift(source_valid, target_valid)
        elif alignment == "scale":
            denominator = float(np.dot(source_valid, source_valid))
            scale = float(np.dot(source_valid, target_valid) / max(denominator, 1e-12))
            shift = 0.0
        else:
            scale, shift = 1.0, 0.0

        aligned = scale * source + shift
        if prediction_space == "inverse_depth":
            # 逆深度必须为正；裁剪后再取倒数可避免除零和负深度。
            aligned_depth = 1.0 / np.clip(aligned, 1.0 / max_depth, 1.0 / min_depth)
        else:
            aligned_depth = aligned

    return np.clip(aligned_depth, min_depth, max_depth).astype(np.float32)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """仅用 NumPy 扩张边缘，允许预测边缘有少量像素偏移。"""
    if radius <= 0:
        return mask
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    result = np.zeros_like(mask, dtype=bool)
    for offset_y in range(2 * radius + 1):
        for offset_x in range(2 * radius + 1):
            result |= padded[
                offset_y : offset_y + mask.shape[0],
                offset_x : offset_x + mask.shape[1],
            ]
    return result


def depth_edge_f1(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    mask: np.ndarray,
    *,
    percentile: float = 90.0,
    tolerance: int = 1,
) -> float:
    """计算深度边缘 F1，重点衡量物体边界是否稳定。"""
    pred_log = np.log(np.clip(prediction.astype(np.float64), 1e-6, None))
    gt_log = np.log(np.clip(ground_truth.astype(np.float64), 1e-6, None))
    pred_grad = np.hypot(*np.gradient(pred_log))
    gt_grad = np.hypot(*np.gradient(gt_log))
    valid_grad = mask & np.isfinite(pred_grad) & np.isfinite(gt_grad)
    if not np.any(valid_grad):
        return float("nan")

    pred_threshold = np.percentile(pred_grad[valid_grad], percentile)
    gt_threshold = np.percentile(gt_grad[valid_grad], percentile)
    pred_edges = valid_grad & (pred_grad >= pred_threshold)
    gt_edges = valid_grad & (gt_grad >= gt_threshold)
    if not pred_edges.any() and not gt_edges.any():
        return 1.0
    if not pred_edges.any() or not gt_edges.any():
        return 0.0

    precision = float((pred_edges & _dilate(gt_edges, tolerance)).sum() / pred_edges.sum())
    recall = float((gt_edges & _dilate(pred_edges, tolerance)).sum() / gt_edges.sum())
    return 2.0 * precision * recall / max(precision + recall, 1e-12)


def evaluate_ground_truth(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    *,
    min_depth: float,
    max_depth: float,
    prediction_space: str = "inverse_depth",
    alignment: str = "scale_shift",
    larger_is_near: bool = True,
    crop: str = "none",
) -> GroundTruthMetrics:
    """对一张预测计算 AbsRel、RMSE、delta1 和深度边缘 F1。"""
    mask = valid_depth_mask(
        ground_truth,
        min_depth=min_depth,
        max_depth=max_depth,
        crop=crop,
    )
    aligned = align_relative_prediction(
        prediction,
        ground_truth,
        mask,
        prediction_space=prediction_space,
        alignment=alignment,
        larger_is_near=larger_is_near,
        min_depth=min_depth,
        max_depth=max_depth,
    )
    valid = mask & np.isfinite(aligned)
    pred_values = aligned[valid].astype(np.float64)
    gt_values = ground_truth[valid].astype(np.float64)
    difference = pred_values - gt_values
    abs_rel = float(np.mean(np.abs(difference) / gt_values))
    rmse = float(np.sqrt(np.mean(difference**2)))
    ratio = np.maximum(pred_values / gt_values, gt_values / pred_values)
    delta1 = float(np.mean(ratio < 1.25))
    edge_f1 = depth_edge_f1(aligned, ground_truth, valid)
    return GroundTruthMetrics(abs_rel, rmse, delta1, edge_f1, int(valid.sum()))
