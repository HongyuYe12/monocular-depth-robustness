import numpy as np
from PIL import Image

from depth_wild.fusion import (
    adaptive_fuse_predictions,
    adaptive_fuse_with_flip,
    enhance_low_light,
    estimate_input_quality,
    reliability_from_consistency,
)


def test_low_light_enhancement_improves_quality_score():
    dark = Image.new("RGB", (32, 24), (20, 25, 30))
    enhanced = enhance_low_light(dark)
    assert estimate_input_quality(enhanced).overall > estimate_input_quality(dark).overall


def test_adaptive_fusion_preserves_identical_predictions():
    depth = np.linspace(0, 1, 100, dtype=np.float32).reshape(10, 10)
    fused, details = adaptive_fuse_predictions(
        depth,
        depth.copy(),
        original_quality=0.4,
        enhanced_quality=0.7,
    )
    assert np.allclose(fused, depth)
    assert details["consistency"] > 0.999


def test_three_way_fusion_weights_and_reliability():
    depth = np.linspace(0, 1, 100, dtype=np.float32).reshape(10, 10)
    fused, details = adaptive_fuse_with_flip(
        depth,
        depth * 2 + 3,
        depth * 0.5 - 1,
        original_quality=0.8,
        enhanced_quality=0.9,
    )
    assert np.allclose(fused, depth, atol=1e-5)
    assert abs(
        details["original_weight"]
        + details["enhanced_weight"]
        + details["flip_weight"]
        - 1.0
    ) < 1e-8
    assert details["level"] == "high"


def test_reliability_marks_inconsistent_low_quality_case():
    result = reliability_from_consistency(
        input_quality=0.2,
        enhanced_consistency=0.3,
        flip_consistency=0.2,
    )
    assert result.level == "low"
    assert result.score < 0.5
