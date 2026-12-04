import numpy as np
from PIL import Image

from depth_wild.fusion import adaptive_fuse_predictions, enhance_low_light, estimate_input_quality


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
