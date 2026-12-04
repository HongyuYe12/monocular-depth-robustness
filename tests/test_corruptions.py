import numpy as np
from PIL import Image

from depth_wild.corruptions import apply_corruption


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
