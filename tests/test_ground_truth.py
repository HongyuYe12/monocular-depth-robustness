import numpy as np

from depth_wild.ground_truth import evaluate_ground_truth


def test_metric_depth_perfect_prediction():
    ground_truth = np.linspace(0.5, 8.0, 100, dtype=np.float32).reshape(10, 10)
    metrics = evaluate_ground_truth(
        ground_truth,
        ground_truth,
        min_depth=0.1,
        max_depth=10.0,
        prediction_space="metric_depth",
        alignment="none",
    )
    assert metrics.abs_rel < 1e-7
    assert metrics.rmse < 1e-7
    assert metrics.delta1 == 1.0
    assert metrics.edge_f1 == 1.0


def test_inverse_depth_scale_shift_alignment():
    ground_truth = np.linspace(0.5, 8.0, 100, dtype=np.float32).reshape(10, 10)
    relative_inverse_depth = 3.5 / ground_truth - 2.0
    metrics = evaluate_ground_truth(
        relative_inverse_depth,
        ground_truth,
        min_depth=0.1,
        max_depth=10.0,
        prediction_space="inverse_depth",
        alignment="scale_shift",
        larger_is_near=True,
    )
    assert metrics.abs_rel < 1e-5
    assert metrics.delta1 == 1.0
