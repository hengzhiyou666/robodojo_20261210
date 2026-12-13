"""Synthetic calibrated views only. Set TEST_DA3_GPU=1 for actual inference."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from rgb_agent.perception.depth import MetricDepth, _baseline_scale, _centers, _prepare


def _plane():
    # Unit-distance frontoparallel textured plane, f * baseline / Z = 60 px.
    tile = np.random.default_rng(123).integers(0, 255, (360, 460, 3), dtype=np.uint8)
    images = np.stack([tile[:300, :400], tile[:300, 60:], tile[60:, :400]])
    K = np.repeat([[[400., 0, 200], [0, 400., 150], [0, 0, 1]]], 3, axis=0)
    poses = np.repeat([np.eye(4)], 3, axis=0)
    poses[1, 0, 3] = poses[2, 1, 3] = -0.15
    return images, K, poses


def test_rejects_unknown_scale_and_invalid_calibration():
    images, K, poses = _plane()
    model = MetricDepth()
    with pytest.raises(ValueError, match="two"):
        model.predict(images[:1], K[:1], poses[:1])
    with pytest.raises(ValueError, match="baseline"):
        model.predict(images, K, poses[[0, 0, 0]])
    poses[1, 1, 1] = -1
    with pytest.raises(ValueError, match="rigid"):
        model.predict(images, K, poses)


def test_camera_centres_and_stereo_scale():
    _, _, poses = _plane()
    poses[1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    known = _centers(poses[:2])
    np.testing.assert_allclose(known[1], [0, -0.15, 0])
    assert _baseline_scale(known, 4 * known + 1) == pytest.approx(0.25)
    with pytest.raises(ValueError, match="baseline"):
        _baseline_scale(known, np.zeros_like(known))


def test_padding_preserves_image_and_calibration():
    images, K, poses = _plane()
    K[:, 0, 2] += [10, -11, 2]
    K[:, 1, 2] += [-3, 8, -5]
    original = K.copy()
    padded, centered, _, offsets = _prepare(images, K, poses)
    np.testing.assert_array_equal(K, original)
    for i, (x, y) in enumerate(offsets):
        np.testing.assert_array_equal(padded[i, y:y+300, x:x+400], images[i])
        np.testing.assert_allclose(centered[i, :2, 2], np.array(padded.shape[2:0:-1]) / 2)


@pytest.mark.skipif(os.getenv("TEST_DA3_GPU") != "1", reason="opt-in CUDA model test")
def test_gpu_metric_depth():
    images, K, poses = _plane()
    model = MetricDepth()
    z = model.predict(images, K, poses)
    assert z.shape == images.shape[:3] and z.dtype == np.float32
    assert np.isfinite(z).mean() > 0.95
    doubled = poses.copy()
    doubled[:, :3, 3] *= 2
    np.testing.assert_allclose(model.predict(images, K, doubled), 2 * z,
                               rtol=0.02, equal_nan=True)
    pair = model.predict(images[:2], K[:2], poses[:2])
    assert pair.shape == (2, 300, 400)
    assert np.nanmedian(pair) > 0
