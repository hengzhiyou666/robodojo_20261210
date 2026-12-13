"""Synthetic calibration and failure modes for sparse RGB scale refinement."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from rgb_agent.perception.scale import refine_scale


def _plane(disparity=20):
    """1 m textured plane. The second camera translates right by 8 cm."""
    h, w, f = 240, 320, 250
    rng = np.random.default_rng(7)
    texture = rng.integers(0, 256, (h, w + disparity), dtype=np.uint8)
    images = np.stack((texture[:, :w], texture[:, disparity:]))
    images = np.repeat(images[..., None], 3, axis=-1)
    K = np.tile([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], (2, 1, 1))
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, 0, 3] = -disparity / f
    depths = np.full((2, h, w), 1.35, dtype=np.float32)
    return images, K, poses, depths


def _refine(*args):
    result, info = refine_scale(*args)
    json.dumps(info, allow_nan=False)
    assert isinstance(info["applied"], bool)
    if not info["applied"]:
        assert info["scale"] == 1.0
        np.testing.assert_array_equal(result, args[-1])
    return result, info


def test_without_opencv(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    _, info = _refine(*_plane())
    assert info["reason"] == "opencv_unavailable"


@pytest.fixture
def stereo():
    pytest.importorskip("cv2")
    return _plane()


@pytest.mark.parametrize("reverse", [False, True])
def test_known_metric_scale_and_outliers(stereo, reverse):
    images, K, poses, depths = stereo
    depths[:, :36] = 3.0
    depths[1, :10] = np.nan
    saved = depths.copy()
    step = -1 if reverse else 1
    corrected, info = _refine(*(a[::step] for a in stereo))
    assert info["applied"] and info["scale"] == pytest.approx(1 / 1.35, rel=0.01)
    assert 12 <= info["inliers"] < info["anchors"]
    np.testing.assert_allclose(corrected[:, 36:], 1.0, atol=0.01)
    np.testing.assert_array_equal(depths, saved)


def test_rotated_camera_and_nonidentity_world_frame(stereo):
    import cv2

    images, K, poses, depths = stereo
    h, w = depths.shape[1:]
    K[1, 0, 0] = 270
    K[1, 1, 1] = 265
    poses[1, :3, :3] = cv2.Rodrigues(np.array([0.04, 0.12, -0.08]))[0]
    poses[1, :3, 3] = [-0.12, 0.07, 0.08]
    # Project the Z=1 plane by homography and compute optical Z in the new frame.
    plane = poses[1, :3, :3].copy()
    plane[:, 2] += poses[1, :3, 3]
    transform = K[1] @ plane @ np.linalg.inv(K[0])
    images[1] = cv2.warpPerspective(images[0], transform, (w, h))
    y, x = np.indices((h, w))
    homogeneous = np.stack([x, y, np.ones_like(x)], axis=-1) @ np.linalg.inv(transform).T
    depths[1] = 1.35 / homogeneous[..., 2]
    world = np.eye(4)
    world[:3, :3] = cv2.Rodrigues(np.array([-0.3, 0.5, 0.1]))[0]
    world[:3, 3] = [0.2, -0.6, 0.1]
    corrected, info = _refine(images, K, poses @ world, depths)
    assert info["applied"]
    np.testing.assert_allclose(corrected, depths / 1.35, rtol=0.02)


def test_orb_fallback(stereo, monkeypatch):
    import cv2

    monkeypatch.delattr(cv2, "SIFT_create", raising=False)
    corrected, info = _refine(*stereo)
    assert info["applied"] and info["detector"] == "ORB"
    np.testing.assert_allclose(corrected, 1.0, atol=0.02)


def test_three_views_must_support_one_scale(stereo):
    images, K, poses, depths = (a[[0, 1, 0]] for a in stereo)
    images[2, :, :-40] = images[0, :, 40:]
    images[2, :, -40:] = 0
    poses[2, 0, 3] = -0.16
    depths /= 2
    corrected, info = _refine(images, K, poses, depths)
    assert info["applied"] and info["supported_views"] == 3
    np.testing.assert_allclose(corrected, 1.0, atol=0.02)
    depths[2] *= 2
    _, info = _refine(images, K, poses, depths)
    assert info["reason"] == "inconsistent_views"


@pytest.mark.parametrize("case", [
    "blank", "small_patch", "vertical_mismatch", "coincident", "behind_camera",
    "tiny_parallax", "bad_calibration", "invalid_predictions", "inconsistent_views",
    "mixed_scale", "depth_edges", "implausible_scale", "no_bias",
])
def test_unreliable_or_redundant_correction_is_skipped(stereo, case):
    images, K, poses, depths = stereo
    if case == "blank":
        images.fill(0)
    elif case == "small_patch":
        images[:, 55:] = images[:, :, 80:] = 0
    elif case == "vertical_mismatch":
        images[1] = np.roll(images[1], 6, axis=0)
    elif case == "coincident":
        poses[1] = poses[0]
    elif case == "behind_camera":
        poses[1, 0, 3] *= -1
    elif case == "tiny_parallax":
        images, K, poses, depths = _plane(disparity=2)
    elif case == "bad_calibration":
        K[0, 0, 0] = np.nan
    elif case == "invalid_predictions":
        depths[0] = 0
        depths[1] = np.nan
    elif case == "inconsistent_views":
        depths[0] = 0.85
    elif case == "mixed_scale":
        depths[:, :120] = 0.5
        depths[:, 120:] = 2.0
    elif case == "depth_edges":
        depths[:, ::2] = 0.5
        depths[:, 1::2] = 2.0
    elif case == "implausible_scale":
        depths.fill(0.1)
    elif case == "no_bias":
        depths.fill(1.0)
    _, info = _refine(images, K, poses, depths)
    assert not info["applied"]


def test_small_opposite_view_bias_recovers_mask_alignment(stereo):
    """One shared factor cannot remove two opposing calibration residuals."""
    from rgb_agent.perception.cloud import build_clouds, select_masks

    images, K, poses, depths = stereo
    depths[0].fill(1.03)
    depths[1].fill(0.97)
    saved = depths.copy()
    masks = np.zeros_like(depths, dtype=bool)
    masks[0, 80:160, 120:220] = True
    masks[1, 80:160, 100:200] = True
    views = {i: dict(rgb=images[i], K=K[i], world_to_optical=poses[i]) for i in range(2)}

    def matched(z):
        return select_masks(views, dict(enumerate(z)), 0, masks[0], {1: [masks[1]]})

    assert set(matched(depths)) == {0}
    corrected, info = _refine(*stereo)
    assert info["reason"] == "scaled_per_view"
    np.testing.assert_allclose(info["view_scales"], 1 / np.array([1.03, .97]), atol=.002)
    assert corrected.dtype == depths.dtype
    assert set(matched(corrected)) == {0, 1}
    target, _, _ = build_clouds(views, dict(enumerate(corrected)), matched(corrected))
    np.testing.assert_allclose(target[:, 2], 1.0, atol=.002)
    np.testing.assert_array_equal(depths, saved)
    rev, info_rev = _refine(*(a[::-1] for a in stereo))
    np.testing.assert_allclose(corrected, rev[::-1], atol=.002)
    assert info_rev["reason"] == "scaled_per_view"


def test_reject_view_specific_correction_if_regions_disagree(stereo):
    images, K, poses, depths = stereo
    depths[0].fill(1.03)
    depths[1].fill(0.97)
    y, x = np.indices(depths.shape[1:])
    depths[0] += np.where((y // 60 + x // 80) % 2, 0.018, -0.018)
    _, info = _refine(images, K, poses, depths)
    assert "view_scales" not in info


def test_three_noisy_views_with_small_biases(stereo):
    """Test calibration independently of the depth model or any simulator."""
    images, K, poses, _ = (a[[0, 1, 0]] for a in stereo)
    h, w = images.shape[1:3]
    poses[:, 0, 3] = [0, -0.08, -0.16]
    rng = np.random.default_rng(2)
    texture = rng.integers(0, 256, (h, w + 40, 3), dtype=np.uint8)
    images = np.stack([texture[:, x:x + w] for x in (0, 20, 40)])
    biases = np.array([0.97, 1., 1.03])
    predictions = (biases[:, None, None] * rng.normal(1., .003, (3, h, w))).astype(np.float32)
    corrected, info = _refine(images, K, poses, predictions)
    assert info["reason"] == "scaled_per_view"
    assert np.mean(np.abs(corrected - 1.)) < .003
    assert np.mean(np.abs(predictions - 1.)) > .02
