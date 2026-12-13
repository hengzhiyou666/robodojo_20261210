"""Synthetic RGB stereo only. No task or simulator inputs."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "2_harness").is_dir())
sys.path.insert(0, str(ROOT / "2_harness"))
from rgb_agent.perception import surface


def _stereo(distance=1.0):
    h, w, disparity, f = 192, 256, 24, 210
    texture = np.random.default_rng(43).integers(0, 256, (h, w + disparity, 3), np.uint8)
    images = np.stack([texture[:, :w], texture[:, disparity:]])
    K = np.tile([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]], (2, 1, 1))
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, 0, 3] = -distance * disparity / f
    y, x = np.indices((h, w))
    slope = 0.025 * (x / w - 0.5) + 0.035 * (y / h - 0.5)
    depths = distance * np.stack([1.06 + slope, 0.95 - slope])
    return images, K, poses, depths.astype(np.float32)


def _run(*arrays):
    saved = [a.copy() for a in arrays]
    result, info = surface.refine_surface(*arrays)
    for src, before in zip(arrays, saved):
        np.testing.assert_array_equal(src, before)
    assert result.shape == arrays[-1].shape
    assert result.dtype == arrays[-1].dtype
    json.dumps(info, allow_nan=False)
    return result, info


@pytest.mark.parametrize(
    "case", ["blank", "tiny_texture", "one_image", "missing_depth", "zero_baseline"]
)
def test_unreliable_inputs_do_not_modify_depth(case):
    images, K, poses, depths = _stereo()
    if case == "blank":
        images.fill(113)
    elif case == "tiny_texture":
        images[:, 8:] = 0
        images[:, :, 40:] = 0
    elif case == "one_image":
        images, K, poses, depths = (a[:1] for a in (images, K, poses, depths))
    elif case == "missing_depth":
        depths[:] = np.nan
    elif case == "zero_baseline":
        poses[1] = poses[0]
    result, info = _run(images, K, poses, depths)
    assert not info["applied"]
    np.testing.assert_array_equal(result, depths)


def _require_features():
    if not hasattr(pytest.importorskip("cv2"), "SIFT_create"):
        pytest.skip("SIFT unavailable")


@pytest.mark.parametrize("distance,angle", [(0.57, 0.0), (1.4, 0.74), (2.5, np.pi / 2)])
def test_recover_depth_under_arbitrary_plane_normal_and_offset(distance, angle):
    _require_features()
    images, K, poses, depths = _stereo(distance)
    c, s = np.cos(angle), np.sin(angle)
    # Rotate and translate the world frame, leaving exactly the same pixels.
    transform = np.array([[c, 0, s, 0.42], [0, 1, 0, -0.15], [-s, 0, c, 0.28], [0, 0, 0, 1]])
    corrected, info = _run(images, K, poses @ transform, depths)
    assert info["applied"]
    np.testing.assert_allclose(corrected, distance, rtol=0.005)


def test_missing_depth_is_not_reconstructed_or_borrowed_from_another_view():
    _require_features()
    images, K, poses, depths = _stereo()
    depths[0] = np.nan
    depths[1, :4] = np.nan
    depths[1, 4:10] = 0
    corrected, info = _run(images, K, poses, depths)
    assert info["applied"]
    np.testing.assert_array_equal(corrected[0], depths[0])
    np.testing.assert_array_equal(corrected[1, :10], depths[1, :10])
    np.testing.assert_allclose(corrected[1, 10:], 1.0, atol=0.005)


def _grid():
    size = 120
    y, x = np.indices((12, 12))
    uv = np.column_stack([x.ravel(), y.ravel()]) * 10 + 5
    check = ((x + 2 * y) % 4 == 0).ravel()
    k = np.array([[100.0, 0, 60], [0, 100.0, 60], [0, 0, 1.0]])
    args = (k, np.eye(4), np.array([0.0, 0.0, 1.0]), 1.0)
    return np.full((size, size), 1.06, np.float32), uv, check, args


@pytest.mark.parametrize("case", ["empty_train", "empty_check", "sparse", "disagree"])
def test_spatial_validation_requires_both_sets_and_agreement(case):
    depths, uv, check, args = _grid()
    if case == "empty_train":
        uv = uv[check]
    elif case == "empty_check":
        uv = uv[~check]
    elif case == "sparse":
        uv = uv[:11]
    elif case == "disagree":
        for x, y in uv[check]:
            depths[y : y + 2, x : x + 2] = 0.95
    assert surface._adjust(depths, uv, np.ones(len(uv)), *args) is None


def test_nearby_surfaces_retain_thickness_along_camera_rays():
    z, uv, _, args = _grid()
    # Two local regions at different elevations and one far from the plane.
    z[31:60, 51:73] -= 0.09
    z[61:79, 11:33] -= 0.055
    z[:5] = 2.5
    saved = z.copy()
    value = surface._adjust(z, uv, np.ones(len(uv)), *args)
    assert value is not None
    corrected, info = value
    json.dumps(info, allow_nan=False)
    np.testing.assert_array_equal(z, saved)
    np.testing.assert_array_equal(corrected[:5], saved[:5])
    np.testing.assert_allclose(corrected[5:], saved[5:] - 0.06, atol=0.001)


def test_skip_expensive_pass_for_consistent_depth(monkeypatch):
    def unexpected(*args):
        pytest.fail("unexpected second feature pass")

    monkeypatch.setattr(surface, "refine_surface", unexpected)
    arrays = _stereo()
    for reason in ("already_consistent", "scaled_per_view", "scaled", "invalid_calibration"):
        info = dict(reason=reason, log_mad=0.005)
        depth, report = surface.refine_if_needed(*arrays, info)
        assert depth is arrays[-1] and info == report


def test_unresolved_scale_can_use_stereo_plane():
    _require_features()
    arrays = _stereo()
    info = dict(reason="scaled", log_mad=0.05)
    depth, report = surface.refine_if_needed(*arrays, info)
    assert report["surface"]["applied"]
    np.testing.assert_allclose(depth, 1.0, atol=0.005)
