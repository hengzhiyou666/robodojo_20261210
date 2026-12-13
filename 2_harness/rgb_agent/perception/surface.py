"""Independent RGB calibration of a dominant plane and per-view depth drift."""
from itertools import combinations

import numpy as np

from .scale import _matches, _sample, _triangulate


def _plane(points, tolerance):
    """Find a dominant surface without assuming its orientation or distance."""
    rng = np.random.default_rng(1)
    a, b, c = points[rng.integers(len(points), size=(3, 256))]
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    errors = np.abs(points @ normals.T - np.sum(normals * a, axis=1))
    errors[:, np.linalg.norm(normals, axis=1) < 0.99] = np.inf
    mask = errors[:, np.argmax((errors < tolerance).sum(axis=0))] < tolerance
    for _ in range(3):
        if mask.sum() < max(24, 0.60 * len(points)):
            return None
        xyz = points[mask]
        mean = xyz.mean(axis=0)
        _, s, v = np.linalg.svd(xyz - mean, full_matrices=False)
        if s[1] < 12 * tolerance * np.sqrt(len(xyz)):
            return None
        normal = v[-1]
        level = mean @ normal
        mask = np.abs(points @ normal - level) < tolerance
    if mask.sum() < max(24, 0.60 * len(points)):
        return None
    return normal, level, mask


def _anchors(cv2, images, K, poses):
    detector = cv2.SIFT_create(nfeatures=2000, contrastThreshold=0.009)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    feat = [detector.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), None) for im in images]
    for i, j in combinations(range(len(images)), 2):
        uv, z = _triangulate(
            cv2, _matches(matcher, feat[i], feat[j]), K[i], K[j], poses[i], poses[j]
        )
        if len(uv):
            rays = np.c_[uv[:, 0], np.ones(len(uv))] @ np.linalg.inv(K[i]).T
            points = (rays * z[:, :1] - poses[i, :3, 3]) @ poses[i, :3, :3]
            yield np.tile([i, j], (len(uv), 1)), uv, z, points


def _design(x, y):
    return np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=-1)


def _robust(A, values, weights, coeff):
    for _ in range(5):
        residual = values - A @ coeff
        bandwidth = np.clip(3 * np.median(abs(residual)), 0.012, 0.08)
        w = weights / (1 + (residual / bandwidth) ** 2) ** 2
        coeff = np.linalg.lstsq(A * w[:, None] ** 0.5, values * w ** 0.5, rcond=None)[0]
    return coeff


def _adjust(z, uv, stereo_z, K, pose, normal, level):
    """Fit smooth depth drift against sparse training anchors and near-plane samples."""
    h, w = z.shape
    samples = _sample(z, uv)
    good = np.isfinite(samples) & (abs(samples / stereo_z - 1) < 0.25)
    uv, samples, stereo_z = uv[good], samples[good], stereo_z[good]
    if len(uv) < 24:
        return None
    # Hold out entire image cells, not individual pixels on a corner.
    xy = uv / [w, h] - 0.5
    cells = (uv / [w, h] * 12).astype(int)
    train = (cells[:, 0] + 2 * cells[:, 1]) % 4 != 0
    if train.sum() < 16 or (~train).sum() < 5 or min(np.ptp(xy[train], axis=0)) < 0.20:
        return None
    A = _design(*xy.T)
    S = A[train]
    values = (samples / stereo_z)[train]
    if np.linalg.cond(S[:, :3]) > 35:
        return None
    init = np.array([np.median(values), 0.0, 0.0])
    base = _robust(S[:, :3], values, np.ones(len(S)), init)
    coeff = np.r_[base, 0.0, 0.0, 0.0]
    # Fit slight curvature only on depth returns close to the initial plane.
    # This avoids learning object edges as changes in the support surface.
    d = np.linalg.inv(K).T @ pose[:3, :3] @ normal
    b = level + pose[:3, 3] @ pose[:3, :3] @ normal
    if abs(b) < 1e-6:
        return None
    sy, sx = np.mgrid[: h : max(1, h // 80), : w : max(1, w // 80)]
    M = _design(sx / w - 0.5, sy / h - 0.5)
    ratio = z[sy, sx] * (sx * d[0] + sy * d[1] + d[2]) / b
    near = abs(ratio - M @ coeff) < 0.035
    if near.mean() < 0.12:
        return None
    coeff2 = _robust(
        np.vstack([S, M[near]]),
        np.r_[values, ratio[near]],
        np.r_[np.ones(len(S)) * near.sum() / len(S), np.ones(near.sum())],
        coeff,
    )
    if np.max(abs(M @ coeff2 - M @ coeff)) < 0.10:
        coeff = coeff2
    pred = A[~train] @ coeff
    err1 = abs(samples[~train] / stereo_z[~train] - 1)
    err2 = abs(samples[~train] / stereo_z[~train] - pred)
    if np.median(err2) >= min(0.015, 0.65 * np.median(err1)) or np.quantile(err2, 0.8) > 0.035:
        return None
    y, x = np.ogrid[:h, :w]
    denom = d[0] * x + d[1] * y + d[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        ideal = b / denom
    q = x / w - 0.5
    r = y / h - 0.5
    fit = coeff[0] + q * (coeff[1] + q * coeff[3] + r * coeff[4]) + r * (coeff[2] + r * coeff[5])
    # Add an optical-axis offset. Two returns on a ray within the near-plane
    # band retain exactly their original normal separation. Fade farther away.
    keep = np.isfinite(z) & (z > 0) & (ideal > 0) & (abs(denom) > 0.2) & (abs(fit - 1) < 0.25)
    result = z.copy()
    weight = np.clip((0.40 - abs(z[keep] / ideal[keep] - fit[keep])) / 0.20, 0.0, 1.0)
    result[keep] += weight * (1 - fit[keep]) * ideal[keep]
    return result, dict(
        anchors=len(uv),
        check=int((~train).sum()),
        before=float(np.median(err1)),
        after=float(np.median(err2)),
    )


def refine_surface(images, K, world_to_optical, depths):
    """Return corrected optical Z and JSON diagnostics, falling back per view."""
    info = dict(applied=False, views={})
    poses = np.asarray(world_to_optical, dtype=float)
    K = np.asarray(K, dtype=float)
    images = np.asarray(images)
    depths = np.asarray(depths)
    n = len(images)
    if (
        depths.ndim != 3
        or images.shape != (*depths.shape, 3)
        or images.dtype != np.uint8
        or depths.dtype.kind != "f"
        or K.shape != (n, 3, 3)
        or poses.shape != (n, 4, 4)
    ):
        raise ValueError("Expected aligned RGB, optical depths, intrinsics and extrinsics")
    if not np.isfinite(K).all() or not np.isfinite(poses).all():
        return depths, dict(info, reason="invalid_calibration")
    try:
        import cv2
    except (ImportError, OSError):
        return depths, dict(info, reason="opencv_unavailable")
    if not hasattr(cv2, "SIFT_create") or len(images) < 2:
        return depths, dict(info, reason="insufficient_views_or_features")
    try:
        pairs = list(_anchors(cv2, images, K, poses))
        if sum(len(p[0]) for p in pairs) < 24:
            return depths, dict(info, reason="insufficient_matches")
        ids, uv, stereo_z, points = [np.concatenate(a) for a in zip(*pairs)]
        fit = _plane(points, 0.005 * np.median(stereo_z))
        if fit is None:
            return depths, dict(info, reason="no_dominant_plane")
        normal, level, inliers = fit
        info.update(anchors=int(inliers.sum()))
        result = depths.copy()
        for i in range(len(images)):
            valid = (ids == i) & inliers[:, None]
            if valid.sum() < 24:
                continue
            refined = _adjust(depths[i], uv[valid], stereo_z[valid], K[i], poses[i], normal, level)
            if refined is not None:
                result[i], info["views"][str(i)] = refined
                info["applied"] = True
    except (cv2.error, np.linalg.LinAlgError):
        return depths, dict(applied=False, reason="geometry_error")
    info["reason"] = "surface_corrected" if info["applied"] else "unreliable_correction"
    return result, info


def refine_if_needed(images, K, poses, depths, scale_info):
    """Only try dense surface calibration if sparse scale checks are inconclusive.

    A residual spread within the scale estimator's 2% deadband does not
    justify the extra feature pass on already consistent observations.
    """
    reason = scale_info.get("reason")
    if reason in {
        "invalid_calibration",
        "geometry_error",
        "opencv_unavailable",
        "insufficient_views_or_resolution",
    }:
        return depths, scale_info
    if reason in {"already_consistent", "scaled_per_view", "scaled"} and scale_info.get(
        "log_mad", np.inf
    ) <= np.log(1.02):
        return depths, scale_info
    updated, details = refine_surface(images, K, poses, depths)
    return updated, {**scale_info, "surface": details}
