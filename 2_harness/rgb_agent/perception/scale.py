"""Check a shared optical-Z scale using only calibrated, synchronized RGB views."""

from itertools import combinations

import numpy as np


def _matches(matcher, first, second):
    """Mutual ratio matches, counting multiple orientations of a corner once."""
    def nearest(a, b):
        return {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(a, b, k=2)
                if m.distance < 0.75 * n.distance}

    ka, da = first
    kb, db = second
    if da is None or db is None or min(len(da), len(db)) < 2:
        return np.empty((0, 2, 2))
    forward, backward = nearest(da, db), nearest(db, da)
    uv = np.array([(ka[i].pt, kb[j].pt) for i, j in forward.items()
                   if backward.get(j) == i], dtype=float).reshape(-1, 2, 2)
    _, unique = np.unique(np.rint(uv / 3), axis=0, return_index=True)
    return uv[unique]


def _triangulate(cv2, uv, ka, kb, a, b):
    """Triangulate in camera A's frame and return optical Z in both frames."""
    rotation = b[:3, :3] @ a[:3, :3].T
    t = b[:3, 3] - rotation @ a[:3, 3]
    if not len(uv) or np.linalg.norm(t) < 1e-6:
        return uv[:0], np.empty((0, 2))

    inv_a, inv_b = np.linalg.inv(ka), np.linalg.inv(kb)
    x, y, z = t
    cross_t = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    fundamental = inv_b.T @ cross_t @ rotation @ inv_a
    pa = np.column_stack((uv[:, 0], np.ones(len(uv))))
    pb = np.column_stack((uv[:, 1], np.ones(len(uv))))
    line_a, line_b = pb @ fundamental, pa @ fundamental.T
    denom = np.minimum(np.linalg.norm(line_a[:, :2], axis=1),
                       np.linalg.norm(line_b[:, :2], axis=1))
    # Both point-to-epipolar-line distances must be below 1.5 pixels.
    good = np.abs((pb * line_b).sum(axis=1)) < 1.5 * denom
    ray_a, ray_b = pa @ inv_a.T @ rotation.T, pb @ inv_b.T
    # Require at least 1.5 degrees of parallax and about five pixels of disparity.
    min_sine = max(np.sin(np.deg2rad(1.5)), 5 / min(ka[0, 0], ka[1, 1], kb[0, 0], kb[1, 1]))
    good &= np.linalg.norm(np.cross(ray_a, ray_b), axis=1) > (
        min_sine * np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_b, axis=1))
    uv = uv[good]
    if not len(uv):
        return uv, np.empty((0, 2))

    proj_a = ka @ np.eye(3, 4)
    proj_b = kb @ np.column_stack((rotation, t))
    xyz_w = cv2.triangulatePoints(proj_a, proj_b, uv[:, 0].T, uv[:, 1].T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz_a = xyz_w[:, :3] / xyz_w[:, 3:]
        xyz_b = xyz_a @ rotation.T + t
        pixels = np.stack((xyz_a @ ka.T, xyz_b @ kb.T), axis=1)
        reproj = pixels[:, :, :2] / pixels[:, :, 2:]
    depths = np.column_stack((xyz_a[:, 2], xyz_b[:, 2]))
    good = (np.isfinite(depths) & (depths > 0)).all(axis=1)
    good &= (np.linalg.norm(reproj - uv, axis=2) < 1.25).all(axis=1)
    return uv[good], depths[good]


def _sample(depth, uv):
    """Exclude invalid samples and corners lying across a depth discontinuity."""
    h, w = depth.shape
    x, y = np.floor(uv).astype(int).T
    block = depth[(y[:, None] + [0, 0, 1, 1]).clip(0, h - 1),
                  (x[:, None] + [0, 1, 0, 1]).clip(0, w - 1)].astype(float)
    lo, hi = block.min(axis=1), block.max(axis=1)
    valid = (lo > 0) & np.isfinite(hi) & (hi < lo * 1.20)
    samples = np.full(len(uv), np.nan)
    samples[valid] = np.median(block[valid], axis=1)
    return samples


def _view_scales(views, uv, log_ratios, size):
    """Give each well-supported image region and camera a single vote."""
    estimates = []
    for view in np.unique(views):
        mask = views == view
        xy = uv[mask] / size
        if len(xy) < 12 or np.min(np.ptp(xy, axis=0)) < 0.25:
            continue
        cells = (4 * xy).astype(int) @ [1, 4]
        occupied = np.unique(cells)
        if len(occupied) >= 5:
            values = log_ratios[mask]
            estimates.append(np.median([np.median(values[cells == c]) for c in occupied]))
    return np.asarray(estimates)


def _validate_view_scales(views, uv, ratios, size, estimates, n):
    """Check camera-dependent bias on disjoint sets of image regions.

    Most inputs share a single scale. Allow small per-view residuals only
    when both halves of a checkerboard support them independently. Require
    every camera, so a view without overlap is never independently scaled.
    """
    if (len(estimates) != n or np.ptp(estimates) <= np.log(1.02)
            or np.ptp(estimates) > np.log(1.15)):
        return False
    center = np.median(estimates)
    for i in range(n):
        keep = views == i
        if keep.sum() < 24:
            return False
        xy = (4 * uv[keep] / size).astype(int)
        cells = xy @ [1, 4]
        ids = np.unique(cells)
        odd = (ids % 4 + ids // 4) % 2 == 1
        if min(odd.sum(), (~odd).sum()) < 4:
            return False
        values = ratios[keep]
        medians = np.array([np.median(values[cells == k]) for k in ids])
        # Predict one half from the other. Reject spatial drift, mixed
        # depth layers, and tiny gains comparable to matching noise.
        for train in (odd, ~odd):
            prediction = np.median(medians[train])
            held = medians[~train]
            residual = np.median(np.abs(held - prediction))
            if residual > np.log(1.01):
                return False
            if (abs(estimates[i] - center) > np.log(1.01)
                    and residual > 0.5 * np.median(np.abs(held - center))):
                return False
    return True


def refine_scale(images, K, world_to_optical, depths):
    """Return scale-corrected depths and JSON-safe diagnostics, without mutation.

    Inputs are VxHxWx3 uint8 RGB, Vx3x3 intrinsics at the image resolution,
    Vx4x4 world-to-optical transforms in metres, and VxHxW predicted optical Z.
    The default correction is shared. Small view-specific biases are corrected
    only with independent spatial support. Unsupported corrections are skipped.
    """
    images, depths = np.asarray(images), np.asarray(depths)
    K, poses = np.asarray(K, dtype=float), np.asarray(world_to_optical, dtype=float)
    info = dict(applied=False, scale=1.0, matches=0, triangulated=0, anchors=0, inliers=0)

    def skip(reason):
        return depths, {**info, "reason": reason}

    if depths.ndim != 3 or images.shape != (*depths.shape, 3) or images.dtype != np.uint8:
        raise ValueError("Expected VxHxWx3 uint8 RGB and matching VxHxW optical depths")
    n, h, w = depths.shape
    if n < 2 or min(h, w) < 16:
        return skip("insufficient_views_or_resolution")
    if (K.shape != (n, 3, 3) or poses.shape != (n, 4, 4)
            or not np.isfinite(K).all() or not np.isfinite(poses).all()
            or (K[:, (0, 1), (0, 1)] <= 0).any() or not np.allclose(K[:, 2], [0, 0, 1])
            or not np.allclose(poses[:, 3], [0, 0, 0, 1])
            or (np.linalg.det(poses[:, :3, :3]) <= 0).any()
            or not np.allclose(poses[:, :3, :3] @ poses[:, :3, :3].transpose(0, 2, 1),
                               np.eye(3), atol=1e-4)):
        return skip("invalid_calibration")
    try:
        import cv2
    except (ImportError, OSError):
        return skip("opencv_unavailable")

    observations = []
    try:
        if hasattr(cv2, "SIFT_create"):
            detector, norm = cv2.SIFT_create(nfeatures=1200), cv2.NORM_L2
            info["detector"] = "SIFT"
        else:
            detector, norm = cv2.ORB_create(nfeatures=1600), cv2.NORM_HAMMING
            info["detector"] = "ORB"
        matcher = cv2.BFMatcher(norm)
        features = [detector.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), None)
                    for im in images]
        for i, j in combinations(range(n), 2):
            uv = _matches(matcher, features[i], features[j])
            info["matches"] += len(uv)
            uv, z = _triangulate(cv2, uv, K[i], K[j], poses[i], poses[j])
            info["triangulated"] += len(uv)
            if not len(uv):
                continue
            pred = np.column_stack((_sample(depths[i], uv[:, 0]), _sample(depths[j], uv[:, 1])))
            valid = np.isfinite(pred).all(axis=1)
            if valid.any():
                ratios = np.log(z[valid]) - np.log(pred[valid])
                observations.append((np.tile([i, j], (len(ratios), 1)), uv[valid], ratios))
    except (cv2.error, np.linalg.LinAlgError):
        return skip("geometry_error")

    if not observations:
        return skip("no_valid_anchors")
    views, uv, ratios = (np.concatenate(items) for items in zip(*observations))
    info["anchors"] = len(ratios)
    estimates = _view_scales(views, uv, ratios, [w, h])
    info["supported_views"] = len(estimates)
    if len(estimates) < 2:
        return skip("insufficient_spatial_support")
    if np.ptp(estimates) > np.log(1.15):
        return skip("inconsistent_views")
    center = np.median(estimates)
    residual = np.abs(ratios - center)
    inliers = (residual < np.log(1.15)).all(axis=1) & (np.ptp(ratios, axis=1) < np.log(1.15))
    info["inliers"] = int(inliers.sum())
    info["log_mad"] = float(np.median(residual))
    if inliers.mean() < 0.65 or info["log_mad"] > np.log(1.08):
        return skip("inconsistent_anchors")
    refined = _view_scales(views[inliers], uv[inliers], ratios[inliers], [w, h])
    if len(refined) < len(estimates):
        return skip("insufficient_inlier_coverage")
    center = np.median(refined)
    if abs(center) > np.log(4):
        return skip("implausible_scale")
    if (np.max(np.abs(refined)) <= np.log(4)
            and _validate_view_scales(views[inliers], uv[inliers], ratios[inliers],
                                      [w, h], refined, n)):
        scales = np.exp(refined)
        factors = scales.astype(np.result_type(depths.dtype, np.float32))
        return depths * factors[:, None, None], {
            **info, "applied": True, "scale": float(np.exp(center)),
            "view_scales": scales.tolist(), "reason": "scaled_per_view",
        }
    if abs(center) < np.log(1.02):
        return skip("already_consistent")
    scale = float(np.exp(center))
    return depths * scale, {**info, "applied": True, "scale": scale, "reason": "scaled"}
