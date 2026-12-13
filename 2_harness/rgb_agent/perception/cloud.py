"""Fuse metric optical-axis depth and image masks in world coordinates."""

import numpy as np


def _mask(value, shape):
    result = np.asarray(value, dtype=bool)
    if result.shape != shape:
        raise ValueError(f"Mask shape {result.shape} does not match depth {shape}")
    return result


def _clean_depth(raw, region):
    """Use zero for missing samples. Reject isolated depth spikes at dense pixels."""
    z = np.array(raw, dtype=np.float32, copy=True)
    z[~np.isfinite(z) | (z <= 0)] = 0
    h, w = z.shape
    padded = np.pad(z, 1)
    labels = np.pad(region, 1) if region is not None else None
    supported = np.zeros_like(z, dtype=bool)
    count = np.zeros_like(z, dtype=np.uint8)
    tolerance = 0.04 * z
    for dy in range(3):
        for dx in range(3):
            if (dy, dx) == (1, 1):
                continue
            neighbour = padded[dy:dy + h, dx:dx + w]
            usable = neighbour > 0
            # Across a silhouette a different depth is expected.
            if labels is not None:
                usable &= labels[dy:dy + h, dx:dx + w] == region
            count += usable
            supported |= usable & (np.abs(neighbour - z) <= tolerance)
    z[(count >= 5) & ~supported] = 0
    return z


class _Frame:
    def __init__(self, view, depth, region=None):
        if np.shape(depth) != np.shape(view["rgb"])[:2]:
            raise ValueError("Depth and RGB must use the same pixel grid")
        self.z = _clean_depth(depth, region)
        self.K = np.asarray(view["K"], dtype=np.float64)
        self.pose = np.asarray(view["world_to_optical"], dtype=np.float64)
        inverse = np.linalg.inv(self.pose)
        self.rays = inverse[:3, :3] @ np.linalg.inv(self.K)
        self.origin = inverse[:3, 3]

    def points(self, y, x):
        # An OpenCV pixel (x, y) denotes its centre. Depth is Z, not ray length.
        pixels = np.column_stack((x, y, np.ones(len(x))))
        return (pixels @ self.rays.T) * self.z[y, x, None] + self.origin

    def mask_bounds(self, region, rtol):
        """Conservative world AABB of all points that could pass project().

        Bound the entire pixel footprint (including nearest-pixel rounding)
        at both ends of the accepted Z interval. Each world coordinate is
        multilinear in (u,v,z) and therefore attains its extrema at corners.
        """
        y, x = np.nonzero(region & (self.z > 0))
        if not len(y):
            return None
        measured = self.z[y, x].astype(float)
        # Round the envelope outwards for the float32 depth test in project().
        margin = 0.001 + rtol * measured.max() + 1e-6 * (1 + measured.max())
        z = [max(0., measured.min() - margin), measured.max() + margin]
        rays = np.array([[u, v, 1.] for u in (x.min() - 0.5, x.max() + 0.5)
                        for v in (y.min() - 0.5, y.max() + 0.5)]) @ self.rays.T
        corners = np.concatenate([rays * d for d in z]) + self.origin
        return corners.min(axis=0), corners.max(axis=0)

    def project(self, points, rtol):
        """Return source indices and corresponding depth-consistent pixels."""
        camera = points @ self.pose[:3, :3].T + self.pose[:3, 3]
        idx = np.flatnonzero(camera[:, 2] > 0)
        uvw = camera[idx] @ self.K.T
        uv = np.floor(uvw[:, :2] / uvw[:, 2:] + 0.5)
        h, w = self.z.shape
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        idx = idx[inside]
        x, y = uv[inside].astype(np.intp).T
        measured = self.z[y, x]
        consistent = (measured > 0) & (np.abs(camera[idx, 2] - measured) <= 0.001 + rtol * measured)
        return idx[consistent], y[consistent], x[consistent]


def select_masks(views, depths, name, mask, others):
    """Extend the selected mask with unambiguous, bidirectionally matching views.

    Each fraction counts all valid points in its source mask. This penalises
    both a tiny patch inside the target and a mask covering the whole scene.
    """
    main = _mask(mask, np.shape(views[name]["rgb"])[:2])
    selected = {name: main}
    if name not in depths or not others:
        return selected
    anchor = _Frame(views[name], depths[name], main)
    points = anchor.points(*np.nonzero(main & (anchor.z > 0)))
    if not len(points):
        return selected

    for key, candidates in others.items():
        if key == name or key not in views or key not in depths:
            continue
        other = _Frame(views[key], depths[key])
        _, y, x = other.project(points, rtol=0.02)
        scores = []
        for candidate in candidates:
            candidate = _mask(candidate, other.z.shape)
            forward = np.count_nonzero(candidate[y, x]) / len(points)
            if forward < 0.2:
                continue
            target = other.points(*np.nonzero(candidate & (other.z > 0)))
            _, v, u = anchor.project(target, rtol=0.02)
            reverse = np.count_nonzero(main[v, u]) / len(target)
            score = 2 * forward * reverse / (forward + reverse)
            scores.append((score, candidate))
        scores.sort(key=lambda pair: pair[0], reverse=True)
        if scores and scores[0][0] >= 0.5:
            if len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.1:
                selected[key] = scores[0][1]
    return selected


def _combine(parts, budget, leaf):
    if not parts:
        return np.empty((0, 3), dtype=np.float32)
    cloud = np.concatenate(parts).astype(np.float32, copy=False)
    # Keep measured points so a voxel crossing an edge cannot invent a surface.
    while len(cloud) > budget:
        # A flat voxel index avoids sorting millions of structured XYZ rows.
        keys = np.floor(cloud.T / leaf).astype(np.int64, order="C")
        keys -= keys.min(axis=1, keepdims=True)
        try:
            flat = np.ravel_multi_index(keys, 1 + keys.max(axis=1))
            _, first = np.unique(flat, return_index=True)
        except ValueError:  # The grid volume exceeds the integer index range.
            _, first = np.unique(keys.T, axis=0, return_index=True)
        cloud = cloud[first]
        leaf *= 2
    return cloud


def build_clouds(views, depths, masks):
    """Return (target, background, stats) with world-space float32 XYZ in metres.

    Only positive mask observations contribute to the target. Unlabelled points
    leave the background only when they agree with a selected observation in
    image position and optical depth. The table can share its image footprint.
    """
    selected = {
        key: _mask(masks[key], np.shape(depths[key]))
        for key in views if key in masks and key in depths
    }
    frames = {
        key: _Frame(view, depths[key], selected.get(key))
        for key, view in views.items() if key in depths
    }
    rtol = 0.01
    bounds = {key: frames[key].mask_bounds(region, rtol) for key, region in selected.items()}
    targets, backgrounds, per_view = [], [], {}
    for key, frame in frames.items():
        y, x = np.nonzero(frame.z > 0)
        xyz = frame.points(y, x)
        direct = selected[key][y, x] if key in selected else np.zeros(len(y), bool)
        targets.append(xyz[direct].astype(np.float32))
        remove = direct.copy()
        for ref, region in selected.items():
            if ref == key or bounds[ref] is None:
                continue
            # Skip full-camera reprojection for unrelated background pixels.
            # The box only prunes the search. The exact mask and optical
            # depth tests still decide which samples leave the background.
            lo, hi = bounds[ref]
            possible = ~remove
            for axis in range(3):
                possible &= (xyz[:, axis] >= lo[axis]) & (xyz[:, axis] <= hi[axis])
            subset = np.flatnonzero(possible)
            if len(subset):
                idx, v, u = frames[ref].project(xyz[subset], rtol)
                remove[subset[idx[region[v, u]]]] = True
        backgrounds.append(xyz[~remove].astype(np.float32))
        per_view[key] = {
            "valid_depth": len(xyz),
            "target_points": int(direct.sum()),
            "reprojected_target_points": int((remove & ~direct).sum()),
            "background_points": int((~remove).sum()),
        }
    target = _combine(targets, budget=20000, leaf=0.002)
    background = _combine(backgrounds, budget=100000, leaf=0.004)
    return target, background, {
        "target_points": len(target),
        "background_points": len(background),
        "per_view": per_view,
    }
