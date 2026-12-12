"""Associate and fuse calibrated RGB-D mask clouds in world coordinates."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree


_MATCH_VOXEL_M = 0.004
_FUSION_VOXEL_M = 0.003
_AMBIGUITY_MARGIN = 0.12


def _voxel_average(cells, values):
    unique, groups, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(unique), values.shape[1]), dtype=float)
    np.add.at(sums, groups, values)
    return unique, sums / counts[:, None]


def _voxel_keys(points, voxel_size):
    # Two camera transforms can put the same point a few ulps apart on a
    # voxel boundary (including world zero). Snap sub-nanometre noise first.
    return np.floor(np.round(points / voxel_size, decimals=8)).astype(np.int64)


def _discard_table_spill(points):
    # A broad, flat layer near the bottom is common when a mask spills onto the
    # table. Trim it only when a compact elevated body is independently visible.
    lower = np.quantile(points[:, 2], 0.08)
    floor = points[points[:, 2] <= lower + 0.003]
    body = points[points[:, 2] >= lower + 0.007]
    if len(floor) < max(10, 0.30 * len(points)) or len(body) < max(10, 0.05 * len(points)):
        return points

    def footprint(cloud):
        span = np.ptp(np.quantile(cloud[:, :2], (0.05, 0.95), axis=0), axis=0)
        return np.prod(np.maximum(span, _MATCH_VOXEL_M))

    if footprint(floor) > 1.35 * footprint(body):
        return body
    return points


@dataclass
class _MaskCloud:
    points: np.ndarray
    low: np.ndarray
    high: np.ndarray
    tree: cKDTree

    @classmethod
    def build(cls, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("跨相机关联需要 N×3 世界系点云")
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) < 4:
            return None
        _, points = _voxel_average(_voxel_keys(points, _MATCH_VOXEL_M), points)
        points = _discard_table_spill(points)
        if len(points) < 4:
            return None
        low, high = np.quantile(points, (0.025, 0.975), axis=0)
        return cls(points, low, high, cKDTree(points))


def _match_score(first, second):
    if first is None or second is None:
        return 0.0

    overlap = np.minimum(first.high, second.high) - np.maximum(first.low, second.low)
    span = np.minimum(first.high - first.low, second.high - second.low)
    # Require horizontal overlap for resolved footprints. Allow a tight margin
    # for nearly edge-on surfaces and use 3-D support to reject unrelated depth.
    horizontal_min = np.where(span[:2] < 0.008, -0.002, np.minimum(0.004, 0.2 * span[:2]))
    if np.any(overlap[:2] < horizontal_min) or overlap[2] < -0.009:
        return 0.0

    size = min(np.linalg.norm(first.high - first.low), np.linalg.norm(second.high - second.low))
    radius = np.clip(0.15 * size, 0.005, 0.011)
    forward, _ = second.tree.query(first.points, distance_upper_bound=radius)
    backward, _ = first.tree.query(second.points, distance_upper_bound=radius)
    support = [np.isfinite(distance).mean() for distance in (forward, backward)]
    # Both clouds must support the match; one cloud covering much of the other
    # can still be a merged mask spanning adjacent instances.
    if min(support) < 0.30 or max(support) < 0.55:
        return 0.0
    return float(np.mean(support))


def _unambiguous_best(scores):
    order = np.argsort(-scores, kind="stable")
    if not len(order) or scores[order[0]] == 0:
        return None
    if len(order) > 1 and scores[order[0]] - scores[order[1]] < _AMBIGUITY_MARGIN:
        return None
    return int(order[0])


def match_views(clouds, preferred_camera):
    """Return groups of matching detection indices, ordered by preferred view."""
    cameras = sorted(clouds, key=lambda camera: camera != preferred_camera)
    items = {camera: [_MaskCloud.build(cloud) for cloud in clouds[camera]] for camera in cameras}
    nodes = [(camera, index) for camera in cameras for index in range(len(items[camera]))]
    neighbors = {node: set() for node in nodes}
    for first, second in combinations(cameras, 2):
        if not items[first] or not items[second]:
            continue
        scores = np.array([[_match_score(a, b) for b in items[second]] for a in items[first]])
        reverse = [_unambiguous_best(column) for column in scores.T]
        for i, row in enumerate(scores):
            j = _unambiguous_best(row)
            if j is not None and reverse[j] == i:
                neighbors[first, i].add((second, j))
                neighbors[second, j].add((first, i))

    order = {node: index for index, node in enumerate(nodes)}
    unvisited = set(nodes)
    groups = []
    for start in nodes:
        if start not in unvisited:
            continue
        unvisited.remove(start)
        component = [start]
        for node in component:
            new_nodes = neighbors[node] & unvisited
            unvisited.difference_update(new_nodes)
            component.extend(new_nodes)
        component.sort(key=order.__getitem__)
        # A bridge through another view must not merge separate instances.
        if all(len(neighbors[node]) == len(component) - 1 for node in component):
            groups.append(dict(component))
        else:
            groups.extend({camera: index} for camera, index in component)
    return sorted(groups, key=lambda group: order[next(iter(group.items()))])


def fuse_clouds(views):
    """Fuse points and RGB by voxel, giving each view equal weight per voxel."""
    if not views:
        return np.empty((0, 3)), np.empty((0, 3))
    if len(views) == 1:
        return views[0]

    keys, samples = [], []
    for points, colors in views:
        points = np.asarray(points, dtype=float)
        colors = np.asarray(colors, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape
                or not np.isfinite(points).all() or not np.isfinite(colors).all()):
            raise ValueError("融合需要逐点对应且有限的世界系坐标和 RGB")
        cells, averages = _voxel_average(_voxel_keys(points, _FUSION_VOXEL_M), np.column_stack((points, colors)))
        keys.append(cells)
        samples.append(averages)

    _, fused = _voxel_average(np.concatenate(keys), np.concatenate(samples))
    return fused[:, :3], fused[:, 3:]
