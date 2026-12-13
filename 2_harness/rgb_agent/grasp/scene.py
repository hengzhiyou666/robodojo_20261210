"""CPU scoring of straight gripper approaches against observed scene geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, cKDTree


def _swept_parts(mesh: trimesh.Trimesh, approach_m: float):
    # For a convex part translated along a segment, the swept solid is exactly
    # the hull of the two endpoint copies. A hull of the entire hand would fill
    # the finger gap. GraspGenX collision meshes already separate convex parts.
    for part in mesh.split(only_watertight=False):
        vertices = np.asarray(part.vertices)
        if approach_m:
            vertices = np.vstack((vertices, vertices - [0, 0, approach_m]))
        # Coplanar triangles can share exactly the same half-space.
        planes = np.unique(ConvexHull(vertices).equations, axis=0)
        normals = np.ascontiguousarray(planes[:, :3].T)
        yield vertices.min(axis=0), vertices.max(axis=0), normals, -planes[:, 3]


@dataclass(frozen=True)
class GripperSweep:
    """Reusable hand geometry. Never contains world points or previous poses."""

    approach_m: float
    parts: tuple
    center: np.ndarray
    radius: float

    @classmethod
    def from_mesh(cls, mesh: trimesh.Trimesh, approach_m: float):
        if not np.isfinite(approach_m) or approach_m < 0:
            raise ValueError("approach_m must be finite and nonnegative")
        parts = tuple(_swept_parts(mesh, approach_m))
        if not parts:
            raise ValueError("collision mesh contains no parts")
        lower = np.min([part[0] for part in parts], axis=0)
        upper = np.max([part[1] for part in parts], axis=0)
        center = (lower + upper) / 2
        return cls(approach_m, parts, center, np.linalg.norm(upper - center))


def score_sweeps(
    grasps: np.ndarray,
    background: np.ndarray,
    mesh: trimesh.Trimesh | GripperSweep,
    *,
    approach_m: float = 0.06,
    voxel_m: float = 0.004,
) -> dict[str, np.ndarray]:
    """Score background support inside each open gripper's approach and final pose.

    Supply (N, 4, 4) world-from-gripper root transforms, (M, 3) world points
    excluding the target, and a gripper-local collision mesh of disconnected
    convex pieces. Distances are in metres. The hand advances along local +Z.

    Count each occupied world voxel once per grasp, even across overlapping
    parts. Risk reaches 0.5 at four distinct voxels (a 2 x 2 patch) and rises
    smoothly towards 1. Zero support can mean missing or occluded observations.
    """
    grasps = np.asarray(grasps, dtype=np.float64)
    background = np.asarray(background, dtype=np.float64)
    if grasps.ndim != 3 or grasps.shape[1:] != (4, 4) or not np.isfinite(grasps).all():
        raise ValueError("grasps must be finite transforms of shape (N, 4, 4)")
    if background.ndim != 2 or background.shape[1] != 3:
        raise ValueError("background must have shape (M, 3)")
    if not np.isfinite(approach_m) or approach_m < 0:
        raise ValueError("approach_m must be finite and nonnegative")
    if not np.isfinite(voxel_m) or voxel_m <= 0:
        raise ValueError("voxel_m must be finite and positive")

    counts = np.zeros(len(grasps), dtype=np.int64)
    background = background[np.isfinite(background).all(axis=1)]
    if not len(grasps) or not len(background):
        return {"occupied_voxels": counts, "risk": np.zeros(len(grasps))}

    sweep = mesh if isinstance(mesh, GripperSweep) else GripperSweep.from_mesh(mesh, approach_m)
    if sweep.approach_m != approach_m:
        raise ValueError("precomputed sweep does not match approach_m")
    # Allow float32 roundoff for points on the mesh boundary.
    tolerance = 1e-7
    radius = sweep.radius + 2 * tolerance
    tree = cKDTree(background)
    for i, pose in enumerate(grasps):
        rotation, translation = pose[:3, :3], pose[:3, 3]
        nearby = tree.query_ball_point(rotation @ sweep.center + translation, radius)
        if not nearby:
            continue
        points = background[nearby]
        local = rotation.T @ (points - translation).T
        hit = np.zeros(len(points), dtype=bool)
        for lo, hi, normals, offsets in sweep.parts:
            inside = (
                (local >= lo[:, None] - tolerance) & (local <= hi[:, None] + tolerance)
            ).all(axis=0)
            candidates = np.flatnonzero(inside & ~hit)
            # Bound temporary storage even for dense views of a nearby surface.
            for start in range(0, len(candidates), 512):
                ids = candidates[start : start + 512]
                dots = np.einsum("ij,jk->ik", local[:, ids].T, normals)
                hit[ids] = (dots <= offsets + tolerance).all(axis=1)
        if hit.any():
            # Test before voxel reduction so a nearby outside point in the
            # same voxel cannot hide a grazing contact.
            voxels = np.floor(points[hit] / voxel_m)
            counts[i] = len(np.unique(voxels, axis=0))

    return {"occupied_voxels": counts, "risk": counts / (counts + 4.0)}


def rank_grasps(scores: np.ndarray, risks: np.ndarray) -> np.ndarray:
    """Return stable best-first indices by GraspGenX confidence minus risk."""
    scores = np.asarray(scores, dtype=np.float64)
    risks = np.asarray(risks, dtype=np.float64)
    if scores.ndim != 1 or scores.shape != risks.shape:
        raise ValueError("scores and risks must be matching one-dimensional arrays")
    if not np.isfinite(scores).all() or not np.isfinite(risks).all():
        raise ValueError("scores and risks must be finite")
    return np.argsort(risks - scores, kind="stable")
