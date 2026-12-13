"""Project visible X5 geometry into calibrated RGB views using CPU ray casting.

Only public URDF meshes, joint observations, calibration and RGB-derived metric
Z are used. The last gripper command is an estimate of finger separation.
A nearby object can still be confused with a robot surface within depth error.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from itertools import product
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from .kinematics import _ROOT, _origin


@lru_cache(maxsize=1)
def _visuals():
    """Cache triangle acceleration structures in each mesh's local frame."""
    import open3d as o3d
    import trimesh

    assets = _ROOT / "Assets" / "Robots" / "x5"
    config = yaml.safe_load((assets / "robot_config.yml").read_text())
    robot = ET.parse(assets / config["urdf_path"])
    joints = {j.find("child").get("link"): j for j in robot.findall("joint")}
    links = ["base_link"] + [f"link{i}" for i in range(1, 7)]
    parts = []
    for link in robot.findall("link"):
        name = parent = link.get("name")
        transform = np.eye(4)
        slide = np.zeros(3)
        # Attach the two fixed camera links and the prismatic fingers to
        # the nearest frame returned by the planner's revolute-joint FK.
        while parent not in links:
            joint = joints[parent]
            origin = _origin(joint)
            if joint.get("type") == "prismatic":
                slide = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            slide = origin[:3, :3] @ slide
            transform = origin @ transform
            parent = joint.find("parent").get("link")
        for visual in link.findall("visual"):
            path = assets / visual.find("geometry/mesh").get("filename")
            mesh = trimesh.load(str(path), force="mesh", process=False)
            scene = o3d.t.geometry.RaycastingScene(nthreads=4)
            scene.add_triangles(
                o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
                o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)),
            )
            corners = np.array(list(product(*mesh.bounds.T)))
            parts.append(
                (name, links.index(parent), transform @ _origin(visual), slide, corners, scene)
            )
    return parts, config["gripper_scale"]


def _placed(planner, state):
    parts, (lo, hi) = _visuals()
    for arm, (q, _) in planner._read_state(state).items():
        frames = planner._frames(arm, q[None])[0]
        side = arm.split("_")[0]
        opening = np.asarray(state.get(f"{side}_ee_joint_state", [1.0]), dtype=float)
        if opening.shape != (1,) or not -1e-6 <= opening[0] <= 1 + 1e-6:
            raise ValueError(f"Invalid {side} gripper command")
        # Public command scale includes a negative closing preload. The
        # URDF prismatic joints stop at zero and mimic each other.
        extension = np.clip(lo + (hi - lo) * opening[0], 0, hi)
        for name, index, local, slide, corners, scene in parts:
            pose = local.copy()
            pose[:3, 3] += extension * slide
            yield side, name, frames[index] @ pose, corners, scene


def _bounds(corners, camera_from_mesh, k, h, w):
    """Conservative projected box. Reject only if entirely outside a frustum plane."""
    xyz = corners @ camera_from_mesh[:3, :3].T + camera_from_mesh[:3, 3]
    u, v, z = (xyz @ k.T).T
    if (
        np.all(z <= 0)
        or np.all(u < 0)
        or np.all(v < 0)
        or np.all(u > (w - 1) * z)
        or np.all(v > (h - 1) * z)
    ):
        return None
    if z.min() <= 1e-6:
        # A wrist's own hand can straddle the optical plane.
        return 0, 0, w, h
    u, v = u / z, v / z
    return (
        max(0, int(np.floor(u.min()))),
        max(0, int(np.floor(v.min()))),
        min(w, int(np.ceil(u.max())) + 1),
        min(h, int(np.ceil(v.max())) + 1),
    )


def _robot_z(name, view, parts, shape):
    import open3d as o3d

    k = np.asarray(view["K"], dtype=float)
    camera = np.asarray(view["world_to_optical"], dtype=float)
    if (
        k.shape != (3, 3)
        or camera.shape != (4, 4)
        or not np.isfinite(k).all()
        or not np.isfinite(camera).all()
        or not np.allclose(k[2], [0, 0, 1])
        or k[0, 0] <= 0
        or k[1, 1] <= 0
        or not np.isclose(k[1, 0], 0)
        or not np.allclose(camera[3], [0, 0, 0, 1])
        or not np.allclose(camera[:3, :3] @ camera[:3, :3].T, np.eye(3), atol=1e-5)
        or np.linalg.det(camera[:3, :3]) <= 0
    ):
        raise ValueError(f"Invalid camera calibration for {name}")
    inverse = np.linalg.inv(k)
    z = np.full(shape, np.inf, dtype=np.float32)
    for side, link, pose, corners, scene in parts:
        if name == side + "_wrist" and link in ("camera", "camera_base"):
            continue  # housing and mount straddle this sensor's optical plane
        transform = camera @ pose
        bounds = _bounds(corners, transform, k, *shape)
        if bounds is None:
            continue
        x0, y0, x1, y1 = bounds
        # Use integer pixel centres as in perception.cloud. Keep the optical
        # ray's third coordinate at 1 so t_hit is optical Z, not radial range.
        rotation = transform[:3, :3].T
        basis = (rotation @ inverse).astype(np.float32)
        rays = np.empty((y1 - y0, x1 - x0, 6), dtype=np.float32)
        rays[..., :3] = -rotation @ transform[:3, 3]
        x = np.arange(x0, x1, dtype=np.float32)[None, :, None]
        y = np.arange(y0, y1, dtype=np.float32)[:, None, None]
        rays[..., 3:] = x * basis[:, 0] + y * basis[:, 1] + basis[:, 2]
        hits = scene.cast_rays(o3d.core.Tensor.from_numpy(rays), nthreads=4)["t_hit"].numpy()
        roi = z[y0:y1, x0:x1]
        np.minimum(roi, hits, out=roi)
    return z


def robot_masks(planner, state, views, depths, *, depth_grid=None):
    """Return a bool HxW mask per calibrated view, preserving closer objects.

    depths is a mapping of view name to inferred optical Z in metres, or a
    VxHxW array in view order. Missing depth gives no evidence of occlusion.
    When depth_grid is set also reject ambiguous mixed depth cells within two
    inference samples of the robot edge. A measured surface closer by over
    7 percent (at least 8 mm) takes precedence over the robot projection.
    """
    if not isinstance(depths, Mapping):
        if len(depths) != len(views):
            raise ValueError("Expected one depth image per view")
        depths = dict(zip(views, depths))
    parts = tuple(_placed(planner, state))
    result = {}
    for name, view in views.items():
        if name not in depths:
            raise ValueError(f"Missing depth for {name}")
        depth = np.asarray(depths[name], dtype=np.float32)
        if depth.ndim != 2 or not depth.size or np.shape(view["rgb"])[:2] != depth.shape:
            raise ValueError(f"Depth must match the RGB grid for {name}")
        z = _robot_z(name, view, parts, depth.shape)
        visible = np.isfinite(z)
        valid = visible & np.isfinite(depth) & (depth > 0)
        visible[valid] = depth[valid] + np.maximum(0.008, 0.07 * z[valid]) >= z[valid]
        if depth_grid is not None:
            from scipy.ndimage import minimum_filter
            radius = int(np.ceil(2 * max(depth.shape) / depth_grid))
            nearby = minimum_filter(z, 2 * radius + 1)
            border = ~np.isfinite(z) & np.isfinite(nearby)
            visible[border] = (np.abs(depth[border] - nearby[border]) <=
                               np.maximum(0.008, 0.07 * nearby[border]))
        result[name] = visible
    return result


def filter_mixed_returns(planner, state, points):
    """Cull isolated RGB depth artifacts near the moving robot only.

    Rank grasps on the full visible background. For whole-arm scene checks the
    estimated depth discontinuity around a moving link can form an artificial
    sparse shell. Limit the density test to the vicinity of the projected arm.
    Dense surfaces stay obstacles, as do distant isolated measurements. Very
    thin surfaces close to the robot can be lost. Simulation use only.
    """
    from scipy.spatial import cKDTree
    if len(points) < 12:
        return points
    tree = cKDTree(points)
    near = np.zeros(len(points), bool)
    for arm, (q, local) in planner._read_state(state).items():
        centers = planner._centers(arm, q[None], local)[0]
        for idx in tree.query_ball_point(centers, planner._radius + 0.08):
            near[idx] = True
    keep = ~near
    keep[near] = tree.query_ball_point(points[near], 0.017, return_length=True) >= 12
    return points[keep]
