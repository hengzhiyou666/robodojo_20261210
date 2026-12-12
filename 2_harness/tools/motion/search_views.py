"""X5 search viewpoints when there is no target measurement to aim at yet."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from .inspection import _GRIPPER_POINTS, _aim_rotation, _project, _rigid_transform


def _camera(frame):
    intrinsic = np.asarray(frame["intrinsic_matrix"], dtype=float)
    size = np.array(frame["depth_m"].shape[::-1])
    if (size.shape != (2,) or min(size) <= 0 or intrinsic.shape != (3, 3)
            or not np.isfinite(intrinsic).all() or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0
            or not np.allclose(intrinsic[2], [0, 0, 1]) or abs(np.linalg.det(intrinsic)) < 1e-8):
        raise ValueError("搜索观察位需要有效的相机内参和画幅")
    return _rigid_transform(frame["world_to_camera_optical"], "相机外参"), intrinsic, size


def _clear_trials(side, base, top, camera_from_tool, head):
    """Swing open fingers toward the outer edge, judging clearance in the head image."""
    head_pose, intrinsic, size = head
    # Also consider the D435 housing and outer edges of the opened finger bases.
    camera_mount = np.linalg.inv(camera_from_tool)[:3, 3]
    samples = np.vstack((_GRIPPER_POINTS, [[0.087, -0.069, 0], [0.087, 0.069, 0]],
                         camera_mount + [[0, 0.04, 0], [0, -0.04, 0]]))
    for yaw, radius, height in product([40, 55, 70, 85], [0.10, 0.16], [0.16, 0.21, 0.26]):
        # Tool X points along the fingers. Sweep around the fixed base, keeping fingers level.
        rotation = Rotation.from_euler("z", 90 - side * yaw, degrees=True).as_matrix()
        position = base + radius * rotation[:, 0]
        position[2] = top + height
        world = samples @ rotation.T + position
        points = world @ head_pose[:3, :3].T + head_pose[:3, 3]
        if np.any(points[:, 2] <= 0.01):
            continue
        pixels = _project(points, intrinsic) / size
        # Positive margins are beyond the corresponding left or right image edge.
        margin = side * (pixels[:, 0] - 0.5) - 0.5
        loss = np.maximum(0.03 - margin, 0)
        yield float(2 * loss.max() + loss.mean()), position, rotation


def _scan_trials(side, base, center, dims, top, camera_from_tool, wrist):
    """View the arm's half of the tabletop, overlapping the opposite view at the center."""
    _, intrinsic, size = wrist
    # Use a coverage grid sized from the work surface, independent of any layout or target.
    xs = center[0] + side * min(0.44, 0.45 * dims[0]) * np.linspace(-0.18, 1, 13)
    ys = center[1] + min(0.16, 0.35 * dims[1]) * np.linspace(-1, 1, 9)
    samples = np.array(list(product(xs, ys, top + np.array([0.005, 0.085]))))
    aim = samples.mean(axis=0)
    camera_offset = _aim_rotation(camera_from_tool, intrinsic, size)
    for offset, advance, height in product([-0.09, -0.055, 0.015, 0.10, 0.16],
                                           [0.125, 0.175, 0.215], [0.29, 0.35, 0.41]):
        camera = np.array([base[0] + side * offset, base[1] + advance, top + height])
        forward = aim - camera
        if np.linalg.norm(forward[:2]) < 0.05:
            continue
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        optical = np.column_stack((right, np.cross(forward, right), forward)) @ camera_offset
        rotation = optical @ camera_from_tool[:3, :3]
        position = camera + optical @ camera_from_tool[:3, 3]
        # Keep the wrist in front of the base, preferring forward reaches to
        # large bends that point back across the shoulder.
        reach = position[:2] - base[:2]
        if reach[1] <= 0.05:
            continue
        alignment = (reach @ rotation[:2, 0]) / np.linalg.norm(reach)
        points = (samples - camera) @ optical
        if np.min(points[:, 2]) < 0.05:
            continue
        pixels = _project(points, intrinsic) / size
        # Discount the bottom corners where the X5's own open fingers appear.
        clear = ((pixels > 0.05) & (pixels < 0.95)).all(axis=1)
        clear &= (pixels[:, 1] < 0.58) | (np.abs(pixels[:, 0] - 0.5) < 0.27)
        if clear.mean() < 0.45:
            continue
        yield float(1 - clear.mean() + 0.10 * (1 - alignment)), position, rotation


def search_poses(phase, arm_name, world_from_tool, arm_base_xyz, table_center_xyz,
                 table_dims_xyz, head_frame, wrist_frame):
    """Return up to twelve world link6 poses [x, y, z, qw, qx, qy, qz] for the planner.

    Framing estimates cannot certify visibility or collision freedom. Check each
    trajectory separately, then reacquire images from the actual reached pose.
    """
    if phase not in ("clear_view", "scan") or arm_name not in ("left_arm", "right_arm"):
        raise ValueError("未知搜索阶段或机械臂")
    tool = _rigid_transform(world_from_tool, "工具位姿")
    base, center, dims = (np.asarray(v, dtype=float) for v in (arm_base_xyz, table_center_xyz, table_dims_xyz))
    if (any(v.shape != (3,) or not np.isfinite(v).all() for v in (base, center, dims))
            or np.any(dims <= 0)):
        raise ValueError("机械臂基座、桌面位置或尺寸无效")
    head, wrist = _camera(head_frame), _camera(wrist_frame)
    camera_from_tool = wrist[0] @ tool
    top = center[2] + dims[2] / 2
    side = -1 if arm_name == "left_arm" else 1
    if phase == "clear_view":
        trials = _clear_trials(side, base, top, camera_from_tool, head)
    else:
        trials = _scan_trials(side, base, center, dims, top, camera_from_tool, wrist)

    results = []
    for loss, position, rotation in trials:
        points = _GRIPPER_POINTS @ rotation.T + position
        if np.min(points[:, 2]) < top + 0.09 or np.linalg.norm(position - base) > 0.52:
            continue
        travel = np.linalg.norm(position - tool[:3, 3])
        turn = Rotation.from_matrix(tool[:3, :3].T @ rotation).magnitude()
        cost = loss + 0.12 * travel + 0.02 * turn
        orientation = Rotation.from_matrix(rotation).as_quat(scalar_first=True)
        results.append((cost, np.r_[position, orientation].tolist()))
    return [pose for _, pose in sorted(results)[:12]]
