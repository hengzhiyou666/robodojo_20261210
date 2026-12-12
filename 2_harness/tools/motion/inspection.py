"""Suggest X5 wrist poses for inspecting a measured object from the side."""

from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation


# Representative X5 gripper points in link6 coordinates, with open jaws.
_JAW_TIPS = np.array([[0.1581, -0.0425, 0.0], [0.1581, 0.0425, 0.0]])
_GRIPPER_POINTS = np.vstack(([[0.0, 0.0, 0.0], [0.085, -0.045, 0.0], [0.085, 0.045, 0.0]], _JAW_TIPS))


def _rigid_transform(value, name):
    transform = np.asarray(value, dtype=float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-4)
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4)
            or np.linalg.det(transform[:3, :3]) <= 0):
        raise ValueError(f"{name} 必须是有效的刚体变换")
    return transform


def _project(camera_points, intrinsics):
    homogeneous = camera_points @ intrinsics.T
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def _aim_rotation(camera_from_tool, intrinsics, image_size):
    """Offset the sightline toward the opening between the projected jaws."""
    camera_tips = _JAW_TIPS @ camera_from_tool[:3, :3].T + camera_from_tool[:3, 3]
    pixel = image_size * [0.50, 0.43]
    if np.all(camera_tips[:, 2] > 0.01):
        middle = _project(camera_tips, intrinsics).mean(axis=0)
        pixel = np.clip(middle - [0, 0.14 * image_size[1]],
                        image_size * [0.40, 0.36], image_size * [0.60, 0.47])
    ray = np.linalg.solve(intrinsics, [*pixel, 1.0])
    # The desired camera rotation must map this ray to the look-at +Z axis.
    axis = np.cross(ray, [0, 0, 1])
    norm = np.linalg.norm(axis)
    if norm < 1e-8:
        return np.eye(3)
    return Rotation.from_rotvec(axis * (np.arctan2(norm, ray[2]) / norm)).as_matrix()


def inspection_poses(points, world_from_tool, world_to_camera_optical, intrinsics, image_size,
                     arm_base_xyz, table_top_z, *, side_view=False):
    """Return up to 12 candidate world-frame link6 poses in wxyz order.

    The camera stays separated from the observed object. The caller must check
    real joint limits, collisions and reachability before moving the arm.
    """
    points = np.asarray(points, dtype=float)
    world_from_tool = _rigid_transform(world_from_tool, "工具位姿")
    world_to_camera = _rigid_transform(world_to_camera_optical, "相机外参")
    intrinsics = np.asarray(intrinsics, dtype=float)
    image_size = np.asarray(image_size, dtype=float)
    arm_base = np.asarray(arm_base_xyz, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("主动观察需要至少三个有效的世界系物体点")
    if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
            or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0
            or not np.allclose(intrinsics[2], [0, 0, 1])
            or abs(np.linalg.det(intrinsics[:2, :2])) < 1e-8):
        raise ValueError("主动观察需要有效的相机内参")
    if (image_size.shape != (2,) or not np.isfinite(image_size).all() or np.any(image_size <= 0)
            or arm_base.shape != (3,) or not np.isfinite(arm_base).all() or not np.isfinite(table_top_z)):
        raise ValueError("图像尺寸、机械臂基座或桌面高度无效")

    camera_from_tool = world_to_camera @ world_from_tool
    aim_rotation = _aim_rotation(camera_from_tool, intrinsics, image_size)
    low, high = np.quantile(points, [0.02, 0.98], axis=0)
    aim = (low + high) / 2
    aim[2] = max(aim[2], table_top_z + 0.012)
    corners = np.array(list(product(*zip(low, high))))
    size = np.max(high - low)
    if size < 0.003:
        return []

    base_direction = arm_base[:2] - aim[:2]
    if np.linalg.norm(base_direction) < 1e-5:
        base_direction = np.linalg.inv(world_to_camera)[:2, 3] - aim[:2]
    azimuth = float(np.arctan2(base_direction[1], base_direction[0]))
    nominal_distance = np.clip(2.0 * size, 0.225, 0.46)
    distances = nominal_distance * np.array([0.68, 0.78, 0.98, 1.22] if side_view else [0.78, 0.98, 1.22])
    rolls = Rotation.from_euler("z", [0, -35, 35, 180], degrees=True).as_matrix() @ aim_rotation
    up = np.array([0., 0., 1.])
    trials = []
    # Guided inspection supplements the head view with a shallow angle on the
    # target's side. Keep the same jaw clearance and visibility checks below.
    elevations = (10, 15, 20) if side_view else (24, 34, 44)
    preferred_elevation = 15 if side_view else 30
    for delta, elevation, distance in product([0, 28, -28, 55, -55, 75, -75], elevations, distances):
        angle = azimuth + np.deg2rad(delta)
        pitch = np.deg2rad(elevation)
        outward = np.array([np.cos(angle) * np.cos(pitch), np.sin(angle) * np.cos(pitch), np.sin(pitch)])
        position = aim + distance * outward
        forward = -outward
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        look = np.column_stack((right, np.cross(forward, right), forward))
        for roll_index, roll in enumerate(rolls):
            rotation = look @ roll
            camera_corners = (corners - position) @ rotation
            if np.min(camera_corners[:, 2]) <= 0.07:
                continue
            pixels = _project(camera_corners, intrinsics)
            if np.any(pixels < 0.06 * image_size) or np.any(pixels > 0.94 * image_size):
                continue
            fill = float(np.max(np.ptp(pixels, axis=0) / image_size))
            if fill < 0.065:
                continue

            tool_rotation = rotation @ camera_from_tool[:3, :3]
            tool_position = position + rotation @ camera_from_tool[:3, 3]
            samples = np.vstack((position, _GRIPPER_POINTS @ tool_rotation.T + tool_position))
            separation = np.maximum(np.maximum(low - samples, samples - high), 0.0)
            if np.min(samples[:, 2]) < table_top_z + 0.020 or np.min(np.linalg.norm(separation, axis=1)) < 0.045:
                continue

            tool_turn = Rotation.from_matrix(world_from_tool[:3, :3].T @ tool_rotation).magnitude()
            travel = np.linalg.norm(tool_position - world_from_tool[:3, 3])
            extension = max(0.0, np.linalg.norm(tool_position - arm_base) - 0.50)
            score = (0.25 * tool_turn + 0.8 * travel + 2.0 * extension + 0.55 * abs(fill - 0.53)
                     + 0.003 * abs(elevation - preferred_elevation) + 0.001 * abs(delta))
            if side_view:
                # A low, shallow view can put link6 directly over the shoulder.
                # Prefer a forward reach and avoid folding back over the base.
                reach = tool_position[:2] - arm_base[:2]
                radius = np.linalg.norm(reach)
                alignment = reach @ tool_rotation[:2, 0] / max(radius, 0.01)
                score += 4.0 * max(0., 0.115 - radius) + 0.14 * (1 - alignment)
                score += 1.8 * max(0., 0.04 - reach[1])
            quat = Rotation.from_matrix(tool_rotation).as_quat(scalar_first=True)
            trials.append((score, delta, elevation, roll_index, distance, np.r_[tool_position, quat].tolist()))

    # Include different camera positions and wrist orientations within a
    # bounded number of downstream planning attempts.
    ordered = sorted(trials, key=lambda entry: entry[0])
    poses = []
    same_azimuth = []
    alternate_distances = []
    used_views = set()
    azimuth_counts = {}
    for trial in ordered:
        _, delta, elevation, roll_index, _, _ = trial
        view = (delta, elevation, roll_index)
        if view in used_views:
            alternate_distances.append(trial)
            continue
        used_views.add(view)
        if azimuth_counts.get(delta, 0) >= 3:
            same_azimuth.append(trial)
            continue
        azimuth_counts[delta] = azimuth_counts.get(delta, 0) + 1
        poses.append(trial)
        if len(poses) == 12:
            break
    selected = (poses + same_azimuth + alternate_distances)[:12]
    if len(selected) > 1:
        distance = selected[0][4]
        if all(trial[4] == distance for trial in selected):
            other_distance = next((trial for trial in ordered if trial[4] != distance), None)
            if other_distance is not None:
                selected[-1] = other_distance
    return [trial[-1] for trial in selected]
