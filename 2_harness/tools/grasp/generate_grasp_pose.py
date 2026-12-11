"""Generate and rank GraspGenX candidates for one measured object."""

import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from align_table import align_table
from check_motion import load_candidates
from check_scene_clearance import collect_hits, under
from verify_sim_lift import bottle_pose


def verify_observation_target(ctx, cloud_path, rgbd_path):
    """Use local simulation geometry to confirm which object the cloud represents."""
    import carb

    query = ctx.scene_query
    table = ctx.task_env.scene_manager._tables[0]
    center = table.get_world_pose()[0]
    nearby = collect_hits(query.overlap_sphere, 2.0, carb.Float3(*map(float, center)))
    if any(not any(under(path, root) for pair in nearby for path in pair) for root in ctx.roots.values()):
        raise ValueError("PhysX 对照查询未命中桌面或目标")

    with np.load(rgbd_path, allow_pickle=False) as observations:
        origin = np.linalg.inv(observations["world_to_camera_optical"])[:3, 3]
    points = np.asarray(json.loads(cloud_path.read_text(encoding="utf-8"))["pc"], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 12 or not np.isfinite(points).all():
        raise ValueError("目标点云有效点不足")

    target_root = ctx.roots["target"]
    hits = 0
    for point in points[np.linspace(0, len(points) - 1, 25, dtype=int)]:
        direction = point - origin
        distance = float(np.linalg.norm(direction))
        if distance <= 0:
            continue
        hit = query.raycast_closest(carb.Float3(*origin), carb.Float3(*(direction / distance)), distance + 0.020)
        if (hit.get("hit") and abs(float(hit["distance"]) - distance) <= 0.020
                and (under(hit["collision"], target_root) or under(hit["rigidBody"], target_root))):
            hits += 1
    if hits < 12:
        raise ValueError(f"识别结果与本回合的验收目标未对齐，命中 {hits}/25 条射线")
    ctx.log(f"目标复核 · {hits}/25 条射线命中")
    return points


def _footprint_center(xy):
    # Average occupied tabletop cells equally to reduce RGB-D sampling density bias.
    cells = np.floor((xy - xy.min(axis=0)) / 0.003).astype(int)
    _, index, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return np.average(xy, axis=0, weights=1.0 / counts[index])


def _pinch_geometry(surface, wrist, heading, grip_center, footprint_center):
    # ARX X5: link6 +X along fingers, Y closes, Z across the 16 mm pad.
    # Use the 85 mm open sweep and the contact depth from the X5 profile/mesh.
    finger_points = (surface - wrist) @ heading
    strip = finger_points[(np.abs(finger_points[:, 2]) <= 0.008)
                          & (finger_points[:, 0] >= 0.090) & (finger_points[:, 0] <= 0.1581)]
    if len(strip) < 8:
        return None
    # Measure before clipping to the aperture; otherwise a wide handle can look narrow.
    lo, hi = np.quantile(strip[:, 1], [0.05, 0.95])
    if not (-0.0425 <= lo < 0 < hi <= 0.0425):
        return None
    width = float((hi - lo) * 1000)
    distance = float(np.linalg.norm(grip_center[:2] - footprint_center) * 1000)
    return {"grip_width_mm": width, "center_offset_mm": distance}


def rank_candidates(candidates, points, table, gripper_depth):
    """Rank thin-object top grasps by visible pinch width and horizontal balance."""
    table_pose = np.asarray(table["table_pose_world"], dtype=float)
    tabletop_frame = Rotation.from_quat(np.roll(table_pose[3:], -1)).as_matrix()
    height = float(table["table_dims_m"][2]) / 2
    local = (points - table_pose[:3]) @ tabletop_frame
    surface = local[local[:, 2] > height + 0.002]
    if len(surface) < 12:
        return [(rank, candidate, None) for rank, candidate in enumerate(candidates[:36], 1)], None

    center = np.median(surface[:, :2], axis=0)
    xy = surface[:, :2] - center
    _, spread, axes = np.linalg.svd(xy, full_matrices=False)
    major_span, minor_span = np.ptp(np.quantile(xy @ axes.T, [0.05, 0.95], axis=0), axis=0)
    thickness = float(np.quantile(surface[:, 2], 0.95) - height)
    if minor_span <= 0 or minor_span < 2 * thickness:
        return [(rank, candidate, None) for rank, candidate in enumerate(candidates[:36], 1)], None
    elongated = spread[0] >= 2 * spread[1] and major_span > 0
    footprint_center = _footprint_center(surface[:, :2])
    preferences = []
    for rank, candidate in enumerate(candidates, 1):
        pose = np.asarray(candidate["grasp_pose"], dtype=float)
        orient = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        heading = tabletop_frame.T @ orient
        closing_xy = heading[:2, 1]
        norm = np.linalg.norm(closing_xy)
        if heading[2, 0] > -0.90 or norm < 1e-6:
            continue
        # For X5 local +X points through the grip and Y closes its jaws.
        error = None
        if elongated:
            error = float(np.degrees(np.arcsin(np.clip(abs(closing_xy @ axes[0]) / norm, 0., 1.))))
            if error > 15:
                continue
        wrist = (pose[:3] - table_pose[:3]) @ tabletop_frame
        grip_center = wrist + gripper_depth * heading[:, 0]
        metrics = _pinch_geometry(surface, wrist, heading, grip_center, footprint_center)
        if metrics is None:
            # Keep uncertain poses available after poses with bilateral depth support.
            cost = float(np.linalg.norm(grip_center[:2] - footprint_center) * 1000)
        else:
            cost = metrics["center_offset_mm"] + metrics["grip_width_mm"] / 2
            candidate = {**candidate, **metrics}
        # Sub-millimetre differences in the same pinch site do not distinguish wrist flips.
        key = (metrics is None, round(cost), -candidate["score"], rank)
        preferences.append((key, rank, candidate, error))

    if not elongated and not any("grip_width_mm" in c for _, _, c, _ in preferences):
        return [(rank, candidate, None) for rank, candidate in enumerate(candidates[:36], 1)], None
    preferred = [(rank, candidate, error) for _, rank, candidate, error in sorted(preferences)]
    shape = {"shape": "thin_elongated" if elongated else "thin", "height_m": thickness,
             "short_span_m": float(minor_span), "supported_candidates": sum("grip_width_mm" in c for _, c, _ in preferred)}
    if elongated:
        shape.update(long_axis_world=(tabletop_frame[:, :2] @ axes[0]).tolist(), crosswise_candidates=len(preferred))
    return preferred, shape


def candidate_page(batch):
    """Return ordered choices with their observation-specific IDs."""
    start = batch["shown"]
    end = min(start + batch.get("page_size", 8), len(batch["candidates"]))
    if start == end:
        raise ValueError("该物体的当前抓姿候选已全部返回，可从此前结果选择候选")
    batch["shown"] = end
    return {
        "object_id": batch["object_id"],
        "recommended_arm": batch["recommended_arm"],
        "recommended_candidate_id": batch["candidates"][start]["candidate_id"],
        "candidate_count": len(batch["candidates"]),
        "remaining_candidate_count": len(batch["candidates"]) - end,
        "candidates": batch["candidates"][start:end],
    }


def generate_grasp_pose(ctx, object_id):
    measurement = ctx.measurements.get(object_id)
    if measurement is None:
        raise ValueError(f"需要先测量物体 {object_id}")
    physics_steps = ctx.playback.steps if ctx.playback is not None else 0
    if (ctx.observation is None or ctx.observation["directory"] != measurement["observation_dir"]
            or ctx.observation["physics_steps"] != physics_steps):
        raise ValueError("当前观测已过期，请重新观察并测量目标")
    if "grasp_batch" in measurement:
        return candidate_page(measurement["grasp_batch"])

    points = verify_observation_target(ctx, measurement["cloud_path"], measurement["rgbd_path"])
    layout = ctx.task_env.scene_manager.layout_manager
    target_label = "target"
    target = layout.get_scene_object(0, layout.get_instance_name(0, target_label))
    vertices = np.asarray(target.local_collision_vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all():
        raise ValueError("目标缺少可用的碰撞网格")
    target_pose = bottle_pose(layout, target_label)

    side = "right" if np.median(points[:, 0]) >= 0 else "left"
    recommended_arm = f"{side}_arm"
    alignment = align_table(ctx.task_env, recommended_arm)
    directory = Path(tempfile.mkdtemp(prefix="grasp_", dir=ctx.run_dir))
    alignment_file = directory / "table.json"
    alignment_file.write_text(json.dumps(alignment, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                              encoding="utf-8")
    candidates_file = directory / "grasp_candidates.json"
    ctx.run_worker((ctx.project / "5_references/GraspGenX/.venv/bin/python",
                    ctx.project / "2_harness/generate_grasp_pose.py", "--point-cloud", measurement["cloud_path"],
                    "--output", candidates_file, "--planner", "graspmoe", "--table-alignment", alignment_file,
                    "--adjust-tabletop"))
    candidates = load_candidates(candidates_file)
    adjusted = sum(candidate.get("table_adjustment_m", 0) > 0 for candidate in candidates)
    ctx.log(f"GraspGenX：{len(candidates)} 个候选通过桌面筛选，自适应修正 {adjusted} 个")
    depth = ctx.task_env.robot_manager.get_robot_by_arm_name(recommended_arm).gripper_bias
    ranked, shape = rank_candidates(candidates, points, alignment, depth)
    if shape:
        ctx.report["grasp_geometry"] = shape
        ctx.log(f"抓姿排序：薄件顶抓候选 {len(ranked)} 个，其中 {shape['supported_candidates']} 个可估计局部夹持宽度")
    if not ranked:
        raise ValueError("本轮没有沿目标横向闭合的顶抓候选")

    summaries = []
    offset = max(ctx.candidates, default=0)
    for preference, (rank, candidate, angle_error) in enumerate(ranked, 1):
        candidate_id = offset + rank
        ctx.candidates[candidate_id] = {
            "candidate": candidate,
            "angle_error": angle_error,
            "object_id": object_id,
            "physics_steps": physics_steps,
        }
        summary = {"candidate_id": candidate_id, "rank": preference, "score": round(candidate["score"], 3)}
        if "grip_width_mm" in candidate:
            summary.update(grip_width_mm=round(candidate["grip_width_mm"], 1),
                           center_offset_mm=round(candidate["center_offset_mm"], 1))
        if angle_error is not None:
            summary["crosswise_error_deg"] = round(angle_error, 1)
        summaries.append(summary)

    best = summaries[0]
    if "grip_width_mm" in best:
        ctx.log(f"推荐抓姿 {best['candidate_id']}：预计夹持宽 {best['grip_width_mm']} mm，"
                f"距可见轮廓中心 {best['center_offset_mm']} mm")
    batch = {"object_id": object_id, "recommended_arm": recommended_arm, "candidates": summaries,
             "shown": 0, "page_size": 4 if shape and shape["supported_candidates"] else 8}
    measurement.update(target_label=target_label, initial_target_pose=target_pose, vertices=vertices, grasp_batch=batch)
    ctx.report["grasp_candidates_file"] = str(candidates_file)
    return candidate_page(batch)
