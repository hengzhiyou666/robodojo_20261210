"""Cull obstructed open-finger endpoints before IK. Full path checks remain mandatory."""

from collections import Counter

import numpy as np

from check_scene_clearance import finger_box, first_overlap
from tools.motion.check_motion import _arm_root
from tools.motion.state import commanded_aperture


def _open_fingers(ctx, arm, root):
    from utils.transformer import pose_to_matrix

    manager = ctx.task_env.robot_manager
    if (arm.ee_link_name != "link6" or len(set(arm.gripper_finger_links)) != 2
            or not np.allclose(manager.planner[arm.robot_name].frame_bias, 0)):
        raise ValueError("无法可靠推算夹指端点")
    opened = arm.gripper_scale[1]
    joints = np.asarray(manager.get_end_effector_real_val(arm, env_idx_list=[0])[0], dtype=float)
    if (not np.isclose(commanded_aperture(ctx, arm), opened, rtol=0, atol=1e-6)
            or joints.size != 2 or not np.allclose(joints, opened, rtol=0, atol=2e-3)):
        raise ValueError("夹爪未完全张开")

    tool = pose_to_matrix(manager.get_link_pose(arm, arm.ee_link_name, env_idx_list=[0])[0])
    fingers = {}
    for link in arm.gripper_finger_links:
        world = pose_to_matrix(manager.get_link_pose(arm, link, env_idx_list=[0])[0])
        relative = np.linalg.solve(tool, world)
        if not np.isfinite(relative).all():
            raise ValueError("夹指相对末端位姿无效")
        fingers[link] = (relative, *finger_box(ctx.task_env.sim.scene.stage, f"{root}/{link}", refine=True))
    return fingers


def _blocked_endpoints(ctx, arm_name, candidates, indices, target_label):
    from utils.transformer import pose_to_matrix

    arm = ctx.task_env.robot_manager.get_robot_by_arm_name(arm_name)
    root = _arm_root(ctx.task_env, arm)
    fingers = _open_fingers(ctx, arm, root)
    allowed = {(link, target_label) for link in fingers}
    blocked = {}
    for i in indices:
        for stage, key, pairs in (("pregrasp", "pregrasp_pose", ()), ("approach", "grasp_pose", allowed)):
            pose = pose_to_matrix(candidates[i][key])
            # One waypoint with zero arm spheres. Joint-space geometry is unknown until IK.
            result = first_overlap(ctx.scene_query, [()], (), [pose], fingers, ctx.roots,
                                   root, arm.base_link, pairs)
            if result["hits"]:
                hit = result["hits"][0]
                blocked[i] = (stage, hit["collision_path"] or hit["rigid_body_path"] or hit["obstacle"])
                break
    return blocked


def screen_grasps(ctx, candidates, arm_options, target_label):
    """Preserve candidate indices and arm priority. Skip unreliable arms individually."""
    if len(candidates) != len(arm_options):
        raise ValueError("候选数与机械臂选项数不一致")
    remaining = [list(arms) for arms in arm_options]
    skipped, obstacles, stages = {}, Counter(), Counter()
    checked = 0
    for name in dict.fromkeys(arm for arms in arm_options for arm in arms):
        indices = [i for i, arms in enumerate(arm_options) if name in arms]
        try:
            blocked = _blocked_endpoints(ctx, name, candidates, indices, target_label)
        except (KeyError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            # Never retain partial results for an arm if its geometry or queries failed.
            skipped[name] = str(exc)
            continue
        checked += len(indices)
        for i, (stage, path) in blocked.items():
            remaining[i].remove(name)
            stages[stage] += 1
            obstacles[path] += 1
    return remaining, {"checked_pairs": checked, "blocked_pairs": sum(stages.values()),
                       "remaining_candidates": sum(bool(arms) for arms in remaining),
                       "obstacles": dict(obstacles), "stages": dict(stages), "skipped_arms": skipped}
