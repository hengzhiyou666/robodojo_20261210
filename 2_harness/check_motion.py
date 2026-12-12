"""Dry-run cuRobo planning for saved link6 grasp candidates in RoboDojo."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from align_table import align_table, run_bottle_episode


def load_candidates(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    pose_order = ["x", "y", "z", "qw", "qx", "qy", "qz"]
    if data["frame"] != "world" or data["link"] != "link6" or data["pose_order"] != pose_order:
        raise ValueError("抓取候选应使用世界系 link6 位姿和 wxyz 四元数")
    candidates = data["candidates"]
    if not candidates:
        raise ValueError("抓取候选为空")
    for index, candidate in enumerate(candidates, start=1):
        poses = np.asarray([candidate["pregrasp_pose"], candidate["grasp_pose"]], dtype=float)
        if poses.shape != (2, 7) or not np.isfinite(poses).all():
            raise ValueError(f"候选 {index} 的预抓取或抓取位姿无效")
        if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, rtol=0, atol=1e-3):
            raise ValueError(f"候选 {index} 的四元数没有归一化")
        if not np.isfinite(candidate["score"]):
            raise ValueError(f"候选 {index} 的评分不是有限数值")
    return candidates


def table_sphere_penetration(spheres, alignment):
    from utils.transformer import pose_to_matrix

    table = pose_to_matrix(alignment["collision_box_pose_arm_base"])
    dimensions = np.asarray(alignment["collision_box_dims_after_m"])
    centers = (spheres[..., :3] - table[:3, 3]) @ table[:3, :3]
    # Signed distance to the aligned oriented box, with zero activation margin.
    offsets = np.abs(centers) - dimensions / 2
    distances = np.linalg.norm(np.maximum(offsets, 0), axis=-1) + np.minimum(offsets.max(axis=-1), 0)
    return np.where(spheres[..., 3] > 0, spheres[..., 3] - distances, 0)


def start_table_contacts(planner, joints, alignment, base_link):
    motion_planner = planner.motion_planner
    state = motion_planner.compute_kinematics(planner._build_joint_state(joints))
    spheres = state.robot_spheres.detach().cpu().numpy().reshape(-1, 4)
    penetration = table_sphere_penetration(spheres, alignment)
    base_indices = set(
        motion_planner.kinematics.config.kinematics_config.get_sphere_index_from_link_name(base_link).cpu().tolist()
    )
    return [
        {
            "sphere_index": int(index),
            "is_fixed_base": int(index) in base_indices,
            "penetration_m": float(penetration[index]),
        }
        for index in np.flatnonzero(penetration > 1e-5)
    ]


def fixed_table_mount_spheres(manager, arm, planner, alignment, contacts):
    from utils.transformer import pose_to_matrix

    if not contacts or not all(contact["is_fixed_base"] for contact in contacts):
        return []
    if arm.robot_name != "x5" or not manager.robot_key[manager.robot_list.index(arm)].is_fixed_base:
        return []
    if planner.motion_planner.scene_collision_checker.get_obstacle_names() != ["table"]:
        return []

    base_from_table = pose_to_matrix(alignment["collision_box_pose_arm_base"])
    half_dims = np.asarray(alignment["collision_box_dims_after_m"]) / 2
    base_origin_in_table = -base_from_table[:3, :3].T @ base_from_table[:3, 3]
    # The fixed X5 base must sit on the top face of the same aligned tabletop.
    if not np.allclose(base_from_table[:3, 2], [0, 0, 1], atol=1e-4) or not np.isclose(
        base_origin_in_table[2], half_dims[2], rtol=0, atol=1e-4
    ) or not np.all(np.abs(base_origin_in_table[:2]) < half_dims[:2]):
        return []
    return [contact["sphere_index"] for contact in contacts]


@contextmanager
def temporarily_mask_mount_spheres(motion_planner, sphere_indices):
    if not sphere_indices:
        yield
        return

    import torch

    params = motion_planner.kinematics.config.kinematics_config
    radii = params.link_spheres
    ik_radii = motion_planner.ik_solver.kinematics.config.kinematics_config.link_spheres
    if radii.data_ptr() != ik_radii.data_ptr():
        raise RuntimeError("cuRobo 的 IK 和轨迹优化使用不同碰撞球缓存")

    previous = radii[:, sphere_indices, 3].clone()
    with torch.no_grad():
        radii[:, sphere_indices, 3] = -100.0  # cuRobo's disabled-sphere sentinel.
    try:
        yield
    finally:
        with torch.no_grad():
            radii[:, sphere_indices, 3] = previous


def solver_summary(result):
    success = getattr(result, "success", None)
    feasible = getattr(result, "feasible", None)
    summary = {
        "returned_seeds": int(success.numel()) if success is not None else 0,
        "successful_seeds": int(success.count_nonzero().item()) if success is not None else 0,
        "feasible_seeds": int(feasible.count_nonzero().item()) if feasible is not None else None,
    }
    errors_by_seed = []
    for name in ("position_error", "rotation_error"):
        errors = getattr(result, name, None)
        if errors is not None:
            values = errors.detach().cpu().numpy()
            errors_by_seed.append(values)
            finite = values[np.isfinite(values)]
            if finite.size:
                summary[f"min_{name}"] = float(finite.min())
    # TrajOpt may drop feasibility metrics when selecting its top result.
    # Distinguish a missed pose from a rejected path with a converged endpoint.
    pos_tol = getattr(result, "position_tolerance", None)
    rot_tol = getattr(result, "orientation_tolerance", None)
    if len(errors_by_seed) == 2 and pos_tol and rot_tol:
        pos, rot = errors_by_seed
        summary["pose_converged_seeds"] = int(np.count_nonzero((pos < float(pos_tol)) & (rot < float(rot_tol))))
    return summary


def trace_solver(solver, attempts, ik_seeds=None):
    solve = solver.solve_pose

    def solve_and_record(*args, **kwargs):
        result = solve(*args, **kwargs)
        attempts.append(solver_summary(result))
        if ik_seeds is not None and attempts[-1]["successful_seeds"]:
            # Snapshot only successful seeds before cuRobo reuses the CUDA buffers.
            # The goal here includes RoboDojo's world-to-base transform and frame bias.
            goal = args[0] if args else kwargs["goal_tool_poses"]
            solutions = result.solution.detach().cpu().numpy()
            mask = result.success.detach().cpu().numpy()
            if mask.dtype == bool and solutions.shape == (*mask.shape, len(solver.joint_names)):
                ik_seeds.extend((row, goal) for row in solutions[mask] if np.isfinite(row).all())
        return result

    return patch.object(solver, "solve_pose", new=solve_and_record)


def _checked_trajectory(result, start, diagnostics):
    positions = np.asarray(result["position"], dtype=float)
    velocities = np.asarray(result["velocity"], dtype=float)
    if (
        positions.ndim != 2 or not len(positions) or positions.shape[1] != len(start)
        or positions.shape != velocities.shape
        or not np.isfinite(positions).all() or not np.isfinite(velocities).all()
        or not np.allclose(positions[0], start, rtol=0, atol=1e-3)
    ):
        return {"status": "failed", "reason": "invalid_or_discontinuous_trajectory", "diagnostics": diagnostics}
    return {
        "status": "success", "position": positions.tolist(), "velocity": velocities.tolist(),
        "diagnostics": diagnostics,
    }


def _check_joint_path(planner, segment, joint_goal, goal, trial):
    """Verify the executed DOFs and FK, not the optimizer's full robot state."""
    motion = planner.motion_planner
    q = np.asarray(segment["position"])
    qd = np.asarray(segment["velocity"])
    if len(q) < 2 or not np.allclose(q[-1], joint_goal, rtol=0, atol=1e-3):
        return "joint_goal_mismatch"
    limits = motion.kinematics.config.kinematics_config.joint_limits
    indices = [limits.joint_names.index(name) for name in planner.active_joints_name]
    dt = float(motion.trajopt_solver.config.interpolation_dt)
    if not np.isfinite(dt) or dt <= 0:
        return "invalid_interpolation_dt"
    # Check both reported and implied joint speeds. Some ARX URDFs contain
    # placeholder speed limits, so also reject jumps over 0.05 rad per sample.
    delta = np.diff(q, axis=0)
    if np.max(np.abs(delta)) > 0.05:
        return "discontinuous_joint_path"
    for values, bounds in ((q, limits.position), (qd, limits.velocity), (delta / dt, limits.velocity)):
        low, high = bounds.detach().cpu().numpy()[:, indices]
        if not ((values >= low - 1e-5) & (values <= high + 1e-5)).all():
            return "joint_path_out_of_bounds"

    state = motion.compute_kinematics(planner._build_joint_state(q[-1]))
    poses = [p.get_link_pose(planner.ee_link).get_pose_vector().detach().cpu().numpy().reshape(-1)
             for p in (goal, state.tool_poses)]
    if any(p.shape != (7,) or not np.isfinite(p).all() for p in poses):
        return "invalid_tool_pose"
    desired, actual = np.asarray(poses, dtype=float)
    norms = np.linalg.norm([desired[3:], actual[3:]], axis=1)
    if not np.allclose(norms, 1.0, rtol=0, atol=1e-3):
        return "invalid_tool_rotation"
    dot = abs(np.dot(desired[3:], actual[3:]) / np.prod(norms))
    pos = float(np.linalg.norm(desired[:3] - actual[:3]))
    rot = float(2 * np.arccos(min(1.0, dot)))
    trial.update(position_error_m=pos, rotation_error_rad=rot)
    cfg = motion.trajopt_solver.config
    if not (pos < cfg.position_tolerance and rot < cfg.orientation_tolerance):
        return "tool_pose_mismatch"
    return None


def _plan_to_ik(planner, start, ik_seeds, diagnostics):
    """Try at most two distinct successful IK branches with cuRobo's joint planner."""
    report = diagnostics["joint_fallback"] = {
        "status": "failed", "ik_solutions": len(ik_seeds), "attempts": [],
    }
    names = planner.motion_planner.ik_solver.joint_names
    indices = [names.index(name) for name in planner.active_joints_name]
    goals = [(row[indices], pose) for row, pose in ik_seeds]
    tried = []
    for joint_goal, goal in sorted(goals, key=lambda item: np.linalg.norm(item[0] - start)):
        if any(np.max(np.abs(other - joint_goal)) < 0.05 for other in tried):
            continue
        tried.append(joint_goal)
        trial = {"status": "failed"}
        report["attempts"].append(trial)
        result = planner.plan_joint(start, joint_goal)
        if result["status"] != "Success":
            trial["reason"] = "joint_planning_failed"
        else:
            segment = _checked_trajectory(result, start, diagnostics)
            reason = segment.get("reason") or _check_joint_path(planner, segment, joint_goal, goal, trial)
            if not reason:
                report["status"] = trial["status"] = "success"
                return segment
            trial["reason"] = reason
        if len(tried) >= 2:
            break
    return None


def plan_segment(planner, start, target, base_pose, *, allow_joint_fallback=False):
    motion = planner.motion_planner
    ik, optimization = [], []
    diagnostics = {"ik_attempts": ik, "trajectory_optimization_attempts": optimization}
    ik_seeds = [] if allow_joint_fallback else None
    with trace_solver(motion.ik_solver, ik, ik_seeds), trace_solver(motion.trajopt_solver, optimization):
        result = planner.plan_path(start, target, real_robot_pose=base_pose)
    if result["status"] == "Success":
        return _checked_trajectory(result, start, diagnostics)
    if ik and not any(attempt["successful_seeds"] for attempt in ik):
        reason = "no_collision_aware_ik_solution"
    elif optimization and not any(attempt["successful_seeds"] for attempt in optimization):
        reason = "trajectory_optimization_failed"
        if allow_joint_fallback:
            # Same aligned collision world. Caller rechecks the returned path
            # against the original robot model, tabletop, and full PhysX scene.
            segment = _plan_to_ik(planner, start, ik_seeds, diagnostics)
            if segment is not None:
                return segment
    else:
        reason = "planner_returned_no_path"
    return {"status": "failed", "reason": reason, "diagnostics": diagnostics}


def recheck_segment(segment, planner, validator, alignment, mount_spheres):
    if segment["status"] != "success":
        return segment

    positions = np.stack([planner._build_cspace_joint_values(joints) for joints in segment["position"]])
    states = planner.device_cfg.to_device(positions).unsqueeze(0)
    # This checker uses the original robot model and has no world obstacles.
    if not bool(validator.validate(states).all().item()):
        return {
            "status": "failed", "reason": "joint_limit_or_self_collision_after_planning",
            "diagnostics": segment["diagnostics"],
        }

    spheres = validator.get_kinematics(states).robot_spheres.detach().cpu().numpy()
    penetration = table_sphere_penetration(spheres, alignment)
    penetration[..., mount_spheres] = 0
    if bool((penetration > 1e-5).any()):
        return {"status": "failed", "reason": "table_collision_after_planning", "diagnostics": segment["diagnostics"]}
    segment["rechecked_waypoints"] = len(positions)
    return segment


def check_motion(task_env, candidates, *, arm_name="right_arm"):
    alignment = align_table(task_env, arm_name)
    manager = task_env.robot_manager
    arm = manager.get_robot_by_arm_name(arm_name)
    planner = manager.planner[arm.robot_name]
    start = np.asarray(manager.get_joint(arm, env_idx_list=[0])[0], dtype=float)
    if start.shape != (len(arm.arm_joints_name),) or not np.isfinite(start).all():
        raise ValueError("仿真返回的初始关节状态无效")
    contacts = start_table_contacts(planner, start, alignment, arm.base_link)
    mount_spheres = fixed_table_mount_spheres(manager, arm, planner, alignment, contacts)
    start_blocked = bool(contacts and not mount_spheres)
    if mount_spheres:
        from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg

        validator = RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config(
            robot_config=planner.motion_planner.config.trajopt_solver_config.robot_config,
            device_cfg=planner.device_cfg,
        ))
        print(f"[motion] 固定底座与桌板的安装接触球 {mount_spheres}，轨迹将用原始碰撞球复查", flush=True)

    attempts = []
    for rank, candidate in enumerate(candidates, start=1):
        with temporarily_mask_mount_spheres(planner.motion_planner, mount_spheres):
            if start_blocked:
                pregrasp = {"status": "skipped", "reason": "start_state_table_collision"}
            else:
                pregrasp = plan_segment(planner, start, candidate["pregrasp_pose"], alignment["arm_base_pose_world"])
            if pregrasp["status"] == "success":
                grasp = plan_segment(
                    planner, pregrasp["position"][-1], candidate["grasp_pose"], alignment["arm_base_pose_world"]
                )
            else:
                grasp = {"status": "skipped", "reason": "pregrasp_path_unavailable"}

        if mount_spheres:
            pregrasp = recheck_segment(pregrasp, planner, validator, alignment, mount_spheres)
            if pregrasp["status"] == "success":
                grasp = recheck_segment(grasp, planner, validator, alignment, mount_spheres)
            elif grasp["status"] == "success":
                grasp = {"status": "skipped", "reason": "pregrasp_path_unavailable"}
        attempts.append({"rank": rank, "score": candidate["score"], "pregrasp": pregrasp, "grasp": grasp})
        pregrasp_status = pregrasp.get("reason", pregrasp["status"])
        grasp_status = grasp.get("reason", grasp["status"])
        print(f"[motion] 候选 {rank}/{len(candidates)}  预抓取 {pregrasp_status}  抓取 {grasp_status}", flush=True)

    ik_control = None
    if not start_blocked:
        motion = planner.motion_planner
        with temporarily_mask_mount_spheres(motion, mount_spheres):
            state = planner._build_joint_state(start)
            goal = motion.compute_kinematics(state).tool_poses.as_goal()
            solution = motion.ik_solver.solve_pose(
                goal_tool_poses=goal, current_state=state, return_seeds=motion.trajopt_solver.config.num_seeds,
            )
            ik_control = solver_summary(solution)
        print(f"[motion] 当前 link6 位姿的 IK 对照: {ik_control['successful_seeds']} 个可用解", flush=True)

    passed = [attempt for attempt in attempts if attempt["grasp"]["status"] == "success"]
    selected_rank = max(passed, key=lambda attempt: attempt["score"])["rank"] if passed else None
    return {
        "arm": arm_name,
        "layout_id": int(task_env.current_env_seed_map[0]),
        "collision_scope": ["modeled_arm_self_collision", "aligned_table"],
        "joint_names": list(arm.arm_joints_name),
        "joint_position_start": start.tolist(),
        "interpolation_dt_s": planner.dt,
        "table_alignment": alignment,
        "start_table_contacts": contacts,
        "fixed_base_table_contact_spheres": mount_spheres,
        "start_state_blocked": start_blocked,
        "current_link6_ik_control": ik_control,
        "selected_candidate_rank": selected_rank,
        "attempts": attempts,
    }


def eval_one_episode(TASK_ENV, model_client):
    path = Path(os.environ["ROBODOJO_MOTION_CANDIDATES"])
    report = check_motion(TASK_ENV, load_candidates(path), arm_name=os.environ["ROBODOJO_MOTION_ARM"])
    report["candidate_file"] = str(path)
    output = Path(os.environ["ROBODOJO_P0_REPORT"])
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[motion] 验收报告 {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True, help="GraspGenX 导出的候选 JSON")
    parser.add_argument("--arm", choices=("left_arm", "right_arm"), default="right_arm")
    args = parser.parse_args()
    try:
        path = args.candidates.resolve()
        load_candidates(path)
        output = run_bottle_episode(
            __file__, run_prefix="robodojo_motion_", report_name="check_motion.json",
            variables={"ROBODOJO_MOTION_CANDIDATES": str(path), "ROBODOJO_MOTION_ARM": args.arm},
        )
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"check_motion: {error}\n")

    report = json.loads(output.read_text(encoding="utf-8"))
    contacts = report["start_table_contacts"]
    if report["start_state_blocked"]:
        part = "固定底座" if all(contact["is_fixed_base"] for contact in contacts) else "机械臂起点"
        penetration = max(contact["penetration_m"] for contact in contacts) * 1000
        parser.exit(1, f"[motion] {part}的碰撞球与桌板重叠，最大 {penetration:.1f} mm。报告 {output}\n")
    rank = report["selected_candidate_rank"]
    if rank is None:
        parser.exit(1, f"[motion] 没有候选通过两段规划。报告 {output}\n")
    print(f"[motion] PASS: 候选 {rank} 的两段规划通过。报告 {output}")


if __name__ == "__main__":
    main()
