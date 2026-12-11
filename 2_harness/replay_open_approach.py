"""Replay one audited RoboDojo approach with both grippers open."""

import argparse
import json
import os
from pathlib import Path
from subprocess import CalledProcessError

import numpy as np
from scipy.spatial.transform import Rotation

from align_table import run_bottle_episode
from check_motion import load_candidates
from check_scene_clearance import audit, first_overlap, finger_box, load_positions, path_geometry


def load_replay(report_path):
    clearance = json.loads(report_path.read_text(encoding="utf-8"))
    plan_path = Path(clearance["motion_report"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    rank = clearance["clear_candidate_rank"]
    if (rank is None or plan["arm"] != "right_arm"
            or any(plan[key] != clearance[key] for key in ("arm", "layout_id"))):
        raise ValueError("报告没有匹配且通过复核的右臂轨迹")
    attempt = next((item for item in plan["attempts"] if item["rank"] == rank), None)
    reviewed = next((item for item in clearance["attempts"] if item["rank"] == rank), None)
    if attempt is None or reviewed is None:
        raise ValueError(f"找不到候选 {rank} 的规划或复核记录")
    checked = reviewed["segments"]
    parts = load_positions(attempt, np.asarray(plan["joint_position_start"]))
    for stage, positions in parts.items():
        result = checked[stage]
        velocity = np.asarray(attempt[stage]["velocity"], dtype=float)
        if (len(positions) < 2 or attempt[stage]["status"] != "success"
                or result["hits"] or result["first_overlap_index"] is not None
                or len(positions) != result["checked_waypoints"]):
            raise ValueError(f"{stage} 没有完整通过场景复核")
        if velocity.shape != positions.shape or not np.isfinite(velocity).all():
            raise ValueError(f"{stage} 速度轨迹无效")
    goal = np.asarray(load_candidates(Path(plan["candidate_file"]))[rank - 1]["grasp_pose"], dtype=float)
    return {**plan, "selected_candidate_rank": rank}, attempt, goal


def bottle_positions(task_env):
    layout = task_env.scene_manager.layout_manager
    positions = np.asarray([layout.get_instance_pose(0, label=f"bottle{i}", relative=False)[0]
                            for i in range(4)], dtype=float)
    if positions.shape != (4, 3) or not np.isfinite(positions).all():
        raise ValueError("无法读取四个瓶子的实际位置")
    return positions


def head_frame(task_env):
    task_env.obs_manager.render_for_capture()
    obs = task_env.obs_manager.get_obs(env_idx_list=[0])[0]
    return obs["vision"]["cam_head"]["color"]


def run_approach(task_env, source, video_path):
    from omni.physx import get_physx_scene_query_interface
    from utils.save_file import VideoStreamWriter
    from utils.transformer import pose_to_matrix

    plan, attempt, goal = load_replay(source)
    rank = attempt["rank"]
    dt = task_env.sim.physics_dt
    if task_env.sim.cfg.decimation != 1 or not np.isclose(plan["interpolation_dt_s"], dt, atol=1e-8, rtol=0):
        raise ValueError("当前仿真的物理步长与轨迹不一致")
    live = audit(task_env, plan, try_next=False, skip_ranks=[])
    if live["clear_candidate_rank"] != rank:
        raise ValueError(f"候选 {rank} 在当前场景重新复核时遇到重叠")

    manager = task_env.robot_manager
    right = manager.get_robot_by_arm_name("right_arm")
    left = manager.get_robot_by_arm_name("left_arm")
    right_key = manager.process_name(right.arm_name)
    open_commands = {
        manager.process_name(arm.gripper_name): {"position": [arm.gripper_scale[1]] * 2, "velocity": [0., 0.]}
        for arm in (left, right)
    }
    left_start = manager.get_joint(left, env_idx_list=[0])[0]
    control = {**open_commands, manager.process_name(left.arm_name):
               {"position": left_start, "velocity": np.zeros_like(left_start)}}
    parts = load_positions(attempt, manager.get_joint(right, env_idx_list=[0])[0])
    articulation = manager.robot_key[manager.robot_list.index(right)]
    limits = articulation.data.soft_joint_pos_limits[0, right.arm_joint_indices].detach().cpu().numpy()
    for positions in parts.values():
        if np.any(positions < limits[:, 0]) or np.any(positions > limits[:, 1]):
            raise ValueError("轨迹超出仿真当前的关节位置限制")

    arm_root = f"{task_env.sim.scene.env_prim_paths[0]}/robot{manager.robot_list.index(right)}"
    planner = manager.planner[right.robot_name]
    world_from_base = pose_to_matrix(plan["table_alignment"]["arm_base_pose_world"])
    bounds = {link: finger_box(task_env.sim.scene.stage, f"{arm_root}/{link}") for link in right.gripper_finger_links}
    query = get_physx_scene_query_interface()
    object_start = bottle_positions(task_env)
    completed = 0
    max_error = 0.0
    max_shift = 0.0
    stop = None
    stage_results = {}
    # Capture and check the measured geometry at 25 Hz during the replay.
    frame_interval = max(1, round(1 / (25 * dt)))
    rgb = head_frame(task_env)
    writer = VideoStreamWriter(str(video_path), *rgb.shape, fps=1 / (frame_interval * dt))
    try:
        writer.append(rgb)
        for stage, positions in parts.items():
            velocities = attempt[stage]["velocity"]
            for index, position in enumerate(positions[1:], start=1):
                control[right_key] = {"position": position, "velocity": velocities[index]}
                manager.control_manager.push([0], [[control]])
                task_env.step(env_idx_list=[0], decimation=1)
                completed += 1
                actual = manager.get_joint(right, env_idx_list=[0])[0]
                error = float(np.max(np.abs(actual - position)))
                if not np.isfinite(error) or error > 0.10:
                    stop = {"reason": "joint_tracking", "stage": stage, "waypoint_index": index,
                            "joint_error_rad": error if np.isfinite(error) else None}
                    break
                max_error = max(max_error, error)
                if completed % frame_interval and index != len(positions) - 1:
                    continue

                writer.append(head_frame(task_env))
                shift = float(np.max(np.linalg.norm(bottle_positions(task_env) - object_start, axis=1)))
                max_shift = max(max_shift, shift)
                if shift > 0.005:
                    stop = {"reason": "bottle_displacement", "stage": stage, "waypoint_index": index}
                    break
                if not np.allclose(manager.get_joint(left, env_idx_list=[0])[0], left_start, atol=0.03, rtol=0):
                    stop = {"reason": "left_arm_drift", "stage": stage, "waypoint_index": index}
                    break
                if any(not np.allclose(manager.get_end_effector_real_val(arm, env_idx_list=[0])[0],
                                       arm.gripper_scale[1], atol=2e-3, rtol=0) for arm in (left, right)):
                    stop = {"reason": "gripper_opening", "stage": stage, "waypoint_index": index}
                    break
                tool_world = pose_to_matrix(manager.get_link_pose(right, right.ee_link_name, env_idx_list=[0])[0])
                fingers = {}
                for link, (center, half) in bounds.items():
                    finger_world = pose_to_matrix(manager.get_link_pose(right, link, env_idx_list=[0])[0])
                    fingers[link] = (np.linalg.solve(tool_world, finger_world), center, half)
                spheres, _, links = path_geometry(planner, right, actual[None], world_from_base)
                overlap = first_overlap(query, spheres, links, tool_world[None], fingers, live["query_control_paths"],
                                        arm_root, right.base_link)
                if overlap["hits"]:
                    stop = {"reason": "scene_overlap", "stage": stage, "waypoint_index": index, "hits": overlap["hits"]}
                    break
            stage_results[stage] = {"last_commanded_waypoint_index": index, "joint_error_rad": error if np.isfinite(error) else None}
            if stop:
                break
            print(f"[approach] 候选 {rank} {stage} 完成，累计 {completed} 个物理步", flush=True)
    finally:
        writer.close(announce=False)

    actual_pose = manager.get_link_pose(right, right.ee_link_name, env_idx_list=[0])[0]
    if not np.isfinite(actual_pose).all():
        raise ValueError("仿真返回的末端位姿无效")
    measured = pose_to_matrix(actual_pose)
    expected = pose_to_matrix(goal)
    position_error = float(np.linalg.norm(measured[:3, 3] - expected[:3, 3]))
    orientation_error = float(np.degrees(Rotation.from_matrix(expected[:3, :3].T @ measured[:3, :3]).magnitude()))
    if stop is None and (position_error > 0.010 or orientation_error > 3.0):
        stop = {"reason": "final_pose_error"}
    return {"candidate_rank": rank, "layout_id": plan["layout_id"], "passed": stop is None, "stop": stop,
            "physics_steps": completed, "physics_dt_s": dt, "stages": stage_results,
            "max_joint_tracking_error_rad": max_error, "max_bottle_translation_m": max_shift,
            "final_link6_pose_world": actual_pose.tolist(), "goal_link6_pose_world": goal.tolist(),
            "final_position_error_m": position_error, "final_rotation_error_deg": orientation_error,
            "head_video": str(video_path)}


def eval_one_episode(TASK_ENV, model_client):
    output = Path(os.environ["ROBODOJO_P0_REPORT"])
    source = Path(os.environ["ROBODOJO_APPROACH_INPUT"])
    try:
        report = run_approach(TASK_ENV, source, output.with_name("cam_head.mp4"))
    except (OSError, KeyError, RuntimeError, ValueError) as exc:
        report = {"passed": False, "error": str(exc)}
    report["scene_clearance_report"] = str(source)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[approach] 回放报告 {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clearance-report", type=Path, required=True)
    args = parser.parse_args()
    source = args.clearance_report.resolve()
    try:
        load_replay(source)
        output = run_bottle_episode(
            __file__, run_prefix="robodojo_approach_", report_name="open_approach.json", enable_scene_queries=True,
            variables={"ROBODOJO_APPROACH_INPUT": str(source)},
        )
        report = json.loads(output.read_text(encoding="utf-8"))
    except (OSError, KeyError, IndexError, ValueError, CalledProcessError) as exc:
        parser.exit(1, f"[approach] 回放未完成 {exc}\n")
    if not report["passed"]:
        parser.exit(1, f"[approach] 未通过 {report.get('error') or report['stop']}。报告 {output}\n")
    print(f"[approach] PASS: 候选 {report['candidate_rank']} 已到达抓取位姿，夹爪张开。"
          f"末端误差 {report['final_position_error_m'] * 1000:.1f} mm / {report['final_rotation_error_deg']:.2f}°。"
          f"报告 {output}，视频 {report['head_video']}", flush=True)


if __name__ == "__main__":
    main()
