"""Verify two loaded finger contacts after the audited approach in RoboDojo."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from subprocess import CalledProcessError

import numpy as np

from align_table import run_bottle_episode
from check_scene_clearance import under
from replay_open_approach import bottle_positions, head_frame, load_replay, run_approach


def load_inputs(report_path, rgbd_path):
    approach = json.loads(report_path.read_text(encoding="utf-8"))
    clearance = Path(approach["scene_clearance_report"])
    plan, attempt, _ = load_replay(clearance)
    if not approach["passed"] or approach["candidate_rank"] != attempt["rank"] or approach["layout_id"] != plan["layout_id"]:
        raise ValueError("需要同一候选轨迹通过仿真接近测试的报告")
    candidate_file = json.loads(Path(plan["candidate_file"]).read_text(encoding="utf-8"))
    cloud_file = Path(candidate_file["point_cloud"])
    points = np.asarray(json.loads(cloud_file.read_text(encoding="utf-8"))["pc"], dtype=float)
    with np.load(rgbd_path) as capture:
        camera_from_world = capture["world_to_camera_optical"]
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 25 or not np.isfinite(points).all()
            or camera_from_world.shape != (4, 4) or not np.isfinite(camera_from_world).all()):
        raise ValueError("目标点云或 RGB-D 相机位姿无效")
    return clearance, approach, np.linalg.inv(camera_from_world)[:3, 3], points


def match_target(query, origin, cloud, bottle_roots):
    import carb

    votes = dict.fromkeys(bottle_roots, 0)
    for point in cloud[np.linspace(0, len(cloud) - 1, 25, dtype=int)]:
        direction = point - origin
        distance = float(np.linalg.norm(direction))
        if distance <= 0:
            continue
        hit = query.raycast_closest(carb.Float3(*origin), carb.Float3(*(direction / distance)), distance + 0.020)
        if not hit.get("hit") or abs(float(hit["distance"]) - distance) > 0.020:
            continue
        for label, root in bottle_roots.items():
            if under(hit["collision"], root) or under(hit["rigidBody"], root):
                votes[label] += 1
                break
    target = max(votes, key=votes.get)
    if votes[target] < 15:
        raise ValueError(f"无法用保存的点云确认目标瓶: {votes}")
    return target, votes


def contact_loads(simulation, dt):
    from pxr import PhysicsSchemaTools

    headers, points = simulation.get_contact_report()[:2]
    for event in headers:
        count = int(event.num_contact_data)
        if count <= 0:
            continue
        actors = (str(PhysicsSchemaTools.intToSdfPath(event.actor0)), str(PhysicsSchemaTools.intToSdfPath(event.actor1)))
        colliders = (str(PhysicsSchemaTools.intToSdfPath(event.collider0)),
                     str(PhysicsSchemaTools.intToSdfPath(event.collider1)))
        offset = int(event.contact_data_offset)
        force = 0.0
        for point in points[offset:offset + count]:
            normal = np.asarray(point.normal, dtype=float)
            impulse = np.asarray(point.impulse, dtype=float)
            if not np.isfinite(normal).all() or not np.isfinite(impulse).all():
                raise ValueError("PhysX 返回无效的接触数据")
            force += abs(float(impulse @ normal)) / dt
        yield actors, colliders, force


def finger_loads(pairs, finger_paths, target_root):
    normal_forces = dict.fromkeys(finger_paths, 0.0)
    unexpected = []
    for actors, colliders, force in pairs:
        for side in (0, 1):
            link = next((name for name, root in finger_paths.items()
                         if under(actors[side], root) or under(colliders[side], root)), None)
            if link is None:
                continue
            if under(actors[1 - side], target_root) or under(colliders[1 - side], target_root):
                normal_forces[link] += force
            elif force >= 0.20:
                unexpected.append({"finger": link, "actor": actors[1 - side], "collider": colliders[1 - side],
                                   "normal_force_n": force})
    return normal_forces, unexpected


def pair_forces(simulation, finger_paths, target_root, dt):
    return finger_loads(contact_loads(simulation, dt), finger_paths, target_root)


def close_in_place(task_env, simulation, finger_paths, label, target_root, video_path):
    from utils.save_file import VideoStreamWriter
    from utils.transformer import pose_to_matrix

    manager = task_env.robot_manager
    right = manager.get_robot_by_arm_name("right_arm")
    left = manager.get_robot_by_arm_name("left_arm")
    controls = {}
    for arm in (left, right):
        q = manager.get_joint(arm, env_idx_list=[0])[0]
        controls[manager.process_name(arm.arm_name)] = {"position": q, "velocity": np.zeros_like(q)}
        controls[manager.process_name(arm.gripper_name)] = {"position": [arm.gripper_scale[1]] * 2, "velocity": [0., 0.]}
    right_gripper = manager.process_name(right.gripper_name)
    wrist = pose_to_matrix(manager.get_link_pose(right, right.ee_link_name, env_idx_list=[0])[0])
    reference = bottle_positions(task_env)
    target_index = int(label.removeprefix("bottle"))
    minimum_q = 0.014
    command = right.gripper_scale[1]
    dt = task_env.sim.physics_dt
    hold_steps = 10
    consecutive = 0
    peak = dict.fromkeys(finger_paths, 0.0)
    history = []
    stop = None

    rgb = head_frame(task_env)
    video = VideoStreamWriter(str(video_path), *rgb.shape, fps=1 / (10 * dt))
    try:
        video.append(rgb)
        for tick in range(1, 281):
            # Keep the current gap as soon as both fingers register a load.
            # The first tick is an open-jaw baseline at the replay endpoint.
            if tick % 4 == 2 and consecutive == 0:
                command = max(minimum_q, command - 0.0005)
            controls[right_gripper]["position"] = [command] * 2
            manager.control_manager.push([0], [[controls]])
            task_env.step(env_idx_list=[0], decimation=1)
            forces, unexpected = pair_forces(simulation, finger_paths, target_root, dt)
            actual_q = manager.get_end_effector_real_val(right, env_idx_list=[0])[0]
            wrist_now = pose_to_matrix(manager.get_link_pose(right, right.ee_link_name, env_idx_list=[0])[0])
            displacement = np.linalg.norm(bottle_positions(task_env) - reference, axis=1)
            if not np.isfinite(actual_q).all() or not np.isfinite(wrist_now).all():
                raise ValueError("仿真返回无效的夹指或末端状态")
            history.append({"tick": tick, "command_m": command, "finger_joint_positions_m": actual_q.tolist(),
                            "target_normal_force_n": forces, "bottle_translation_m": displacement.tolist()})
            for link in forces:
                peak[link] = max(peak[link], forces[link])
            if tick == 1 and max(forces.values()) >= 0.20:
                stop = {"reason": "target_contact_before_closing"}
            elif unexpected:
                stop = {"reason": "finger_contact_with_other_collider", "contacts": unexpected}
            elif max(forces.values()) > 12.0:
                stop = {"reason": "finger_force_limit"}
            elif displacement[target_index] > 0.012 or np.max(np.delete(displacement, target_index)) > 0.003:
                stop = {"reason": "bottle_displacement_limit"}
            elif np.linalg.norm(wrist_now[:3, 3] - wrist[:3, 3]) > 0.002:
                stop = {"reason": "wrist_displacement_limit"}
            consecutive = consecutive + 1 if min(forces.values()) >= 0.20 else 0
            if tick % 10 == 0 or stop or consecutive == hold_steps:
                video.append(head_frame(task_env))
            if stop or consecutive == hold_steps:
                break
    finally:
        video.close(announce=False)

    if stop is None and consecutive < hold_steps:
        stop = {"reason": "no_sustained_bilateral_load_within_closure_limit"}
    return {"passed": stop is None, "stop": stop, "target_label": label, "target_prim_path": target_root,
            "finger_prim_paths": finger_paths, "physics_dt_s": dt, "physics_steps": len(history),
            "consecutive_bilateral_steps": consecutive, "min_loaded_force_n": 0.20,
            "peak_target_normal_force_n": peak, "head_video": str(video_path), "samples": history}


@contextmanager
def reproduce_close(task_env, approach_path, rgbd_path, run_dir):
    from omni.physx import get_physx_scene_query_interface, get_physx_simulation_interface
    from env.scene_manager.contact_monitor import acquire_contact_processing, release_contact_processing
    from env.scene_manager.objects.physics_utils import enable_contact_report

    clearance, approach, origin, cloud = load_inputs(approach_path, rgbd_path)
    lookup = json.loads(clearance.read_text(encoding="utf-8"))["query_control_paths"]
    if int(task_env.current_env_seed_map[0]) != approach["layout_id"]:
        raise ValueError("当前仿真布局与接近报告不一致")
    roots = {f"bottle{i}": lookup[f"bottle{i}"] for i in range(4)}
    target, votes = match_target(get_physx_scene_query_interface(), origin, cloud, roots)
    manager = task_env.robot_manager
    right = manager.get_robot_by_arm_name("right_arm")
    root = f"{task_env.sim.scene.env_prim_paths[0]}/robot{manager.robot_list.index(right)}"
    fingers = {link: f"{root}/{link}" for link in right.gripper_finger_links}
    if not acquire_contact_processing():
        raise ValueError("无法启用 PhysX 接触报告")
    try:
        for path in (*fingers.values(), roots[target]):
            enable_contact_report(task_env.sim.scene.stage.GetPrimAtPath(path), threshold=0.0, include_colliders=False)
        print(f"[close] 目标 {target}，有效射线 {votes[target]}/25", flush=True)
        replay = run_approach(task_env, clearance, run_dir / "cam_head_approach.mp4")
        if not replay["passed"]:
            raise ValueError(f"闭爪前的接近回放未通过: {replay['stop']}")
        report = close_in_place(task_env, get_physx_simulation_interface(), fingers, target, roots[target],
                                run_dir / "cam_head_close.mp4")
        report.update(candidate_rank=approach["candidate_rank"], target_votes=votes, approach_report=str(approach_path))
        yield report, lookup
    finally:
        release_contact_processing()


def eval_one_episode(TASK_ENV, model_client):
    output = Path(os.environ["ROBODOJO_P0_REPORT"])
    approach_path = Path(os.environ["ROBODOJO_CLOSE_APPROACH"])
    rgbd_path = Path(os.environ["ROBODOJO_CLOSE_RGBD"])
    try:
        with reproduce_close(TASK_ENV, approach_path, rgbd_path, output.parent) as (report, _):
            pass
    except (OSError, KeyError, RuntimeError, ValueError) as exc:
        report = {"passed": False, "error": str(exc), "approach_report": str(approach_path)}
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[close] 闭爪报告 {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approach-report", type=Path, required=True)
    parser.add_argument("--rgbd", type=Path, required=True)
    args = parser.parse_args()
    approach = args.approach_report.resolve()
    rgbd = args.rgbd.resolve()
    try:
        load_inputs(approach, rgbd)
        output = run_bottle_episode(
            __file__, run_prefix="robodojo_close_", report_name="gripper_close.json", enable_scene_queries=True,
            variables={"ROBODOJO_CLOSE_APPROACH": str(approach), "ROBODOJO_CLOSE_RGBD": str(rgbd)},
        )
        report = json.loads(output.read_text(encoding="utf-8"))
    except (OSError, KeyError, ValueError, RuntimeError, CalledProcessError) as exc:
        parser.exit(1, f"[close] 验收未完成 {exc}\n")
    if not report["passed"]:
        parser.exit(1, f"[close] 未通过 {report.get('error') or report['stop']}。报告 {output}\n")
    forces = report["samples"][-1]["target_normal_force_n"]
    load = ", ".join(f"{link} {force:.2f} N" for link, force in forces.items())
    print(f"[close] PASS: 已持续双侧接触 {report['target_label']}，{load}。"
          f"报告 {output}，视频 {report['head_video']}", flush=True)


if __name__ == "__main__":
    main()
