"""Screen grasp endpoints with the same collision-aware IK used by check_motion."""

from copy import deepcopy

import numpy as np

from align_table import align_table
from check_motion import fixed_table_mount_spheres, start_table_contacts, temporarily_mask_mount_spheres


def _goal_for_arm(planner, base_pose, world_pose):
    from utils.transformer import calculate_target_pose

    # Match RoboDojo CuroboPlanner.plan_path, including its configured frame bias.
    # The input pose already describes link6, with the gripper offset applied.
    origin = np.asarray(planner.robot_origin_pose, dtype=np.float32)
    target = calculate_target_pose(base_pose, planner.robot_origin_pose, world_pose)
    position, quaternion = planner._trans_from_world_to_base(origin, np.asarray(target, dtype=np.float32))
    return planner._build_goal_pose(position + planner.frame_bias, quaternion)


def endpoint_ik_mask(task_env, arm_name, candidates):
    """Verify IK for both endpoints of each candidate on this arm, without moving it."""
    accepted = np.zeros(len(candidates), dtype=bool)
    if not len(candidates):
        return accepted

    from curobo.types import JointState

    manager = task_env.robot_manager
    arm = manager.get_robot_by_arm_name(arm_name)
    planner = manager.planner[arm.robot_name]
    motion = planner.motion_planner
    solver = motion.ik_solver
    previous_world = deepcopy(motion.scene_collision_checker.scene_model)
    try:
        alignment = align_table(task_env, arm_name)
        base_pose = alignment["arm_base_pose_world"]
        joints = manager.get_joint(arm, env_idx_list=[0])[0]
        contacts = start_table_contacts(planner, joints, alignment, arm.base_link)
        mounts = fixed_table_mount_spheres(manager, arm, planner, alignment, contacts)
        if contacts and not mounts:
            return accepted

        start = planner._build_joint_state(joints)
        with temporarily_mask_mount_spheres(motion, mounts):
            for index, candidate in enumerate(candidates):
                pregrasp = solver.solve_pose(
                    _goal_for_arm(planner, base_pose, candidate["pregrasp_pose"]),
                    current_state=start, return_seeds=1,
                )
                if not planner._is_success(pregrasp.success):
                    continue
                # solution uses the IK solver's active joint order, unlike js_solution
                # which may also contain locked joints. Copy before reusing CUDA buffers.
                at_pregrasp = JointState.from_position(
                    pregrasp.solution[:, 0, :].clone(), joint_names=solver.joint_names,
                )
                grasp = solver.solve_pose(
                    _goal_for_arm(planner, base_pose, candidate["grasp_pose"]),
                    current_state=at_pregrasp, return_seeds=1,
                )
                accepted[index] = planner._is_success(grasp.success)
    finally:
        # Both X5 arms share this planner, but the table is in each arm's base frame.
        motion.update_world(previous_world)
    return accepted
