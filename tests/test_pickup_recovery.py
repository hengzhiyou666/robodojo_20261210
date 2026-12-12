"""Check policy feedback, lift correction limits and batch identity without a simulator."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

import run_general_pickup as pickup
from agent.tool_loop import run_tool_loop
from tools.motion.check_motion import _untried_grasps, check_motion
from tools.motion.move_arm import _extra_rise, move_arm
from tools.motion.state import MotionPlan
from tools.perception.observe import observe
from tools.registry import pickup_registry


class RecoveryTest(unittest.TestCase):
    def test_noncontiguous_batch_report_uses_layout_not_queue_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            plan.write_text(json.dumps({"rounds": [{"layout": 5, "queue_index": 0},
                                                    {"layout": 28, "queue_index": 1}]}))
            with patch.dict(os.environ, ROBODOJO_P0_REPORT=str(plan), ROBODOJO_PICKUP_BATCH_SIZE="2"), \
                    patch.object(pickup, "run_episode"), patch.object(pickup, "log"):
                pickup.eval_one_episode(NS(current_env_seed_map=[1]), None)
                with self.assertRaises(ValueError):
                    pickup.eval_one_episode(NS(current_env_seed_map=[2]), None)
            report = json.loads((Path(tmp) / "round_02/pickup.json").read_text())
            self.assertEqual((report["queue_index"], report["layout"]), (1, 28))
            self.assertEqual(len(json.loads(plan.read_text())["rounds"]), 2)

    def test_repeated_frames_do_not_run_the_camera_or_loop_forever(self):
        frame = {"capture": {"observation_id": "obs_1", "camera": "head"},
                 "id": "obs_1", "physics_steps": 1, "preview": "image", "model_image": "image", "camera": "head"}
        with tempfile.TemporaryDirectory() as tmp:
            ctx = NS(run_dir=Path(tmp), playback=NS(steps=1), task_env=Mock(), observation=frame,
                     instruction="pick up", passed=False, log=Mock(), model=Mock())
            self.assertTrue(observe(ctx, "head")["cached"])
            ctx.model.choose.return_value = '{"tool":"observe","arguments":{"camera":"head"}}'
            with self.assertRaisesRegex(RuntimeError, "连续 5 次"):
                run_tool_loop(ctx, pickup_registry())
            self.assertEqual(ctx.model.choose.call_count, 5)
            ctx.task_env.get_obs.assert_not_called()
            trace = (ctx.run_dir / "tool_trace.jsonl").read_text().splitlines()
            self.assertEqual(json.loads(trace[-1])["result"]["repeated_reads"], 5)

    def test_only_untried_pairs_from_current_object_step_and_ik_page(self):
        def record(priority, arms, obj="obj_1", step=7):
            return dict(physics_steps=step, object_id=obj, preference=priority, ik_arms=arms)

        ctx = NS(motion_attempts=[{"phase": "grasp", "rank": 3, "arm": "left_arm", "physics_steps": 7}],
                 candidates={1: record(2, ["right_arm"]), 2: record(3, []),
                             3: record(1, ["left_arm", "right_arm"]), 4: record(4, ["left_arm"], step=2),
                             5: record(5, ["left_arm"], obj="obj_3")})
        self.assertEqual(_untried_grasps(ctx, "obj_1", 7), [(3, "right_arm"), (1, "right_arm")])

    def test_no_extra_lift_for_dropped_unstable_successful_or_retried_grasp(self):
        for heights, count in [([0., 0.], 1), ([.085, .096], 1), ([.098, .088], 1),
                               ([.105, .104], 1), ([.096, .096], 2)]:
            self.assertIsNone(_extra_rise(heights, .1, .115, count))

    def test_model_must_request_a_new_plan_and_checked_move_for_short_correction(self):
        arm = NS(arm_name="right_arm", gripper_finger_links=["link7", "link8"],
                 base_link="base", ee_link_name="link6")
        robot = NS(robot_list=[arm], get_robot_by_arm_name=lambda name: arm,
                   get_joint=lambda *a, **k: [np.zeros(6)],
                   get_link_pose=lambda *a, **k: [np.zeros(7)])
        env = NS(scene_manager=NS(layout_manager=None), robot_manager=robot,
                 sim=NS(scene=NS(env_prim_paths=["/env"])), is_episode_end=lambda: True, success=[False])
        pose = np.eye(4)
        trajectory = np.zeros((3, 6))
        grasp = MotionPlan(arm.arm_name, "obj_1", 7, {}, 0, pose)
        playback = NS(steps=0, aperture=lambda _: 0.)
        def advance(*args):
            playback.steps += 1
        playback.move, playback.hold = Mock(side_effect=advance), Mock(side_effect=advance)
        ctx = NS(task_env=env, playback=playback, grasp_arm=arm.arm_name, grasp_object_id="obj_1",
                 last_grasp=grasp, motion_attempts=[], plans={}, required_lift_m=.1, lift_height_m=.115,
                 roots={"target": "/item"}, report={"target_start_world_m": [0, 0, 0]}, passed=False,
                 measurements={"obj_1": {"target_label": "target", "vertices": np.ones((4, 3)),
                                         "initial_target_pose": pose}}, log=Mock())
        def at(z):
            matrix = pose.copy()
            matrix[2, 3] = z
            return matrix
        near, done = at(.096809), at(.115)
        with patch("tools.motion.check_motion.bottle_pose", side_effect=[pose, near, done]), \
                patch("tools.motion.move_arm.bottle_pose", side_effect=[pose] + [near]*50 + [near] + [done]*50), \
                patch("tools.motion.check_motion.plan_lift", return_value=(trajectory, trajectory)) as planner:
            first = check_motion(ctx, "lift", arm.arm_name)
            playback.move.assert_not_called()
            result = move_arm(ctx, first["plan_id"], "lift")
            self.assertFalse(result["passed"])
            self.assertAlmostEqual(result["extra_rise_m"], .018191)
            self.assertEqual(planner.call_count, 1)
            with self.assertRaises(ValueError):
                move_arm(ctx, first["plan_id"], "lift")
            second = check_motion(ctx, "lift", arm.arm_name)
            self.assertAlmostEqual(planner.call_args.kwargs["lift_m"], .018191)
            self.assertEqual(playback.move.call_count, 1)
            env.success[0] = True
            result = move_arm(ctx, second["plan_id"], "lift")
            self.assertTrue(result["passed"])
            self.assertEqual(len(ctx.report["lift_history"]), 2)
            with self.assertRaisesRegex(ValueError, "不适合继续"):
                check_motion(ctx, "lift", arm.arm_name)
            self.assertEqual(planner.call_count, 2)
