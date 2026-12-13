"""Synthetic public observations and grasp candidates for the X5 motion toolkit."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from rgb_agent.motion.actions import Motion
from rgb_agent.motion.kinematics import X5Planner


class ActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = X5Planner()

    def setUp(self):
        self.motion = Motion(self.planner)
        self.state = {
            "left_arm_joint_state": np.zeros(6),
            "right_arm_joint_state": np.array([0.1, 0.2, 0.1, 0, 0, 0]),
            "left_ee_joint_state": [1.0],
            "right_ee_joint_state": [0.25],
            "left_ee_pose": np.zeros(7),  # offsets must come from joint FK
        }
        self.goal = self.planner.fk("left_arm", [0, 2.0, 1.5, -1.0, 0, 0])
        self.before = self.goal.copy()
        self.before[:3, 3] -= 0.06 * self.goal[:3, 0]
        self.candidates = {
            "pregrasp_world": np.stack([np.eye(4), self.before]),
            "grasp_world": np.stack([np.eye(4), self.goal]),
            "source_id": np.array([1, 0]),  # distinct from sorted row id
        }

    def _check(self):
        return self.motion.plan_and_check(self.state, None, None, "left_arm", offset_m=[0, 0, 0.04])[
            "plan_id"
        ]

    def _assert_actions(self, actions, active):
        self.assertTrue(actions)
        fields = {k for k in self.state if k.endswith("_joint_state")}
        for command in actions:
            self.assertEqual(set(command), fields)
            for key, value in command.items():
                self.assertEqual(value.shape, (6,) if "_arm_" in key else (1,))
                self.assertEqual(value.dtype, np.float32)
                self.assertTrue(np.isfinite(value).all())
                if key != active:
                    np.testing.assert_array_equal(value, np.asarray(self.state[key], np.float32))

    def test_single_check_sorted_candidate_and_complete_commands(self):
        cloud = np.empty((0, 3))
        with patch.object(self.planner, "plan", wraps=self.planner.plan) as call:
            checked = self.motion.plan_and_check(
                self.state, cloud, self.candidates, "left_arm", candidate_id=np.int64(1)
            )
            self.assertEqual(call.call_count, 1)
            self.assertIs(call.call_args.kwargs["background"], cloud)
            np.testing.assert_array_equal(call.call_args.args[2], [self.before, self.goal])
        json.dumps(checked, allow_nan=False)
        actions = self.motion.move_arm(self.state, checked["plan_id"])
        self._assert_actions(actions, "left_arm_joint_state")
        self.assertEqual(checked["candidate_id"], 1)
        self.assertEqual(checked["steps"], len(actions))
        self.assertEqual(checked["duration_s"], len(actions) / 25)
        before, approach = checked["segment_steps"]
        self.assertEqual(before + approach, len(actions))
        for index, expected in ((before - 1, self.before), (-1, self.goal)):
            actual = self.planner.fk("left_arm", actions[index]["left_arm_joint_state"])
            np.testing.assert_allclose(actual, expected, atol=1e-4)

    def test_world_offset_uses_fk_and_keeps_orientation(self):
        arm = "right_arm"
        offset = np.array([0.01, 0.0, 0.04])
        expected = self.planner.fk(arm, self.state["right_arm_joint_state"])
        expected[:3, 3] += offset
        checked = self.motion.plan_and_check(self.state, None, None, arm, offset_m=offset)
        self.assertEqual(checked["offset_m"], offset.tolist())
        json.dumps(checked, allow_nan=False)
        actions = self.motion.move_arm(self.state, checked["plan_id"])
        self._assert_actions(actions, "right_arm_joint_state")
        actual = self.planner.fk(arm, actions[-1]["right_arm_joint_state"])
        np.testing.assert_allclose(actual, expected, atol=1e-4)
        actions[0]["left_arm_joint_state"][0] = 1
        self.assertEqual(self.state["left_arm_joint_state"][0], 0)
        self.assertEqual(actions[-1]["left_arm_joint_state"][0], 0)

    def test_ranked_checks_skip_unreachable_rows_and_store_only_the_winner(self):
        previous = self._check()
        with patch.object(self.planner, "_plan", wraps=self.planner._plan) as full_plan:
            checked = self.motion.check_candidates(self.state, None, self.candidates)
            self.assertEqual(full_plan.call_count, 1)
        json.dumps(checked, allow_nan=False)
        self.assertEqual(checked["arm"], "left_arm")
        self.assertEqual(checked["candidate_id"], 1)
        self.assertEqual(checked["num_checked"], 3)
        self.assertEqual(checked["rows_checked"], 2)
        self.assertEqual(checked["failure_counts"], {
            "ik": 2, "scene": 0, "path": 0, "self_collision": 0, "other_arm": 0,
        })
        with self.assertRaises(ValueError):
            self.motion.move_arm(self.state, previous)
        actions = self.motion.move_arm(self.state, checked["plan_id"])
        self._assert_actions(actions, "left_arm_joint_state")
        self.assertEqual(len(actions), checked["steps"])
        actual = self.planner.fk("left_arm", actions[-1]["left_arm_joint_state"])
        np.testing.assert_allclose(actual, self.goal, atol=1e-4)

    def test_auto_tries_other_arm_on_same_row_before_next_candidate(self):
        self.state["right_arm_joint_state"] = np.zeros(6)
        # The positive-X grasp is nearer the right base, but all right-arm
        # endpoint branches collide. Left can reach it without a detour.
        grasp = self.planner.fk("left_arm", [-0.72, 2.46, 2.28, -0.18, 0.5, 0.71])
        before = grasp.copy()
        before[:3, 3] -= 0.06 * grasp[:3, 0]
        self.candidates["pregrasp_world"][0] = before
        self.candidates["grasp_world"][0] = grasp
        checked = self.motion.check_candidates(self.state, None, self.candidates, limit=1)
        self.assertEqual(checked["candidate_id"], 0)
        self.assertEqual(checked["arm"], "left_arm")
        self.assertEqual(checked["num_checked"], 2)
        self.assertEqual(checked["failure_counts"], {
            "ik": 0, "scene": 0, "path": 0, "self_collision": 1, "other_arm": 0,
        })
        with self.assertRaisesRegex(ValueError, "ik=0, scene=0, path=0, self_collision=1, other_arm=0"):
            self.motion.check_candidates(self.state, None, self.candidates, "right_arm", limit=1)
        with self.assertRaises(ValueError):
            self.motion.move_arm(self.state, checked["plan_id"])

    def test_batch_limit_and_failure_reasons(self):
        with self.assertRaisesRegex(ValueError, "ik=2, scene=0, path=0"):
            self.motion.check_candidates(self.state, None, self.candidates, limit=1)
        for limit in (0, -1, 2.2, True):
            with self.assertRaises(ValueError):
                self.motion.check_candidates(self.state, None, self.candidates, limit=limit)
        with self.assertRaises(ValueError):
            self.motion.check_candidates(self.state, None, self.candidates, arm="missing")
        # Both endpoints are clear. The second pose's straight segment
        # sweeps through this offset halfway, so only the path test rejects it.
        obstacle = (self.goal @ [0.03, 0.03, 0.025, 1])[None, :3]
        with self.assertRaisesRegex(ValueError, "ik=1, scene=0, path=1.*blocked path samples: scene"):
            self.motion.check_candidates(self.state, obstacle, self.candidates, "left_arm")

    def test_inter_arm_conflict_is_not_reported_as_background(self):
        self.state["left_arm_joint_state"] = np.array([-np.pi / 2, 1.5, 1, 0, 0, 0])
        self.state["right_arm_joint_state"] = np.array([np.pi / 2, 1.5, 1, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "scene=0, path=0, self_collision=0, other_arm=2.*start collision"):
            self.motion.check_candidates(self.state, None, self.candidates, limit=1)
        self.assertIsNone(self.motion.pending_id)

    def test_endpoint_failure_avoids_full_planning_and_reuses_cloud(self):
        obstacle = (self.goal @ [0.03, 0, 0, 1])[None, :3]
        with patch.object(self.planner, "_plan") as plan:
            with patch.object(self.planner, "_scene", wraps=self.planner._scene) as scene:
                with self.assertRaisesRegex(ValueError, "ik=3, scene=1, path=0"):
                    self.motion.check_candidates(self.state, obstacle, self.candidates)
                self.assertEqual(scene.call_count, 1)
            plan.assert_not_called()

    def test_supersession_one_use_and_reset(self):
        first, second = self._check(), self._check()
        self.assertNotEqual(first, second)
        with self.assertRaises(ValueError):
            self.motion.move_arm(self.state, first)
        self.assertTrue(self.motion.move_arm(self.state, second))
        with self.assertRaises(ValueError):
            self.motion.move_arm(self.state, second)
        plan = self._check()
        self.motion.reset()
        with self.assertRaises(ValueError):
            self.motion.move_arm(self.state, plan)
        self.assertNotEqual(self._check(), plan)

    def test_failed_check_also_supersedes_previous_plan(self):
        previous = self._check()
        cloud = (self.goal @ [0.03, 0, 0, 1])[None, :3]
        with self.assertRaisesRegex(ValueError, "collision"):
            self.motion.plan_and_check(self.state, cloud, self.candidates, "left_arm", candidate_id=1)
        with self.assertRaises(ValueError):
            self.motion.move_arm(self.state, previous)

    def test_any_changed_command_field_makes_plan_stale(self):
        for field in self.state:
            if not field.endswith("_joint_state"):
                continue
            plan = self._check()
            previous = self.state[field][0]
            self.state[field][0] -= 0.01
            with self.assertRaisesRegex(ValueError, "Stale"):
                self.motion.move_arm(self.state, plan)
            self.state[field][0] = previous
            with self.assertRaises(ValueError):
                self.motion.move_arm(self.state, plan)

    def test_gripper_interpolation_and_plan_invalidation(self):
        plan_id = self._check()
        for arm, target in (("left_arm", 0.0), ("right_arm", 1.0), ("right_arm", 0.25)):
            key = arm.split("_")[0] + "_ee_joint_state"
            actions = self.motion.control_gripper(self.state, arm, target)
            self._assert_actions(actions, key)
            values = np.array([self.state[key][0]] + [a[key][0] for a in actions])
            self.assertEqual(values[-1], target)
            self.assertTrue(np.all((0 <= values) & (values <= 1)))
            self.assertLessEqual(np.max(abs(np.diff(values))), 2 / 25 + 1e-6)
            np.testing.assert_allclose(
                values, np.linspace(values[0], target, len(values)), atol=1e-6
            )
        with self.assertRaises(ValueError):
            self.motion.move_arm(self.state, plan_id)

    def test_bad_inputs_rejected_before_planning(self):
        with patch.object(self.planner, "plan") as plan:
            for kwargs in (
                {},
                {"offset_m": [0, 0, 0], "candidate_id": 0},
                {"offset_m": [1, 2]},
                {"offset_m": [np.nan, 0, 0]},
                {"offset_m": [0.5, 0.5, 0]},
                {"candidate_id": -1},
                {"candidate_id": 2},
                {"candidate_id": True},
                {"candidate_id": 1.0},
            ):
                with self.assertRaises(ValueError):
                    self.motion.plan_and_check(
                        self.state, None, self.candidates, "left_arm", **kwargs
                    )
            plan.assert_not_called()
        for opening in (-0.01, 1.01, False, [1], np.nan, "0.6"):
            with self.assertRaises(ValueError):
                self.motion.control_gripper(self.state, "right_arm", opening)
        for bad in (
            {},
            {"right_arm_joint_state": [0] * 5},
            {"left_ee_joint_state": [np.inf]},
            {"right_arm_joint_state": [0] * 5 + [3.15]},
        ):
            with self.assertRaises(ValueError):
                state = dict(self.state, **bad) if bad else {}
                self.motion.control_gripper(state, "left_arm", 0.0)

    def test_no_empty_or_partial_plan_is_cached(self):
        with patch.object(self.planner, "plan", return_value=[np.empty((0, 6))]):
            with self.assertRaises(ValueError):
                self._check()
        with patch.object(self.planner, "plan", return_value=[np.ones((1, 6))]):
            with self.assertRaises(ValueError):
                self.motion.plan_and_check(
                    self.state, None, self.candidates, "left_arm", candidate_id=1
                )
        with patch.object(self.planner, "plan", return_value=[np.full((1, 6), 4.0)]):
            with self.assertRaisesRegex(ValueError, "limits"):
                self._check()


if __name__ == "__main__":
    unittest.main()
