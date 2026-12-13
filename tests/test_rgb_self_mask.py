"""Synthetic RGB grid and occluder tests for public dual-X5 visual geometry."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from rgb_agent.motion.kinematics import X5Planner
from rgb_agent.motion.self_mask import robot_masks
from rgb_agent.perception.calibration import cameras_from_obs


class SelfMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = X5Planner()
        cls.shape = (120, 160)

    def setUp(self):
        self.state = {}
        for side in ("left", "right"):
            arm = side + "_arm"
            q = np.zeros(6)
            pose = self.planner.fk(arm, q)
            quat = Rotation.from_matrix(pose[:3, :3]).as_quat()
            self.state[arm + "_joint_state"] = q
            self.state[side + "_ee_joint_state"] = [1.0]
            self.state[side + "_ee_pose"] = np.r_[pose[:3, 3], np.roll(quat, 1)]
        vision = {
            "cam_" + name: {"color": np.zeros((*self.shape, 3), np.uint8)}
            for name in ("head", "left_wrist", "right_wrist")
        }
        self.views = cameras_from_obs({"vision": vision, "state": self.state})
        self.depths = {name: np.full(self.shape, 2.0, np.float32) for name in self.views}

    def test_home_masks_show_two_arms_and_open_fingers_without_filling_gap(self):
        masks = robot_masks(self.planner, self.state, self.views, self.depths)
        self.assertEqual(masks.keys(), self.views.keys())
        for name, mask in masks.items():
            self.assertEqual(mask.shape, self.shape)
            self.assertEqual(mask.dtype, np.bool_)
            self.assertTrue(mask[:, :80].any() and mask[:, 80:].any(), name)
            self.assertFalse(mask[90, 80], name)
            self.assertFalse(mask[:30, :].any(), name)
        self.assertLess(np.mean(masks["left_wrist"] ^ masks["right_wrist"]), 0.001)

    def test_gripper_command_changes_only_projected_parts(self):
        opened = robot_masks(self.planner, self.state, self.views, self.depths)
        self.state["left_ee_joint_state"] = [0.0]
        closed = robot_masks(self.planner, self.state, self.views, self.depths)
        self.assertGreater(np.mean(opened["left_wrist"] ^ closed["left_wrist"]), 0.10)
        self.assertTrue((opened["head"] ^ closed["head"]).any())
        np.testing.assert_array_equal(opened["right_wrist"], closed["right_wrist"])

    def test_closer_surfaces_survive_and_depth_inputs_do_not_change(self):
        reference = robot_masks(self.planner, self.state, self.views, self.depths)
        stack = np.stack(list(self.depths.values()))
        stack[:, :, :80] = 0.01  # nearer than the fingers in either wrist camera
        stack[:, :, 120:] = np.nan
        original = stack.copy()
        result = robot_masks(self.planner, self.state, self.views, stack)
        for name, mask in result.items():
            self.assertFalse(mask[:, :80].any(), name)
            np.testing.assert_array_equal(mask[:, 80:], reference[name][:, 80:])
        np.testing.assert_array_equal(stack, original)

    def test_oblique_pixel_uses_optical_z_not_euclidean_distance(self):
        # The ray through (80,60) is (1,0,1). It hits the 30 mm radius left
        # base about 0.279 m ahead in optical Z, approximately 0.394 m away.
        optical = np.eye(4)
        optical[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        optical[:3, 3] = -optical[:3, :3] @ [-0.60, -0.75, 0.799]
        head = dict(
            self.views["head"],
            world_to_optical=optical,
            K=np.array([[40.0, 0, 40], [0, 40, 60], [0, 0, 1]]),
        )
        for z, expected in [(0.285, True), (0.271, True), (0.22, False)]:
            mask = robot_masks(
                self.planner, self.state, {"head": head}, {"head": np.full(self.shape, z)}
            )["head"]
            self.assertEqual(mask[60, 80], expected)

    def test_updated_joints_and_camera_calibration_are_not_cached(self):
        head = self.views["head"]
        views = {"head": head}
        original = robot_masks(self.planner, self.state, views, self.depths)["head"]
        self.state["left_arm_joint_state"] = [0, 1.5, 1, 0, 0, 0]
        moved = robot_masks(self.planner, self.state, views, self.depths)["head"]
        self.assertGreater(np.count_nonzero(original ^ moved), 100)
        head["K"][0, 2] += 5
        shifted = robot_masks(self.planner, self.state, views, self.depths)["head"]
        np.testing.assert_array_equal(shifted[:, 5:], moved[:, :-5])
        camera = np.eye(4)
        camera[2, 3] = -2.0  # robot is entirely behind the optical plane
        head["world_to_optical"] = camera
        self.assertFalse(robot_masks(self.planner, self.state, views, self.depths)["head"].any())

    def test_missing_or_misaligned_inputs_fail(self):
        with self.assertRaises(ValueError):
            robot_masks(self.planner, self.state, self.views, {})
        with self.assertRaises(ValueError):
            robot_masks(self.planner, self.state, self.views, np.zeros((2, *self.shape)))
        with self.assertRaises(ValueError):
            robot_masks(self.planner, self.state, self.views, {"head": np.ones((50, 50))})
        self.state["left_ee_joint_state"] = [np.nan]
        with self.assertRaises(ValueError):
            robot_masks(self.planner, self.state, self.views, self.depths)


if __name__ == "__main__":
    unittest.main()
