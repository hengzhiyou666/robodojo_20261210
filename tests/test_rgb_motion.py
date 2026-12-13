"""Synthetic X5 kinematics and planning checks. No simulator or task inputs."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from rgb_agent.motion.kinematics import X5Planner


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = X5Planner()

    def setUp(self):
        self.state = {"left_arm_joint_state": np.zeros(6), "right_arm_joint_state": np.zeros(6)}
        self.arm = "left_arm"
        self.q = np.array([0, 2.0, 1.5, -1.0, 0, 0])
        self.goal = self.planner.fk(self.arm, self.q)

    def test_home_pose_matches_public_base_and_urdf_offsets(self):
        for arm, x in [("left_arm", -0.30), ("right_arm", 0.30)]:
            pose = self.planner.fk(arm, np.zeros(6))
            np.testing.assert_allclose(
                pose,
                [
                    [0, -1, 0, x + 0.0005],
                    [1, 0, 0, -0.3523],
                    [0, 0, 1, 0.9215],
                    [0, 0, 0, 1],
                ],
                atol=1e-6,
            )
        np.testing.assert_allclose(self.planner.lower, [-10] * 5 + [-3.14])
        np.testing.assert_allclose(self.planner.upper, [10] * 5 + [3.14])

    def test_reachable_both_arms_25hz_and_straight_segment(self):
        for arm in ("left_arm", "right_arm"):
            goal = self.planner.fk(arm, self.q)
            before = goal.copy()
            before[:3, 3] -= 0.06 * goal[:3, 0]
            transit, line = self.planner.plan(self.state, arm, [before, goal])
            q = np.vstack([self.state[arm + "_joint_state"], transit, line])
            self.assertEqual(q.shape[1], 6)
            self.assertTrue(np.all((q >= self.planner.lower) & (q <= self.planner.upper)))
            self.assertFalse(np.array_equal(q[0], q[1]))
            speed = np.diff(q, axis=0) * 25
            acceleration = np.diff(np.vstack([np.zeros(6), speed, np.zeros(6)]), axis=0) * 25
            self.assertLessEqual(np.max(np.abs(speed)), 2.0001)
            self.assertLessEqual(np.max(np.abs(acceleration)), 10.001)
            np.testing.assert_allclose(self.planner.fk(arm, transit[-1]), before, atol=1e-4)
            np.testing.assert_allclose(self.planner.fk(arm, line[-1]), goal, atol=1e-4)
            poses = np.stack([self.planner.fk(arm, qi) for qi in line])
            local = (poses[:, :3, 3] - before[:3, 3]) @ before[:3, :3]
            self.assertTrue((np.diff(local[:, 0]) > 0).all())
            np.testing.assert_allclose(local[:, 1:], 0, atol=0.001)
            np.testing.assert_allclose(poses[:, :3, :3] - goal[:3, :3], 0, atol=0.003)

    def test_singular_wrist_and_nonzero_observed_positions(self):
        self.state["right_arm_joint_state"] = np.array([0.03, 1.5, 1.0, 0, 0, 0])
        for pitch in [np.pi / 2, -np.pi / 2]:
            goal = self.planner.fk("right_arm", [0.23, 1.6, 1.44, -0.06, pitch, 0.23])
            (path,) = self.planner.plan(self.state, "right_arm", [goal])
            self.assertLess(np.max(abs(path[0] - self.state["right_arm_joint_state"])), 0.08)
            np.testing.assert_allclose(self.planner.fk("right_arm", path[-1]), goal, atol=1e-4)

    def test_hold_and_empty_goal_list(self):
        pose = self.planner.fk(self.arm, np.zeros(6))
        (hold,) = self.planner.plan(self.state, self.arm, [pose])
        np.testing.assert_array_equal(hold, np.zeros((1, 6)))
        self.assertEqual(self.planner.plan(self.state, self.arm, []), [])

    def test_local_translation_from_observed_pose(self):
        self.state["left_arm_joint_state"] = self.q
        goal = self.goal.copy()
        goal[2, 3] += 0.10
        (path,) = self.planner.plan(self.state, self.arm, [goal])
        poses = np.stack([self.planner.fk(self.arm, qi) for qi in path])
        np.testing.assert_allclose(poses[:, :2, 3] - goal[:2, 3], 0, atol=0.001)
        self.assertTrue((np.diff(poses[:, 2, 3]) > 0).all())
        np.testing.assert_allclose(poses[-1], goal, atol=1e-4)

    def test_screening_preserves_alternative_ik_branches(self):
        # The nearest branch hits this arm itself. A later branch can reach
        # both endpoints and complete the entire straight segment.
        q = [1.1, 2.0, 1.4, -1.9, 0.6, 2.2]
        goal = self.planner.fk(self.arm, q)
        pre = goal.copy()
        pre[:3, 3] -= 0.06 * goal[:3, 0]
        choices = self.planner._ik(self.arm, pre, np.zeros(6))
        clear = self.planner._checker(self.arm, self.planner._read_state(self.state), None)
        valid = clear(choices)
        self.assertFalse(valid[0])
        self.assertTrue(valid[1:].any())
        row, arm, paths, failures = self.planner.plan_candidates(
            self.state, [(pre, goal)], self.arm
        )
        self.assertEqual((row, arm, sum(failures.values())), (0, self.arm, 0))
        np.testing.assert_allclose(self.planner.fk(arm, paths[0][-1]), pre, atol=1e-4)
        np.testing.assert_allclose(self.planner.fk(arm, paths[1][-1]), goal, atol=1e-4)

    def test_both_wrist_stops_keep_nearby_solution(self):
        for angle in (-3.14, 3.14):
            q = self.q.copy()
            q[-1] = angle
            self.state["left_arm_joint_state"] = q * [1, 1, 1, 1, 1, 0.97]
            goal = self.planner.fk(self.arm, q)
            (path,) = self.planner.plan(self.state, self.arm, [goal])
            np.testing.assert_allclose(path[-1], q, atol=1e-4)
            self.assertTrue(np.all(abs(path[:, -1]) <= 3.14))

    def test_intermediate_obstacle_forces_a_detour(self):
        # Deliberately put an observed point in the palm halfway along the
        # unobstructed joint-space path, away from both endpoint poses.
        mid = self.planner.fk(self.arm, self.q / 2)
        offset = np.array([0.03, 0.0, 0.0, 1.0])
        obstacle = (mid @ offset)[:3]
        (direct,) = self.planner.plan(self.state, self.arm, [self.goal])
        (detour,) = self.planner.plan(self.state, self.arm, [self.goal], obstacle[None])

        def closest(path):
            palms = [(self.planner.fk(self.arm, q) @ offset)[:3] for q in path]
            return np.linalg.norm(palms - obstacle, axis=1).min()

        self.assertLess(closest(direct), 0.015)
        self.assertGreater(closest(detour), 0.035)
        np.testing.assert_allclose(self.planner.fk(self.arm, detour[-1]), self.goal, atol=1e-4)

    def test_scene_blocked_palm_and_finger(self):
        for local in [[0.03, 0, 0, 1], [0.149, 0.047, 0, 1]]:
            obstacle = (self.goal @ local)[:3]
            with self.assertRaisesRegex(ValueError, "collision .*scene"):
                self.planner.plan(self.state, self.arm, [self.goal], obstacle[None])

    def test_collision_screen_matches_exhaustive_distances(self):
        # Synthetic configurations only. Do not sample benchmark scenes.
        p = self.planner
        rng = np.random.default_rng(8507)
        robot = p._read_state(self.state)
        points = rng.uniform([-.6, -.6, .75], [.6, .6, 1.3], size=(130, 3))
        counts = set()
        for arm, other in [("left_arm", "right_arm"), ("right_arm", "left_arm")]:
            q_other, local_other = robot[other]
            fixed = p._centers(other, q_other[None], local_other)[0]
            check = p._checker(arm, robot, cKDTree(points))
            for _ in range(20):
                q = rng.uniform(-2.5, 2.5, size=(32, 6))
                q[0, 5] = 3.15  # outside the last joint's limits
                centers = p._centers(arm, q, robot[arm][1])
                d = centers[:, p._i] - centers[:, p._j]
                own = (np.einsum("bni,bni->bn", d, d) > p._self_dist2).all(axis=1)
                inter = cdist(centers.reshape(-1, 3), fixed, "sqeuclidean")
                outside_other = (inter.reshape(len(q), len(fixed), -1) > p._inter_dist2).all(axis=(1, 2))
                dist = cdist(centers.reshape(-1, 3), points).min(axis=1)
                outside_scene = (dist.reshape(len(q), -1) > p._radius + .003).all(axis=1)
                limits = ((q >= p.lower) & (q <= p.upper)).all(axis=1)
                expected = np.select([~limits, ~own, ~outside_other, ~outside_scene], [1, 2, 3, 4], 0)
                np.testing.assert_array_equal(check._codes(q), expected)
                counts.update(expected)
        self.assertEqual(counts, {0, 1, 2, 3, 4})

    def test_current_robot_cloud_mask_for_both_arms(self):
        points = []
        for arm in ("left_arm", "right_arm"):
            pose = self.planner.fk(arm, np.zeros(6))
            points.append((pose @ [0.03, 0, 0, 1])[:3])
        points.extend([[0, 0.12, 0.8], [0, np.nan, 0]])
        visible = self.planner.without_robot(self.state, points)
        np.testing.assert_array_equal(visible, [[0, 0.12, 0.8]])

    def test_self_and_other_arm_collisions_are_rejected(self):
        self.state["left_arm_joint_state"] = [0, 0, -0.2, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, "collision .*self_collision"):
            self.planner.plan(self.state, self.arm, [self.goal])
        self.state["left_arm_joint_state"] = [-np.pi / 2, 1.5, 1, 0, 0, 0]
        pose = self.planner.fk(self.arm, self.state["left_arm_joint_state"])
        self.planner.plan(self.state, self.arm, [pose])
        self.state["right_arm_joint_state"] = [np.pi / 2, 1.5, 1, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, "collision .*other_arm"):
            self.planner.plan(self.state, self.arm, [pose])

    def test_invalid_or_unreachable_input_raises(self):
        far = np.eye(4)
        far[1, 3] = 2
        for bad in [
            np.eye(3),
            np.diag([-1, 1, 1, 1]),
            np.ones((4, 4)),
            np.full((4, 4), np.nan),
            far,
        ]:
            with self.assertRaises(ValueError):
                self.planner.plan(self.state, self.arm, [self.goal, bad])
        with self.assertRaises(ValueError):
            self.planner.plan(self.state, "invalid", [self.goal])
        with self.assertRaises(ValueError):
            self.planner.plan(self.state, self.arm, [self.goal], np.zeros((5, 2)))
        with self.assertRaises(ValueError):
            self.planner.plan({}, self.arm, [self.goal])
        self.state["left_arm_joint_state"][-1] = 3.15
        with self.assertRaisesRegex(ValueError, "limits"):
            self.planner.plan(self.state, self.arm, [self.goal])


if __name__ == "__main__":
    unittest.main()
