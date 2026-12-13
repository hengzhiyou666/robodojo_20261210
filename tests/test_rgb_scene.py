"""Synthetic geometry for testing RGB background collision scoring on CPU."""

import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from rgb_agent.grasp.scene import GripperSweep, rank_grasps, score_sweeps


def _fingers(angle=0.0):
    fingers = []
    for x in (-0.025, 0.025):
        part = trimesh.creation.box(extents=[0.010, 0.010, 0.020])
        part.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 0, 1]))
        part.apply_translation([x, 0, 0.05])
        fingers.append(part)
    return trimesh.util.concatenate(fingers)


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.mesh = _fingers()
        self.pose = np.eye(4)[None]

    def test_fingers_and_open_gap_at_zero_approach(self):
        points = [[-0.025, 0, 0.05], [0, 0, 0.05], [0.025, 0, 0.05]]
        result = score_sweeps(self.pose, points, self.mesh, approach_m=0)
        np.testing.assert_array_equal(result["occupied_voxels"], [2])
        np.testing.assert_allclose(result["risk"], [2 / 6])
        gap = score_sweeps(self.pose, [[0, 0, 0.02]], self.mesh)
        np.testing.assert_array_equal(gap["occupied_voxels"], [0])

    def test_entire_approach_includes_both_endpoints_and_middle(self):
        # Finger Z intervals are [-.02, 0] at start and [.04, .06] at finish.
        points = [[0.025, 0, z] for z in (-0.02, 0.02, 0.06, 0.08)]
        swept = score_sweeps(self.pose, points, self.mesh)
        final = score_sweeps(self.pose, points, self.mesh, approach_m=0)
        np.testing.assert_array_equal(swept["occupied_voxels"], [3])
        np.testing.assert_array_equal(final["occupied_voxels"], [1])

    def test_obstacle_on_rotated_approach_only(self):
        poses = np.repeat(self.pose, 2, axis=0)
        poses[1, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        poses[1, :3, 3] = [0.3, -0.1, 0.5]
        obstacle = np.array([[0.32, -0.1, 0.475]])
        result = score_sweeps(poses, obstacle, self.mesh)
        np.testing.assert_array_equal(result["occupied_voxels"], [0, 1])
        np.testing.assert_array_equal(rank_grasps([0.8, 0.9], result["risk"]), [0, 1])
        # Occlusion removes evidence of contact, leaving only model confidence.
        unseen = score_sweeps(poses, obstacle[:0], self.mesh)
        np.testing.assert_array_equal(unseen["risk"], [0, 0])
        np.testing.assert_array_equal(rank_grasps([0.8, 0.9], unseen["risk"]), [1, 0])

    def test_inside_bounds_but_outside_rotated_finger(self):
        mesh = _fingers(np.pi / 4)
        result = score_sweeps(self.pose, [[0.031, 0.006, 0.05]], mesh)
        np.testing.assert_array_equal(result["occupied_voxels"], [0])

    def test_count_each_contact_voxel_once_across_points_and_parts(self):
        shifted = self.mesh.copy().apply_translation([0, 0.001, 0])
        overlapping = trimesh.util.concatenate([self.mesh, shifted])
        points = [[0.031, 0, 0.05], [0.029, 0, 0.05], [0.029, 0, 0.05]]
        # The first point is outside the mesh but shares a voxel with the others.
        result = score_sweeps(self.pose, points, overlapping)
        np.testing.assert_array_equal(result["occupied_voxels"], [1])

    def test_risk_is_monotonic_in_unique_support(self):
        points = [[0.025, 0, 0.045 + i * 0.002] for i in range(5)]
        risks = []
        for size in (0.020, 0.004, 0.001):
            result = score_sweeps(self.pose, points, self.mesh, voxel_m=size)
            risks.append(result["risk"][0])
        self.assertTrue(0 < risks[0] < risks[1] < risks[2] < 1)

    def test_empty_candidates_and_invalid_samples(self):
        empty = score_sweeps(self.pose[:0], np.zeros((3, 3)), self.mesh)
        self.assertEqual(empty["risk"].shape, (0,))
        self.assertEqual(empty["occupied_voxels"].dtype.kind, "i")
        missing = score_sweeps(self.pose, [[np.nan, 0, 0.04]], self.mesh)
        np.testing.assert_array_equal(missing["risk"], [0])
        for kwargs in ({"approach_m": -0.01}, {"voxel_m": 0}):
            with self.assertRaises(ValueError):
                score_sweeps(self.pose, np.zeros((1, 3)), self.mesh, **kwargs)

    def test_equal_risk_preserves_model_preference_and_tie_order(self):
        order = rank_grasps([0.1, 0.7, 0.3, 0.7], [0.5] * 4)
        np.testing.assert_array_equal(order, [1, 3, 2, 0])

    def test_precomputed_hand_reuses_only_matching_geometry(self):
        rng = np.random.default_rng(142)
        cloud = rng.uniform(-0.05, 0.05, (2000, 3))
        prepared = GripperSweep.from_mesh(self.mesh, 0.06)
        fresh = score_sweeps(self.pose, cloud, self.mesh)
        cached = score_sweeps(self.pose, cloud, prepared)
        np.testing.assert_array_equal(cached["occupied_voxels"], fresh["occupied_voxels"])
        with self.assertRaisesRegex(ValueError, "does not match"):
            score_sweeps(self.pose, cloud, prepared, approach_m=0.04)


if __name__ == "__main__":
    unittest.main()
