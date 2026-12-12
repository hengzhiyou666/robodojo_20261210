"""The X5 mesh extends beyond the nominal tip used by GraspMoE."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from generate_grasp_pose import adjust_tabletop_grasps, link6_candidates, table_clearance


TABLE = {"table_pose_world": [0, 0, -0.025, 1, 0, 0, 0], "table_dims_m": [1, 1, 0.05]}
SWEEP = [0.085, 0.016, 0.060, 0, 0, 0.120]
MESH = np.array([[x, y, 0.158] for x in (-0.044, 0.044) for y in (-0.005, 0.005)])
SURFACE = np.array([[x, y, 0.0043] for x in (-0.007, 0.007) for y in np.linspace(-0.004, 0.004, 5)])


def top_grasp(offset=0):
    pose = np.diag([1, -1, -1, 1]).astype(np.float32)
    pose[2, 3] = 0.143 + 0.0043 + offset
    return pose


def correct(grasps, cloud=SURFACE, table=TABLE, sources=None):
    clearance = table_clearance(grasps, MESH, table, 0.06)
    return adjust_tabletop_grasps(grasps, clearance, cloud, MESH, table, SWEEP,
                                  sources=sources or ["obb"] * len(grasps), fingertip_depth=0.143)


class ThinSurfaceTest(unittest.TestCase):
    def test_recovers_only_shallow_obb_and_preserves_clearance(self):
        poses = np.stack([top_grasp(), top_grasp(-0.020), top_grasp()])
        adjusted, shifts = correct(poses, sources=["obb", "obb", "diff"])
        self.assertAlmostEqual(shifts[0], 0.0122, delta=2e-6)
        np.testing.assert_array_equal(adjusted[1:], poses[1:])
        np.testing.assert_array_equal(adjusted[0, :2], poses[0, :2])
        self.assertGreaterEqual(table_clearance(adjusted, MESH, TABLE, 0.06)[0], 0.0015)

    def test_rejects_surfaces_without_usable_bilateral_tip_support(self):
        for cloud in (SURFACE - [0, 0, 0.002], SURFACE + [0.010, 0, 0],
                      SURFACE + [0, 0.007, 0], SURFACE * [7, 1, 1], SURFACE[:7]):
            with self.subTest(first_point=cloud[0]):
                _, shifts = correct(np.array([top_grasp()]), cloud)
                self.assertFalse(shifts.any())

    def test_keeps_original_selection_when_any_pose_already_passes(self):
        poses = np.stack([top_grasp(), top_grasp(0.013)])
        adjusted, shifts = correct(poses)
        np.testing.assert_array_equal(adjusted, poses)
        self.assertFalse(shifts.any())

    def test_uses_table_normal_and_rejects_tilted_approach(self):
        tilt = Rotation.from_euler("y", 5, degrees=True)
        table = {**TABLE, "table_pose_world": [*tilt.apply([0, 0, -0.025]),
                                                *tilt.as_quat(scalar_first=True)]}
        transform = np.eye(4)
        transform[:3, :3] = tilt.as_matrix()
        poses = np.stack([transform @ top_grasp(), top_grasp()])
        adjusted, shifts = correct(poses, tilt.apply(SURFACE), table)
        self.assertGreater(shifts[0], 0)
        self.assertEqual(shifts[1], 0)
        np.testing.assert_allclose(adjusted[0, :3, 3] - poses[0, :3, 3], tilt.apply([0, 0, shifts[0]]))
        self.assertGreaterEqual(table_clearance(adjusted, MESH, table, 0.06)[0], 0.0015)

    def test_reports_smallest_penetration_when_no_valid_candidates_remain(self):
        poses = np.stack([top_grasp(), top_grasp(-0.020)])
        with self.assertRaisesRegex(ValueError, "10.70 mm"):
            link6_candidates(poses, [0.2, 0.9], np.eye(4), top_k=None, pregrasp_distance_m=0.06,
                             clearance=table_clearance(poses, MESH, TABLE, 0.06))


if __name__ == "__main__":
    unittest.main()
