"""Check contact support and ranking for taller objects using sampled surfaces."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from tools.grasp.generate_grasp_pose import rank_candidates


TABLE = {"table_pose_world": [0, 0, -0.025, 1, 0, 0, 0], "table_dims_m": [1, 1, 0.05]}
GRIPPER_DEPTH = 0.145


def side_grasp(center, score):
    x, y, z = center
    return {"grasp_pose": [x - GRIPPER_DEPTH, y, z, 1, 0, 0, 0], "score": score}


class TallGraspProfileTest(unittest.TestCase):
    def test_prefers_supported_narrow_middle_over_high_scoring_rim(self):
        theta, height = np.meshgrid(np.linspace(0, 2 * np.pi, 96, endpoint=False),
                                    np.arange(0.020, 0.201, 0.003))
        radius = np.where((height > 0.075) & (height < 0.140), 0.014, 0.027)
        points = np.column_stack(((radius * np.cos(theta)).ravel(),
                                  (radius * np.sin(theta)).ravel(), height.ravel()))
        rim = side_grasp((0, 0, 0.182), 0.99)
        no_surface = side_grasp((0.10, 0, 0.100), 0.97)
        neck = side_grasp((0, 0, 0.107), 0.40)
        ranked, shape = rank_candidates([rim, no_surface, neck], points, TABLE, GRIPPER_DEPTH)

        self.assertEqual(shape["shape"], "tall")
        self.assertEqual([rank for rank, _, _ in ranked], [3, 1, 2])
        middle, upper, unsupported = [candidate for _, candidate, _ in ranked]
        self.assertLess(middle["grip_width_mm"], upper["grip_width_mm"])
        self.assertAlmostEqual(middle["grasp_height_fraction"], 0.5, delta=0.1)
        self.assertGreater(upper["grasp_height_fraction"], 0.8)
        self.assertGreaterEqual(middle["contact_pair_count"], 2)
        self.assertNotIn("contact_pair_count", unsupported)

    def test_disconnected_surfaces_do_not_substitute_for_supported_grasp(self):
        x, height = np.meshgrid(np.arange(-0.050, 0.010, 0.003), np.arange(0.020, 0.201, 0.003))
        left = np.column_stack((x.ravel(), np.full(x.size, -0.018), height.ravel()))
        right = left + [0, 0.036, 0]
        candidate = side_grasp((0, 0, 0.107), 0.9)

        ranked, shape = rank_candidates([candidate], np.concatenate((left, right)), TABLE, GRIPPER_DEPTH)

        self.assertEqual(shape["shape"], "tall")
        self.assertEqual(shape["supported_candidates"], 0)
        self.assertEqual(ranked, [(1, candidate, None)])


if __name__ == "__main__":
    unittest.main()
