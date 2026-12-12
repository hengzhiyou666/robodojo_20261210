"""Exercise grasp ranking when a narrow or high-score pose lacks coverage."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from tools.grasp.generate_grasp_pose import rank_candidates


TABLE = {"table_pose_world": [0, 0, -0.025, 1, 0, 0, 0], "table_dims_m": [1, 1, 0.05]}
GRIPPER_DEPTH = 0.145


class GraspPriorityTest(unittest.TestCase):
    def test_thin_grasp_reaches_further_inside_the_visible_part(self):
        # The narrow top rewards the old width-only metric, although all points
        # under that grasp are at the finger tips. A wider band has pad coverage.
        long_axis, world_z = np.meshgrid(np.arange(-0.02, 0.021, 0.002),
                                        np.arange(0.004, 0.041, 0.002))
        half_width = np.where(world_z >= 0.024, 0.008, 0.010)
        contact_patch = np.column_stack((long_axis.ravel(), half_width.ravel(), world_z.ravel()))
        sides = np.concatenate((contact_patch, contact_patch * [1, -1, 1]))
        x, y = np.meshgrid(np.r_[np.arange(-0.06, -0.03, 0.005), np.arange(0.035, 0.065, 0.005)],
                           np.arange(-0.06, 0.061, 0.005))
        footprint = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.021)))
        points = np.concatenate((sides, footprint))
        turn_down = [2 ** -0.5, 0, 2 ** -0.5, 0]
        shallow = {"grasp_pose": [0, 0, 0.038 + GRIPPER_DEPTH, *turn_down], "score": 0.06}
        engaged = {"grasp_pose": [0, 0, 0.013 + GRIPPER_DEPTH, *turn_down], "score": 0.92}

        ranked, shape = rank_candidates([shallow, engaged], points, TABLE, GRIPPER_DEPTH)

        self.assertEqual(shape["shape"], "thin")
        self.assertEqual([rank for rank, _, _ in ranked], [2, 1])
        inside, tips = [candidate for _, candidate, _ in ranked]
        self.assertGreater(inside["grip_width_mm"], tips["grip_width_mm"])
        self.assertGreater(inside["pad_engagement_mm"], tips["pad_engagement_mm"])

    def test_sparse_view_prioritizes_centered_coverage_without_claiming_contact(self):
        # Only front faces are observed. Their normals face the approach axis,
        # leaving no confirmed opposition across the closing direction.
        y, z = np.meshgrid(np.arange(-0.024, 0.025, 0.003), np.arange(0.03, 0.171, 0.003))
        center_face = np.column_stack((np.zeros(y.size), y.ravel(), z.ravel()))
        edge_face = center_face.copy()
        edge_face[:, 0] = 0.10
        edge_face[:, 1] = edge_face[:, 1] / 4 - 0.015
        points = np.concatenate((center_face, edge_face))
        edge = {"grasp_pose": [0.10 - GRIPPER_DEPTH, 0, 0.09, 1, 0, 0, 0], "score": 0.95}
        mid = {"grasp_pose": [-GRIPPER_DEPTH, 0, 0.09, 1, 0, 0, 0], "score": 0.60}

        ranked, shape = rank_candidates([edge, mid], points, TABLE, GRIPPER_DEPTH)

        self.assertEqual(shape["shape"], "tall")
        self.assertEqual(shape["supported_candidates"], 0)
        self.assertEqual(ranked, [(2, mid, None), (1, edge, None)])


if __name__ == "__main__":
    unittest.main()
