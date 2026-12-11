"""CPU checks for the General Pickup harness using synthetic input."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from agent.tool_loop import _parse_reply
from tools.grasp.generate_grasp_pose import rank_candidates
from tools.registry import pickup_registry
from verify_sim_lift import LiftPathError, check_lift_displacement


class GeneralPickupSmokeTest(unittest.TestCase):
    def test_prefers_narrow_centered_grasp_on_thin_object(self):
        # A 7 mm thick part with a 24 mm neck and a 66 mm wide handle.
        x, y = np.mgrid[-75:76:3, -33:34:3]
        mask = np.abs(y) <= np.where(x < 45, 12, 33)
        points = np.column_stack((x[mask], y[mask], np.full(mask.sum(), 7))) / 1000
        table = {"table_pose_world": [0, 0, -0.025, 1, 0, 0, 0], "table_dims_m": [1, 1, 0.05]}

        # Rotate local +X toward the table and close the jaws along world Y.
        quaternion = [2**-0.5, 0, 2**-0.5, 0]  # wxyz
        handle = {"grasp_pose": [0.06, 0, 0.152, *quaternion], "score": 0.9}
        neck = {"grasp_pose": [0.012, 0, 0.152, *quaternion], "score": 0.3}
        ranked, _ = rank_candidates([handle, neck], points, table, gripper_depth=0.145)

        self.assertEqual([candidate_id for candidate_id, _, _ in ranked], [2, 1])
        narrow, wide = (candidate for _, candidate, _ in ranked)
        self.assertLess(narrow["grip_width_mm"], wide["grip_width_mm"])
        self.assertLess(narrow["center_offset_mm"], wide["center_offset_mm"])

    def test_accepts_one_registered_tool_request_per_reply(self):
        raw = '{"tool":"observe","arguments":{"camera":"head"}}'
        call = _parse_reply(raw)
        pickup_registry()[call["tool"]].validate(call["arguments"])
        with self.assertRaises(ValueError):
            _parse_reply(raw + "\n" + raw)

    def test_lateral_lift_checks_requested_endpoint(self):
        path = np.array([[0, 0, 0], [0, -0.02, 0.05], [0, -0.05, 0.115]])
        angles = np.zeros(len(path))
        check_lift_displacement(path, angles, lift_m=0.115, max_xy_m=0.012, xy_offset_m=(0, -0.05))
        with self.assertRaises(LiftPathError):
            check_lift_displacement(path, angles, lift_m=0.115, max_xy_m=0.012, xy_offset_m=(0, 0.05))


if __name__ == "__main__":
    unittest.main()
