"""Exercise the X5 workspace screen without starting the simulator."""

import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from tools.grasp.generate_grasp_pose import candidate_page, rank_candidates
from tools.grasp.reach import candidate_arm_options, read_arm_geometry


def write_x5_chain(path):
    # Only the joints are needed to reproduce X5 kinematics in a fresh checkout.
    joints = [
        ("0 0 0.0605", "0 0 0", "0 0 1"),
        ("0.020 0 0.040", "0 0 0", "0 1 0"),
        ("-0.264 0 0", "3.1416 0 0", "0 1 0"),
        ("0.245 0 -0.056", "0 0 0", "0 1 0"),
        ("0.06775 0.0005 -0.0865", "0 0 0", "0 0 1"),
        ("0.02895 0 0.0865", "-3.1416 0 0", "1 0 0"),
    ]
    nodes = ['<robot name="x5">', '<link name="base_link"/>']
    parent = "base_link"
    for i, (xyz, rpy, axis) in enumerate(joints, start=1):
        child = f"link{i}"
        nodes.append(f'<link name="{child}"/><joint name="joint{i}" type="revolute">'
                     f'<parent link="{parent}"/><child link="{child}"/>'
                     f'<origin xyz="{xyz}" rpy="{rpy}"/><axis xyz="{axis}"/>'
                     '<limit lower="-3.14" upper="3.14" velocity="2" effort="10"/></joint>')
        parent = child
    path.write_text("\n".join([*nodes, "</robot>"]), encoding="utf-8")


def pose(x, rotation=(1, 0, 0, 0)):
    return [x, 0, 0.1005, *rotation]


def candidate(pregrasp_x, grasp_x):
    return {"pregrasp_pose": pose(pregrasp_x), "grasp_pose": pose(grasp_x), "score": 1.0}


class PickupReachTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.urdf = Path(folder.name) / "arm.urdf"
        write_x5_chain(self.urdf)
        self.geometry = read_arm_geometry(self.urdf)
        self.assertIsNotNone(self.geometry)
        self.base = [0, 0, 0, 1, 0, 0, 0]

    def test_wrist_orientation_and_rotated_base(self):
        local = np.array([pose(0.610), pose(0.610, rotation=(0, 0, 0, 1))])
        # Turn the gripper 180 degrees at the same location. Its wrist point
        # moves twice the 28.95 mm terminal X offset relative to the shoulder.
        bound = 0.264 + math.hypot(0.245, 0.056) + math.hypot(0.06775, 0.0005)
        expected = 0.610 - 0.020 - bound + np.array([-0.02895, 0.02895])
        np.testing.assert_allclose(self.geometry.excess_m(local, self.base), expected, atol=1e-6)

        rotation = Rotation.from_euler("zyx", [90, 45, 15], degrees=True)
        translation = [0.30, -0.45, 0.765]
        base = [*translation, *rotation.as_quat(scalar_first=True)]
        local_q = Rotation.from_quat(local[:, 3:], scalar_first=True)
        world = np.column_stack((rotation.apply(local[:, :3]) + translation,
                                 (rotation * local_q).as_quat(scalar_first=True)))
        np.testing.assert_allclose(self.geometry.excess_m(world, base), expected, atol=1e-6)

    def test_one_arm_must_cover_both_endpoints(self):
        models = {"left_arm": (self.geometry, self.base),
                  "right_arm": (self.geometry, [1, 0, 0, 1, 0, 0, 0])}
        candidates = [candidate(0.1, 0.2), candidate(0.9, 0.8),
                      candidate(0.5, 0.5), candidate(0.1, 0.9)]
        self.assertEqual(candidate_arm_options(candidates, models, "right_arm"),
                         [["left_arm"], ["right_arm"], ["right_arm", "left_arm"], []])

    def test_unknown_chain_is_left_to_the_motion_planner(self):
        unknown = read_arm_geometry(self.urdf, tool_link="different_tool")
        self.assertIsNone(unknown)
        models = {"right_arm": (unknown, self.base)}
        self.assertEqual(candidate_arm_options([candidate(2, 2)], models, "right_arm"),
                         [["right_arm"]])

    def test_filter_before_top_36_and_keep_original_candidate_number(self):
        candidates = [candidate(1.5, 1.5) for _ in range(36)] + [candidate(0.25, 0.24)]
        options = candidate_arm_options(candidates, {"left_arm": (self.geometry, self.base)}, "left_arm")
        table = {"table_pose_world": [0, 0, 0, 1, 0, 0, 0], "table_dims_m": [1, 1, 0.05]}
        ranked, _ = rank_candidates(candidates, np.zeros((12, 3)), table, 0.145, arm_options=options)
        self.assertEqual([rank for rank, _, _ in ranked], [37])

    def test_page_exposes_only_arm_with_successful_endpoint_ik(self):
        records = {
            i: {"candidate": candidate(x, x), "geometric_arms": ["right_arm", "left_arm"],
                "ik_arms": []}
            for i, x in enumerate((0.3, 0.4, 0.5), start=1)
        }
        ctx = SimpleNamespace(candidates=records, task_env=object(), log=lambda _: None, pump=lambda: None)
        batch = {"object_id": "obj_1", "page_size": 1, "next_index": 0, "ik_candidate_count": 0,
                 "candidates": [{"candidate_id": i, "rank": i, "score": 1.0} for i in records]}

        def ik_mask(task_env, arm, candidates):
            self.assertIs(task_env, ctx.task_env)
            good_x = {"right_arm": 0.5, "left_arm": 0.4}[arm]
            return np.array([c["grasp_pose"][0] == good_x for c in candidates])

        with patch("tools.grasp.generate_grasp_pose.endpoint_ik_mask", side_effect=ik_mask):
            first = candidate_page(ctx, batch)
            self.assertEqual(first["recommended_candidate_id"], 2)
            self.assertEqual(first["recommended_arm"], "left_arm")
            self.assertEqual(first["candidates"][0]["ik_arms"], ["left_arm"])
            second = candidate_page(ctx, batch)
            self.assertEqual(second["recommended_candidate_id"], 3)
            self.assertEqual(second["recommended_arm"], "right_arm")
        self.assertFalse(records[1]["ik_arms"])
