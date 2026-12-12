"""Exercise the actual first_overlap policy without starting Isaac Sim."""

from contextlib import ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from tools.grasp.scene_screen import screen_grasps


def matrix(x, y=0):
    pose = np.eye(4)
    pose[:2, 3] = (x, y)
    return pose


class SceneScreenTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        carblib = NS(Float3=lambda *xyz: xyz, Float4=lambda *xyzw: xyzw)
        stack.enter_context(patch.dict(sys.modules, {
            "carb": carblib, "utils.transformer": NS(pose_to_matrix=np.asarray),
        }))
        stack.enter_context(patch("tools.grasp.scene_screen.finger_box",
                                  return_value=(np.zeros(3), np.full(3, .01))))
        arms = {name: NS(arm_name=name, robot_name="x5", base_link="base", ee_link_name="link6",
                         gripper_scale=(0., .04), gripper_finger_links=["link7", "link8"])
                for name in ("left_arm", "right_arm")}
        self.opening = {name: [.04, .04] for name in arms}
        manager = NS(robot_list=list(arms.values()), get_robot_by_arm_name=arms.get,
                     planner={"x5": NS(frame_bias=np.zeros(3))},
                     get_end_effector_real_val=lambda arm, **kw: [self.opening[arm.arm_name]],
                     get_link_pose=lambda arm, link, **kw: [matrix(1, {"link6": 0, "link7": .04,
                                                                       "link8": -.04}[link])])
        scene = NS(stage=None, env_prim_paths=["/world"])
        env = NS(robot_manager=manager, sim=NS(scene=scene))
        self.ctx = NS(task_env=env, roots={"target": "/world/target"}, playback=NS(aperture=lambda arm: .04),
                      scene_query=NS(overlap_box=self.overlap))

    @staticmethod
    def overlap(half, center, quat, record, stop):
        x, y, _ = center
        obstacle = {1: "target", 2: "block", 3: "robot0"}.get(x)
        if obstacle and y == .04:
            record(NS(collision=f"/world/{obstacle}/mesh", rigid_body=f"/world/{obstacle}"))

    def test_only_approach_allows_target_and_only_own_robot_is_ignored(self):
        candidates = [{"pregrasp_pose": matrix(x), "grasp_pose": matrix(y)}
                      for x, y in ((0, 1), (1, 0), (0, 2), (0, 3))]
        options = [["right_arm", "left_arm"] for _ in candidates]
        result, stats = screen_grasps(self.ctx, candidates, options, "target")
        self.assertEqual(result, [["right_arm", "left_arm"], [], [], ["left_arm"]])
        self.assertEqual(options[2], ["right_arm", "left_arm"])
        self.assertEqual(stats["checked_pairs"], 8)
        self.assertEqual(stats["stages"], {"pregrasp": 2, "approach": 3})
        self.assertEqual(stats["obstacles"]["/world/block/mesh"], 2)
        self.assertEqual(stats["remaining_candidates"], 2)

    def test_unsettled_finger_preserves_only_that_arm_for_full_checks(self):
        self.opening["left_arm"][1] = .01
        candidate = {"pregrasp_pose": matrix(0), "grasp_pose": matrix(2)}
        result, stats = screen_grasps(self.ctx, [candidate], [["right_arm", "left_arm"]], "target")
        self.assertEqual(result, [["left_arm"]])
        self.assertEqual(stats["blocked_pairs"], 1)
        self.assertEqual(list(stats["skipped_arms"]), ["left_arm"])

    def test_query_error_discards_partial_screen_for_that_arm(self):
        def flaky(half, center, *args):
            if center[0] == 4:
                raise RuntimeError("query failed")
            self.overlap(half, center, *args)

        self.ctx.scene_query.overlap_box = flaky
        candidates = [{"pregrasp_pose": matrix(0), "grasp_pose": matrix(x)} for x in (2, 4)]
        options = [["left_arm"], ["left_arm"]]
        result, stats = screen_grasps(self.ctx, candidates, options, "target")
        self.assertEqual(result, options)
        self.assertEqual(stats["blocked_pairs"], 0)
        self.assertEqual(stats["skipped_arms"], {"left_arm": "query failed"})
