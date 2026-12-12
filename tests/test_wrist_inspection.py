"""Exercise wrist inspection and per-view checks without running the simulator."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from tools.grasp.generate_grasp_pose import verify_observation_target
from tools.perception.observe import current_observation
from tools.registry import pickup_registry


class WristInspectionTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        xyz = np.zeros((25, 3))
        xyz[:, 2] = np.linspace(0.78, 0.92, 25)
        self.cloud = root / "target_cloud.json"
        self.cloud.write_text(json.dumps({"pc": xyz.tolist()}))
        views = {}
        for i, camera in enumerate(("head", "left_wrist")):
            rgbd = root / f"{camera}.npz"
            extrinsic = np.eye(4)
            extrinsic[0, 3] = -i
            np.savez(rgbd, depth_m=np.ones((48, 64)), intrinsic_matrix=np.eye(3),
                     world_to_camera_optical=extrinsic)
            views[camera] = {"rgbd": rgbd, "cloud": (xyz, np.zeros_like(xyz))}
        arm = SimpleNamespace(arm_name="left_arm", gripper_scale=[0, 0.044],
                              ee_link_name="link6", base_link="base")
        table = SimpleNamespace(get_world_pose=lambda: (np.zeros(3), None),
                                get_local_scale=lambda: np.ones(3))
        manager = SimpleNamespace(get_robot_by_arm_name=lambda name: arm,
                                  get_link_pose=lambda *a, **kw: [np.zeros(7)],
                                  get_joint=lambda *a, **kw: [np.zeros(6)])
        env = SimpleNamespace(robot_manager=manager, scene_manager=SimpleNamespace(
            _tables=[table], layout_manager=None))
        playback = SimpleNamespace(steps=0, aperture=lambda arm: 0.044)
        playback.move = Mock(side_effect=lambda *args: setattr(playback, "steps", 3))
        self.ctx = SimpleNamespace(
            observation={"physics_steps": 0, "id": "obs_1", "views": views},
            measurements={"obj_1": {"cloud_path": self.cloud, "observation_id": "obs_1"}},
            detections={"obj_1": {"id": "obj_1", "sam3_prompt": "cup", "sources": views}},
            task_env=env, playback=playback, grasp_arm=None, log=Mock(), pump=Mock(), plans={},
            motion_attempts=[], candidates={}, report={}, roots={"target": "/cup"}, scene_query=Mock())
        self.registry = pickup_registry()
        self.inspection = dict(arm="left_arm", phase="inspect", object_id="obj_1")
        self.transformer = patch.dict(sys.modules, {
            "utils.transformer": SimpleNamespace(pose_to_matrix=lambda pose: np.eye(4)),
            "carb": SimpleNamespace(Float3=lambda *v: tuple(v))})
        self.transformer.start()
        self.addCleanup(self.transformer.stop)

    def call(self, name, **args):
        spec = self.registry[name]
        spec.validate(args)
        return spec.handler(self.ctx, **args)

    def test_only_explicit_move_executes_the_checked_inspection(self):
        poses = [[0., 0., 1., 1., 0., 0., 0.], [0.2, 0., 1., 1., 0., 0., 0.]]
        path = np.zeros((4, 6))
        with patch("tools.motion.inspection.inspection_poses", return_value=poses), patch(
                "tools.motion.check_motion._plan_open_paths",
                side_effect=[ValueError("blocked"), {"inspect": (path, path)}]) as planner:
            checked = self.call("check_motion", **self.inspection)
        self.ctx.playback.move.assert_not_called()
        self.assertEqual(planner.call_args.args[2], [("inspect", poses[1])])
        self.assertEqual(checked["segments"], ["inspect"])
        self.assertEqual(checked["camera"], "left_wrist")
        with self.assertRaises(ValueError):
            self.call("move_arm", plan_id=checked["plan_id"], segment="approach")
        moved = self.call("move_arm", plan_id=checked["plan_id"], segment="inspect")
        self.ctx.playback.move.assert_called_once()
        self.assertTrue(moved["new_observation_required"])
        self.assertIsNone(self.ctx.last_grasp)
        with self.assertRaises(ValueError):
            current_observation(self.ctx)
        with self.assertRaises(ValueError):
            self.call("move_arm", plan_id=checked["plan_id"], segment="inspect")
        self.ctx.candidates[1] = {"physics_steps": 0, "object_id": "obj_1"}
        with self.assertRaisesRegex(ValueError, "重新观测"):
            self.call("check_motion", phase="grasp", arm="left_arm", candidate_id=1)

    def test_no_movement_on_failed_checks_or_during_grasp(self):
        with patch("tools.motion.inspection.inspection_poses", return_value=[[0.] * 7]), patch(
                "tools.motion.check_motion._plan_open_paths", side_effect=ValueError("overlap")):
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.call("check_motion", **self.inspection)
        self.ctx.grasp_arm = "right_arm"
        with self.assertRaisesRegex(ValueError, "right_arm"):
            self.call("check_motion", **self.inspection)
        self.ctx.playback.move.assert_not_called()
        self.assertFalse(self.ctx.plans)

    def test_verify_rays_from_each_origin_and_drop_a_rejected_view(self):
        origins = []

        def raycast(origin, direction, distance):
            origins.append(origin[0])
            return {"hit": origin[0] == 1, "distance": distance - 0.02, "collision": "/cup/model"}

        self.ctx.scene_query.raycast_closest.side_effect = raycast
        with patch("tools.grasp.generate_grasp_pose.collect_hits", return_value=[("/cup", "/cup")]):
            points, path, views = verify_observation_target(self.ctx, "obj_1", self.cloud)
            self.assertEqual(origins, [0.] * 25 + [1.] * 25)
            self.assertEqual(views, ["left_wrist"])
            self.assertNotEqual(path, self.cloud)
            self.assertEqual(json.loads(path.read_text())["views"], views)
            self.assertEqual(len(points), 25)
            self.ctx.scene_query.raycast_closest.side_effect = lambda *a: {"hit": False}
            with self.assertRaisesRegex(ValueError, "全部视角"):
                verify_observation_target(self.ctx, "obj_1", self.cloud)
