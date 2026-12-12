"""Check that guided view changes use the same controls as other planned motion."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from tools.motion.check_motion import check_motion
from tools.motion.inspection import inspection_poses
from tools.motion.move_arm import move_arm


class SearchMotionTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        views = {}
        for camera in ("head", "left_wrist", "right_wrist"):
            rgbd = self.root / f"{camera}.npz"
            np.savez(rgbd, depth_m=np.ones((48, 64)), intrinsic_matrix=np.eye(3),
                     world_to_camera_optical=np.eye(4))
            views[camera] = {"rgbd": rgbd}
        manager = SimpleNamespace(
            get_robot_by_arm_name=lambda name: SimpleNamespace(
                arm_name=name, gripper_scale=[0, 0.044], ee_link_name="link6", base_link="base"),
            get_link_pose=lambda *a, **kw: [np.zeros(7)],
            get_joint=lambda *a, **kw: [np.zeros(6)])
        table = SimpleNamespace(get_world_pose=lambda: (np.zeros(3), None),
                                get_local_scale=lambda: np.ones(3))
        env = SimpleNamespace(robot_manager=manager, scene_manager=SimpleNamespace(
            _tables=[table], layout_manager=None))
        playback = SimpleNamespace(steps=0, aperture=lambda arm: 0.044)
        playback.move = Mock(side_effect=lambda *args: setattr(playback, "steps", playback.steps + 3))
        self.ctx = SimpleNamespace(
            strategy="guided", task_env=env, report={}, playback=playback, plans={}, motion_attempts=[],
            observation={"physics_steps": 0, "id": "obs_1", "views": views},
            grasp_arm=None, log=Mock(), pump=Mock())
        self.poses = [[0.1, 0, 1, 1, 0, 0, 0], [0.2, 0, 1, 1, 0, 0, 0]]
        self.search = Mock(return_value=self.poses)
        modules = patch.dict(sys.modules, {
            "utils.transformer": SimpleNamespace(pose_to_matrix=lambda pose: np.eye(4)),
            "tools.motion.search_views": SimpleNamespace(search_poses=self.search)})
        modules.start()
        self.addCleanup(modules.stop)
        self.path = np.zeros((4, 6))
        planner = patch("tools.motion.check_motion._plan_open_paths")
        self.plan = planner.start()
        self.addCleanup(planner.stop)

    def test_clear_and_scan_require_a_fresh_frame_and_an_explicit_move(self):
        self.plan.side_effect = [
            ValueError("blocked"), {"clear_view": (self.path, self.path)}, {"scan": (self.path, self.path)}]
        check = check_motion(self.ctx, "clear_view", "left_arm")
        self.ctx.playback.move.assert_not_called()
        self.assertNotIn("object_id", check)
        self.assertEqual(self.search.call_args.args[:2], ("clear_view", "left_arm"))
        self.assertEqual(self.plan.call_args.args[2], [("clear_view", self.poses[1])])
        with self.assertRaisesRegex(ValueError, "只包含"):
            move_arm(self.ctx, check["plan_id"], "scan")
        cleared = move_arm(self.ctx, check["plan_id"], "clear_view")
        self.assertTrue(cleared["new_observation_required"])
        self.assertEqual(cleared["camera"], "head")
        with self.assertRaisesRegex(ValueError, "重新调用 observe"):
            check_motion(self.ctx, "scan", "right_arm")
        self.ctx.observation.update(physics_steps=3, id="obs_2")
        scan = check_motion(self.ctx, "scan", "right_arm")
        self.assertEqual(self.search.call_args.args[:2], ("scan", "right_arm"))
        self.assertEqual(self.plan.call_args.args[2], [("scan", self.poses[0])])
        move = move_arm(self.ctx, scan["plan_id"], "scan")
        self.assertEqual(move["camera"], "right_wrist")
        self.assertTrue(move["new_observation_required"])
        self.assertEqual(self.ctx.playback.move.call_count, 2)

    def test_failed_plans_and_stale_observations_never_execute(self):
        self.plan.side_effect = ValueError("collision")
        with self.assertRaisesRegex(ValueError, "collision"):
            check_motion(self.ctx, "clear_view", "left_arm")
        self.assertFalse(self.ctx.plans)
        self.plan.side_effect = None
        self.plan.return_value = {"scan": (self.path, self.path)}
        plan_id = check_motion(self.ctx, "scan", "left_arm")["plan_id"]
        self.ctx.observation.update(id="obs_2")
        with self.assertRaisesRegex(ValueError, "观测已更换"):
            move_arm(self.ctx, plan_id, "scan")
        self.ctx.playback.move.assert_not_called()

    def test_require_calibration_open_gripper_and_no_object_arguments(self):
        for phase in ("clear_view", "scan"):
            for kwargs in ({"object_id": "obj_1"}, {"candidate_id": 1}):
                with self.assertRaisesRegex(ValueError, "只需要"):
                    check_motion(self.ctx, phase, "left_arm", **kwargs)
        self.ctx.strategy = "multiview"
        with self.assertRaisesRegex(ValueError, "guided"):
            check_motion(self.ctx, "scan", "left_arm")
        self.ctx.strategy = "guided"
        self.ctx.grasp_arm = "left_arm"
        with self.assertRaisesRegex(ValueError, "left_arm"):
            check_motion(self.ctx, "clear_view", "right_arm")
        self.ctx.grasp_arm = None
        self.ctx.playback.aperture = lambda arm: 0.
        with self.assertRaisesRegex(ValueError, "夹爪张开"):
            check_motion(self.ctx, "scan", "left_arm")
        self.ctx.playback.aperture = lambda arm: 0.044
        del self.ctx.observation["views"]["left_wrist"]
        with self.assertRaisesRegex(ValueError, "left_wrist"):
            check_motion(self.ctx, "scan", "left_arm")
        del self.ctx.observation["views"]["head"]
        with self.assertRaisesRegex(ValueError, "head"):
            check_motion(self.ctx, "clear_view", "right_arm")
        self.plan.assert_not_called()
        self.ctx.playback.move.assert_not_called()

    def test_guided_inspection_selects_the_shallow_profile(self):
        cloud_path = self.root / "obj_1.json"
        cloud_path.write_text(json.dumps({"pc": [[0, 0, 1]] * 3}))
        self.ctx.measurements = {"obj_1": {"observation_id": "obs_1", "cloud_path": cloud_path}}
        self.plan.return_value = {"inspect": (self.path, self.path)}
        with patch("tools.motion.inspection.inspection_poses", return_value=self.poses) as poses:
            for strategy in ("multiview", "guided"):
                self.ctx.strategy = strategy
                check_motion(self.ctx, "inspect", "left_arm", object_id="obj_1")
                self.assertEqual(poses.call_args.kwargs["side_view"], strategy == "guided")
        self.ctx.playback.move.assert_not_called()

    def test_side_view_elevation_and_clearance(self):
        mount = np.eye(4)
        mount[:3, :3] = [[0, -0.5, np.sqrt(0.75)], [-1, 0, 0], [0, -np.sqrt(0.75), -0.5]]
        mount[:3, 3] = [0.085, 0, 0.051]
        intrinsics = np.array([[397., 0., 320.], [0., 397., 240.], [0., 0., 1.]])
        z = 0.765
        center = np.array([-0.061, -0.153, z + 0.09])
        points = center + np.array([[-0.06, -0.05, -0.09], [0, 0, 0], [0.06, 0.05, 0.09]])
        poses = inspection_poses(points, np.eye(4), np.linalg.inv(mount), intrinsics, [640, 480],
                                 [-0.3, -0.45, z], z, side_view=True)
        self.assertTrue(poses)
        for pose in poses:
            tool = np.eye(4)
            tool[:3, :3] = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
            tool[:3, 3] = pose[:3]
            camera = tool @ mount
            ray = camera[:3, 3] - center
            elevation = np.degrees(np.arctan2(ray[2], np.linalg.norm(ray[:2])))
            self.assertTrue(9.99 <= elevation <= 20.01)
            for y in (-0.0425, 0.0425):
                self.assertGreaterEqual((tool @ [0.1581, y, 0, 1])[2], z + 0.02)
