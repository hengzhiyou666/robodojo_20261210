"""Check active-view geometry against an X5-like calibrated wrist mount."""

from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from tools.motion.inspection import inspection_poses


class InspectionGeometryTest(unittest.TestCase):
    def setUp(self):
        self.table_z = 0.765
        self.arm_base = np.array([-0.30, -0.45, self.table_z])
        self.world_from_tool = np.eye(4)
        self.world_from_tool[:3, :3] = Rotation.from_euler("xyz", [0, -12, 50], degrees=True).as_matrix()
        self.world_from_tool[:3, 3] = [-0.24, -0.36, 0.97]
        self.tool_from_camera = np.eye(4)
        # The D435 optical axis pitches 30 degrees below link6's forward axis.
        self.tool_from_camera[:3, :3] = [[0, -0.5, np.sqrt(0.75)], [-1, 0, 0], [0, -np.sqrt(0.75), -0.5]]
        self.tool_from_camera[:3, 3] = [0.085, 0, 0.051]
        self.intrinsics = np.array([[397., 0., 320.], [0., 397., 240.], [0., 0., 1.]])
        self.image_size = np.array([640, 480])
        self.points = np.array(list(product(np.linspace(-0.127, 0.003, 9),
                                            np.linspace(-0.203, -0.103, 9),
                                            np.linspace(self.table_z, self.table_z + 0.18, 15))))

    def _poses(self, *, points=None, world_to_camera=None):
        if world_to_camera is None:
            world_to_camera = np.linalg.inv(self.world_from_tool @ self.tool_from_camera)
        return inspection_poses(self.points if points is None else points, self.world_from_tool,
                                world_to_camera, self.intrinsics, self.image_size,
                                self.arm_base, self.table_z)

    def _camera_for_pose(self, pose):
        tool = np.eye(4)
        tool[:3, :3] = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
        tool[:3, 3] = pose[:3]
        return tool @ self.tool_from_camera

    def test_tall_object_fits_calibrated_views_with_separation(self):
        poses = self._poses()
        self.assertGreaterEqual(len(poses), 6)
        self.assertLessEqual(len(poses), 12)
        center = np.mean(self.points, axis=0)
        azimuths = set()
        ranges = set()
        for pose in poses:
            self.assertAlmostEqual(np.linalg.norm(pose[3:]), 1.)
            camera = self._camera_for_pose(pose)
            ray = camera[:3, 3] - center
            ranges.add(round(np.linalg.norm(ray), 3))
            azimuths.add(round(np.degrees(np.arctan2(ray[1], ray[0]))))
            elevation = np.degrees(np.arctan2(ray[2], np.linalg.norm(ray[:2])))
            self.assertTrue(20. <= elevation <= 48.)
            camera_points = (self.points - camera[:3, 3]) @ camera[:3, :3]
            self.assertTrue(np.all(camera_points[:, 2] > 0.07))
            pixels = camera_points @ self.intrinsics.T
            pixels = pixels[:, :2] / pixels[:, 2:3]
            self.assertTrue(np.all(pixels > self.image_size * 0.05))
            self.assertTrue(np.all(pixels < self.image_size * 0.95))
            center_camera = (center - camera[:3, 3]) @ camera[:3, :3]
            self.assertLess(abs(center_camera[0] / center_camera[2]), 0.08)
        self.assertGreaterEqual(len(azimuths), 3)
        self.assertGreaterEqual(len(ranges), 2)

    def test_camera_mount_is_derived_from_supplied_live_tool_pose(self):
        camera_world = self.world_from_tool @ self.tool_from_camera
        original = self._poses(world_to_camera=np.linalg.inv(camera_world))
        self.tool_from_camera[1, 3] += 0.05
        adjusted = self._poses(world_to_camera=np.linalg.inv(self.world_from_tool @ self.tool_from_camera))
        self.assertGreater(len(adjusted), 0)
        self.assertNotEqual(adjusted[0], original[0])

    def test_rejects_invalid_mount_or_degenerate_target(self):
        with self.assertRaisesRegex(ValueError, "相机外参"):
            self._poses(world_to_camera=np.zeros((4, 4)))
        self.assertEqual(self._poses(points=np.tile(self.points[0], (4, 1))), [])
