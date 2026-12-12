"""CPU checks for the General Pickup camera selection and RGB-D files."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from pickup_capture import capture_camera_rgbd, capture_head_rgbd


class PickupCameraCaptureTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.vision = {}
        self.sensors = {}
        names = ["cam_right_wrist", "cam_head", "cam_left_wrist"]
        for index, name in enumerate(names, start=1):
            intrinsic = np.diag([80. + index, 95., 1.])
            transform = np.eye(4)
            transform[0, 3] = index
            self.sensors[name] = SimpleNamespace(
                get_intrinsics_matrix=Mock(return_value=intrinsic),
                get_view_matrix_ros=Mock(return_value=transform),
            )
            self.vision[name] = {
                "color": np.full((3, 4, 3), index * 16, dtype=np.uint8),
                "depth": np.full((3, 4, 1), index / 4, dtype=np.float32),
            }
        manager = SimpleNamespace(camera_names=[names], cameras=[[self.sensors[name] for name in names]])
        self.env = SimpleNamespace(camera_manager=manager)
        self.observation = {"env_idx": 0, "vision": self.vision}

    def test_selected_camera_uses_its_own_pixels_and_calibration(self):
        for camera in ("head", "left_wrist", "right_wrist"):
            with self.subTest(camera=camera):
                name = f"cam_{camera}"
                path = capture_camera_rgbd(self.env, self.observation, self.output, camera)
                self.assertEqual(path, self.output / f"{name}_rgbd.npz")
                with Image.open(self.output / f"{name}.png") as image:
                    np.testing.assert_array_equal(np.asarray(image), self.vision[name]["color"])
                sensor = self.sensors[name]
                with np.load(path, allow_pickle=False) as rgbd:
                    np.testing.assert_array_equal(rgbd["depth_m"], self.vision[name]["depth"][..., 0])
                    np.testing.assert_array_equal(
                        rgbd["world_to_camera_optical"], sensor.get_view_matrix_ros.return_value,
                    )
                    focal_x = sensor.get_intrinsics_matrix.return_value[0, 0]
                    np.testing.assert_array_equal(rgbd["intrinsic_matrix"], np.diag([focal_x, focal_x, 1.]))
                self.assertEqual(sensor.get_intrinsics_matrix.return_value[1, 1], 95.)
                sensor.get_view_matrix_ros.assert_called_once_with(device="cpu")

    def test_wrist_transform_is_read_again_after_motion(self):
        sensor = self.sensors["cam_left_wrist"]
        first = capture_camera_rgbd(self.env, self.observation, self.output / "first", "left_wrist")
        sensor.get_view_matrix_ros.return_value[2, 3] = 0.25
        second = capture_camera_rgbd(self.env, self.observation, self.output / "second", "left_wrist")
        with np.load(first) as before, np.load(second) as after:
            self.assertEqual(before["world_to_camera_optical"][2, 3], 0.)
            self.assertEqual(after["world_to_camera_optical"][2, 3], 0.25)
        self.assertEqual(sensor.get_view_matrix_ros.call_count, 2)

    def test_head_wrapper_retains_filenames(self):
        path = capture_head_rgbd(self.env, self.observation, self.output)
        self.assertEqual(path.name, "cam_head_rgbd.npz")
        self.assertTrue(path.with_name("cam_head.png").is_file())

    def test_missing_depth_does_not_fall_back_to_head(self):
        del self.vision["cam_right_wrist"]["depth"]
        with self.assertRaisesRegex(ValueError, "cam_right_wrist.*distance_to_image_plane"):
            capture_camera_rgbd(self.env, self.observation, self.output, "right_wrist")
        with self.assertRaisesRegex(ValueError, "未知相机"):
            capture_camera_rgbd(self.env, self.observation, self.output, "outside")
        self.assertEqual(list(self.output.iterdir()), [])
