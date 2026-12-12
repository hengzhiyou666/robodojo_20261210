"""Exercise General Pickup's calibrated multi-camera tools without Isaac Sim."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from tools.perception.find_object import find_object
from tools.perception.measure_object import measure_object
from tools.perception.observe import observe


CAMERAS = ("head", "left_wrist", "right_wrist")
WIDTH, HEIGHT = 64, 48


class PickupViewsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.vision = {}
        self.masks = {}
        sensors = []
        for index, (camera, center_x) in enumerate(zip(CAMERAS, (0., 0.02, -0.02))):
            # These cameras have different world positions. Each positive
            # 20 mm camera translation moves a point four pixels to the left.
            intrinsics = np.array([[160., 0., 32.5], [0., 160., 24.5], [0., 0., 1.]])
            world_to_camera = np.eye(4)
            world_to_camera[0, 3] = -center_x
            sensors.append(SimpleNamespace(
                get_intrinsics_matrix=Mock(return_value=intrinsics),
                get_view_matrix_ros=Mock(return_value=world_to_camera),
            ))
            self.vision[f"cam_{camera}"] = {
                "color": np.full((HEIGHT, WIDTH, 3), 30 * (index + 1), dtype=np.uint8),
                "depth": np.full((HEIGHT, WIDTH), 0.8),
            }

        manager = SimpleNamespace(camera_names=[list(self.vision)], cameras=[sensors])
        task_env = SimpleNamespace(
            get_obs=Mock(return_value={"env_idx": 0, "vision": self.vision}),
            camera_manager=manager,
        )
        self.ctx = SimpleNamespace(
            task_env=task_env, model=SimpleNamespace(find=Mock(side_effect=self.segment)),
            run_dir=Path(temporary.name), observation=None, playback=None,
            detections={}, measurements={}, log=Mock(),
        )

    def segment(self, image_path, name, color, output_dir, *, camera="head"):
        self.assertEqual(image_path.name, f"cam_{camera}.png")
        self.assertEqual((name, color), ("cup", None))
        objects = []
        if camera in self.masks:
            left, top, right, bottom = self.masks[camera]
            mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
            mask[top:bottom, left:right] = 255
            Image.fromarray(mask).save(output_dir / "mask_0.png")
            objects.append({"id": 0, "box_xyxy": [left, top, right, bottom], "score": 0.9})
        return {"camera": camera, "sam3_prompt": name, "objects": objects, "count": len(objects)}

    def find_cups(self):
        return find_object(self.ctx, "obs_1", "cup")

    def read_cloud(self, object_id):
        path = self.ctx.measurements[object_id]["cloud_path"]
        self.assertEqual(path.name, "target_cloud.json")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_same_cup_merges_three_calibrated_views(self):
        # The two wrists each see one additional strip on opposite sides.
        self.masks.update(head=(28, 20, 37, 29), left_wrist=(23, 20, 33, 29),
                          right_wrist=(32, 20, 42, 29))
        observation = observe(self.ctx, "head")
        self.assertCountEqual(observation["views"], CAMERAS)
        self.ctx.task_env.get_obs.assert_called_once()
        result = self.find_cups()
        self.ctx.task_env.get_obs.assert_called_once()
        self.assertEqual(result["count"], 1)
        item = result["objects"][0]
        self.assertEqual(item["id"], "obj_1")
        self.assertEqual(item["camera"], "head")
        self.assertCountEqual(item["views"], CAMERAS)
        self.assertEqual(item["box_xyxy"], [28, 20, 37, 29])

        measurement = measure_object(self.ctx, "obj_1")
        self.assertCountEqual(measurement["views"], CAMERAS)
        self.assertCountEqual(measure_object(self.ctx, "obj_1")["views"], CAMERAS)
        self.assertEqual(measurement["frame"], "world")
        cloud = self.read_cloud("obj_1")
        self.assertCountEqual(cloud["views"], CAMERAS)
        points, colors = np.asarray(cloud["pc"]), np.asarray(cloud["pc_color"])
        self.assertEqual(points.shape, (99, 3))
        self.assertEqual(colors.shape, points.shape)
        self.assertEqual(measurement["valid_points"], len(points))
        np.testing.assert_allclose(measurement["surface_median_xyz_m"], [0, 0, 0.8], atol=1e-8)
        np.testing.assert_allclose(colors[points[:, 0].argmin()], [60, 60, 60])
        np.testing.assert_allclose(colors[points[:, 0].argmax()], [90, 90, 90])

    def test_wrist_detection_survives_empty_head_segmentation(self):
        self.masks["right_wrist"] = (32, 20, 41, 29)
        observe(self.ctx, "head")
        result = self.find_cups()
        self.assertEqual(result["count"], 1)
        item = result["objects"][0]
        self.assertEqual(item["camera"], "right_wrist")
        self.assertEqual(item["views"], ["right_wrist"])
        self.assertEqual(item["box_xyxy"], [32, 20, 41, 29])
        measurement = measure_object(self.ctx, item["id"])
        self.assertEqual(measurement["views"], ["right_wrist"])
        np.testing.assert_allclose(measurement["surface_median_xyz_m"], [0, 0, 0.8], atol=1e-8)

    def test_different_cups_have_distinct_object_ids(self):
        self.masks.update(head=(28, 20, 37, 29), left_wrist=(49, 20, 58, 29))
        observe(self.ctx, "head")
        result = self.find_cups()
        self.assertEqual(result["count"], 2)
        self.assertEqual({item["id"] for item in result["objects"]}, {"obj_1", "obj_2"})
        for item in result["objects"]:
            camera = item["camera"]
            self.assertEqual(item["views"], [camera])
            measurement = measure_object(self.ctx, item["id"])
            center_x = 0. if camera == "head" else 0.125
            np.testing.assert_allclose(
                measurement["surface_median_xyz_m"], [center_x, 0, 0.8], atol=1e-8,
            )

    def test_missing_wrist_depth_leaves_head_capture_usable(self):
        for camera in ("left_wrist", "right_wrist"):
            del self.vision[f"cam_{camera}"]["depth"]
        self.masks["head"] = (28, 20, 37, 29)
        result = observe(self.ctx, "right_wrist")
        self.assertEqual(result["camera"], "head")
        self.assertEqual(result["views"], ["head"])
        result = self.find_cups()
        self.assertEqual(result["count"], 1)
        self.ctx.model.find.assert_called_once()
        self.assertEqual(measure_object(self.ctx, "obj_1")["views"], ["head"])

    def test_single_failure_isolated_but_all_errors_are_not_zero_detections(self):
        self.masks["head"] = (28, 20, 37, 29)
        def segment_or_fail(*args, camera):
            if camera == "left_wrist":
                raise RuntimeError("left unavailable")
            return self.segment(*args, camera=camera)

        self.ctx.model.find.side_effect = segment_or_fail
        observe(self.ctx, "head")
        result = self.find_cups()
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["unavailable"], {"left_wrist": "left unavailable"})
        self.ctx.model.find.side_effect = RuntimeError("all unavailable")
        with self.assertRaisesRegex(ValueError, "所有视角"):
            self.find_cups()

    def test_guided_head_only_then_one_wrist_sam_calls(self):
        from tools.registry import pickup_registry
        registry = pickup_registry("guided")
        self.masks.update(head=(28, 20, 37, 29), left_wrist=(23, 20, 33, 29),
                          right_wrist=(32, 20, 42, 29))
        observation = registry["observe"].handler(self.ctx, camera="head")
        self.assertEqual(observation["views"], ["head"])
        self.assertEqual(self.ctx.observation["model_image"].name, "cam_head.png")
        result = registry["find_object"].handler(self.ctx, observation_id="obs_1", name="cup")
        self.assertEqual(result["objects"][0]["views"], ["head"])
        self.assertEqual(self.ctx.model.find.call_count, 1)
        observe(self.ctx, "left_wrist", display_cameras=("head", "left_wrist"))
        paired = find_object(self.ctx, "obs_2", "cup", cameras=("head", "left_wrist"))
        self.assertEqual(self.ctx.model.find.call_count, 3)
        self.assertCountEqual(paired["objects"][0]["views"], ["head", "left_wrist"])

    def test_tools_reject_observations_after_motion_or_replacement(self):
        self.masks["head"] = (28, 20, 37, 29)
        observe(self.ctx, "head")
        self.find_cups()
        measure_object(self.ctx, "obj_1")
        self.ctx.playback = SimpleNamespace(steps=1)
        with self.assertRaisesRegex(ValueError, "重新调用 observe"):
            self.find_cups()
        with self.assertRaisesRegex(ValueError, "重新调用 observe"):
            measure_object(self.ctx, "obj_1")
        replacement = observe(self.ctx, "head")
        self.assertNotEqual(replacement["observation_id"], "obs_1")
        with self.assertRaisesRegex(ValueError, "最新的 observation_id"):
            self.find_cups()
        with self.assertRaisesRegex(ValueError, "当前观测"):
            measure_object(self.ctx, "obj_1")
