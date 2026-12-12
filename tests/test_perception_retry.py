"""Test one-frame SAM3 retry behavior without loading a model or simulator."""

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


class PerceptionRetryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.ctx = SimpleNamespace(model=SimpleNamespace(find=Mock(side_effect=self.segment)),
                                   log=Mock(), detections={}, playback=None)
        self.boxes = {}
        self.observe("obs_1")

    def observe(self, observation_id):
        directory = self.root / observation_id
        directory.mkdir()
        image, rgbd = directory / "head.png", directory / "head.npz"
        Image.new("RGB", (640, 480)).save(image)
        np.savez(rgbd, depth_m=np.full((480, 640), 0.8), world_to_camera_optical=np.eye(4),
                 intrinsic_matrix=np.array([[400., 0., 320.], [0., 400., 240.], [0., 0., 1.]]))
        self.ctx.observation = {
            "id": observation_id, "physics_steps": 0, "directory": directory,
            "preview": image, "model_image": image, "camera": "head",
            "views": {"head": {"image": image, "rgbd": rgbd}},
        }

    def segment(self, image_path, name, color, output_dir, *, camera):
        objects = []
        key = output_dir.name if image_path.name == "crop.png" else "full"
        with Image.open(image_path) as source:
            for index, box in enumerate(self.boxes.get(key, [])):
                mask = Image.new("L", source.size)
                mask.paste(255, box)
                mask.save(output_dir / f"mask_{index}.png")
                objects.append({"id": index, "score": 0.9, "box_xyxy": list(box)})
        return {"objects": objects, "camera": camera, "sam3_prompt": name}

    def test_empty_queries_cache_by_prompt_and_frame(self):
        self.assertEqual(find_object(self.ctx, "obs_1", "clip", "blue")["count"], 0)
        hit = find_object(self.ctx, "obs_1", " BLUE   clip ")
        self.assertTrue(hit["cached"])
        self.assertIn("blue clip", hit["hint"])
        self.assertEqual(self.ctx.model.find.call_count, 1)
        self.assertTrue(find_object(self.ctx, "obs_1", "clip")["crop_retry"])
        self.assertTrue(find_object(self.ctx, "obs_1", "clip")["cached"])
        self.assertNotIn("crop_retry", find_object(self.ctx, "obs_1", "clamp"))
        self.assertEqual(self.ctx.model.find.call_count, 5)
        self.observe("obs_2")
        self.assertTrue(find_object(self.ctx, "obs_2", "clip")["crop_retry"])
        self.assertEqual(self.ctx.model.find.call_count, 8)
        self.ctx.playback = SimpleNamespace(steps=1)
        with self.assertRaisesRegex(ValueError, "重新调用 observe"):
            find_object(self.ctx, "obs_2", "clip")

    def test_crop_masks_return_to_calibrated_frame_and_reuse_ids(self):
        self.boxes["1"] = [(248, 140, 260, 148)]
        result = find_object(self.ctx, "obs_1", "clip")
        self.assertEqual(result["objects"][0]["box_xyxy"], [504, 236, 516, 244])
        source = self.ctx.detections["obj_1"]["sources"]["head"]
        with Image.open(source["mask"]) as mask:
            self.assertEqual(mask.size, (640, 480))
            self.assertEqual(mask.getbbox(), (504, 236, 516, 244))
        np.testing.assert_allclose(source["cloud"][0].mean(axis=0), [0.38, 0, 0.8], atol=1e-9)
        directory = self.ctx.observation["directory"] / "find_1"
        data = json.loads((directory / "detections.json").read_text())
        self.assertEqual(directory / data["masks"]["obj_1"]["head"]["mask"], source["mask"])
        annotated = self.ctx.observation["model_image"]
        find_object(self.ctx, "obs_1", "other")
        cached = find_object(self.ctx, "obs_1", "clip")
        self.assertTrue(cached["cached"])
        self.assertEqual(cached["objects"], result["objects"])
        self.assertEqual(self.ctx.observation["model_image"], annotated)
        self.assertEqual(len(self.ctx.detections), 1)

    def test_overlapping_crops_deduplicate_and_discard_cut_edges(self):
        self.boxes.update({"0": [(310, 140, 330, 148), (375, 145, 384, 155)],
                           "1": [(54, 140, 74, 148), (131, 0, 150, 10)]})
        result = find_object(self.ctx, "obs_1", "clip")
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["objects"][0]["box_xyxy"], [310, 236, 330, 244])

    def test_full_view_hit_avoids_crops_and_errors_are_not_cached(self):
        self.ctx.model.find.side_effect = RuntimeError("offline")
        with self.assertRaisesRegex(ValueError, "offline"):
            find_object(self.ctx, "obs_1", "clip")
        self.ctx.model.find.side_effect = self.segment
        self.boxes["full"] = [(5, 10, 25, 20)]
        self.assertEqual(find_object(self.ctx, "obs_1", "clip")["count"], 1)
        self.assertTrue(find_object(self.ctx, "obs_1", "clip")["cached"])
        self.assertEqual(self.ctx.model.find.call_count, 2)
