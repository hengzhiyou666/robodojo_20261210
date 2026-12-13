"""Synthetic pinhole cameras only. Run with python3 tests/test_rgb_cloud.py."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from rgb_agent.perception.cloud import _Frame, build_clouds, select_masks


def camera(shape=(56, 80), x=0.0, focal=80):
    h, w = shape
    pose = np.eye(4)
    pose[0, 3] = -x
    return {
        "rgb": np.zeros((h, w, 3), np.uint8),
        "K": np.array([[focal, 0, w // 2], [0, focal, h // 2], [0, 0, 1]]),
        "world_to_optical": pose,
        "source": "synthetic",
    }


def scene():
    # A 20 cm baseline shifts the foreground by 16 px and the table by 8 px.
    views = {"a": camera(), "b": camera(x=0.2)}
    depths = {key: np.full((56, 80), 2.0) for key in views}
    depths["a"][22:34, 32:48] = 1
    depths["b"][22:34, 16:32] = 1
    # A closer neighbour partly occludes the foreground when seen from b.
    depths["a"][22:34, 49:57] = 0.8
    depths["b"][22:34, 29:37] = 0.8
    return views, depths, {key: z == 1 for key, z in depths.items()}


class CloudTests(unittest.TestCase):
    def test_rotated_extrinsic_and_off_axis_z(self):
        view = camera((5, 7), focal=4)
        rotation = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        view["world_to_optical"][:3, :3] = rotation
        view["world_to_optical"][:3, 3] = -rotation @ [2, -1, 0.3]
        z = np.zeros((5, 7))
        z[2, 5] = 2
        target, background, _ = build_clouds({"a": view}, {"a": z}, {"a": z > 0})
        np.testing.assert_allclose(target, [[4, -1, -0.7]], atol=1e-6)
        self.assertEqual(background.shape, (0, 3))

    def test_unmasked_view_preserves_table_and_neighbour(self):
        views, depths, masks = scene()
        depths["b"][masks["b"]] += np.random.default_rng(0).uniform(
            -0.004, 0.004, size=masks["b"].sum()
        )
        target, background, stats = build_clouds(views, depths, {"a": masks["a"]})
        self.assertEqual(target.shape, (12 * 16, 3))
        self.assertTrue(np.all(target[:, 2] == 1))
        self.assertEqual(stats["per_view"]["b"]["reprojected_target_points"], 12 * 13)
        self.assertEqual(np.count_nonzero(background[:, 2] == 0.8), 2 * 12 * 8)
        expected_table = sum((z == 2).sum() for z in depths.values())
        self.assertEqual(np.count_nonzero(background[:, 2] == 2), expected_table)
        self.assertFalse(np.any(np.abs(background[:, 2] - 1) < 0.01))
        self.assertEqual(len(background), stats["background_points"])
        json.dumps(stats, allow_nan=False)

    def test_select_by_geometry_and_fuse(self):
        views, depths, masks = scene()
        candidates = [depths["b"] == 0.8, np.ones_like(masks["b"]), masks["b"]]
        chosen = select_masks(views, depths, "a", masks["a"], {"b": candidates})
        self.assertEqual(set(chosen), {"a", "b"})
        np.testing.assert_array_equal(chosen["b"], masks["b"])
        target, background, _ = build_clouds(views, depths, chosen)
        self.assertTrue(np.all(target[:, 2] == 1))
        self.assertTrue(np.all(background[:, 2] != 1))
        self.assertGreater(len(target), masks["a"].sum())

    def test_skip_ambiguous_or_inconsistent_views(self):
        views, depths, masks = scene()
        almost = masks["b"].copy()
        almost[22] = False
        chosen = select_masks(views, depths, "a", masks["a"], {"b": [almost, masks["b"]]})
        self.assertEqual(set(chosen), {"a"})
        depths["b"][masks["b"]] = 1.4
        chosen = select_masks(views, depths, "a", masks["a"], {"b": [masks["b"]]})
        self.assertEqual(set(chosen), {"a"})

    def test_different_depth_at_same_pixel_is_kept(self):
        z = np.ones((9, 9))
        z[4, 4] = 0.75
        views = {name: camera(z.shape) for name in ("a", "b", "c")}
        depths = {"a": z, "b": np.ones_like(z), "c": np.full_like(z, 0.5)}
        target, background, _ = build_clouds(views, depths, {"a": z < 1})
        np.testing.assert_allclose(target, [[0, 0, 0.75]])
        self.assertEqual(len(background), z.size * 3 - 1)

    def test_camera_facing_away_has_no_overlap(self):
        views, depths, masks = scene()
        views["b"]["world_to_optical"][:3, :3] = np.diag([-1, 1, -1])
        chosen = select_masks(views, depths, "a", masks["a"], {"b": [masks["b"]]})
        self.assertEqual(set(chosen), {"a"})
        _, _, stats = build_clouds(views, depths, chosen)
        self.assertEqual(stats["per_view"]["b"]["reprojected_target_points"], 0)

    def test_ignore_invalid_depth_and_isolated_spike_without_mutating_input(self):
        z = np.ones((9, 9))
        z[1, 1:5] = [np.nan, np.inf, 0, -1]
        z[5, 4] = 20
        original = z.copy()
        target, background, _ = build_clouds({"a": camera(z.shape)}, {"a": z}, {"a": np.ones_like(z)})
        self.assertEqual(len(target), z.size - 5)
        self.assertEqual(len(background), 0)
        self.assertTrue(np.all(target[:, 2] == 1))
        np.testing.assert_array_equal(z, original)

    def test_empty_depth_and_missing_view(self):
        views, depths, masks = scene()
        for depth_input in ({}, {"a": np.zeros_like(depths["a"])}):
            chosen = select_masks(views, depth_input, "a", masks["a"], {"b": [masks["b"]]})
            self.assertEqual(set(chosen), {"a"})
            target, background, stats = build_clouds(views, depth_input, chosen)
            for cloud in (target, background):
                self.assertEqual(cloud.shape, (0, 3))
                self.assertEqual(cloud.dtype, np.float32)
            self.assertEqual(stats["target_points"], 0)

    def test_voxel_limit_keeps_observations(self):
        z = np.ones((320, 320))
        views = {"a": camera(z.shape, focal=1000)}
        target, background, _ = build_clouds(views, {"a": z}, {})
        self.assertEqual(target.shape, (0, 3))
        self.assertGreater(len(background), 0)
        self.assertLessEqual(len(background), 100000)
        self.assertTrue(np.all(background[:, 2] == 1))

    def test_bounded_reprojection_agrees_with_dense_under_view_rotations(self):
        rng = np.random.default_rng(47)
        for _ in range(16):
            views, depths, masks = scene()
            rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            world = np.eye(4)
            world[:3, :3] = rot
            world[:3, 3] = rng.normal(size=3)
            for name, view in views.items():
                view["world_to_optical"] = view["world_to_optical"] @ world
                depths[name] *= rng.uniform(.995, 1.005, size=depths[name].shape)
            masks.pop("b")
            pruned = build_clouds(views, depths, masks)
            all_space = (np.full(3, -np.inf), np.full(3, np.inf))
            with patch.object(_Frame, "mask_bounds", return_value=all_space):
                dense = build_clouds(views, depths, masks)
            np.testing.assert_array_equal(pruned[0], dense[0])
            np.testing.assert_array_equal(pruned[1], dense[1])
            self.assertEqual(pruned[2], dense[2])

    def test_bounded_reprojection_keeps_half_pixel_and_depth_tolerance(self):
        view = camera(focal=120)
        z = np.full(view["rgb"].shape[:2], 1.0)
        mask = np.zeros_like(z, dtype=bool)
        mask[12, 14] = True
        frame = _Frame(view, z)
        lo, hi = frame.mask_bounds(mask, 0.01)
        rays = np.array([[x, y, 1.] for x in (13.5001, 14.4999)
                         for y in (11.5001, 12.4999)]) @ frame.rays.T
        samples = np.concatenate([rays * d for d in (0.98901, 1.01099)])
        hits, _, _ = frame.project(samples, rtol=.01)
        self.assertEqual(len(hits), len(samples))
        self.assertTrue(((lo <= samples) & (samples <= hi)).all())


if __name__ == "__main__":
    unittest.main()
