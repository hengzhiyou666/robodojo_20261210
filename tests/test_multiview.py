"""CPU tests for calibrated cross-view association and voxel fusion."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from tools.perception.multiview import fuse_clouds, match_views


def surface(x0=0.0, *, width=0.036, z=0.80):
    x, y = np.meshgrid(np.linspace(x0, x0 + width, 10), np.linspace(-0.014, 0.014, 8))
    return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, z)))


class TestMultiview(unittest.TestCase):
    def test_associates_matching_clouds_with_preferred_view_first(self):
        first = surface()
        second = surface(0.041)
        first_partial = first[first[:, 0] < 0.027] + [0.001, 0.001, -0.002]
        clouds = {
            "left_wrist": [second + [0.001, 0, 0], first_partial],
            "head": [first, second],
            "right_wrist": [first_partial, surface(0.18)],
        }
        self.assertEqual(match_views(clouds, "head"), [
            {"head": 0, "left_wrist": 1, "right_wrist": 0},
            {"head": 1, "left_wrist": 0},
            {"right_wrist": 1},
        ])
        self.assertEqual(list(match_views(clouds, "head")[0]), ["head", "left_wrist", "right_wrist"])

    def test_keeps_close_disjoint_objects_separate(self):
        # A 3 mm horizontal gap must not be closed by nearest-neighbor matching.
        clouds = {"head": [surface()], "left_wrist": [surface(0.039)]}
        self.assertEqual(match_views(clouds, "head"), [{"head": 0}, {"left_wrist": 0}])

    def test_ignores_a_broad_shared_table_spill(self):
        x, y = np.meshgrid(np.arange(-0.020, 0.125, 0.004), np.arange(-0.030, 0.031, 0.004))
        floor = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.765)))
        first = np.concatenate((surface(), floor))
        second = np.concatenate((surface(0.050), floor))
        clouds = {"head": [first], "left_wrist": [second, surface(0.001)]}
        self.assertEqual(match_views(clouds, "head"), [{"head": 0, "left_wrist": 1}, {"left_wrist": 0}])

    def test_refuses_ambiguous_duplicates_and_transitive_matches(self):
        duplicates = {"head": [surface(), surface()], "left_wrist": [surface()]}
        self.assertEqual(match_views(duplicates, "head"), [{"head": 0}, {"head": 1}, {"left_wrist": 0}])
        bridge = {"head": [surface()], "left_wrist": [surface(0.021)], "right_wrist": [surface(0.042)]}
        self.assertEqual(match_views(bridge, "head"), [{"head": 0}, {"left_wrist": 0}, {"right_wrist": 0}])

    def test_fusion_preserves_point_color_pairing_and_balances_density(self):
        head_points = np.array([[0.0100, 0.0101, 0.8001], [0.0200, 0.0100, 0.8000]])
        head_colors = np.array([[0, 40, 120], [220, 40, 0]], dtype=np.uint8)
        wrist_points = np.array([[0.0110, 0.0101, 0.8005]] * 200 + [[0.0300, 0.0100, 0.8000]])
        wrist_colors = np.array([[100, 220, 20]] * 200 + [[40, 80, 120]], dtype=np.uint8)
        points, colors = fuse_clouds([(head_points, head_colors), (wrist_points, wrist_colors)])
        np.testing.assert_allclose(points, [[0.0105, 0.0101, 0.8003], head_points[1], wrist_points[-1]])
        np.testing.assert_allclose(colors, [[50, 130, 70], head_colors[1], wrist_colors[-1]])

        exact_points, exact_colors = fuse_clouds([(head_points, head_colors)])
        self.assertIs(exact_points, head_points)
        self.assertIs(exact_colors, head_colors)
