"""The fine check must clear an empty corner and keep real contacts along a path."""
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from check_scene_clearance import first_overlap, hull_boxes


class FingerEnvelopeTest(unittest.TestCase):
    def setUp(self):
        # A tapered convex finger with vertices only at the two ends.
        self.vertices = np.array([[x, sign * radius, z] for x, radius in ((0., .020), (.086, .004))
                                  for sign, z in product((-1, 1), (-.008, .008))])
        self.boxes = hull_boxes(self.vertices, 16)
        self.fingers = {"tip": (np.eye(4), np.array([.043, 0., 0.]), np.array([.043, .020, .008]), self.boxes)}

    def test_convex_interior_and_edges_covered_even_between_vertex_planes(self):
        self.assertEqual(len(self.boxes), 16)
        fraction = np.linspace(0, 1, 501)[:, None, None]
        edges = self.vertices[:4] * (1 - fraction) + self.vertices[4:] * fraction
        weights = np.random.default_rng(5).dirichlet(np.ones(len(self.vertices)), size=1000)
        points = np.vstack([edges.reshape(-1, 3), weights @ self.vertices])
        covered = np.zeros(len(points), dtype=bool)
        for center, half in self.boxes:
            covered |= (np.abs(points - center) <= half + 1e-12).all(axis=1)
        self.assertTrue(covered.all())
        self.assertEqual(len(hull_boxes(self.vertices[:4], 16)), 1)

    def test_obstacle_at_empty_corner_then_inside_tip_is_caught_before_endpoint(self):
        # The local Y coordinate of the obstacle is 15 mm at the first pose,
        # then 3 mm and finally 27 mm. Only the middle sample hits the finger.
        body = "/world/neighbor"
        def overlap(half, center, quat, record, stop):
            local = Rotation.from_quat(quat).inv().apply(np.array([.085, .015, 0]) - center)
            if (np.abs(local) <= half).all():
                record(NS(collision=body + "/part", rigid_body=body))

        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[:, 1, 3] = [0, .012, -.012]
        query = NS(overlap_box=overlap)
        carb = NS(Float3=lambda *a: np.array(a), Float4=lambda *a: np.array(a))
        def check(fingers, allowed=()):
            return first_overlap(query, [(), (), ()], (), poses, fingers, {"target": body},
                                 "/world/arm", "base", allowed)
        with patch.dict(sys.modules, {"carb": carb}):
            self.assertEqual(check({"tip": self.fingers["tip"][:3]})["first_overlap_index"], 0)
            result = check(self.fingers)
            self.assertEqual(result["first_overlap_index"], 1)
            self.assertEqual(result["hits"][0]["link"], "tip")
            self.assertFalse(check(self.fingers, {("tip", "target")})["hits"])
            self.assertTrue(check(self.fingers, {("other", "target")})["hits"])
