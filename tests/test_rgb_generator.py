"""CPU checks for GraspMoE pose conversion and association with sweep scores."""

import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from rgb_agent.grasp import generator
from rgb_agent.grasp.generator import _points, _ranked_poses, _root_from_link6


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.roots = np.repeat(np.eye(4)[None], 2, axis=0)
        self.roots[0, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        self.roots[0, :3, 3] = [0.2, -0.1, 0.05]
        self.mesh = trimesh.creation.box(extents=[0.01, 0.01, 0.02])
        self.mesh.apply_translation([0, 0, 0.12])
        self.empty = np.empty((0, 3))

    def test_urdf_child_pose_uses_fixed_xyz_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gripper.urdf"
            joint = """<robot><joint name="world_joint" type="fixed">
                <parent link="world"/><child link="link6"/>
                <origin rpy="0 -1.57079632679 1.57079632679" xyz="0.01 0 0.02"/>
                </joint></robot>"""
            path.write_text(joint)
            pose = _root_from_link6(path)
            expected = [[0, -1, 0, 0.01], [0, 0, -1, 0], [1, 0, 0, 0.02], [0, 0, 0, 1]]
            np.testing.assert_allclose(pose, expected, atol=1e-9)
            path.write_text(joint.replace("link6", "wrong_link"))
            with self.assertRaises(ValueError):
                _root_from_link6(path)

    def test_sweep_uses_model_root_and_reorders_every_field(self):
        # A single point lies only in the middle of the first approach.
        obstacle = [[0.29, -0.1, 0.05]]
        mount = np.array(
            [[0, -1, 0, 0.01], [0, 0, -1, 0], [1, 0, 0, 0.02], [0, 0, 0, 1]]
        )
        result = _ranked_poses(
            self.roots, [0.9, 0.8], ["diff", "obb"], obstacle, self.mesh, mount
        )
        expected = self.roots[::-1] @ mount
        np.testing.assert_allclose(result["grasp_world"], expected)
        expected[0, 2, 3] -= 0.06
        expected[1, 0, 3] -= 0.06
        np.testing.assert_allclose(result["pregrasp_world"], expected)
        np.testing.assert_array_equal(result["source_id"], [1, 0])
        np.testing.assert_array_equal(result["occupied_voxels"], [0, 1])
        np.testing.assert_allclose(result["risk"], [0, 0.2])
        np.testing.assert_allclose(result["confidence"], [0.8, 0.9])

    def test_explicit_empty_background_ranks_by_confidence(self):
        result = _ranked_poses(
            self.roots, [0.5, 0.7], ["obb", "diff"], self.empty, self.mesh, np.eye(4)
        )
        np.testing.assert_array_equal(result["source_id"], [0, 1])
        np.testing.assert_array_equal(result["risk"], [0, 0])
        np.testing.assert_array_equal(result["grasp_world"], self.roots[::-1])

    def test_invalid_poses_and_scores_are_dropped_together(self):
        poses = np.repeat(np.eye(4)[None], 6, axis=0)
        poses[0, 0, 3] = np.inf
        poses[1, 0, 0] = -1
        poses[2, 1, 0] = 0.2
        poses[3, 3, 0] = 1
        scores = np.array([0.8, 0.9, 0.9, 0.7, np.nan, 0.5])
        tags = ["diff"] * 5 + ["obb"]
        result = _ranked_poses(poses, scores, tags, self.empty, self.mesh, np.eye(4))
        np.testing.assert_array_equal(result["source_id"], [1])
        np.testing.assert_allclose(result["confidence"], [0.5])
        scores[-1] = np.inf
        empty = _ranked_poses(poses, scores, tags, self.empty, self.mesh, np.eye(4))
        self.assertEqual(empty["grasp_world"].shape, (0, 4, 4))
        self.assertTrue(all(len(values) == 0 for values in empty.values()))

    def test_malformed_background_cannot_disable_risk_scoring(self):
        self.assertEqual(_points(self.empty, "background").shape, (0, 3))
        for invalid in ([], [[0, 0]], [[np.nan, 0, 0]]):
            with self.assertRaises(ValueError):
                _points(invalid, "background")

    def test_worker_reuses_weights_but_regenerates_and_rescores_every_cloud(self):
        # Simulate a model constructor that advances all three RNGs.
        torch_rng = random.Random()
        def draw():
            return (random.random() + np.random.rand() + torch_rng.random()) / 3

        def load(*args, **kwargs):
            draw()
            return SimpleNamespace(gripper=SimpleNamespace(collision_mesh=self.mesh))

        def infer(points, sampler, planner):
            self.assertEqual(planner, "graspmoe")
            return self.roots, [0.9 + draw() * 0.01, 0.8], ["diff", "obb"], None

        init, planner = Mock(side_effect=load), Mock(side_effect=infer)
        modules = {
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True),
                                     manual_seed=torch_rng.seed),
            "graspgenx._constants": SimpleNamespace(MIN_OBJECT_POINT_COUNT=1),
            "graspgenx.grasp_server": SimpleNamespace(GraspGenXSampler=init),
            "graspgenx.samplers": SimpleNamespace(run_planner_on_object=planner),
            "graspgenx.utils.point_cloud": SimpleNamespace(resample_point_cloud_fixed=None),
            "graspgenx.utils.checkpoint_io": SimpleNamespace(
                load_model_cfg=lambda *args: SimpleNamespace(data=SimpleNamespace(num_points=500))),
        }
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        generator._runtime.cache_clear()
        self.addCleanup(generator._runtime.cache_clear)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "release").mkdir()
            (root / generator.GRIPPER).mkdir()
            (root / generator.GRIPPER / "coll_mesh.obj").touch()
            modules["graspgenx"] = SimpleNamespace(get_gripper_descriptions_assets=lambda: root)
            with patch.dict(sys.modules, modules), patch.dict(os.environ), \
                    patch.multiple(generator, DESCRIPTIONS=root, WEIGHTS=root,
                                   _root_from_link6=lambda _: np.eye(4)):
                target = np.ones((20, 3))
                cold = generator.generate(target, self.empty, seed=19)
                other = generator.generate(target + 1, [[0.29, -0.1, 0.05]], seed=2)
                warm = generator.generate(target, self.empty, seed=19)
                init.assert_called_once()
                self.assertEqual(planner.call_count, 3)
                np.testing.assert_array_equal(planner.call_args_list[1].args[0], target + 1)
                self.assertEqual(list(other["source_id"]), [1, 0])
                self.assertEqual(list(cold["source_id"]), [0, 1])
                for key in cold:
                    np.testing.assert_array_equal(cold[key], warm[key])
