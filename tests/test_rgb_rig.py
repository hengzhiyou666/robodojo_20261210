"""Checks confined to independent PyBullet sensors. No task environment or model."""
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
p = pytest.importorskip("pybullet", reason="independent camera tests need PyBullet")
from rgb_agent.bench.rig import Rig
from rgb_agent.perception.calibration import cameras_from_obs


def _move(rig, obs, side):
    cmd = {name: value.copy() for name, value in obs["state"].items()}
    signs = {"left": -1, "right": 1}
    key = side + "_arm_joint_state"
    for angle in np.linspace(0, .9, 16):
        cmd[key][0] = obs["state"][key][0] + signs[side] * angle
        rig.step(cmd)
    return rig.observe()


def _verify_mount(rig, obs, side):
    # Compare the camera against a separate forward kinematic implementation
    # in the independent physics engine. Use the URDF link, not its inertial frame.
    pos, quat = rig._sim.getLinkState(rig._arms[side], 5, computeForwardKinematics=True)[4:6]
    world_ee = np.eye(4)
    world_ee[:3, :3] = np.reshape(p.getMatrixFromQuaternion(quat), (3, 3))
    world_ee[:3, 3] = pos
    world_cam = obs["vision"][f"cam_{side}_wrist"]["extrinsic_matrix"]
    mount = np.linalg.inv(world_ee) @ world_cam
    np.testing.assert_allclose(mount[:3, 3], [.08484205, 0, .05093968], atol=1e-6)
    np.testing.assert_allclose(-mount[:3, 2], [.86600833, 0, -.50002957], atol=1e-5)


def test_moving_wrist_views_use_measured_arm_poses():
    with closing(Rig(99)) as rig:
        obs = rig.observe()
        assert list(obs["vision"]) == ["cam_head", "cam_left_wrist", "cam_right_wrist"]
        for name, view in obs["vision"].items():
            assert set(view) == {"color", "intrinsic_matrix", "extrinsic_matrix"}
            focal = 640 * (10 / 22.212 if name == "cam_head" else 13 / 20.955)
            np.testing.assert_allclose(view["intrinsic_matrix"],
                                       [[focal, 0, 320], [0, focal, 240], [0, 0, 1]])
        for side, other in (("left", "right"), ("right", "left")):
            before = obs["vision"]
            _verify_mount(rig, obs, side)
            obs = _move(rig, obs, side)
            _verify_mount(rig, obs, side)
            after = obs["vision"]
            for key in ("cam_head", f"cam_{other}_wrist"):
                np.testing.assert_allclose(before[key]["extrinsic_matrix"],
                                           after[key]["extrinsic_matrix"], atol=1e-4)
            key = f"cam_{side}_wrist"
            delta = after[key]["extrinsic_matrix"] - before[key]["extrinsic_matrix"]
            assert np.linalg.norm(delta[:3, 3]) > .20
            assert np.mean(before[key]["color"] != after[key]["color"]) > .1


def test_calibrated_pixel_matches_rendered_off_axis_marker():
    with closing(Rig(99)) as rig:
        obs = _move(rig, rig.observe(), "left")
        for key, view in cameras_from_obs(obs).items():
            uv = [410, 150]
            optical_point = np.linalg.solve(view["K"], [*uv, 1]) * .09
            world = np.linalg.solve(view["world_to_optical"], [*optical_point, 1])
            marker = rig._body(p.GEOM_SPHERE, world[:3], [1, 0, 1], mass=0, radius=.002)
            rgb = rig.observe()["vision"]["cam_" + key]["color"]
            rig._sim.removeBody(marker)
            red, green, blue = np.moveaxis(rgb, -1, 0)
            v, u = np.where((red > 70) & (green < 20) & (blue > 70))
            assert len(u) > 50
            np.testing.assert_allclose([u.mean(), v.mean()], uv, atol=.4)


def test_legacy_three_tripods_are_stationary():
    with closing(Rig(99, fixed_cameras=True)) as rig:
        obs = rig.observe()
        moved = _move(rig, obs, "left")
        for name, view in obs["vision"].items():
            np.testing.assert_array_equal(view["extrinsic_matrix"],
                                          moved["vision"][name]["extrinsic_matrix"])
            np.testing.assert_allclose(view["intrinsic_matrix"][1], [0, 565.4045678, 239])
