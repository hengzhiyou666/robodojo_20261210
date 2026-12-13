"""Synthetic dual-X5 tabletop in PyBullet DIRECT, independent of any task simulator.

The two wrist cameras follow each arm's joint readings. Camera-to-world
transforms use local -Z forward, +Y up. Only RGB, calibration, instructions
and robot state leave observe(). The external evaluator measures lift via score().
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
import pybullet as p
import yaml
from PIL import Image
from pybullet_utils.bullet_client import BulletClient

from ..motion.kinematics import X5Planner
from ..perception.calibration import _public_rig

_ROOT = Path(__file__).resolve().parents[3] / "3_benchmark" / "RoboDojo"
_ASSETS = _ROOT / "Assets" / "Robots" / "x5"
_SIDES = ("left", "right")
_COLORS = {
    "red": (0.95, 0.09, 0.06),
    "green": (0.07, 0.80, 0.18),
    "blue": (0.07, 0.28, 0.99),
    "yellow": (1.0, 0.85, 0.02),
    "purple": (0.65, 0.14, 0.94),
    "orange": (1.0, 0.42, 0.03),
}
_W, _H, _FOV = 640, 480, 46
_SUBSTEPS = 20
_JOINTS = tuple(range(8))


def _arm_file(folder):
    # Bullet does not load GLB. Drop only the two fixed, visual-only camera
    # links, keeping all eight moving joints, STL meshes and inertias intact.
    tree = ElementTree.parse(_ASSETS / "X5A.urdf")
    for node in list(tree.getroot()):
        if node.get("name") in {"camera", "camera_base", "hand_to_camera_mount", "camera_joint"}:
            tree.getroot().remove(node)
    for mesh in tree.iter("mesh"):
        mesh.set("filename", str(_ASSETS / mesh.get("filename")))
    path = folder / "x5.urdf"
    tree.write(path)
    return str(path)


def _texture(folder, rng):
    # Reproducible grain and flecks for stereo correspondence on the tabletop.
    grain = rng.normal(0, 10, (512, 512, 1)) + rng.normal(0, 5, (512, 1, 1))
    pixels = np.clip(grain + [209, 187, 161], 0, 255).astype(np.uint8)
    path = folder / "grain.png"
    Image.fromarray(pixels).save(path)
    return str(path)


def _projection(k, near, far):
    """Map pinhole intrinsics to TinyRenderer, which flips v around H - 1."""
    projection = np.array([
        [2 * k[0, 0] / _W, 0, 1 - 2 * k[0, 2] / _W, 0],
        [0, 2 * k[1, 1] / _H, 2 * (k[1, 2] + 1) / _H - 1, 0],
        [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
        [0, 0, -1, 0],
    ])
    return projection.ravel(order="F").tolist()


class Rig:
    """Single seeded test scene. Commands are sampled at 25 Hz."""

    def __init__(self, seed=0, *, fixed_cameras=False):
        self.fixed_cameras = fixed_cameras
        self._sim = BulletClient(connection_mode=p.DIRECT)
        try:
            self._build(np.random.default_rng(seed))
        except BaseException:
            self.close()
            raise

    def _build(self, rng):
        sim = self._sim
        sim.setGravity(0, 0, -9.81)
        sim.setTimeStep(1 / (25 * _SUBSTEPS))
        sim.setPhysicsEngineParameter(numSolverIterations=100, enableFileCaching=0)
        config = yaml.safe_load((_ROOT / "env_cfg/robot/dual_x5.yml").read_text())
        top = config["robots"][0]["default_root_pos"][2]
        self._arms, self._command = {}, {}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            table = self._body(p.GEOM_BOX, [0, -0.1, top - 0.03], [1, 1, 1],
                               halfExtents=[0.65, 0.48, 0.03], mass=0)
            sim.changeVisualShape(table, -1, textureUniqueId=sim.loadTexture(_texture(folder, rng)))
            arm_file = _arm_file(folder)
            for side, robot in zip(_SIDES, config["robots"]):
                arm = sim.loadURDF(arm_file, robot["default_root_pos"],
                                   np.roll(robot["default_root_rot"], -1), useFixedBase=True)
                self._arms[side] = arm
                home = [0.23 if side == "left" else -0.23, 1.6, 1.5, -1.2, 0, 0]
                self._command[side] = np.array([*home, 1.0])
                for j, value in enumerate([*home, 0.044, 0.044]):
                    sim.resetJointState(arm, j, value)
                    if j >= 6:
                        sim.changeDynamics(arm, j, lateralFriction=1.4, frictionAnchor=1)
                    if j != 2:
                        sim.changeVisualShape(arm, j, rgbaColor=[0.15, 0.17, 0.20, 1])

        colors = rng.choice(list(_COLORS), 3, replace=False)
        shape = rng.choice(["cube", "cylinder"])
        self._instruction = f"Pick up the {colors[0]} {shape} from the table."
        x = rng.choice([-1, 1]) * rng.uniform(0.065, 0.145)
        y = rng.uniform(-0.165, -0.10)
        self._target = self._object(rng, shape, colors[0], x, y, top)
        for i, side in enumerate((-1, 1)):
            self._object(rng, ("cube", "cylinder")[i], colors[i + 1],
                         side * rng.uniform(0.16, 0.20), rng.uniform(-0.30, -0.27), top)

        self._setup_cameras(top)
        hold = self._state()
        for _ in range(7):
            self.step(hold)
        self._z0 = self._height()
        self._peak = self._z0

    def _setup_cameras(self, top):
        if self.fixed_cameras:
            # Preserve the earlier synthetic benchmark exactly, including its
            # vertical principal point and its three different tripod origins.
            self._tripods = {
                key: p.computeViewMatrix([dx, -0.84, top + 0.63], [0, -0.15, top + 0.04], [0, 0, 1])
                for key, dx in (("cam_head", 0), ("cam_left_wrist", -0.20), ("cam_right_wrist", 0.20))
            }
            self._tripod_projection = p.computeProjectionMatrixFOV(_FOV, _W / _H, 0.04, 3)
            f = _H * 0.5 / np.tan(np.deg2rad(_FOV / 2))
            self._tripod_k = np.array([[f, 0, _W / 2], [0, f, _H / 2 - 1], [0, 0, 1]])
            return
        self._robot = X5Planner()
        self._optics = {}
        for key, (pose, fx, fy) in _public_rig(_ASSETS, _ROOT).items():
            k = np.array([[fx * _W, 0, _W / 2], [0, fy * _H, _H / 2], [0, 0, 1]])
            near = 0.005 if key == "head" else 0.0001
            self._optics[key] = pose, k, _projection(k, near, 10.0)

    def _camera_views(self, state):
        if self.fixed_cameras:
            for name, view in self._tripods.items():
                yield name, view, self._tripod_projection, self._tripod_k
            return
        head, k, projection = self._optics["head"]
        yield "cam_head", np.linalg.inv(head).ravel(order="F").tolist(), projection, k
        mount, k, projection = self._optics["wrist"]
        for side in _SIDES:
            # Use the measured angles at exposure time, not the motor command.
            # The public URDF and robot_config.yml define the rigid sensor mount.
            ee = self._robot.fk(side + "_arm", state[side + "_arm_joint_state"])
            view = np.linalg.inv(ee @ mount).ravel(order="F").tolist()
            yield f"cam_{side}_wrist", view, projection, k

    def _body(self, kind, position, color, *, mass=0.055, yaw=0, **geometry):
        sim = self._sim
        collision = sim.createCollisionShape(kind, **geometry)
        if "height" in geometry:
            geometry["length"] = geometry.pop("height")
        visual = sim.createVisualShape(kind, rgbaColor=[*color, 1], **geometry)
        body = sim.createMultiBody(mass, collision, visual, position, p.getQuaternionFromEuler([0, 0, yaw]))
        sim.changeDynamics(body, -1, lateralFriction=1.0, spinningFriction=0.001, restitution=0)
        return body

    def _object(self, rng, shape, color, x, y, top):
        half = rng.uniform(0.024, 0.029)
        center = [x, y, top + half + 0.002]
        if shape == "cube":
            return self._body(p.GEOM_BOX, center, _COLORS[color], halfExtents=[half] * 3,
                              yaw=rng.uniform(-np.pi / 4, np.pi / 4))
        return self._body(p.GEOM_CYLINDER, center, _COLORS[color], radius=half * 0.87, height=2 * half)

    def _state(self):
        state = {}
        for side, arm in self._arms.items():
            joints = self._sim.getJointStates(arm, _JOINTS[:6])
            state[side + "_arm_joint_state"] = np.array([j[0] for j in joints], dtype=np.float32)
            # Public gripper state is the normalized last command.
            state[side + "_ee_joint_state"] = self._command[side][-1:].astype(np.float32)
        return state

    def observe(self):
        vision = {}
        state = self._state()
        for name, view, projection, k in self._camera_views(state):
            _, _, rgba, _, _ = self._sim.getCameraImage(
                _W, _H, view, projection, renderer=p.ER_TINY_RENDERER,
                flags=p.ER_NO_SEGMENTATION_MASK, lightDirection=[-2, -3, 6], shadow=0,
            )
            vision[name] = {
                "color": np.asarray(rgba, np.uint8).reshape(_H, _W, 4)[:, :, :3].copy(),
                "intrinsic_matrix": k.copy(),
                "extrinsic_matrix": np.linalg.inv(np.reshape(view, (4, 4), order="F")),
            }
        return {"extra_info": {"detailed_instruction": self._instruction},
                "vision": vision, "state": state}

    def step(self, action):
        """Drive ordinary position motors. Grasp and release depend on contact alone."""
        commands = {}
        for side in _SIDES:
            q = np.asarray(action[side + "_arm_joint_state"], dtype=float)
            g = np.asarray(action[side + "_ee_joint_state"], dtype=float)
            if q.shape != (6,) or g.shape != (1,) or not np.isfinite(q).all() or not 0 <= g[0] <= 1:
                raise ValueError(f"Invalid joint command for {side}")
            commands[side] = np.r_[q, g]
        for tick in range(1, _SUBSTEPS + 1):
            for side, arm in self._arms.items():
                start = self._command[side]
                target = start + (commands[side] - start) * (tick / _SUBSTEPS)
                # X5 gripper command range [-.010, .044] m, limited by URDF stops.
                finger = max(0.0, 0.054 * target[6] - 0.010)
                self._sim.setJointMotorControlArray(
                    arm, _JOINTS, p.POSITION_CONTROL, targetPositions=[*target[:6], finger, finger],
                    forces=[100] * 6 + [14, 14], positionGains=[0.25] * 8,
                )
            self._sim.stepSimulation()
        self._command = commands
        if hasattr(self, "_peak"):
            self._peak = max(self._peak, self._height())

    def _height(self):
        return self._sim.getBasePositionAndOrientation(self._target)[0][2]

    def score(self):
        """Evaluation only. Never forward these values as agent observations."""
        return {"rise_m": self._height() - self._z0, "peak_rise_m": self._peak - self._z0}

    def close(self):
        if self._sim is not None:
            self._sim.disconnect()
            self._sim = None
