"""CPU motion planning for the public dual ARX X5 description.

Inputs are observed joint positions (radians), world-from-link6 poses and
optional observed world points (metres). Neither the target object nor a
carried payload is modelled. The other arm and scene are held stationary.
Sphere and sampled-path checks are approximate. They do not certify clearance
from missing surfaces, tracking error, contact forces or robot dynamics.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist
from scipy.spatial.transform import Rotation


_ROOT = Path(__file__).resolve().parents[3] / "3_benchmark" / "RoboDojo"
_ARMS = ("left_arm", "right_arm")
_HZ = 25
_SPEED = 2.0  # chosen joint speed cap in rad/s, below the URDF velocity limits
_RESOLUTION = 0.008  # approximate sphere travel per collision sample, metres
_CLEARANCE = 0.003  # arm-to-arm and arm-to-point gap in metres


def _origin(joint):
    origin = joint.find("origin")
    pose = np.eye(4)
    pose[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
    rpy = np.fromstring(origin.get("rpy"), sep=" ")
    pose[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    return pose


def _pose(goal):
    pose = np.asarray(goal, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Each goal must be a finite 4x4 world_from_link6 pose")
    rot = pose[:3, :3]
    if not (
        np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
        and np.allclose(rot.T @ rot, np.eye(3), atol=1e-4)
        and np.linalg.det(rot) > 0
    ):
        raise ValueError("Goal must be a rigid transform")
    return pose


def _joint_vector(q):
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.size != 6 or not np.isfinite(q).all():
        raise ValueError("Expected six finite arm joint positions")
    return q


class _CollisionCheck:
    """Per-request collision checks with mutually exclusive failure counts.

    At an endpoint we keep all IK branches alive until each fails one test.
    The last test to eliminate the remaining branches explains that endpoint.
    Path diagnostics instead record the first blocked sample of each rejected
    edge. These are observations about the bounded search, not a proof that
    an obstacle blocks every possible path.
    """

    _reasons = (None, "ik", "self_collision", "other_arm", "scene")

    def __init__(self, planner, arm, robot, scene):
        self.planner = planner
        self.arm = arm
        self.local = robot[arm][1]
        self.scene = scene
        self.path_blockers = set()
        other = _ARMS[1 - _ARMS.index(arm)]
        q, local = robot[other]
        self.stationary = planner._centers(other, q[None], local)[0]
        self.gap = planner._radius + _CLEARANCE
        # Reject distant pairs by conservative bounding boxes. Keep a small
        # rounding pad and run the original exact distances for nearby pairs.
        pad = planner._radius[:, None]
        self.lo = (self.stationary - pad).min(axis=0) - self.gap[:, None] - 1e-9
        self.hi = (self.stationary + pad).max(axis=0) + self.gap[:, None] + 1e-9
        if scene is not None:
            self.scene_lo = scene.mins - self.gap[:, None] - 1e-9
            self.scene_hi = scene.maxes + self.gap[:, None] + 1e-9

    def _codes(self, q):
        p = self.planner
        codes = (~((q >= p.lower) & (q <= p.upper)).all(axis=1)).astype(np.uint8)
        centers = p._centers(self.arm, q, self.local)
        # pdist only materialises one row of distances at a time. Expanding
        # both ends of all sphere pairs for the entire path used several MB.
        self_clear = np.fromiter(
            ((pdist(row, "sqeuclidean") > p._pair_limits).all() for row in centers),
            dtype=bool, count=len(centers),
        )
        codes[(codes == 0) & ~self_clear] = 2
        if codes.all():
            return codes
        nearby = ((centers >= self.lo) & (centers <= self.hi)).all(axis=2)
        rows, ids = np.nonzero(nearby & (codes == 0)[:, None])
        if len(rows):
            inter = cdist(centers[rows, ids], self.stationary, "sqeuclidean")
            codes[rows[(inter <= p._inter_dist2[ids]).any(axis=1)]] = 3
        if self.scene is not None:
            nearby = ((centers >= self.scene_lo) & (centers <= self.scene_hi)).all(axis=2)
            rows, ids = np.nonzero(nearby & (codes == 0)[:, None])
            if len(rows):
                bound = np.nextafter(self.gap.max(), np.inf)
                nearest = self.scene.query(centers[rows, ids], distance_upper_bound=bound)[0]
                codes[rows[nearest <= self.gap[ids]]] = 4
        return codes

    def __call__(self, q):
        return self._codes(q) == 0

    def endpoint(self, q):
        codes = self._codes(q)
        return self._reasons[codes.max()] if codes.all() else None

    def path_clear(self, q):
        codes = self._codes(q)
        failed = np.flatnonzero(codes)
        if not len(failed):
            return True
        self.path_blockers.add(self._reasons[codes[failed[0]]])
        return False


class X5Planner:
    """Independent, deterministic planning from robot description and observations."""

    def __init__(self):
        assets = _ROOT / "Assets" / "Robots" / "x5"
        robots = yaml.safe_load((_ROOT / "env_cfg/robot/dual_x5.yml").read_text())
        self._bases = {}
        for arm, robot in zip(_ARMS, robots["robots"]):
            pose = np.eye(4)
            pose[:3, 3] = robot["default_root_pos"]
            quat = np.roll(robot["default_root_rot"], -1)  # wxyz -> xyzw
            pose[:3, :3] = Rotation.from_quat(quat).as_matrix()
            self._bases[arm] = pose
        joints = {j.get("name"): j for j in ET.parse(assets / "X5A.urdf").findall("joint")}
        chain = [joints[f"joint{i}"] for i in range(1, 7)]
        self._origins = np.stack([_origin(j) for j in chain])
        # d5.z and d6.z cancel because joint5 rotates around Z. Bound
        # link6 distance from the shoulder axis before solving full IK.
        d1, d2, d3, d4, d5, d6 = self._origins[:, :3, 3]
        self._shoulders = {
            arm: base[:3, 3] + base[:3, 2] * (d1[2] + d2[2]) for arm, base in self._bases.items()
        }
        self._reach = sum(np.linalg.norm(d) for d in (d2[:2], d3, d4, d5[:2], d6[:2])) + 1e-4
        self._axes = np.array([np.fromstring(j.find("axis").get("xyz"), sep=" ") for j in chain])
        self.lower, self.upper, velocity = np.array(
            [[float(j.find("limit").get(k)) for j in chain] for k in ("lower", "upper", "velocity")]
        )
        self._speed = np.minimum(velocity, _SPEED)
        model = yaml.safe_load((assets / "curobo.yml").read_text())["robot_cfg"]["kinematics"]
        self._acceleration = np.asarray(model["cspace"]["max_acceleration"][:6])
        self._load_spheres(joints, model)

    def _load_spheres(self, joints, model):
        # Flatten the fixed wrist attachments into link6. The public sphere
        # model omits fingers and uses sparse 2 mm samples for the shoulder.
        # Approximate these three collision meshes with local spheres in mm.
        mount = _origin(joints["hand_to_camera_mount"])
        fixed = {"camera_base": mount, "camera": mount @ _origin(joints["camera_joint"])}
        shoulder = [
            (0, 0, 9, 27),
            (0, 29, 11, 27),
            (0, -29, 11, 27),
            (20, 30, 36, 26),
            (20, -30, 36, 26),
        ]
        finger = [(-5, -2, z, 22) for z in (-18, 0, 18)] + [
            (15, -10, -14, 18),
            (15, -10, 10, 17),
            (34, -13, -4, 20),
            (51, -18, -1, 15),
            (62, -22, 0, 11),
        ]
        names = ["base_link"] + [f"link{i}" for i in range(1, 7)]
        parents, spheres, labels = [], [], []
        for name, spec in model["collision_spheres"].items():
            block = np.asarray([[*s["center"], s["radius"]] for s in spec])
            if name == "link1":
                block = np.asarray(shoulder) * 1e-3
            if name in fixed:
                pose = fixed[name]
                block[:, :3] = block[:, :3] @ pose[:3, :3].T + pose[:3, 3]
            parents.extend([6 if name in fixed else names.index(name)] * len(block))
            labels.extend([name] * len(block))
            spheres.extend(block)
        self._finger_start = len(spheres)
        for i, sign in [(7, 1), (8, -1)]:
            joint = joints[f"joint{i}"]
            block = np.asarray(finger) * 1e-3
            block[:, 1] *= sign
            block[:, :3] += _origin(joint)[:3, 3]
            parents.extend([6] * len(block))
            labels.extend(["link6"] * len(block))
            spheres.extend(block)
        self._finger_axis = np.repeat([1, -1], len(finger))
        self._open = float(joints["joint7"].find("limit").get("upper"))
        self._parents = np.array(parents)
        self._local = np.asarray(spheres)[:, :3]
        self._radius = np.asarray(spheres)[:, 3]
        self._inter_dist2 = (self._radius[:, None] + self._radius + _CLEARANCE) ** 2
        ignore = model["self_collision_ignore"]
        self._i, self._j = np.array(
            [
                (i, j)
                for i, a in enumerate(labels)
                for j, b in enumerate(labels)
                if i < j and a != b and a not in ignore[b] and b not in ignore[a]
            ]
        ).T
        buffer = np.asarray([model["self_collision_buffer"][link] for link in labels])
        self_r = np.maximum(self._radius + buffer / 2, 0)
        self._self_dist2 = (self_r[self._i] + self_r[self._j]) ** 2
        # scipy.pdist returns the flattened strict upper triangle. Negative
        # limits exempt exactly the pairs ignored in the public robot model.
        pair_limits = np.full((len(labels), len(labels)), -1.0)
        pair_limits[self._i, self._j] = self._self_dist2
        self._pair_limits = pair_limits[np.triu_indices(len(labels), k=1)]

    def _frames(self, arm, q):
        if arm not in self._bases:
            raise ValueError(f"Unknown arm {arm!r}")
        frames = np.empty((len(q), 7, 4, 4))
        frames[:, 0] = self._bases[arm]
        vectors = (q[:, :, None] * self._axes).reshape(-1, 3)
        rotations = Rotation.from_rotvec(vectors).as_matrix().reshape(len(q), 6, 3, 3)
        for i, origin in enumerate(self._origins):
            child = frames[:, i + 1]
            child[:] = frames[:, i] @ origin
            child[:, :3, :3] = child[:, :3, :3] @ rotations[:, i]
        return frames

    def fk(self, arm, q):
        """Return the exact URDF world_from_link6 pose at six arm angles."""
        return self._frames(arm, _joint_vector(q)[None])[0, 6]

    def _read_state(self, state):
        result = {}
        for arm in _ARMS:
            key = arm + "_joint_state"
            if key not in state:
                raise ValueError(f"Missing observed {key}")
            observed = np.asarray(state[key], dtype=float).reshape(-1)
            q = _joint_vector(observed[:6])
            if np.any(q < self.lower - 1e-6) or np.any(q > self.upper + 1e-6):
                raise ValueError(f"{arm} joint state outside URDF limits")
            # Six-joint observations carry no prismatic positions. In that
            # case model the fully opened hand. Accept joint7/8 in metres.
            fingers = observed[6:] if observed.size == 8 else np.full(2, self._open)
            if not np.isfinite(fingers).all():
                raise ValueError(f"Invalid {arm} finger positions")
            local = self._local.copy()
            local[self._finger_start :, 1] += self._finger_axis * np.repeat(
                np.clip(fingers, 0, self._open), len(self._finger_axis) // 2
            )
            result[arm] = (np.clip(q, self.lower, self.upper), local)
        return result

    def _centers(self, arm, q, local):
        frames = self._frames(arm, q)[:, self._parents, :3]
        return np.einsum("bnij,nj->bni", frames[..., :3], local) + frames[..., 3]

    def without_robot(self, state, points):
        """Remove nonfinite points and estimated current robot surfaces from a world cloud.

        Real surfaces touching a robot sphere may also be removed. No semantic
        masks, simulator geometry or object poses are used.
        """
        cloud = np.asarray(points, dtype=float)
        if cloud.ndim != 2 or cloud.shape[1] != 3:
            raise ValueError("Expected an (N, 3) world point cloud")
        cloud = cloud[np.isfinite(cloud).all(axis=1)]
        if not len(cloud):
            return cloud
        tree = cKDTree(cloud)
        keep = np.ones(len(cloud), dtype=bool)
        for arm, (q, local) in self._read_state(state).items():
            centers = self._centers(arm, q[None], local)[0]
            for ids in tree.query_ball_point(centers, self._radius + 0.005):
                keep[ids] = False
        return cloud[keep]

    def _ik(self, arm, goal, seed):
        """Solve both shoulder, wrist and elbow branches, nearest turns first.

        Replacing the two URDF roll offsets ±3.1416 by ±pi for the analytic
        decomposition gives R = Rz(q1) Ry(h) Rz(v) Rx(q6), h=q2-q3-q4,
        v=-q5. Check each solution using the original, unrounded URDF.
        """
        base = self._bases[arm]
        rotation = base[:3, :3].T @ goal[:3, :3]
        p = base[:3, :3].T @ (goal[:3, 3] - base[:3, 3])
        d1, d2, d3, d4, d5, d6 = self._origins[:, :3, 3]
        a, b = -d3[0], math.hypot(d4[0], d4[2])
        tilt = math.atan2(d4[2], d4[0])
        # The offsets d5.z and d6.z cancel. Remove the remaining hand offset.
        x, y, z = p - d1 - d6[0] * rotation[:, 0]
        rho = x * x + y * y - d5[1] ** 2
        if rho < -1e-8:
            return np.empty((0, 6))
        solutions = []
        for radial in (math.sqrt(max(0, rho)), -math.sqrt(max(0, rho))):
            q1 = math.atan2(y, x) - math.atan2(-d5[1], radial)
            u = Rotation.from_euler("z", -q1).as_matrix() @ rotation
            cv = math.hypot(u[0, 0], u[2, 0])
            if cv < 3e-5:  # wrist singularity, pitch is a free parameter
                pitches = seed[1] - seed[2] - seed[3] + np.arange(32) * (math.pi / 16)
                wrists = []
                v = math.copysign(math.pi / 2, u[1, 0])
                for h in pitches:
                    residual = Rotation.from_euler("yz", [-h, -v]).as_matrix() @ u
                    wrists.append((h, v, math.atan2(residual[2, 1], residual[2, 2])))
            else:
                wrists = [
                    (
                        math.atan2(-s * u[2, 0], s * u[0, 0]),
                        math.atan2(u[1, 0], s * cv),
                        math.atan2(-s * u[1, 2], s * u[1, 1]),
                    )
                    for s in (1, -1)
                ]
            for h, v, q6 in wrists:
                # Represent planar coordinates by x - i*z. Then
                # w = exp(i*q2) * (-a + b * exp(i*(tilt - q3))).
                w = complex(radial - d2[0], d2[2] - z) - d5[0] * np.exp(1j * h)
                cosine = (a * a + b * b - abs(w) ** 2) / (2 * a * b)
                if abs(cosine) > 1.0001:
                    continue
                elbow = math.acos(max(-1, min(1, cosine)))
                for theta in (elbow, -elbow):
                    q2 = np.angle(w) - np.angle(-a + b * np.exp(1j * theta))
                    q3 = tilt - theta
                    solutions.append([q1, q2, q3, q2 - q3 - h, -v, q6])
        if not solutions:
            return np.empty((0, 6))
        q = np.asarray(solutions)
        turns = np.rint((seed - q) / math.tau)
        # Rounding of the fixed rolls can put an otherwise feasible angle
        # just beyond a stop. Project back, then require the same FK accuracy.
        low = np.ceil((self.lower - 1e-4 - q) / math.tau)
        high = np.floor((self.upper + 1e-4 - q) / math.tau)
        q += math.tau * np.clip(turns, low, high)
        q = np.clip(q[(low <= high).all(axis=1)], self.lower, self.upper)
        if not len(q):
            return q
        actual = self._frames(arm, q)[:, 6]
        delta = actual - goal
        valid = (np.linalg.norm(delta[:, :3, 3], axis=1) < 0.0001) & (
            np.linalg.norm(delta[:, :3, :3], axis=(1, 2)) < 0.0002
        )
        q = q[valid]
        return q[np.argsort(np.linalg.norm(q - seed, axis=1))]

    def _scene(self, state, background):
        if background is None:
            return None
        points = self.without_robot(state, background)
        return cKDTree(points) if len(points) else None

    def _checker(self, arm, robot, scene):
        return _CollisionCheck(self, arm, robot, scene)

    @staticmethod
    def _path_clear(path, clear):
        # Subdivide even between controller samples. The conservative lever
        # lengths bound displacement by the sum of angular changes times reach.
        levers = np.array([0.85, 0.81, 0.55, 0.32, 0.28, 0.19])
        travel = np.abs(np.diff(path, axis=0)) @ levers
        steps = np.maximum(1, np.ceil(travel / _RESOLUTION).astype(int))
        ends = np.cumsum(steps)
        samples = np.arange(ends[-1])
        edge = np.searchsorted(ends, samples, side="right")
        t = (1 - (ends[edge] - samples - 1) / steps[edge])[:, None]
        dense = (1 - t) * path[edge] + t * path[edge + 1]
        return all(clear.path_clear(dense[i : i + 96]) for i in range(0, len(dense), 96))

    def _time(self, knots):
        """Rest-to-rest quintic time law, sampled and bounded at 25 Hz."""
        delta = np.abs(np.diff(knots, axis=0)).sum(axis=0)
        duration = max(
            (1.875 * delta / self._speed).max(), np.sqrt(5.78 * delta / self._acceleration).max()
        )
        spline = CubicSpline(np.linspace(0, 1, len(knots)), knots)
        ticks = max(1, math.ceil(_HZ * duration))
        for _ in range(8):
            t = np.linspace(0, 1, ticks + 1)
            q = spline(t ** 3 * (10 + t * (-15 + 6 * t)))
            q[0], q[-1] = knots[0], knots[-1]
            vel = np.diff(q, axis=0) * _HZ
            acc = np.diff(vel, axis=0, prepend=np.zeros((1, 6)), append=np.zeros((1, 6))) * _HZ
            # Reserve half the acceleration at a join for the next segment.
            acc[[0, -1]] *= 2
            factor = max(
                np.max(np.abs(vel) / self._speed),
                math.sqrt(np.max(np.abs(acc) / self._acceleration)),
            )
            if factor <= 1.000001:
                return q
            ticks = math.ceil(ticks * factor * 1.02)
        raise ValueError("Could not time trajectory within joint motion bounds")

    def _straight(self, arm, q, start, goal, clear):
        """Track a short, constant-orientation segment by continuous IK."""
        if np.array_equal(start, goal):
            return q[None].copy()
        distance = np.linalg.norm(goal[:3, 3] - start[:3, 3])
        knots = [q]
        for t in np.linspace(0, 1, max(2, math.ceil(distance / 0.01) + 1))[1:]:
            waypoint = (1 - t) * start + t * goal
            choices = self._ik(arm, waypoint, knots[-1])
            if not len(choices) or np.max(np.abs(choices[0] - knots[-1])) > 0.5:
                return None  # unreachable or discontinuous branch
            knots.append(choices[0])
        path = self._time(knots)
        poses = self._frames(arm, path)[:, 6]
        t = np.linspace(0, 1, len(path))
        s = t ** 3 * (10 + t * (-15 + 6 * t))
        desired = start[None] + s[:, None, None] * (goal - start)[None]
        error = poses - desired
        if (
            np.max(np.linalg.norm(error[:, :3, 3], axis=1)) > 0.001
            or np.max(np.linalg.norm(error[:, :3, :3], axis=(1, 2))) > 0.003
        ):
            return None
        return path[1:] if self._path_clear(path, clear) else None

    def _detour(self, start, end, clear):
        """Bounded bidirectional RRT-Connect search and shortcutting."""
        rng = np.random.default_rng(0)
        low = np.maximum(np.minimum(start, end) - 1.4, self.lower)
        high = np.minimum(np.maximum(start, end) + 1.4, self.upper)

        def extend(tree, target):
            nodes, parents = tree
            index = np.argmin(np.linalg.norm(np.asarray(nodes) - target, axis=1))
            diff = target - nodes[index]
            step = min(1.0, 0.36 / max(1e-12, np.linalg.norm(diff)))
            new = nodes[index] + diff * step
            if not self._path_clear(np.array([nodes[index], new]), clear):
                return None
            nodes.append(new)
            parents.append(index)
            return step == 1

        def trace(tree):
            nodes, parents = tree
            result = []
            index = len(nodes) - 1
            while index != -1:
                result.append(nodes[index])
                index = parents[index]
            return result

        trees = [([start], [-1]), ([end], [-1])]
        for i in range(96):
            a, b = trees if i % 2 == 0 else reversed(trees)
            if extend(a, rng.uniform(low, high)) is None:
                continue
            while True:
                reached = extend(b, a[0][-1])
                if reached is None:
                    break
                if reached:
                    route = trace(trees[0])[::-1] + trace(trees[1])[1:]
                    segments = []
                    j = 0
                    while j < len(route) - 1:
                        k = len(route) - 1
                        while k > j and not self._path_clear(np.array([route[j], route[k]]), clear):
                            k -= 1
                        if j == k:
                            return None
                        segments.append(self._time([route[j], route[k]])[1:])
                        j = k
                    path = np.vstack([start, *segments])
                    return path[1:] if self._path_clear(path, clear) else None
        return None

    @staticmethod
    def _local_move(start, end):
        return (
            np.linalg.norm(end[:3, 3] - start[:3, 3]) <= 0.20
            and np.linalg.norm(end[:3, :3] - start[:3, :3]) < 0.0002
        )

    def _track(self, arm, q, pose, goals, clear):
        segments = []
        for goal in goals:
            line = self._straight(arm, q, pose, goal, clear)
            if line is None:
                return None
            segments.append(line)
            q, pose = line[-1], goal
        return segments

    def _group(self, arm, q, goals, clear):
        # Find a branch that supports the following straight segments before
        # committing to a free-space transit to the first pose.
        start = self.fk(arm, q)
        if self._local_move(start, goals[0]):
            segments = self._track(arm, q, start, goals, clear)
            if segments is not None:
                return segments
        if np.allclose(start, goals[0], atol=1e-7, rtol=0):
            choices = q[None]
        else:
            choices = self._ik(arm, goals[0], q)
        if not len(choices):
            raise ValueError("No inverse kinematics solution within X5 joint limits")
        detours = []
        valid = clear(choices)
        if not valid.any():
            raise ValueError(f"Endpoint collision ({clear.endpoint(choices)})")
        for target in choices[valid]:
            tail = self._track(arm, target, goals[0], goals[1:], clear)
            if tail is None:
                continue
            path = self._time([q, target])
            if self._path_clear(path, clear):
                return [path[1:], *tail]
            detours.append((target, tail))
        for target, tail in detours[:2]:
            path = self._detour(q, target, clear)
            if path is not None:
                return [path, *tail]
        reason = self._endpoint_failure(arm, q, goals[1:], clear)
        if reason:
            raise ValueError(f"Endpoint failed IK or collision checks ({reason})")
        blockers = ", ".join(sorted(clear.path_blockers)) or "no continuous IK branch"
        raise ValueError(f"No collision-free X5 path found (path checks: {blockers})")

    def plan(self, state, arm, goals, background=None):
        """Plan one (T, 6) radian array per world_from_link6 goal at 25 Hz.

        Each array excludes the segment's start and includes the terminal
        command. An identical goal gives one hold command. Successive poses
        with matching orientation within 20 cm specify a straight segment.
        Other transitions use free-space joint motion. A ValueError reports
        invalid inputs or failure of the bounded search. No partial plan is
        returned. The optional (N, 3) background excludes the target.
        """
        if arm not in _ARMS:
            raise ValueError(f"Unknown X5 arm {arm!r}")
        goals = [_pose(goal) for goal in goals]
        robot = self._read_state(state)
        q = robot[arm][0]
        clear = self._checker(arm, robot, self._scene(state, background))
        reason = clear.endpoint(q[None])
        if reason:
            raise ValueError(f"Observed X5 configuration is in collision ({reason})")
        return self._plan(arm, q, goals, clear)

    def _plan(self, arm, q, goals, clear):
        paths = []
        i = 0
        while i < len(goals):
            clear.path_blockers.clear()
            j = i + 1
            while j < len(goals) and self._local_move(goals[j - 1], goals[j]):
                j += 1
            try:
                group = self._group(arm, q, goals[i:j], clear)
            except ValueError as exc:
                raise ValueError(f"Goal group [{i}:{j}] failed: {exc}") from exc
            paths.extend(group)
            q = paths[-1][-1]
            i = j
        return paths

    def _endpoint_failure(self, arm, q, goals, clear):
        """Require at least one collision-free branch per pose, before path search."""
        if any(np.linalg.norm(g[:3, 3] - self._shoulders[arm]) > self._reach for g in goals):
            return "ik"
        choices = [self._ik(arm, goal, q) for goal in goals]
        if any(not len(branches) for branches in choices):
            return "ik"
        for branches in choices:
            reason = clear.endpoint(branches)
            if reason:
                return reason
        return None

    def plan_candidates(self, state, ordered_pairs, arm="auto", background=None):
        """Return the first complete plan in rank order, sharing a single scene index.

        Each rejected arm/row contributes exactly one reason. Start and
        endpoint collisions distinguish self, opposite arm and background.
        Passing both endpoints does not establish branch continuity or path
        clearance. Run the full planner as well.
        """
        if arm not in (*_ARMS, "auto"):
            raise ValueError(f"Unknown X5 arm {arm!r}")
        robot = self._read_state(state)
        scene = self._scene(state, background)
        arms = _ARMS if arm == "auto" else (arm,)
        checks = {side: self._checker(side, robot, scene) for side in arms}
        start_failure = {side: check.endpoint(robot[side][0][None]) for side, check in checks.items()}
        failures = {"ik": 0, "scene": 0, "path": 0, "self_collision": 0, "other_arm": 0}
        path_blockers = set()
        for row, pair in enumerate(ordered_pairs):
            pregrasp, grasp = pair
            goals = [_pose(pregrasp), _pose(grasp)]
            order = sorted(
                arms, key=lambda side: np.linalg.norm(goals[1][:3, 3] - self._bases[side][:3, 3])
            )
            for side in order:
                q, clear = robot[side][0], checks[side]
                reason = start_failure[side] or self._endpoint_failure(side, q, goals, clear)
                if reason:
                    failures[reason] += 1
                    continue
                try:
                    segments = self._plan(side, q, goals, clear)
                except ValueError:
                    failures["path"] += 1
                    path_blockers.update(clear.path_blockers)
                    continue
                return row, side, segments, failures
        counts = ", ".join(f"{key}={value}" for key, value in failures.items())
        details = []
        for side, reason in start_failure.items():
            if reason:
                details.append(f"{side} start collision ({reason})")
        if path_blockers:
            details.append("blocked path samples: " + ", ".join(sorted(path_blockers)))
        detail = " " + ". ".join(details) if details else ""
        raise ValueError(f"No feasible plan after {sum(failures.values())} arm checks ({counts}){detail}")
