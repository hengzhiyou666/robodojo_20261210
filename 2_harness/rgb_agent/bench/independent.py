"""Paired CPU experiment for the incremental effect of observed background geometry.

From the repository root, with NumPy, SciPy and trimesh available:

    python3 -m pip install --target /tmp/independent-bullet --no-deps pybullet==3.2.7
    PYTHONPATH=/tmp/independent-bullet:2_harness python3 -m rgb_agent.bench.independent

This tests ranking only. Both arms receive idealized target-conditioned proposals.
Neither arm has to find a target, estimate depth from RGB or solve robot kinematics.
There are no recorded episodes, learned scores, reference poses or task assets.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib.metadata import version
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import pybullet as p
from scipy.stats import binomtest
import trimesh

from rgb_agent.grasp.scene import rank_grasps, score_sweeps


CLUTTER = (0, 1, 3, 5)
SHAPES = ("box", "cylinder")
FINGER = (0.012, 0.020, 0.064)  # full dimensions, metres
OPEN = 0.080
OFFSET = (OPEN + FINGER[0]) / 2
Z_FINAL = 0.007 + FINGER[2] / 2
STROKE = 0.090
LIFT = 0.100
HZ = 240
MIN_RISE = 0.065
MAX_PUSH = 0.015
HOLD_STEPS = HZ // 4


@dataclass(frozen=True)
class Body:
    kind: str
    size: tuple[float, float, float]
    xy: tuple[float, float]
    yaw: float

    def support(self, angle: float) -> float:
        """Distance to the vertical support plane with the given outward normal."""
        w, d, _ = self.size
        if self.kind == "cylinder":
            return w / 2
        a = angle - self.yaw
        return (w * abs(math.cos(a)) + d * abs(math.sin(a))) / 2

    def spawn(self) -> int:
        w, d, h = self.size
        if self.kind == "cylinder":
            shape = p.createCollisionShape(p.GEOM_CYLINDER, radius=w / 2, height=h)
            volume = math.pi * w**2 * h / 4
        else:
            shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=np.array(self.size) / 2)
            volume = w * d * h
        uid = p.createMultiBody(700 * volume, shape, basePosition=(*self.xy, h / 2 + 0.0002),
                                baseOrientation=p.getQuaternionFromEuler((0, 0, self.yaw)))
        p.changeDynamics(uid, -1, lateralFriction=0.8, restitution=0)
        return uid


def generate(seed, case, shape, count):
    # Independent streams keep the neutral tie-break independent of clutter.
    geom, clutter, order = map(np.random.default_rng, np.random.SeedSequence([seed, case]).spawn(3))
    w, d = geom.uniform(0.028, 0.052, 2)
    target = Body(shape, (w, w if shape == "cylinder" else d, geom.uniform(0.035, 0.070)),
                  tuple(geom.uniform(-0.012, 0.012, 2)), geom.uniform(-math.pi, math.pi))
    others = []
    for _ in range(1000):
        if len(others) == count:
            break
        kind = str(clutter.choice(SHAPES))
        w, d = clutter.uniform(0.022, 0.046, 2)
        size = (w, w if kind == "cylinder" else d, clutter.uniform(0.030, 0.085))
        yaw, angle = clutter.uniform(-math.pi, math.pi, 2)
        r = (target.support(angle) + Body(kind, size, (0, 0), yaw).support(angle)
             + clutter.uniform(0.003, 0.030))
        xy = tuple(np.array(target.xy) + r * np.array([math.cos(angle), math.sin(angle)]))
        body = Body(kind, size, xy, yaw)
        # Require pairwise separation along the line joining body centres.
        for other in others:
            dx, dy = np.subtract(other.xy, xy)
            a = math.atan2(dy, dx)
            if math.hypot(dx, dy) < body.support(a) + other.support(a) + 0.002:
                break
        else:
            others.append(body)
    if len(others) != count:
        raise RuntimeError("Could not place all bodies without overlap")
    n = 2 if shape == "box" else 8
    angles = target.yaw + order.permutation(n) * math.pi / n
    return [target, *others], angles


def reset(bodies):
    p.resetSimulation()
    p.setPhysicsEngineParameter(fixedTimeStep=1 / HZ, numSolverIterations=80,
                                deterministicOverlappingPairs=1)
    p.setGravity(0, 0, -9.81)
    table = p.createCollisionShape(p.GEOM_BOX, halfExtents=(0.5, 0.5, 0.02))
    p.createMultiBody(0, table, basePosition=(0, 0, -0.02))
    ids = [b.spawn() for b in bodies]
    if any(p.getClosestPoints(a, b, 0) for a, b in combinations(ids, 2)):
        raise RuntimeError("Initial overlap")
    for _ in range(HZ // 4):
        p.stepSimulation()
    return ids


def observe(target_id):
    """Single oblique orthographic depth view with a perfect target mask."""
    # Only first returns count. Masking target pixels leaves real occlusion holes.
    grid = np.arange(-0.112, 0.112, 0.002)
    x, y = np.meshgrid(grid, grid)
    end = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -0.01)))
    rays = p.rayTestBatch(end + [0.0, -0.18, 0.36], end, numThreads=1)
    return np.asarray([ray[3] for ray in rays if ray[0] not in (-1, target_id)]).reshape(-1, 3)


def proposals(xy, angles):
    # Local +Z points down, local X is the closing axis.
    poses = np.tile(np.eye(4), (len(angles), 1, 1))
    c, s = np.cos(angles), np.sin(angles)
    poses[:, 0, :2], poses[:, 1, :2] = np.c_[c, s], np.c_[s, -c]
    poses[:, 2, 2] = -1
    poses[:, :3, 3] = (*xy, Z_FINAL)
    return poses


def open_hand():
    return trimesh.util.concatenate([
        trimesh.creation.box(extents=FINGER).apply_translation((x, 0, 0))
        for x in (-OFFSET, OFFSET)
    ])


def choose(poses, cloud, mesh):
    """The only policy inputs are proposals, visible points and open-hand mesh."""
    neutral = np.zeros(len(poses))
    baseline = int(rank_grasps(neutral, neutral)[0])
    support = score_sweeps(poses, cloud, mesh, approach_m=STROKE)
    ranked = int(rank_grasps(neutral, support["risk"])[0])
    return baseline, ranked, {k: v.tolist() for k, v in support.items()}


def spawn_hand(pose):
    """Vertical slide with two symmetric force-limited prismatic jaws, no attachment."""
    finger = p.createCollisionShape(p.GEOM_BOX, halfExtents=np.array(FINGER) / 2)
    yaw = math.atan2(pose[1, 0], pose[0, 0])
    identity = [(0, 0, 0, 1)] * 3
    # Fingers have symmetric cross sections, so the Y/Z sign reversal between
    # the scoring frame and the upright physics frame leaves their volumes equal.
    uid = p.createMultiBody(
        baseMass=0, basePosition=pose[:3, 3] + [0, 0, STROKE],
        baseOrientation=p.getQuaternionFromEuler((0, 0, yaw)),
        linkMasses=[0.25, 0.08, 0.08], linkCollisionShapeIndices=[-1, finger, finger],
        linkVisualShapeIndices=[-1] * 3, linkParentIndices=[0, 1, 1],
        linkPositions=[(0, 0, 0), (-OFFSET, 0, 0), (OFFSET, 0, 0)],
        linkOrientations=identity, linkInertialFramePositions=[(0, 0, 0)] * 3,
        linkInertialFrameOrientations=identity, linkJointTypes=[p.JOINT_PRISMATIC] * 3,
        linkJointAxis=[(0, 0, 1), (1, 0, 0), (-1, 0, 0)])
    for link in (1, 2):
        p.changeDynamics(uid, link, lateralFriction=1.0, restitution=0)
    return uid


def positions(ids):
    return np.array([p.getBasePositionAndOrientation(uid)[0] for uid in ids])


def execute(bodies, pose, initial):
    """Score dynamics in a fresh replay. No measurements feed back to choose()."""
    ids = reset(bodies)
    np.testing.assert_allclose(positions(ids), initial, atol=1e-10, rtol=0)
    hand = spawn_hand(pose)
    peak = 0.0
    held_rise, contacts = [], []
    # Time in steps, slide displacement, inward jaw displacement.
    closed = OPEN / 2
    stages = [(168, -STROKE, 0), (144, -STROKE, closed),
              (180, LIFT - STROKE, closed), (120, LIFT - STROKE, closed)]
    z0 = x0 = 0
    for phase, (steps, z1, x1) in enumerate(stages):
        for step in range(1, steps + 1):
            t = (1 - math.cos(math.pi * step / steps)) / 2
            z, x = z0 + (z1 - z0) * t, x0 + (x1 - x0) * t
            p.setJointMotorControlArray(hand, (0, 1, 2), p.POSITION_CONTROL,
                                        targetPositions=(z, x, x), forces=(25, 6, 6))
            p.stepSimulation()
            delta = positions(ids) - initial
            if len(ids) > 1:
                peak = max(peak, float(np.linalg.norm(delta[1:], axis=1).max()))
            if phase == len(stages) - 1 and step > steps - HOLD_STEPS:
                held_rise.append(float(delta[0, 2]))
                touching = {c[3] for c in p.getContactPoints(hand, ids[0]) if c[9] > 0.01}
                contacts.append({1, 2} <= touching)
        z0, x0 = z1, x1
    lifted = min(held_rise) >= MIN_RISE and all(contacts)
    return dict(lifted=lifted, success=lifted and peak <= MAX_PUSH,
                min_rise_m=min(held_rise), bilateral_steps=sum(contacts), peak_push_m=peak)


def trial(seed, case, shape, count, mesh):
    bodies, angles = generate(seed, case, shape, count)
    ids = reset(bodies)
    initial = positions(ids)
    cloud = observe(ids[0])
    poses = proposals(bodies[0].xy, angles)
    a, b, support = choose(poses, cloud, mesh)
    baseline, ranked = (execute(bodies, poses[i], initial) for i in (a, b))
    if a == b and baseline != ranked:
        raise RuntimeError("Replay mismatch for identical actions")
    if count == 0 and (a != b or any(support["occupied_voxels"])):
        raise RuntimeError("Unexpected collision support in empty scene")
    return dict(case=case, shape=shape, neighbors=count, bodies=[asdict(x) for x in bodies],
                angles_rad=angles.tolist(), visible_points=len(cloud), **support,
                baseline=dict(index=a, **baseline), ranked=dict(index=b, **ranked))


def summary(rows):
    a = [r["baseline"] for r in rows]
    b = [r["ranked"] for r in rows]
    wins = sum(y["success"] and not x["success"] for x, y in zip(a, b))
    losses = sum(x["success"] and not y["success"] for x, y in zip(a, b))
    result = dict(n=len(rows), changed=sum(x["index"] != y["index"] for x, y in zip(a, b)),
                  wins=wins, losses=losses, delta_pp=100 * (wins - losses) / len(rows),
                  exact_p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0)
    for key, group in [("baseline", a), ("ranked", b)]:
        result[key] = dict(success=sum(r["success"] for r in group),
                           lifted=sum(r["lifted"] for r in group),
                           disturbed=sum(r["peak_push_m"] > MAX_PUSH for r in group))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--repeats", type=int, default=8, help="cases per shape and clutter level")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0:
        parser.error("Use positive repeats and a nonnegative seed")
    out = args.output or Path("6_runs") / datetime.now().strftime("independent_cloud_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    mesh = open_hand()
    rows = []
    client = p.connect(p.DIRECT)
    try:
        with (out / "trials.jsonl").open("w") as stream:
            for _ in range(args.repeats):
                for shape in SHAPES:
                    for count in CLUTTER:
                        row = trial(args.seed, len(rows), shape, count, mesh)
                        rows.append(row)
                        print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    finally:
        p.disconnect(client)
    report = dict(seed=args.seed, repeats=args.repeats, total=summary(rows),
                  by_neighbors={n: summary([r for r in rows if r["neighbors"] == n]) for n in CLUTTER},
                  by_shape={s: summary([r for r in rows if r["shape"] == s]) for s in SHAPES},
                  versions={name: version(name) for name in ("pybullet", "numpy", "trimesh", "scipy")},
                  min_rise_m=MIN_RISE, max_push_m=MAX_PUSH, hold_s=HOLD_STEPS / HZ,
                  scope="Ranking only. Ideal target proposals, single masked first-hit depth view, "
                        "two sliding fingers, dynamic primitives. No RGB inference or robot arm.")
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out, json.dumps(report["total"]))


if __name__ == "__main__":
    main()
