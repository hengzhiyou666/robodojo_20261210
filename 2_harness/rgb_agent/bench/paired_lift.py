"""Open-loop PyBullet execution of the frozen paired_grasps top picks.

From workspace root, using the saved independent experiments and pybullet 3.2.7:
  OPENBLAS_NUM_THREADS=1 PYTHONPATH=/tmp/independent-bullet:2_harness \
    python3 -B -m rgb_agent.bench.paired_lift
The default writes once to 6_runs/paired_grasps_test/lift.
Add --verify to recompute metrics from the saved per-step states without physics.
Use --output NEW_DIR for a fresh rerun.

A finite-force Cartesian stage moves the public X5 hand. Every action starts
above the scene and commands its original pregrasp and grasp poses, regardless
of obstacles. No feedback from the simulated scene changes these commands.
The objects are free dynamic bodies. There are no grasp constraints, object
resets or attachments. The stage is a proxy for a fixed-orientation wrist,
without arm reachability, self-collision, perception or task execution.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation
from scipy.stats import binomtest

from rgb_agent.bench.paired_grasps import HAND, OUT, Prism


ARMS = ("baseline", "ranked")
HZ, ITERATIONS = 240, 80
STAGES = {"lead_in": 480, "approach": 168, "close": 144, "lift": 192, "hold": 120}
SETTLE, LAST = 96, 60
LEAD, LIFT = 0.50, 0.12
RISE, DISTURBANCE, CONTACT = 0.080, 0.015, 0.01
DENSITY = 700.0
OPEN = 0.044
FORCE = (30.0, 30.0, 30.0, 8.0, 8.0)
FRICTION = {"object": 0.8, "table": 0.8, "hand": 1.0}
MASSES = {"stage_x": 0.02, "stage_y": 0.02, "link6": 0.30, "link7": 0.055, "link8": 0.055}
MARGIN = 0.0002
HAND_FILE = "x5_stage.urdf"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def make_hand(out):
    """Keep all X5 URDF collisions/joint frames. Replace world with three slides."""
    src = ET.parse(HAND / "gripper.urdf")
    robot = ET.Element("robot", name="fixed_orientation_x5")
    base = ET.SubElement(robot, "link", name="base")
    inertial = ET.SubElement(base, "inertial")
    ET.SubElement(inertial, "mass", value="0")
    ET.SubElement(inertial, "inertia", ixx="0", ixy="0", ixz="0", iyy="0", iyz="0", izz="0")
    for name, mass in MASSES.items():
        if name.startswith("stage"):
            link = ET.SubElement(robot, "link", name=name)
        else:
            link = src.find(f"link[@name='{name}']")
            robot.append(link)
            for visual in link.findall("visual"):
                link.remove(visual)
            for mesh in link.findall("collision/geometry/mesh"):
                path = (HAND / mesh.get("filename")).resolve(strict=True)
                mesh.set("filename", os.path.relpath(path, out))
        # PyBullet computes link inertia from collision geometry and this mass.
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass", value=str(mass))
        ET.SubElement(inertial, "inertia", ixx="1e-5", ixy="0", ixz="0",
                      iyy="1e-5", iyz="0", izz="1e-5")
    parent = "base"
    for i, name in enumerate(("stage_x", "stage_y", "link6")):
        joint = ET.SubElement(robot, "joint", name=f"slide_{i}", type="prismatic")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=name)
        ET.SubElement(joint, "axis", xyz=("1 0 0", "0 1 0", "0 0 1")[i])
        ET.SubElement(joint, "limit", lower="-0.70", upper="0.70", effort="30", velocity="1")
        parent = name
    for name in ("joint7", "joint8"):
        joint = src.find(f"joint[@name='{name}']")
        for mimic in joint.findall("mimic"):
            joint.remove(mimic)  # Separate motors, same command and force cap.
        assert float(joint.find("limit").get("upper")) == OPEN
        robot.append(joint)
    ET.indent(robot)
    ET.ElementTree(robot).write(out / HAND_FILE, encoding="utf-8", xml_declaration=True)


def spawn(body, table=False):
    """Use the actual polygon stored for each prism, including 32-sided ellipses."""
    if table:
        geom = p.createCollisionShape(p.GEOM_BOX, halfExtents=np.array(
            [body.width, body.depth, body.height]) / 2)
        mass = 0
    else:
        xy = body.outline() - body.xy
        area = abs(xy[:, 0] @ np.roll(xy[:, 1], -1) - xy[:, 1] @ np.roll(xy[:, 0], -1)) / 2
        mass = DENSITY * body.height * area
        verts = np.vstack([np.c_[xy, np.full(len(xy), z)] for z in (-body.height/2, body.height/2)])
        geom = p.createCollisionShape(p.GEOM_MESH, vertices=verts.tolist())
    center = [*body.xy, body.bottom + body.height / 2 + (0 if table else 0.001)]
    uid = p.createMultiBody(baseMass=mass, baseCollisionShapeIndex=geom, basePosition=center)
    p.changeDynamics(uid, -1, lateralFriction=FRICTION["table" if table else "object"], restitution=0)
    if not table:
        p.changeDynamics(uid, -1, collisionMargin=MARGIN)
    return uid


def commands(start, end):
    """Trajectory depends only on the saved link6 poses and global constants."""
    np.testing.assert_allclose(start[:3, :3], end[:3, :3], atol=1e-7)
    rot = Rotation.from_matrix(start[:3, :3])
    shift = np.array([0.0, 0.0, LEAD])
    origin = start[:3, 3] + shift
    pre = rot.inv().apply(-shift)
    grasp = rot.inv().apply(end[:3, 3] - origin)
    raised = grasp + rot.inv().apply([0, 0, LIFT])
    a = np.r_[np.zeros(3), OPEN, OPEN]
    endpoints = (np.r_[pre, OPEN, OPEN], np.r_[grasp, OPEN, OPEN],
                 np.r_[grasp, 0, 0], np.r_[raised, 0, 0], np.r_[raised, 0, 0])
    q = []
    for steps, b in zip(STAGES.values(), endpoints):
        t = (1 - np.cos(np.pi * np.arange(1, steps + 1) / steps))[:, None] / 2
        q.append(a + t * (b - a))
        a = b
    traj = np.vstack(q)
    return origin, rot.as_quat(), traj, origin + rot.apply(traj[:, :3])


def place_hand(out, origin, quat):
    hand = p.loadURDF(str(out / HAND_FILE), basePosition=origin, baseOrientation=quat,
                      useFixedBase=True)
    names = [p.getJointInfo(hand, i)[1].decode() for i in range(p.getNumJoints(hand))]
    if names != ["slide_0", "slide_1", "slide_2", "joint7", "joint8"]:
        raise RuntimeError(f"Unexpected joint order {names}")
    if [len(p.getCollisionShapeData(hand, j)) for j in (2, 3, 4)] != [5, 3, 3]:
        raise RuntimeError("Expected eleven X5 convex components")
    for j in (2, 3, 4):
        p.changeDynamics(hand, j, lateralFriction=FRICTION["hand"], restitution=0)
    for j in (3, 4):
        p.resetJointState(hand, j, OPEN)  # Set the initial aperture before stepping.
    np.testing.assert_allclose(p.getLinkState(hand, 2, computeForwardKinematics=True)[4],
                               origin, atol=1e-6)
    return hand


def drive(hand, q):
    p.setJointMotorControlArray(hand, range(5), p.POSITION_CONTROL,
                                targetPositions=q, positionGains=[0.12] * 5,
                                velocityGains=[1.0] * 5, forces=FORCE)
    p.stepSimulation()


def positions(ids):
    return np.array([p.getBasePositionAndOrientation(i)[0] for i in ids])


def execute(out, scene, start, end):
    origin, quat, q, desired_xyz = commands(start, end)
    p.resetSimulation()
    p.setPhysicsEngineParameter(fixedTimeStep=1 / HZ, numSolverIterations=ITERATIONS,
                                deterministicOverlappingPairs=1)
    p.setGravity(0, 0, -9.81)
    table = spawn(scene[1], table=True)
    ids = [spawn(o) for o in (scene[0], *scene[2:])]
    for _ in range(SETTLE):
        p.stepSimulation()
    hand = place_hand(out, origin, quat)
    if any(p.getClosestPoints(hand, obj, 0) for obj in [table, *ids]):
        raise RuntimeError("Initial interpenetration")
    initial = positions(ids)
    xyz = np.empty((len(q), len(ids), 3))
    forces = np.zeros((len(q), 2))
    wrist = np.empty((len(q), 3))
    joints = np.empty_like(q)
    for t, command in enumerate(q):
        drive(hand, command)
        xyz[t] = positions(ids)
        wrist[t] = p.getLinkState(hand, 2, computeForwardKinematics=True)[4]
        joints[t] = [state[0] for state in p.getJointStates(hand, range(5))]
        for c in p.getContactPoints(hand, ids[0]):
            if c[3] in (3, 4):
                forces[t, c[3] - 3] += c[9]
    return dict(initial=initial, xyz=xyz, normal_N=forces, wrist_m=wrist, desired_m=desired_xyz,
                q=q, joints=joints)


def summarize_motion(data):
    delta = data["xyz"] - data["initial"]
    h = delta[:, 0, 2]
    if not np.isfinite(delta).all() or len(h) != sum(STAGES.values()):
        raise RuntimeError("Incomplete physics trace")
    rise = float(h[-LAST:].min())
    bilateral = int((data["normal_N"][-LAST:] >= CONTACT).all(axis=1).sum())
    lift = rise >= RISE and bilateral == LAST
    push = float(np.linalg.norm(delta[:, 1:], axis=-1).max(initial=0.0))
    err = np.linalg.norm(data["wrist_m"] - data["desired_m"], axis=-1)
    milestones = np.cumsum(list(STAGES.values())) - 1
    return dict(lifted=lift, clean_lift=lift and push <= DISTURBANCE, bilateral_steps=bilateral,
                high_enough=rise >= RISE, min_held_rise_m=rise, final_rise_m=float(h[-1]),
                peak_rise_m=float(h.max()), peak_neighbor_displacement_m=push,
                disturbed=push > DISTURBANCE,
                wrist_error_m={k: float(v) for k, v in zip(STAGES, err[milestones])})


def run_case(source, out, verify):
    i = source["case"]
    saved = OUT / f"case_{i:02d}.npz"
    if digest(saved) != source["sha256"]:
        raise RuntimeError(f"Frozen candidates changed in case {i}")
    row = dict(case=i, shape=source["shape"], neighbors=source["neighbors"],
               source_sha256=source["sha256"])
    traces = {}
    with np.load(saved, allow_pickle=False) as tape:
        scene = [Prism(**data) for data in json.loads(str(tape["geometry"]))]
        for key in ARMS:
            index = int(tape[f"{key}_index"])
            assert index == source[key]["index"]
            start, end = tape["pregrasp_world"][index], tape["grasp_world"][index]
            path = out / f"trace_{i:02d}_{key}.npz"
            if verify:
                with np.load(path, allow_pickle=False) as data:
                    trace = dict(data)
                _, _, q, desired = commands(start, end)
                np.testing.assert_allclose(trace["q"], q)
                np.testing.assert_allclose(trace["desired_m"], desired)
            else:
                trace = execute(out, scene, start, end)
                with path.open("xb") as f:
                    np.savez_compressed(f, **trace)
            traces[key] = trace
            row[key] = dict(index=index, sha256=digest(path), **summarize_motion(trace))
    np.testing.assert_allclose(traces["baseline"]["initial"], traces["ranked"]["initial"],
                               atol=1e-10, rtol=0)
    if row["baseline"]["index"] == row["ranked"]["index"]:
        for k in traces["baseline"]:
            np.testing.assert_array_equal(traces["baseline"][k], traces["ranked"][k])
    return row


def simulate(source, out):
    client = p.connect(p.DIRECT)
    try:
        return run_case(source, out, False)
    finally:
        p.disconnect(client)


def stats(rows):
    summary = dict(n=len(rows))
    for key in ARMS:
        arm = [row[key] for row in rows]
        low = np.array([x["min_held_rise_m"] for x in arm])
        summary[key] = {k: sum(x[k] for x in arm) for k in
                        ("lifted", "clean_lift", "disturbed", "high_enough")}
        summary[key].update(mean_min_held_rise_m=float(low.mean()),
                            median_min_held_rise_m=float(np.median(low)),
                            mean_peak_rise_m=float(np.mean([x["peak_rise_m"] for x in arm])))
    for metric in ("lifted", "clean_lift"):
        gains = [r["case"] for r in rows if r["ranked"][metric] and not r["baseline"][metric]]
        losses = [r["case"] for r in rows if r["baseline"][metric] and not r["ranked"][metric]]
        n = len(gains) + len(losses)
        summary[metric] = dict(wins=len(gains), losses=len(losses), gained_cases=gains,
                               lost_cases=losses, delta_pp=100*(len(gains)-len(losses))/len(rows),
                               exact_p=binomtest(len(gains), n).pvalue if n else 1.0)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "lift")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    source_file = OUT / "trials.jsonl"
    source = [json.loads(line) for line in source_file.read_text().splitlines()]
    assert len(source) == 48 and [r["case"] for r in source] == list(range(48))
    if args.verify:
        rows = [run_case(r, out, True) for r in source]
    else:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "protocol.json").exists():
            raise FileExistsError("Use a fresh --output directory or --verify")
        make_hand(out)
        protocol = dict(n=len(source), source_sha256=digest(source_file), script_sha256=digest(Path(__file__)),
                        x5_stage_sha256=digest(out / HAND_FILE), pybullet=version("pybullet"),
                        inputs="Frozen selected link6 poses only. Each scene reset before each action.",
                        procedure="Force-limited three-axis slide at constant orientation. Independent symmetric X5 motors.",
                        nominal_mass_kg=MASSES, dynamic_object_density_kg_m3=DENSITY,
                        object_margin_m=MARGIN, friction=FRICTION, force_limits_N=FORCE,
                        motor_position_gain=0.12, motor_velocity_gain=1.0,
                        world_z_start_above_pregrasp_m=LEAD, world_z_lift_m=LIFT,
                        open_joint_m=OPEN, steps=STAGES, settle_steps=SETTLE,
                        hz=HZ, iterations=ITERATIONS, hold_test_steps=LAST,
                        primary="lifted requires target rise AND bilateral normal forces on every final test step",
                        threshold_rise_m=RISE, threshold_normal_N_per_finger=CONTACT,
                        secondary="clean_lift also requires every neighbor center remain within the displacement limit",
                        max_neighbor_displacement_m=DISTURBANCE, comparison="Two-sided exact paired McNemar",
                        limitations="Idealized Cartesian wrist with no IK or robot links. Assumed masses and friction. "
                                    "Fingers independently driven, no mimic constraint. No feedback from scene.")
        with (out / "protocol.json").open("x") as f:
            print(json.dumps(protocol, indent=2), file=f)
        rows = []
        with ProcessPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(simulate, r, out) for r in source]
            for f in futures:
                rows.append(f.result())
                print(f"Simulated pair {len(rows)}/48", flush=True)
    report = dict(total=stats(rows), by_neighbors={str(count): stats(
        [r for r in rows if r["neighbors"] == count]) for count in (0, 1, 3, 5)})
    if args.verify:
        assert rows == [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
        assert report == json.loads((out / "summary.json").read_text())
        print("All 96 trace hashes, commands, metrics and paired starts verified.")
    else:
        with (out / "trials.jsonl").open("x") as f:
            for r in rows:
                print(json.dumps(r, allow_nan=False), file=f)
        with (out / "summary.json").open("x") as f:
            print(json.dumps(report, indent=2, allow_nan=False), file=f)
    print(json.dumps(report["total"]))


if __name__ == "__main__":
    main()
