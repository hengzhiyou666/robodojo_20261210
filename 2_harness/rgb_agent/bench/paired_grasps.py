"""Fixed paired GraspGenX component experiment, using no task data.

From the workspace root:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONPATH=2_harness \
    5_references/GraspGenX/.venv/bin/python -B -m rgb_agent.bench.paired_grasps
Add --verify to reproduce the collision report on CPU from the saved poses.
Use --output NEW_DIRECTORY to run a fresh copy without replacing any results.

The policy receives two noisy first-hit point clouds (target and background),
with ideal pixel labels. Both choices come from ONE GraspMoE invocation per
scene. After all choices are frozen, a separate solver intersects the whole
open X5 with the complete solids, including unobserved backs and interiors.
This measures approach geometry, without RGB perception, IK or a physical lift.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binomtest
import trimesh

from rgb_agent.grasp import generator


SEED = 327193
SHAPES = ("box", "round", "ellipse", "hexagon")
CLUTTER = (0, 1, 3, 5)
CASES = tuple(product(range(3), SHAPES, CLUTTER))
OUT = generator.ROOT / "6_runs/paired_grasps_test"
HAND = generator.DESCRIPTIONS / "gripper_descriptions/assets/x_grippers" / generator.GRIPPER
PIXEL, SIGMA, DROPOUT = 0.0022, 0.0009, 0.15
TOL = 1e-6  # metres, exclude tangency and solver roundoff


@dataclass(frozen=True)
class Prism:
    """Upright convex polygons. Curved outlines use 32 straight sides throughout."""
    shape: str
    width: float
    depth: float
    height: float
    angle: float
    xy: tuple[float, float]
    bottom: float = 0.0

    def outline(self):
        if self.shape == "box":
            poly = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        else:
            a = np.linspace(0, 2 * np.pi, 6 if self.shape == "hexagon" else 32, endpoint=False)
            poly = np.c_[np.cos(a), np.sin(a)]
        c, s = np.cos(self.angle), np.sin(self.angle)
        return (poly * [self.width / 2, self.depth / 2]) @ [[c, s], [-s, c]] + self.xy

    def planes(self):
        """Interior satisfies A @ xyz <= b with unit outward normals."""
        p = self.outline()
        edge = np.roll(p, -1, axis=0) - p
        n = edge[:, ::-1] * [1, -1] / np.linalg.norm(edge, axis=1)[:, None]
        A = np.vstack((np.c_[n, np.zeros(len(n))], [0, 0, -1], [0, 0, 1]))
        b = np.r_[(n * p).sum(axis=1), -self.bottom, self.bottom + self.height]
        return A, b


TABLE = Prism("box", 1.0, 1.0, 0.05, 0.0, (0.0, 0.0), -0.05)


def make_scene(rng, shape, count):
    w, d = rng.uniform([0.036, 0.033], [0.068, 0.072])
    target = Prism(shape, w, w if shape in ("round", "hexagon") else d,
                   rng.uniform(0.028, 0.095), rng.uniform(0, 2 * np.pi),
                   tuple(rng.uniform(-0.025, 0.025, 2)))
    others = []
    for _ in range(1000):
        if len(others) == count:
            return [target, TABLE, *others]
        # Separation along the centre line guarantees disjoint footprints.
        theta, yaw = rng.uniform(0, 2 * np.pi, 2)
        u = np.array([np.cos(theta), np.sin(theta)])
        kind = str(rng.choice(SHAPES))
        w, d = rng.uniform(0.022, 0.060, 2)
        proto = Prism(kind, w, w if kind in ("round", "hexagon") else d,
                      rng.uniform(0.025, 0.120), yaw, (0, 0))
        offset = ((target.outline() - target.xy) @ u).max() - (proto.outline() @ u).min()
        xy = target.xy + (offset + rng.uniform(0.004, 0.034)) * u
        body = Prism(kind, w, proto.depth, proto.height, yaw, tuple(xy))
        for other in others:
            axis = xy - other.xy
            axis /= np.linalg.norm(axis)
            if (body.outline() @ axis).min() < (other.outline() @ axis).max() + 0.002:
                break
        else:
            others.append(body)
    raise RuntimeError("Could not place requested clutter")


def observe(rng, scene):
    """Two oblique orthographic cameras, 120 degrees apart, perfect registration."""
    grid = (np.arange(160) - 79.5) * PIXEL
    x, y = (a.ravel()[:, None] for a in np.meshgrid(grid, grid))
    az = rng.uniform(0, 2 * np.pi)
    clouds = []
    for angle in (az, az + 2 * np.pi / 3):
        el = np.deg2rad(rng.uniform(42, 70))
        toward = np.array([np.cos(angle) * np.cos(el), np.sin(angle) * np.cos(el), np.sin(el)])
        right = np.array([-np.sin(angle), np.cos(angle), 0])
        plane = x * right + y * np.cross(toward, right) + [0, 0, 0.040]
        depth = np.full(len(plane), -np.inf)
        label = np.full(len(plane), -1)
        for i, solid in enumerate(scene):
            # Clip each line plane + t*toward against every face. Largest t
            # wins across all objects, so masked pixels leave occlusion holes.
            A, b = solid.planes()
            den = A @ toward
            lo, hi = np.full(len(plane), -np.inf), np.full(len(plane), np.inf)
            for n, k, v in zip(A, b, den):
                residual = k - plane @ n
                if abs(v) < 1e-12:
                    hi[residual < 0] = -np.inf
                elif v > 0:
                    hi = np.minimum(hi, residual / v)
                else:
                    lo = np.maximum(lo, residual / v)
            win = (lo <= hi) & (hi > depth)
            depth[win], label[win] = hi[win], i
        keep = (label >= 0) & (rng.random(len(plane)) >= DROPOUT)
        depth += rng.normal(0, SIGMA, len(plane))
        points = (plane[keep] + depth[keep, None] * toward).astype(np.float32)
        mask = label[keep] == 0
        clouds.append((points[mask], points[~mask]))
    return tuple(np.concatenate(parts) for parts in zip(*clouds))


def init_sampler():
    release = (generator.WEIGHTS / "release").resolve(strict=True)
    os.environ["GRASPGENX_CHECKPOINT_DIR"] = str(generator.WEIGHTS)
    os.environ["GRASPGENX_GRIPPER_CFG_DIR"] = str(generator.DESCRIPTIONS.resolve(strict=True))
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.utils.checkpoint_io import load_model_cfg

    # Keep the shared GPU free for other work.
    free, total = torch.cuda.mem_get_info()
    available = min(7 * 2**30, free - 20 * 2**30)
    if available < 3 * 2**30:
        raise RuntimeError("Not enough shared GPU memory available")
    torch.cuda.set_per_process_memory_fraction(available / total)
    torch.manual_seed(SEED)
    cfg = load_model_cfg(str(release / "gen"), str(release / "dis"))
    if not (HAND / "coll_mesh.obj").is_file():
        raise FileNotFoundError(HAND / "coll_mesh.obj")
    return GraspGenXSampler(cfg, gripper_name=generator.GRIPPER)


def choose(sampler, seed, target, background):
    """Seed controls diffusion only. No scene objects or unseen points enter here."""
    import torch
    from graspgenx._constants import MIN_OBJECT_POINT_COUNT
    from graspgenx.samplers import run_planner_on_object
    from graspgenx.utils.point_cloud import resample_point_cloud_fixed

    if len(target) < MIN_OBJECT_POINT_COUNT:
        return {}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    budget = int(sampler.cfg.data.num_points)
    if len(target) > budget:
        target = resample_point_cloud_fixed(torch.from_numpy(target), budget).numpy()
    poses, scores, tags, _ = run_planner_on_object(target, sampler, planner="graspmoe")
    frame = generator._root_from_link6(HAND / "gripper.urdf")
    mesh = sampler.gripper.collision_mesh

    def rank(cloud):
        return generator._ranked_poses(poses, scores, tags, cloud, mesh, frame)

    # The empty-background arm preserves the planner's tie order. Store poses
    # and risks in the ranked arm's order, with explicit baseline indices.
    base, ranked = rank(np.empty((0, 3))), rank(background)
    if not len(ranked["confidence"]):
        return {}
    def keys(result):
        return [(p.tobytes(), float(s), int(t)) for p, s, t in zip(
            result["grasp_world"], result["confidence"], result["source_id"])]
    a, b = keys(base), keys(ranked)
    if sorted(a) != sorted(b) or base["confidence"][0] != ranked["confidence"].max():
        raise RuntimeError("Paired candidate identity or confidence check failed")
    return dict(**ranked, baseline_index=b.index(a[0]), ranked_index=0,
                raw_candidate_count=len(scores))


def open_x5():
    """Independent geometry in link6 coordinates, using individual URDF assets."""
    robot = ET.parse(HAND / "gripper.urdf")
    parts = []
    for name in ("link6", "link7", "link8"):
        offset = np.zeros(3)
        if name != "link6":
            joint = robot.find(f"./joint[@name='joint{name[-1]}']")
            assert joint.get("type") == "prismatic" and joint.find("parent").get("link") == "link6"
            origin = joint.find("origin")
            assert origin.get("rpy") == "0 0 0"
            offset = np.fromstring(origin.get("xyz"), sep=" ")
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            offset += float(joint.find("limit").get("upper")) * axis
        for part in robot.findall(f"./link[@name='{name}']/collision"):
            assert part.find("origin").attrib == {"xyz": "0 0 0", "rpy": "0 0 0"}
            path = HAND / part.find("geometry/mesh").get("filename")
            parts.append(trimesh.load_mesh(path, process=False).vertices.view(np.ndarray) + offset)
    if len(parts) != 11:
        raise RuntimeError("Unexpected X5 geometry")
    return parts


def penetration(parts, travel, solid):
    """Maximum depth into a prism during a continuous, constant-rotation stroke.

    A point of a convex link at fraction u is sum_i w_i*v_i + u*travel,
    w_i >= 0, sum w_i = 1, 0 <= u <= 1. Maximize t such that the point
    lies at least t inside every face of the solid. This LP needs neither
    point/voxel counts nor sampled times. t is not a translation distance.
    """
    A, b = solid.planes()
    best = 0.0
    for verts in parts:
        M, v = A @ verts.T, A @ travel
        if np.any(M.min(axis=1) + np.minimum(v, 0) >= b - TOL):
            continue  # a single separating face suffices
        n = len(verts)
        ans = linprog(np.r_[np.zeros(n + 1), -1.0],
                      A_ub=np.c_[M, v, np.ones(len(b))], b_ub=b,
                      A_eq=np.r_[np.ones(n), 0, 0][None], b_eq=[1.0],
                      bounds=[(0, None)] * n + [(0, 1), (None, None)], method="highs")
        if not ans.success:
            raise RuntimeError(ans.message)
        best = max(best, float(-ans.fun))
    return best if best > TOL else 0.0


def check_solver(hand):
    # Endpoints clear, body crossed only in the middle, then a parallel miss.
    cube = Prism("box", 0.02, 0.02, 0.02, 0.0, (0, 0))
    probe = np.array(list(product([-0.032, -0.028], [-0.002, 0.002], [0.008, 0.012])))
    move = np.array([0.06, 0, 0])
    assert penetration([probe], [0, 0, 0], cube) == 0
    assert penetration([probe + move], [0, 0, 0], cube) == 0
    np.testing.assert_allclose(penetration([probe], move, cube), 0.01, atol=1e-9)
    assert penetration([probe + [0, 0.03, 0]], move, cube) == 0
    # Verify frame conventions independently of the overlap test.
    frame = generator._root_from_link6(HAND / "gripper.urdf")
    xyz = np.concatenate(hand) @ frame[:3, :3].T + frame[:3, 3]
    ref = trimesh.load_mesh(HAND / "coll_mesh.obj").bounds
    np.testing.assert_allclose([xyz.min(0), xyz.max(0)], ref, atol=1e-5)


def assess(hand, scene, tape, index):
    start, end = tape["pregrasp_world"][index], tape["grasp_world"][index]
    np.testing.assert_allclose(start[:3, :3], end[:3, :3])
    travel = end[:3, 3] - start[:3, 3]
    np.testing.assert_allclose(np.linalg.norm(travel), 0.06, atol=1e-6)
    parts = [p @ start[:3, :3].T + start[:3, 3] for p in hand]
    depths = [penetration(parts, travel, body) for body in scene]
    return dict(index=index, confidence=float(tape["confidence"][index]),
                source=("diff", "obb")[int(tape["source_id"][index])],
                observed_risk=float(tape["risk"][index]),
                collision=any(depths[1:]), table=bool(depths[1]), clutter=any(depths[2:]),
                open_target_overlap=bool(depths[0]), interior_depth_m=depths)


def summarize(rows):
    pairs = [(r["baseline"], r["ranked"]) for r in rows if "baseline" in r]
    wins = sum(a["collision"] and not b["collision"] for a, b in pairs)
    losses = sum(b["collision"] and not a["collision"] for a, b in pairs)
    n = len(pairs)
    report = dict(cases=len(rows), paired=n, no_choice=len(rows) - n,
                  changed=sum(a["index"] != b["index"] for a, b in pairs),
                  prevented=wins, introduced=losses,
                  reduction_pp=100 * (wins - losses) / n if n else None,
                  paired_exact_p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0)
    for key, group in zip(("baseline", "ranked"), zip(*pairs)):
        report[key] = {k: sum(int(x[k]) for x in group) for k in
                       ("collision", "table", "clutter", "open_target_overlap")}
        report[key].update(mean_confidence=float(np.mean([x["confidence"] for x in group])),
                           diffusion=sum(x["source"] == "diff" for x in group))
    return report


def evaluate(out, hand):
    rows = []
    for i, (_, shape, count) in enumerate(CASES):
        path = out / f"case_{i:02d}.npz"
        with np.load(path, allow_pickle=False) as tape:
            scene = [Prism(**data) for data in json.loads(str(tape["geometry"]))]
            row = dict(case=i, shape=shape, neighbors=count, target_points=len(tape["target"]),
                       background_points=len(tape["background"]), sha256=sha256(path.read_bytes()).hexdigest(),
                       candidates=len(tape["confidence"]) if "confidence" in tape else 0)
            if row["candidates"]:
                for key in ("baseline", "ranked"):
                    row[key] = assess(hand, scene, tape, int(tape[key + "_index"]))
                if row["baseline"]["index"] == row["ranked"]["index"]:
                    assert row["baseline"] == row["ranked"]
            rows.append(row)
    report = dict(total=summarize(rows),
                  by_neighbors={str(c): summarize([r for r in rows if r["neighbors"] == c])
                                for c in CLUTTER},
                  by_shape={s: summarize([r for r in rows if r["shape"] == s]) for s in SHAPES})
    return rows, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    out = args.output
    hand = open_x5()
    check_solver(hand)
    if args.verify:
        rows, report = evaluate(out, hand)
        assert report == json.loads((out / "summary.json").read_text())
        assert rows == [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
        print("All stored results and file hashes verified.", report["total"])
        return
    out.mkdir(parents=True, exist_ok=True)
    sampler = init_sampler()
    import torch
    protocol = dict(seed=SEED, shapes=SHAPES, neighbors=CLUTTER, repeats=3, cases=len(CASES),
                    generator="CUDA X5 GraspMoE, one proposal set per scene",
                    checkpoints=[str(Path(p).name) for p in
                                 (sampler.cfg.eval.gen_checkpoint, sampler.cfg.eval.dis_checkpoint)],
                    inputs="Two first-hit orthographic views, ideal target masks, no hidden geometry",
                    pixel_m=PIXEL, depth_noise_std_m=SIGMA, dropout=DROPOUT,
                    primary="Open hand intersects table or clutter along 60 mm approach, excluding target",
                    metric="LP on 11 X5 URDF convex parts and full prism solids. Depths ordered target, table, neighbors.",
                    tolerance_m=TOL, statistics="Two-sided exact McNemar test, paired choices only",
                    scope="Geometry only. No RGB inference, robot IK, jaw closure, dynamics or lift success.",
                    versions={p: version(p) for p in ("torch", "numpy", "trimesh", "scipy")},
                    gpu=torch.cuda.get_device_name(),
                    sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in
                            (Path(__file__), Path(generator.__file__), Path(generator.__file__).with_name("scene.py"))})
    with (out / "protocol.json").open("x") as log:
        print(json.dumps(protocol, indent=2), file=log)
    for i, (_, shape, count) in enumerate(CASES):
        geom, sensor = map(np.random.default_rng, np.random.SeedSequence([SEED, i]).spawn(2))
        scene = make_scene(geom, shape, count)
        target, background = observe(sensor, scene)
        result = choose(sampler, SEED + i, target, background)
        with (out / f"case_{i:02d}.npz").open("xb") as f:
            np.savez_compressed(f, target=target, background=background,
                                geometry=json.dumps([asdict(s) for s in scene]), **result)
        print(f"Saved choices {i + 1}/{len(CASES)}", flush=True)
    print("Peak torch reservation (MiB)", torch.cuda.max_memory_reserved() // 2**20, flush=True)
    del sampler
    torch.cuda.empty_cache()
    rows, report = evaluate(out, hand)
    with (out / "trials.jsonl").open("x") as log:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=log)
    with (out / "summary.json").open("x") as log:
        print(json.dumps(report, indent=2, allow_nan=False), file=log)
    print(json.dumps(report["total"]))


if __name__ == "__main__":
    main()
