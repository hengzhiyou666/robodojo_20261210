"""Run GraspGenX in its CUDA environment on RGB-derived metric world points.

Input NPZ contains target (N, 3) and background (M, 3) in metres. Use (0, 3)
for a deliberately unobserved background. Output poses are world-from-link6,
best first. source_id identifies the GraspMoE branch (0 diffusion, 1 OBB).
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation

if not __package__:  # Also allow direct invocation with the GraspGenX interpreter.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rgb_agent.grasp.scene import GripperSweep, rank_grasps, score_sweeps


ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / "1_models" / "GraspGenX"
DESCRIPTIONS = ROOT / "5_references" / "GraspGenX" / "ext" / "gripper_descriptions"
GRIPPER = "arx_x5"
APPROACH_M = 0.06
BRANCH_IDS = {"diff": 0, "obb": 1}
_inference_lock = Lock()


def _root_from_link6(urdf: Path) -> np.ndarray:
    """The URDF calls the model's canonical gripper root 'world'."""
    joint = ET.parse(urdf).find("./joint[@name='world_joint'][@type='fixed']")
    if (
        joint is None
        or joint.find("parent[@link='world']") is None
        or joint.find("child[@link='link6']") is None
    ):
        raise ValueError(f"Expected fixed world -> link6 joint in {urdf}")
    origin = joint.find("origin")
    if origin is None:
        raise ValueError(f"Missing world_joint origin in {urdf}")
    pose = np.eye(4)
    rpy = np.array(origin.attrib["rpy"].split(), dtype=float)
    pose[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    pose[:3, 3] = np.array(origin.attrib["xyz"].split(), dtype=float)
    if not np.isfinite(pose).all():
        raise ValueError(f"Invalid world_joint origin in {urdf}")
    return pose


def _points(array: np.ndarray, name: str) -> np.ndarray:
    points = np.asarray(array, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")
    finite = np.isfinite(points).all(axis=1)
    if len(points) and not finite.any():
        raise ValueError(f"{name} contains no finite points")
    return points[finite]


def _ranked_poses(grasps, confidence, branches, background, mesh, root_from_link6):
    """Score in the model's root frame, then convert both endpoints to link6."""
    grasps = np.asarray(grasps, dtype=np.float64)
    confidence = np.asarray(confidence)
    source_id = np.array([BRANCH_IDS[b] for b in branches], dtype=np.uint8)
    if grasps.shape != (len(branches), 4, 4) or confidence.shape != source_id.shape:
        raise ValueError("Inconsistent GraspMoE results")

    valid = np.isfinite(grasps).all(axis=(1, 2)) & np.isfinite(confidence)
    valid &= (confidence >= 0) & (confidence <= 1)
    valid &= np.isclose(grasps[:, 3, :], [0, 0, 0, 1]).all(axis=1)
    candidates = np.flatnonzero(valid)
    rotations = grasps[candidates, :3, :3]
    rigid = np.isclose(
        rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-4
    ).all(axis=(1, 2))
    keep = candidates[rigid & (np.linalg.det(rotations) > 0)]
    grasps, confidence, source_id = grasps[keep], confidence[keep], source_id[keep]

    swept = score_sweeps(grasps, background, mesh, approach_m=APPROACH_M)
    order = rank_grasps(confidence, swept["risk"])
    grasp_world = grasps[order] @ root_from_link6
    pregrasp_world = grasp_world.copy()
    pregrasp_world[:, :3, 3] -= APPROACH_M * grasps[order, :3, 2]
    return {
        "grasp_world": grasp_world,
        "pregrasp_world": pregrasp_world,
        "confidence": confidence[order],
        "risk": swept["risk"][order],
        "occupied_voxels": swept["occupied_voxels"][order],
        "source_id": source_id[order],
    }


def _seed(torch, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@lru_cache(maxsize=1)
def _runtime():
    """One frozen model and one X5 swept mesh per dedicated CUDA worker."""
    import torch
    from graspgenx import get_gripper_descriptions_assets
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.utils.checkpoint_io import load_model_cfg

    if not torch.cuda.is_available():
        raise RuntimeError("GraspGenX requires a CUDA GPU")
    _seed(torch, 0)
    release = (WEIGHTS / "release").resolve(strict=True)
    assets = get_gripper_descriptions_assets() / GRIPPER
    # Reject missing geometry before upstream can substitute a dummy box.
    if not (assets / "coll_mesh.obj").is_file():
        raise FileNotFoundError(assets / "coll_mesh.obj")
    root_from_link6 = _root_from_link6(assets / "gripper.urdf")
    cfg = load_model_cfg(str(release / "gen"), str(release / "dis"))
    sampler = GraspGenXSampler(cfg, gripper_name=GRIPPER)
    sweep = GripperSweep.from_mesh(sampler.gripper.collision_mesh, APPROACH_M)
    return sampler, int(cfg.data.num_points), sweep, root_from_link6


def generate(target: np.ndarray, background: np.ndarray, *, seed: int = 0):
    """Sample on the target only, then rank on this request's background."""
    target = _points(target, "target")
    background = _points(background, "background")
    # Set local paths before the upstream import hook can attempt any download.
    os.environ["GRASPGENX_CHECKPOINT_DIR"] = str(WEIGHTS.resolve(strict=True))
    os.environ["GRASPGENX_GRIPPER_CFG_DIR"] = str(DESCRIPTIONS.resolve(strict=True))
    import torch
    from graspgenx._constants import MIN_OBJECT_POINT_COUNT
    from graspgenx.samplers import run_planner_on_object
    from graspgenx.utils.point_cloud import resample_point_cloud_fixed

    if len(target) < MIN_OBJECT_POINT_COUNT:
        raise ValueError(
            f"GraspGenX needs at least {MIN_OBJECT_POINT_COUNT} target points"
        )
    # The upstream sampler and its RNGs are shared in this dedicated process.
    # Re-seed *after* lazy initialization so warm and cold requests agree.
    # GraspMoE computes an N x N distance matrix before internal resampling.
    # Match GraspGenX's input budget. Preserve every observed obstacle point.
    with _inference_lock:
        sampler, budget, sweep, root_from_link6 = _runtime()
        _seed(torch, seed)
        if len(target) > budget:
            target = resample_point_cloud_fixed(torch.from_numpy(target), budget).numpy()
        grasps, scores, branches, _ = run_planner_on_object(
            target, sampler, planner="graspmoe"
        )
    return _ranked_poses(
        grasps,
        scores,
        branches,
        background,
        sweep,
        root_from_link6,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        result = generate(data["target"], data["background"], seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.savez(output, **result)


if __name__ == "__main__":
    main()
