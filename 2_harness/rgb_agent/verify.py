"""Estimate motion of a previously measured surface using fresh calibrated RGB.

No contact, force or benchmark success signal is available. Matching is conservative:
unreliable identity or geometry returns uncertainty, never a certificate of grip.
Only the binding for the last executed grasp may survive a frame change.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class _Patch:
    center: np.ndarray
    origin: np.ndarray
    color: np.ndarray
    area: float
    radius: float
    tolerance: float


@dataclass(frozen=True)
class _Reference:
    frame: int
    object_id: str
    query: str
    views: dict[str, _Patch]
    arm: str | None
    grasp: np.ndarray | None


@lru_cache(maxsize=1)
def _jaw():
    # Public hardware dimensions, independent of the selected object and scene.
    root = Path(__file__).resolve().parents[2]
    config = root / "3_benchmark/RoboDojo/Assets/Robots/x5/robot_config.yml"
    data = yaml.safe_load(config.read_text(encoding="utf8"))
    return float(data["gripper_bias"]), float(data["gripper_scale"][1])


def _patch(view, mask, depth):
    rgb = view["rgb"]
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != rgb.shape[:2] or np.shape(depth) != mask.shape:
        return None
    # Reject severely clipped masks and sparse estimates, including pixels that
    # the public robot mesh projection removed from the predicted depth image.
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        return None
    y, x = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if len(x) < max(16, mask.sum() / 3):
        return None
    z = depth[y, x].astype(float)
    k = view["K"]
    pose = view["world_to_optical"]
    rays = np.column_stack((x, y, np.ones_like(x))) @ np.linalg.inv(k).T
    points = (rays * z[:, None] - pose[:3, 3]) @ pose[:3, :3]
    center = np.median(points, axis=0)
    radius = float(np.quantile(np.linalg.norm(points - center, axis=1), .85))
    # Inexact surface medians vary with masks and camera baseline. This is a
    # consistency tolerance, not a calibrated bound or a task height threshold.
    d = float(np.median(z))
    tol = max(2.5 * d / min(k[0, 0], k[1, 1]), .015 * d, .25 * radius)
    color = np.quantile(rgb[y, x], [.25, .50, .75], axis=0) / 255.
    area = float(len(z) * d * d / (k[0, 0] * k[1, 1]))
    if not np.isfinite([*center, radius, area, tol]).all() or area <= 0:
        return None
    origin = -pose[:3, :3].T @ pose[:3, 3]
    return _Patch(center, origin, color, area, radius, tol)


def _similar(previous, patch):
    if patch is None:
        return False
    return (1/3 <= patch.area / previous.area <= 3 and
            np.sqrt(np.mean((previous.color - patch.color) ** 2)) <= .18)


def grasp_reference(frame, *, arm=None, candidate_id=None):
    """Copy compact RGB fingerprints, without retaining frames, models or plans.

    Called before sending a grasp trajectory. Only read the existing measurement,
    never launch an inference worker or block movement on missing evidence.
    """
    try:
        oid = frame.measurement
        if not oid or frame.depths is None:
            return None
        _, query, _ = frame.objects[oid]
        views = {}
        for name, mask in frame.masks.items():
            view, z = frame.views[name], frame.depths[name]
            ref = _patch(view, mask, z)
            if ref is None:
                continue
            # Same-prompt lookalikes in the old view could swap identities after
            # occlusion. Never choose by detection order or confidence.
            detections = frame.detections.get((name, query), ())
            if any(not np.array_equal(det["mask"], mask) and
                   _similar(ref, _patch(view, det["mask"], z)) for det in detections):
                continue
            views[name] = ref
        if not views:
            return None
        pose = None
        if candidate_id is not None:
            if not isinstance(candidate_id, (int, np.integer)) or candidate_id < 0:
                return None
            pose = np.array(frame.candidates["grasp_world"][candidate_id], dtype=float, copy=True)
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                return None
        return _Reference(frame.frame, oid, query, views, arm, pose)
    except (AttributeError, TypeError, KeyError, IndexError, ValueError, np.linalg.LinAlgError):
        return None


def verify_grasp(reference, frame, arm):
    """Compare independent visual displacement with the hand's observed FK.

    Status describes visible evidence only. A closed-hand command does not
    establish contact. Motion evidence requires two agreeing camera views.
    """
    if arm not in ("left_arm", "right_arm"):
        raise ValueError("Expected left_arm or right_arm")
    out = dict(arm=arm, status="uncertain", frame=frame.frame)
    if reference is None or reference.arm not in (None, arm):
        return dict(out, reason="No usable visual reference for this arm")
    if frame.frame <= reference.frame:
        return dict(out, reason="A newer observation is required")
    out.update(reference_frame=reference.frame, reference_object_id=reference.object_id)
    if frame.robot is None:
        return dict(out, reason="No observed robot state")
    planner, state = frame.robot
    hand = planner.fk(arm, state[arm + "_joint_state"])
    command = float(state[arm.split("_")[0] + "_ee_joint_state"][0])
    bias, half_gap = _jaw()
    tcp = hand[:3, 3] + hand[:3, 0] * bias
    matched = {}
    for name, old in reference.views.items():
        if name not in frame.views:
            continue
        dets = frame._segment(name, reference.query)
        if not dets:
            continue
        depth = frame._depths()[name]
        choices = [_patch(frame.views[name], det["mask"], depth) for det in dets]
        plausible = [p for p in choices if _similar(old, p)]
        if len(plausible) > 1:
            return dict(out, reason="Multiple similar detections, identity ambiguous")
        if plausible:
            matched[name] = plausible[0]
    if not matched:
        return dict(out, reason="Target missing, occluded or appearance/size mismatch")

    before = [reference.views[k] for k in matched]
    after = list(matched.values())
    delta = np.array([b.center - a.center for a, b in zip(before, after)])
    shift = np.median(delta, axis=0)
    tolerance = max(np.hypot(a.tolerance, b.tolerance) for a, b in zip(before, after))
    out.update(matched_views=list(matched), consistency_tolerance_m=round(float(tolerance), 5))
    if np.max(np.linalg.norm(delta - shift, axis=1)) > tolerance:
        return dict(out, reason="Camera displacement estimates disagree")
    out.update(displacement_xyz_m=shift.round(5).tolist(), estimated_rise_m=round(float(shift[2]), 5))
    if len(after) < 2:
        return dict(out, reason="Only one matching view, displacement unconfirmed")
    for patches in (before, after):
        # A second label on the same optical centre is not a second baseline.
        if max(np.linalg.norm(a.origin-b.origin) for a in patches for b in patches) < 1e-4:
            return dict(out, reason="Coincident camera centres, no independent baseline")
        if any(np.linalg.norm(a.center-b.center) > a.radius+b.radius+tolerance
               for a in patches for b in patches):
            return dict(out, reason="Inconsistent surface locations across views")

    # Distance to the public finger centre is a necessary proximity test only.
    distances = [np.linalg.norm(p.center - tcp) - p.radius for p in after]
    if min(distances) > half_gap + 2*tolerance:
        return dict(out, status="separated", reason="Visible target is away from the fingers")
    if command >= .99 or max(distances) > half_gap + tolerance:
        return dict(out, reason="Open hand command or uncertain finger proximity")
    if reference.grasp is None:
        return dict(out, reason="No reference hand pose to compare motion")
    start = reference.grasp
    local = (np.array([p.center for p in before]) - start[:3, 3]) @ start[:3, :3]
    expected = local @ hand[:3, :3].T + hand[:3, 3]
    error = float(np.max(np.linalg.norm(expected - [p.center for p in after], axis=1)))
    out.update(max_motion_mismatch_m=round(error, 5))
    if error > tolerance or np.linalg.norm(shift) <= 2*tolerance:
        return dict(out, reason="Motion is too small or inconsistent with hand displacement")
    return dict(out, status="motion_consistent",
                reason="Visible surface moved consistently with hand. Sustained contact unknown.")
