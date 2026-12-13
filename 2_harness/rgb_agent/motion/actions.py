"""One-use motion checks and complete 25 Hz joint commands for the dual X5.

RoboDojo reports the last normalized gripper command, not measured finger
positions. Keep that signal unchanged in arm moves. X5Planner uses the
open-finger approximation for these six-angle arm observations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kinematics import X5Planner

_ARMS = ("left_arm", "right_arm")
_HZ = 25
# One request spans at most one nominal X5 reach (metres). From the URDF,
# .02 + .264 + hypot(.245, .056) + .06775 + .02895 is about .632 m.
# IK and scene checks still decide the feasibility of each actual pose.
_MAX_OFFSET_M = 0.64
_GRIPPER_RATE = 2.0  # normalized travel per second
# X5A.urdf joint1...6 symmetric limits. A gripper-only request bypasses
# planning, so the held arm commands also need a bounds check.
_JOINT_LIMITS = np.array([10.0] * 5 + [3.14])


def _numeric(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must have finite real values and shape {shape}")
    return a


def _snapshot(state):
    """Copy only the four public joint fields that are also command fields."""
    if state is None:
        raise ValueError("Missing joint state")
    result = {}
    for side in ("left", "right"):
        joint_key = side + "_arm_joint_state"
        opening_key = side + "_ee_joint_state"
        if joint_key not in state or opening_key not in state:
            raise ValueError(f"Missing {side} arm or gripper joint state")
        q = _numeric(state[joint_key], (6,), joint_key)
        g = _numeric(state[opening_key], (1,), opening_key)
        if not -1e-6 <= g[0] <= 1 + 1e-6:
            raise ValueError(f"{opening_key} must be normalized to [0, 1]")
        if np.any(np.abs(q.astype(float)) > _JOINT_LIMITS + 1e-6):
            raise ValueError(f"{joint_key} outside X5 joint limits")
        result[joint_key] = q.astype(np.float32)
        result[opening_key] = np.clip(g, 0, 1).astype(np.float32)
    return result


def _candidate_arrays(candidates):
    arrays = []
    for key in ("pregrasp_world", "grasp_world"):
        if candidates is None or key not in candidates:
            raise ValueError(f"Missing {key} candidates")
        values = np.asarray(candidates[key])
        if values.ndim != 3 or values.shape[1:] != (4, 4) or values.dtype.kind not in "iuf":
            raise ValueError(f"Invalid {key} candidates, expected a numeric (N, 4, 4) array")
        arrays.append(values)
    if len(arrays[0]) != len(arrays[1]):
        raise ValueError("Mismatched pregrasp and grasp candidate counts")
    return arrays


def _candidate(candidates, row):
    if isinstance(row, (bool, np.bool_)) or not isinstance(row, (int, np.integer)) or row < 0:
        raise ValueError("candidate_id must be a nonnegative integer row index")
    arrays = _candidate_arrays(candidates)
    if row >= len(arrays[0]):
        raise ValueError("candidate_id outside available rows")
    return [_numeric(a[row], (4, 4), "candidate pose").astype(float) for a in arrays]


def _commands(snapshot, active_key, values):
    # Per-sample copies let queue consumers mutate a command without changing
    # any future action, cached path, or observation.
    return [
        {key: (row if key == active_key else value).copy() for key, value in snapshot.items()}
        for row in values
    ]


@dataclass(frozen=True)
class _Plan:
    plan_id: str
    arm: str
    start: dict
    path: np.ndarray


class Motion:
    """Store only the latest successful check. Every plan can be consumed once."""

    def __init__(self, planner=None):
        self.planner = X5Planner() if planner is None else planner
        self._serial = 0
        self.reset()

    @property
    def pending_id(self):
        return None if self._pending is None else self._pending.plan_id

    def reset(self):
        """Discard a pending check without recycling its identifier."""
        self._pending = None

    def plan_and_check(self, state, background, candidates, arm, candidate_id=None, offset_m=None):
        """Check one sorted candidate row or a world XYZ translation in metres.

        Both candidate poses are checked together, without a gripper action.
        Relative translations preserve the current link6 orientation. Failures
        raise ValueError and supersede any previous plan. A successful return
        is JSON serializable and contains no executable joint arrays.
        """
        self.reset()
        if arm not in _ARMS:
            raise ValueError(f"Invalid arm {arm!r}")
        if (candidate_id is None) == (offset_m is None):
            raise ValueError("Supply exactly one of candidate_id or offset_m")
        start = _snapshot(state)
        if candidate_id is not None:
            goals = _candidate(candidates, candidate_id)
            candidate_id = int(candidate_id)
        else:
            offset = _numeric(offset_m, (3,), "offset_m").astype(float)
            if np.linalg.norm(offset) > _MAX_OFFSET_M:
                raise ValueError(f"World offset exceeds {_MAX_OFFSET_M} m per request")
            goal = self.planner.fk(arm, start[arm + "_joint_state"]).copy()
            goal[:3, 3] += offset
            goals = [goal]
            offset_m = offset.tolist()

        segments = self.planner.plan(start, arm, goals, background=background)
        return self._store(start, arm, segments, candidate_id, offset_m)

    def check_candidates(self, state, background, candidates, arm="auto", limit=24):
        """Check ranked rows in order without moving or changing either gripper.

        Limit counts rows. With auto, each row can take two arm checks,
        nearest base first. num_checked counts (row, arm) attempts including
        the success. Only the first fully valid plan is eligible for move_arm.
        """
        self.reset()
        if (
            isinstance(limit, (bool, np.bool_))
            or not isinstance(limit, (int, np.integer))
            or limit < 1
        ):
            raise ValueError("limit must be a positive integer number of candidate rows")
        start = _snapshot(state)
        pregrasp, grasp = _candidate_arrays(candidates)
        ordered_pairs = zip(pregrasp[:limit], grasp[:limit])
        row, side, segments, failures = self.planner.plan_candidates(
            start, ordered_pairs, arm=arm, background=background
        )
        result = self._store(start, side, segments, row, None)
        result.update(
            num_checked=sum(failures.values()) + 1,
            rows_checked=row + 1,
            failure_counts=failures,
        )
        return result

    def _store(self, start, arm, segments, candidate_id, offset_m):
        if len(segments) != (2 if candidate_id is not None else 1):
            raise ValueError("Incomplete motion plan")
        arrays = []
        for segment in segments:
            q = np.asarray(segment, dtype=np.float32)
            if q.ndim != 2 or q.shape[1] != 6 or not len(q) or not np.isfinite(q).all():
                raise ValueError("Expected nonempty finite (T, 6) motion segments")
            if np.any(np.abs(q) > _JOINT_LIMITS + 1e-6):
                raise ValueError("Planned command outside X5 joint limits")
            arrays.append(q)
        path = np.concatenate(arrays)
        self._serial += 1
        plan_id = f"m{self._serial}"
        self._pending = _Plan(plan_id, arm, start, path)
        return {
            "plan_id": plan_id,
            "arm": arm,
            "candidate_id": candidate_id,
            "offset_m": offset_m,
            "steps": len(path),
            "segment_steps": [len(q) for q in arrays],
            "duration_s": len(path) / _HZ,
        }

    def move_arm(self, state, plan_id):
        """Consume a checked path only at its original dual-arm command state."""
        plan = self._pending
        if plan is None or not isinstance(plan_id, str) or plan_id != plan.plan_id:
            raise ValueError("Unknown, superseded or consumed plan_id")
        self.reset()
        current = _snapshot(state)
        if any(not np.array_equal(current[k], q) for k, q in plan.start.items()):
            raise ValueError("Stale plan: observed robot state changed. Use plan_and_check again.")
        return _commands(current, plan.arm + "_joint_state", plan.path)

    def control_gripper(self, state, arm, opening):
        """Interpolate one normalized command (0 closed, 1 open), holding both arms."""
        self.reset()
        if arm not in _ARMS:
            raise ValueError(f"Invalid arm {arm!r}")
        target = float(_numeric(opening, (), "opening"))
        if not 0 <= target <= 1:
            raise ValueError("opening must be normalized to [0, 1]")
        start = _snapshot(state)
        key = arm.split("_")[0] + "_ee_joint_state"
        initial = float(start[key][0])
        ticks = max(1, math.ceil(abs(target - initial) * _HZ / _GRIPPER_RATE))
        values = np.linspace(initial, target, ticks + 1, dtype=np.float32)[1:, None]
        return _commands(start, key, values)
