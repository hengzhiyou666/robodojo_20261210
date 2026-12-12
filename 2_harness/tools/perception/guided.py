"""State for the head-first comparison. Tool selection and execution stay separate."""

from dataclasses import dataclass, field
from functools import partial

import numpy as np

from tools.motion.check_motion import ViewUnavailable
from .observe import MissingSearchView, current_observation


ARMS = ("left_arm", "right_arm")
WRIST = {"left_arm": "left_wrist", "right_arm": "right_wrist"}
VIEW_ACTIONS = {"clear_view", "scan", "inspect"}


def nearest_arm(manager, xyz):
    distances = {}
    for name in ARMS:
        arm = manager.get_robot_by_arm_name(name)
        base = manager.get_link_pose(arm, arm.base_link, env_idx_list=[0], is_relative=False)[0]
        distance = np.linalg.norm(np.asarray(base[:3]) - xyz)
        if not np.isfinite(distance):
            raise ValueError("无法计算目标到机械臂基座的距离")
        distances[name] = float(distance)
    return min(distances, key=distances.get), distances


@dataclass
class GuidedSearch:
    """Guide Qwen's search without initiating any motion inside a perception call."""
    stage: str = "head"
    cleared: set = field(default_factory=set)
    arm: str | None = None
    object_id: str | None = None
    checked_plan: str | None = None

    def wrap(self, registry):
        from dataclasses import replace

        return {name: replace(tool, handler=partial(self.dispatch, name, tool.handler))
                for name, tool in registry.items()}

    def cameras(self):
        if self.stage in ("left_wrist", "right_wrist"):
            return (self.stage,)
        if self.stage == "paired":
            return ("head", WRIST[self.arm])
        if self.stage == "exhausted":
            return ("head", "left_wrist", "right_wrist")
        return ("head",)

    def requested_motion(self):
        if self.stage == "clear":
            return "clear_view", next(a for a in ARMS if a not in self.cleared)
        if self.stage == "scan_left":
            return "scan", "left_arm"
        if self.stage == "scan_right":
            return "scan", "right_arm"
        if self.stage == "inspect":
            return "inspect", self.arm
        return None

    def hint(self):
        motion = self.requested_motion()
        if not motion:
            return f"Use find_object on {', '.join(self.cameras())} with the latest observation_id."
        phase, arm = motion
        if self.checked_plan:
            return f"Use move_arm with plan_id={self.checked_plan} and segment={phase}."
        extra = f" and object_id={self.object_id}" if phase == "inspect" else " only"
        return f"Request check_motion with phase={phase} and arm={arm}{extra}."

    def advance(self, ctx, phase, arm, success):
        # Failure permits a fallback, never an unchecked arm command.
        self.checked_plan = None
        if phase == "clear_view":
            self.cleared.add(arm)
            if len(self.cleared) == len(ARMS):
                self.stage = "head_retry"
        elif phase == "scan":
            self.stage = WRIST[arm] if success else ("scan_right" if arm == "left_arm" else "exhausted")
        elif phase == "inspect":
            self.stage = "paired" if success else "head_fallback"
            if success:
                ctx.report["inspection_arm"] = arm
        ctx.report.setdefault("view_actions", []).append(
            {"phase": phase, "arm": arm, "executed": success, "next_stage": self.stage})

    def dispatch(self, name, handler, ctx, /, **args):
        if name == "observe":
            # Capture all extrinsics for planning, disclose only the selected search views.
            cameras = self.cameras()
            focus = args["camera"] if args["camera"] in cameras else cameras[0]
            try:
                result = handler(ctx, camera=focus, display_cameras=cameras)
            except MissingSearchView as exc:
                if self.stage not in WRIST.values():
                    raise
                self.stage = "scan_right" if self.stage == "left_wrist" else "exhausted"
                ctx.log(f"跳过本次腕部搜索 · {exc}")
                raise ValueError(f"{exc} · Request observe with camera=head for the next view.") from exc
            self.checked_plan = None
            if self.stage == "inspect":
                # New IDs must be obtained if Qwen voluntarily reacquires the scene.
                self.stage = "head_retry" if self.cleared else "head"
            result.update(search_stage=self.stage, view_hint=self.hint())
            return result

        if name == "find_object":
            if self.requested_motion():
                raise ValueError(self.hint())
            result = handler(ctx, **args, cameras=self.cameras())
            if not result["count"]:
                self.stage = {"head": "clear", "head_retry": "scan_left",
                              "left_wrist": "scan_right", "right_wrist": "exhausted"}.get(self.stage, self.stage)
                if self.stage not in ("paired", "head_fallback", "exhausted"):
                    result["hint"] = self.hint()
            result.update(search_stage=self.stage)
            return result

        if name == "measure_object":
            if self.requested_motion() and self.stage != "inspect":
                raise ValueError(self.hint())
            result = dict(handler(ctx, **args))
            result.pop("view_hint", None)
            result.pop("inspection_arms", None)
            self.object_id = args["object_id"]
            if self.stage in ("head", "head_retry", "inspect"):
                self.arm, distances = nearest_arm(ctx.task_env.robot_manager, result["surface_median_xyz_m"])
                self.stage = "inspect"
                self.checked_plan = None
                ctx.report["base_distance_m"] = distances
                result.update(base_distance_m=distances, nearest_arm=self.arm, view_hint=self.hint())
                ctx.log(f"近臂侧拍 · 左臂 {distances['left_arm']:.3f} m，右臂 {distances['right_arm']:.3f} m，建议 {self.arm}")
            else:
                if self.stage in ("left_wrist", "right_wrist"):
                    self.arm = next(a for a in ARMS if WRIST[a] == self.stage)
                if self.stage == "exhausted":
                    self.arm = next((a for a in ARMS if WRIST[a] in result["views"]), None)
                    if self.arm is None:
                        self.arm, _ = nearest_arm(ctx.task_env.robot_manager, result["surface_median_xyz_m"])
                        self.stage = "inspect"
                        result.update(nearest_arm=self.arm, view_hint=self.hint())
                if self.stage != "inspect":
                    # If inspection planning failed no arm moved. Retain dual-arm IK in this case.
                    required = None if self.stage == "head_fallback" else self.arm
                    ctx.measurements[self.object_id]["required_arm"] = required
                    ctx.report["required_grasp_arm"] = required
                    result.update(required_grasp_arm=required, ready_for_grasps=True)
                    if self.stage == "paired":
                        contributed = WRIST[self.arm] in result["views"]
                        result["side_view_contributed"] = contributed
                        if not contributed:
                            result["fallback_reason"] = "No matching wrist mask for this head detection."
                            ctx.log("侧拍后没有匹配的腕部掩码，仅采用主摄测量")
            result.update(search_stage=self.stage)
            return result

        if name == "check_motion" and args["phase"] in VIEW_ACTIONS:
            phase, arm = args["phase"], args["arm"]
            if self.checked_plan or self.requested_motion() != (phase, arm):
                raise ValueError(self.hint())
            if args.get("candidate_id") is not None or args.get("object_id") != (
                    self.object_id if phase == "inspect" else None):
                raise ValueError(self.hint())
            current_observation(ctx)
            try:
                result = handler(ctx, **args)
            except ViewUnavailable as exc:
                self.advance(ctx, phase, arm, False)
                if phase == "inspect":
                    ctx.measurements[self.object_id]["required_arm"] = None
                    ctx.report.update(inspection_fallback=str(exc), side_view_contributed=False)
                    hint = f"Side view unavailable. Use generate_grasp_pose with object_id={self.object_id}."
                else:
                    hint = self.hint()
                raise ValueError(f"{exc} · {hint}") from exc
            self.checked_plan = result["plan_id"]
            result["view_hint"] = self.hint()
            return result

        if name == "move_arm" and args["segment"] in VIEW_ACTIONS:
            motion = self.requested_motion()
            if not motion or args["segment"] != motion[0] or args["plan_id"] != self.checked_plan:
                raise ValueError(self.hint())
            result = handler(ctx, **args)
            self.advance(ctx, *motion, True)
            result.update(search_stage=self.stage, after_observe=self.hint())
            return result

        if name == "generate_grasp_pose":
            if self.requested_motion():
                raise ValueError(self.hint())
            record = ctx.measurements.get(args["object_id"], {})
            if "required_arm" not in record:
                raise ValueError("请先在本次观测中测量目标，确认补拍结果和抓取臂")
        return handler(ctx, **args)
