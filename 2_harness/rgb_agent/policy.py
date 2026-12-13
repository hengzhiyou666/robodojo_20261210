"""Single-environment, episode-local policy. Only Qwen can request a tool."""
from __future__ import annotations

import json
import re
import subprocess
import time

import numpy as np

from .geometry import Snapshot
from .verify import grasp_reference, verify_grasp
from .choices import options
from .motion.actions import _snapshot
from .perception.calibration import cameras_from_obs


def _tool(name, description, **args):
    return {"name": name, "description": description, "arguments": args}


VISION = [
    _tool("observe", "Inspect a current RGB view. Returns its image.", camera="head | left_wrist | right_wrist"),
    _tool("find_object", "Segment objects matching a visual phrase. Returns 2D regions only, no physical motion.",
          camera="observed camera name", query="string"),
    _tool("measure_object", "Estimate XYZ in metres from the current object's masks and calibrated RGB views.",
          object_id="string from find_object"),
    _tool("generate_grasp_pose", "Compute the 6D hand poses required for grasp planning from a measured object.",
          object_id="string from measure_object"),
]
MOTION = [
    _tool("verify_grasp", "Re-observe the selected target and compare displacement with hand motion.", arm="bound arm"),
    _tool("plan_and_check", "Plan only. grasp uses generated poses to place OPEN fingers around the measured object. carry requests minimum travel with a closed hand (5% tracking allowance up to 5 mm). free moves the wrist relative to its current position without targeting an object. World +Z is up.",
          mode="grasp | carry | free",
          arm="auto for grasp checks both arms, otherwise left_arm or right_arm",
          offset_cm="null for grasp. For carry or free use numeric [dx,dy,dz] in centimeters"),
    _tool("move_arm", "Send one checked motion. Each plan is valid once, on its original observation.",
          plan_id="string from plan_and_check"),
    _tool("control_gripper", "Actuate fingers in place. Closing can only grasp something already BETWEEN the fingers. Cancels unexecuted plans.",
          arm="left_arm | right_arm", command="close | open"),
]


def _parse(raw):
    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError("Repeated JSON keys")
        return d

    def invalid(value):
        raise ValueError(f"Non-finite number {value}")

    text = raw.strip()
    # A leading explanation may accompany a single fenced, non-actuating request.
    # Never guess which of multiple objects should run, or infer a motor command.
    match = re.fullmatch(r"([^`{}\[\]]{0,512})```(?:json)?\s*([^`]+)\s*```", text, re.S | re.I)
    data = json.loads(match.group(2) if match else text, object_pairs_hook=unique,
                      parse_constant=invalid)
    json.dumps(data, allow_nan=False)
    if isinstance(data, dict):
        if match and match.group(1) and data.get("tool") not in (
            "observe", "find_object", "measure_object", "generate_grasp_pose", "plan_and_check"
        ):
            raise ValueError("Actions and finish require a single unambiguous JSON object")
        if set(data) == {"tool", "summary"} and data["tool"] == "finish" and isinstance(data["summary"], str):
            return {"finish": True, "summary": data["summary"]}
        if set(data) == {"finish", "summary"} and data["finish"] is True and isinstance(data["summary"], str):
            return data
        if set(data) == {"tool", "arguments"} and isinstance(data["tool"], str) and isinstance(data["arguments"], dict):
            return data
    raise ValueError("Expected one tool and its arguments, or finish=true with a summary")


def _log(msg):
    print("[rgb] " + msg, flush=True)


def _ms(t0):
    return round(1000 * (time.perf_counter() - t0))


class NoDecision(RuntimeError):
    """No action was produced, even if a prior command physically succeeded."""


class Agent:
    def __init__(self, models=None, *, readonly=False, motion=None, max_turns=24):
        self.max_turns = max_turns
        if models is None:
            from .models import VisionModels
            models = VisionModels()
        self.models = models
        self.readonly = readonly
        if not readonly and motion is None:
            from .motion.actions import Motion
            motion = Motion()
        self.motion = motion
        self.tools = VISION + ([] if readonly else MOTION)
        self.reset()

    def reset(self):
        self.history, self.trace = [], []
        self.frame = self.image = self.instruction = None
        self.observed = set()
        self.state = {}
        self.actions = None
        self.last_move = None
        self.reference = None
        self._sent_plan = None
        self._pending_obs = None
        self.finished = False
        if self.motion is not None:
            self.motion.reset()

    def new_frame(self, instruction, views, state):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Missing detailed_instruction")
        if self.instruction is not None and instruction != self.instruction:
            raise ValueError("Episode changed without reset")
        if not self.readonly:
            state = _snapshot(state)
        self.instruction = instruction
        number = 1 if self.frame is None else self.frame.frame + 1
        if self.actions is not None:
            diff = {k: round(float(np.max(np.abs(state[k] - v))), 4)
                    for k, v in self.actions[-1].items()}
            feedback = dict(frame=number, feedback="new robot state after commands",
                            max_abs_joint_error=diff, object_outcome="unknown")
            if self._sent_plan:
                self.last_move = dict(**self._sent_plan, end_joint_error_rad=diff[
                    self._sent_plan["arm"] + "_joint_state"])
                self._sent_plan = None
            if self.motion:
                feedback["last_finger_commands"] = {
                    side + "_arm": ("open" if state[side + "_ee_joint_state"][0] >= 0.99 else
                                     "close requested, grasp unverified" if state[side + "_ee_joint_state"][0] <= 0.01 else
                                     "partial") for side in ("left", "right")}
                feedback["link6_displacement_xyz_m"] = {
                    arm: (self.motion.planner.fk(arm, state[arm + "_joint_state"])[:3, 3] -
                          self.motion.planner.fk(arm, self.state[arm + "_joint_state"])[:3, 3]).round(5).tolist()
                    for arm in ("left_arm", "right_arm")}
            self.history.append(feedback)
        robot = (self.motion.planner, state) if self.motion else None
        self.frame = Snapshot(views, number, self.models, robot)
        self.state = state
        self.image = self.actions = None
        self.observed.clear()
        if self.motion is not None:
            self.motion.reset()

    def update_obs(self, obs):
        instruction = obs.get("extra_info", {}).get("detailed_instruction")
        views = cameras_from_obs(obs)
        state = {key: np.array(obs["state"][key], copy=True)
                 for side in ("left", "right")
                 for key in (side + "_arm_joint_state", side + "_ee_joint_state")}
        # XPolicyLab can send observations between waypoints. Use the latest
        # at decision time so that feedback is measured across the full chunk.
        self._pending_obs = (instruction, views, _snapshot(state))

    def _consume_observation(self):
        if self._pending_obs is not None:
            self.new_frame(*self._pending_obs)
            self._pending_obs = None

    def _scene(self, exclude_selected, *, planning=False):
        if exclude_selected and self.frame.measurement:
            bg = self.frame.background
        else:
            _, bg, _ = self.frame.clouds({})
        if self.motion is not None:
            bg = self.motion.planner.without_robot(self.state, bg)
            if planning:
                from .motion.self_mask import filter_mixed_returns
                bg = filter_mixed_returns(self.motion.planner, self.state, bg)
        if not len(bg):
            raise ValueError("Scene cloud is empty")
        return bg

    def call(self, name, args):
        self._consume_observation()
        if self.frame is None or self.actions is not None or self.finished:
            raise ValueError("Awaiting a new observation or episode")
        spec = next((t for t in self.tools if t["name"] == name), None)
        if spec is None:
            raise ValueError("Tool is not available")
        fields = set(spec["arguments"])
        if name == "plan_and_check":
            if not ((args.get("mode") == "grasp" and set(args) <= fields and args.get("offset_cm") is None) or
                    (args.get("mode") in ("carry", "free") and set(args) == fields)):
                raise ValueError("Provide mode and arm, with offset_cm=null for grasp or an XYZ array for carry or free.")
        elif set(args) != fields:
            raise ValueError("Expected arguments " + str(sorted(fields)))
        frame = self.frame
        if name in ("observe", "find_object"):
            cam = args["camera"]
            if cam not in frame.views:
                raise ValueError("No such camera")
            if name == "observe":
                if cam in self.observed:
                    raise ValueError("Identical RGB frame already visible. No new information.")
                self.observed.add(cam)
                self.image = frame.views[cam]["rgb"]
                return dict(frame=frame.frame, camera=cam, shape=list(self.image.shape),
                            robot_state={k: np.asarray(v, float).round(5).tolist() for k, v in self.state.items()})
            if cam not in self.observed:
                raise ValueError("Camera has not been observed on this frame")
            found = frame.find(cam, args["query"])
            return dict(**found, evidence="Pixel locations only. No depth, contact or hand positioning inferred.")
        if name == "verify_grasp":
            if self.reference is None or self.reference.arm != args["arm"]:
                raise ValueError("No current visual grasp reference for this arm")
            return verify_grasp(self.reference, frame, args["arm"])
        if name == "measure_object":
            if self.motion:
                self.motion.reset()
            return frame.measure(**args)
        if name == "generate_grasp_pose":
            if self.motion:
                self.motion.reset()
            if not frame.measurement or args["object_id"] != frame.measurement:
                raise ValueError("Missing measurement for this object on this frame")
            poses = frame.propose(args["object_id"], self._scene(True))
            poses["effect"] = "Candidates only. No arm has reached the object."
            return poses
        if name == "plan_and_check":
            if args["mode"] == "grasp":
                if frame.candidates is None:
                    raise ValueError("Grasp planning needs 6D proposals from generate_grasp_pose for a measured object. No arm has moved.")
                plan = self.motion.check_candidates(self.state, self._scene(True, planning=True), frame.candidates,
                                                    arm=args.get("arm", "auto"), limit=len(frame.candidates["confidence"]))
                return dict(**plan, status="Planned only. Hand has NOT moved. Only move_arm executes a plan.")
            delta = args["offset_cm"]
            if isinstance(delta, str):
                delta = json.loads(delta)
            delta = np.asarray(delta)
            if delta.shape != (3,) or delta.dtype.kind not in "iuf" or not np.isfinite(delta).all():
                raise ValueError("Expected a three-component offset_cm")
            delta = delta.astype(float) / 100
            if args["arm"] not in ("left_arm", "right_arm"):
                raise ValueError("Translation needs a named arm")
            side = args["arm"].split("_")[0]
            if args["mode"] == "carry" and self.state[side + "_ee_joint_state"][0] >= 0.99:
                raise ValueError("The selected gripper is still open. It cannot carry an object.")
            # The margin belongs to minimum-travel commands only. Recheck
            # the extended trajectory; never lower the acceptance threshold.
            request = delta
            distance = np.linalg.norm(delta)
            if args["mode"] == "carry" and 0 < distance < 0.64:
                delta = delta * (1 + min(.05, .005 / distance, (.64 - distance) / distance))
            plan = self.motion.plan_and_check(self.state, self._scene(False, planning=True), None,
                                            args["arm"], offset_m=delta)
            return dict(**plan, requested_m=request.tolist(), status="Planned only. Hand has NOT moved.")
        if name == "move_arm":
            plan = self.plan_info()
            self.actions = self.motion.move_arm(self.state, **args)
            self._sent_plan = plan
            if plan and plan["mode"] == "grasp":
                self.reference = grasp_reference(frame, arm=plan["arm"], candidate_id=plan["candidate_id"])
        elif name == "control_gripper":
            if args["command"] not in ("close", "open"):
                raise ValueError("Expected command close or open")
            if args["command"] == "open" and self.reference and self.reference.arm == args["arm"]:
                self.reference = None
            self.actions = self.motion.control_gripper(self.state, args["arm"],
                                                       float(args["command"] == "open"))
        result = dict(status="commands prepared, outcome unknown", steps=len(self.actions))
        if name == "move_arm":
            result["effect"] = "Arm only. Both grippers retain their prior commands."
        else:
            result["effect"] = "Fingers only. No arm movement. Object motion has not been confirmed."
        return result

    def plan_info(self):
        """Expose only a still-live plan. Command feedback arrives with the next state."""
        if self.motion is None or self.motion.pending_id is None:
            return None
        for e in reversed(self.history):
            if e.get("tool") == "plan_and_check" and e.get("result", {}).get("plan_id") == self.motion.pending_id:
                return dict(plan_id=self.motion.pending_id, arm=e["result"]["arm"], candidate_id=e["result"].get("candidate_id"),
                            mode=e["arguments"]["mode"], frame=e["frame"])
        return None

    def available_tools(self):
        """Describe capabilities with bound inputs, independent of task identity."""
        frame = self.frame
        requires = {"verify_grasp": self.reference is not None, "find_object": bool(self.observed),
                    "measure_object": bool(frame.objects),
                    "generate_grasp_pose": bool(frame.measurement),
                    "move_arm": self.motion is not None and self.motion.pending_id is not None}
        result = []
        for tool in self.tools:
            name = tool["name"]
            if not requires.get(name, True):
                continue
            if name == "observe":
                choices = [cam for cam, view in frame.views.items() if cam not in self.observed]
                if not choices:
                    continue
                tool = dict(tool, arguments={"camera": " | ".join(choices)})
            if name == "measure_object":
                tool = dict(tool, arguments={"object_id": " | ".join(frame.objects)})
            if name == "generate_grasp_pose":
                tool = dict(tool, arguments={"object_id": frame.measurement})
            if name == "plan_and_check":
                # Any arm can always move freely. A transport request is
                # meaningful only for an arm commanded to close.
                modes = []
                if frame.candidates is not None:
                    modes.append("grasp")
                if any(self.state[k + "_ee_joint_state"][0] < .99 for k in ("left", "right")):
                    modes.append("carry")
                modes.append("free")
                descriptions = {
                    "grasp": "grasp targets a generated pose with OPEN fingers (auto tries both arms, offset_cm=null).",
                    "carry": "carry requests minimum travel with closed fingers (5% allowance up to 5 mm).",
                    "free": "free translates the wrist from its present location without targeting detected objects.",
                }
                args = dict(mode=" | ".join(modes),
                            arm="auto (grasp only) | left_arm | right_arm" if "grasp" in modes else "left_arm | right_arm",
                            offset_cm="world [dx,dy,dz] in centimeters, +Z up" + (" or null for grasp" if "grasp" in modes else ""))
                tool = dict(tool, arguments=args, description="Plan only. " + " ".join(descriptions[m] for m in modes))
            if name == "move_arm":
                tool = dict(tool, arguments=dict(plan_id=self.motion.pending_id))
            result.append(tool)
        return result

    def evidence(self):
        """Describe the latest commanded motion without assuming object contact."""
        arm_state = {}
        for side in ("left", "right"):
            arm = side + "_arm"
            if side + "_ee_joint_state" not in self.state:
                continue
            opening = self.state[side + "_ee_joint_state"][0]
            info = {"finger_command": "open" if opening >= .99 else "closed" if opening <= .01 else "partial"}
            if self.last_move and self.last_move["arm"] == arm:
                mode = self.last_move["mode"]
                info["motion_feedback"] = self.last_move
                if mode == "grasp":
                    info["meaning"] = ("Last arm command targeted a predicted grasp pose. Fingers still open, no grip."
                                       if opening >= .99 else
                                       "Last arm command targeted a grasp pose. Finger closure requested. Hold unverified.")
                elif mode == "carry":
                    info["meaning"] = "Transport motion commanded. Measure the object separately to verify displacement."
            arm_state[arm] = info
        return arm_state

    def decide(self, limit=16):
        self._consume_observation()
        if self.frame is None or self.actions is not None or self.finished:
            raise ValueError("Need a fresh observation")
        previous_failure, repeats = None, 0
        deadline = time.monotonic() + 85
        for _ in range(min(limit, self.max_turns - len(self.trace))):
            if time.monotonic() > deadline:
                raise NoDecision("Decision time limit exceeded")
            t0 = time.perf_counter()
            visible = next((k for k,v in self.frame.views.items() if self.image is v["rgb"]), None)
            context = self.history + [dict(current_frame=self.frame.frame, image_already_visible=visible,
                current_measurement=self.frame.measurement, poses_ready=self.frame.candidates is not None,
                unexecuted_plan=self.plan_info(), robot_now=self.evidence(),
                request=self.instruction, units="1 m = 100 cm",
                note="Ground decisions in the current scene. Arm movement is not evidence of object movement.")]
            tools = self.available_tools()
            menu = options(self)
            selection = None
            if hasattr(self.models, "select"):
                try:
                    raw, selection = self.models.select(self.instruction, menu, context, self.image)
                except ValueError as exc:
                    self.history.append(dict(error=str(exc)[:160]))
                    self.trace.append(dict(frame=self.frame.frame, error=str(exc), model_ms=_ms(t0)))
                    _log(f"Qwen 第 {len(self.trace)} 次回复 · 参数校验失败 · {exc} [{_ms(t0)}ms]")
                    continue
            else:
                raw = self.models.choose(self.instruction, tools, context, image=self.image)
            elapsed = _ms(t0)
            event = dict(frame=self.frame.frame, raw=raw, model_ms=elapsed,
                         selection=selection, offered=[t["name"] for t in tools])
            self.trace.append(event)
            _log(f"──────── Qwen 第 {len(self.trace)} 次回复 ────────")
            try:
                req = _parse(raw)
            except ValueError as exc:
                event["error"] = str(exc)
                self.history.append({"error": "Invalid response. Supply just one JSON object. " + str(exc)[:160]})
                _log(f"请求格式错误 · {exc} [{elapsed}ms]")
                continue
            if req.get("finish"):
                self.finished = True
                self.history.append(req)
                _log(f"Qwen 结束本轮 · {req['summary']} [{elapsed}ms]")
                return None
            name, args = req["tool"], req["arguments"]
            _log(f"Qwen 选中工具：{name} {json.dumps(args, ensure_ascii=False)} [{elapsed}ms]")
            _log(f"Harness 调用 {name}")
            start = time.perf_counter()
            try:
                if name not in event["offered"]:
                    raise ValueError("Missing current inputs for tool or unknown tool name")
                if any(e.get("frame") == self.frame.frame and e.get("tool") == name and
                       e.get("arguments") == args for e in self.history):
                    raise ValueError("Identical request on unchanged observation")
                result = self.call(name, args)
                event["result"] = result
                message = f"{name} 执行成功 · {json.dumps(result, ensure_ascii=False)[:260]}"
                # plan_and_check owns pose selection. Keep full numerical candidates
                # in the trace, not in the dialogue as fictitious command arguments.
                if name == "generate_grasp_pose" and not self.readonly:
                    response = dict(result={k: v for k, v in result.items() if k != "best"})
                else:
                    response = dict(result=result)
            except (TypeError, ValueError, KeyError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                event["error"] = str(exc)
                # Never put arbitrary subprocess logs, paths or internal diagnostics into the prompt.
                message = f"{name} 执行失败 · {exc}"
                response = dict(error=str(exc)[:220] if isinstance(exc, ValueError) else "Tool execution failed")
            event["tool_ms"] = _ms(start)
            _log(f"{message} [{event['tool_ms']}ms]")
            self.history.append(dict(frame=self.frame.frame, **req, **response))
            failure = (req, response) if "error" in response else None
            repeats = repeats + 1 if failure and failure == previous_failure else int(bool(failure))
            previous_failure = failure
            if repeats >= 3:
                raise NoDecision("Repeated same failed request on unchanged observation")
            if self.actions is not None:
                return self.actions
        raise NoDecision("Tool budget exhausted without an action or finish")

    def get_action(self):
        """Single environment only. A model finish never determines evaluator success."""
        self._consume_observation()
        try:
            actions = None if self.finished else self.decide()
        except NoDecision as exc:
            _log(f"未得到有效动作，保持当前位姿 · {exc}")
            self.finished = True
            actions = None
        if actions is None:
            # Continue holding at the observed state. Only the evaluator can end the episode.
            return [{k: v.astype(np.float32) for k, v in self.state.items()}]
        return actions
