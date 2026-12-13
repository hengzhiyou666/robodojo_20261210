"""Episode-local, typed capabilities. No task names, rollout data or ordered script."""
import json
import numpy as np


def options(agent):
    """Offer exactly actions whose input bindings are live; never execute an option here."""
    frame = agent.frame
    motion = agent.motion
    current = [e for e in agent.history if e.get("frame") == frame.frame and "tool" in e]
    options = {}

    def offer(key, detail, name, bindings):
        choices = [b for b in bindings if not any(
            c["tool"] == name and c["arguments"] == b for c in current)]
        if choices:
            options[key] = dict(description=detail, tool=name, bindings=choices)

    offer("observe", "Inspect an unseen RGB camera view of the current scene.",
          "observe", [dict(camera=k) for k in frame.views if k not in agent.observed])
    # Different phrases remain possible on an observed image. Limit redundant
    # attempts per view, and never spend a second inference on the identical query.
    offer("find", "Locate an object by its appearance in an inspected image, returning 2D IDs.",
          "find_object", [dict(camera=k) for k in frame.views if k in agent.observed and
                          not any(e["tool"]=="find_object" and e["arguments"].get("camera")==k
                                  and e.get("result",{}).get("count",0) for e in current) and
                          sum(e["tool"]=="find_object" and e["arguments"].get("camera")==k for e in current)<2])
    offer("measure", "Get 3D geometry of a detected object needed for manipulation.",
          "measure_object", [dict(object_id=k) for k in frame.objects if k != frame.measurement])
    if frame.measurement and frame.candidates is None:
        offer("generate", "Generate possible hand poses around the measured object.",
              "generate_grasp_pose", [dict(object_id=frame.measurement)])
    if motion:
        arms = ("left_arm", "right_arm")
        g = {a: agent.state[a.split("_")[0]+"_ee_joint_state"][0] for a in arms}
        if frame.candidates is not None:
            ready = [a for a in arms if g[a] >= .99]
            if len(ready) == 2:
                ready.insert(0, "auto")
            if any(e.get("error") and e.get("arguments",{}).get("mode")=="grasp" and
                   e["arguments"].get("arm")=="auto" for e in current):
                ready = []
            offer("plan", "Plan a collision-checked reach to an object using generated grasp poses.",
                  "plan_and_check", [dict(mode="grasp",arm=a,offset_cm=None) for a in ready])
        if motion.pending_id is not None:
            offer("move", "Execute the pending plan now, preserving finger commands.",
                  "move_arm", [dict(plan_id=motion.pending_id)])
        offer("close", "Close fingers to grasp something between them at the current hand pose.",
              "control_gripper", [dict(arm=a, command="close") for a in arms if g[a] > .01])
        offer("open", "Open fingers to release or prepare the hand.",
              "control_gripper", [dict(arm=a, command="open") for a in arms if g[a] < .99])
        # A stationary pose after closing cannot supply co-motion evidence.
        if (agent.reference is not None and agent.last_move and
                agent.last_move["arm"] == agent.reference.arm and agent.last_move["mode"] != "grasp"):

            offer("verify", "Use fresh RGB geometry to assess object motion versus hand motion.",
                  "verify_grasp", [dict(arm=agent.reference.arm)])
        for mode, detail in (("carry", "Plan motion of a closed hand to lift or transport the object. Must execute separately."),
                             ("free", "Plan wrist translation for repositioning, without targeting an object.")):
            offer(mode, detail, "plan_and_check", [dict(mode=mode,arm=a) for a in arms
                if (mode=="free" or g[a]<.99) and sum(e["tool"]=="plan_and_check" and
                e["arguments"].get("arm")==a and e["arguments"].get("mode")==mode for e in current)<2])
    options["finish"] = dict(description="Stop, preserving current posture. Report progress or uncertainty.",
                             tool="finish",bindings=[{}])
    return options


def bind(menu, key, index, extra=None):
    """Do not interpolate or evaluate model text as a request."""
    action = menu[key]
    args = action["bindings"][index].copy()
    if key == "finish":
        return dict(finish=True, summary=str(extra or "Stopped."))
    if key == "find":
        if not isinstance(extra, str) or not 0 < len(extra.strip()) <= 128:
            raise ValueError("Expected one visual query")
        args["query"] = extra.strip()
    elif key in ("carry","free"):
        delta = np.asarray(json.loads(extra))
        if delta.shape != (3,) or delta.dtype.kind not in "iuf" or not np.isfinite(delta).all() or not delta.any():
            raise ValueError("Expected a nonzero displacement [dx,dy,dz] in cm")
        args["offset_cm"] = delta.tolist()
    return dict(tool=action["tool"], arguments=args)


def recent(history):
    """Bound prompt size; complete events remain in the episode log."""
    events=[]
    for e in history[-12:]:
        if "feedback" in e:
            events.append(dict(actual_arm_displacement_m=e.get("link6_displacement_xyz_m")))
        elif "tool" in e:
            result = {k:v for k,v in e.get("result",{}).items()
                      if k not in ("robot_state","shape","duration_s","segment_steps","best","effect","scale_check")}
            events.append([e["tool"],e["arguments"], e.get("error",result)])
        elif "error" in e:
            events.append({"invalid":e["error"]})
    return events
