"""The tools available to the local RoboDojo agent."""

from agent.tool_loop import Tool
from pickup_capture import PICKUP_CAMERAS
from tools.grasp.generate_grasp_pose import generate_grasp_pose
from tools.gripper.control_gripper import control_gripper
from tools.motion.check_motion import check_motion
from tools.motion.move_arm import move_arm
from tools.perception.find_object import find_object
from tools.perception.measure_object import measure_object
from tools.perception.observe import observe


def _tool(handler, description, required, **properties):
    return Tool(handler.__name__, description, {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }, handler)


def _choice(*values):
    return {"type": "string", "enum": list(values)}


def pickup_registry(strategy="multiview"):
    if strategy not in ("guided", "multiview"):
        raise ValueError(f"未知观察策略 {strategy!r}")
    guided = strategy == "guided"
    phases = ("clear_view", "scan") if guided else ()
    string = {"type": "string"}
    arm_name = _choice("left_arm", "right_arm")
    available = (
        _tool(observe, "Capture calibrated RGB-D and show the current search view." if guided else
              "Capture all available RGB-D views together. Choose the main view (head for overview). "
              "Returns one observation_id and a labeled camera preview.",
              ["camera"], camera=_choice(*PICKUP_CAMERAS)),
        _tool(find_object, "Segment the current search views using a category and optional color." if guided else
              "Segment the requested category and optional color in all views of the latest "
              "observation. Returns object IDs, camera names, boxes, scores and labeled images.",
              ["observation_id", "name"], observation_id=string, name=string, color={"type": ["string", "null"]}),
        _tool(measure_object, "Measure one detected object using masks and depth from matching views. "
              "Returns world position and saves its combined 3D point cloud.", ["object_id"], object_id=string),
        _tool(generate_grasp_pose, "Use GraspGenX on a measured object. For each candidate, ik_arms lists arms with "
              "solutions at both endpoints. Returns a recommended candidate and arm. Repeat on the same object "
              "to check more candidates if remaining_unchecked_count is positive.",
              ["object_id"], object_id=string),
        _tool(check_motion, ("clear_view withdraws one arm from the head view. scan points its wrist at "
              "the table. Both take phase and arm only. " if guided else "") +
              "Plan and collision-check motion for the chosen arm. Phase inspect needs "
              "a measured object_id and plans a contact-free wrist viewpoint with open fingers. "
              "Phase grasp needs one candidate_id "
              "and returns a plan with pregrasp and approach segments. Phase lift checks the currently grasped "
              "object and returns a plan with a lift segment. Planning leaves the arm in place.",
              ["phase", "arm"], phase=_choice(*phases, "inspect", "grasp", "lift"), arm=arm_name,
              candidate_id={"type": "integer"}, object_id=string),
        _tool(move_arm, "Execute one segment from a checked plan. Inspect moves the wrist to look at the object. "
              "Pregrasp reaches the staging pose, approach reaches "
              "the grasp pose with open jaws, and lift raises and briefly holds the object. Lift returns the simulator verdict.",
              ["plan_id", "segment"], plan_id=string, segment=_choice(*phases, "inspect", "pregrasp", "approach", "lift")),
        _tool(control_gripper, "Open or close the specified gripper. Closing requires an arm already at a checked "
              "grasp pose. This tool controls only the jaws.", ["arm", "command"], arm=arm_name,
              command=_choice("open", "close")),
    )
    registry = {tool.name: tool for tool in available}
    if guided:
        from tools.perception.guided import GuidedSearch

        return GuidedSearch().wrap(registry)
    return registry
