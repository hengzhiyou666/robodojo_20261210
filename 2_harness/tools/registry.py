"""The tools available to the local RoboDojo agent."""

from agent.tool_loop import Tool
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


def pickup_registry():
    string = {"type": "string"}
    arm_name = _choice("left_arm", "right_arm")
    available = (
        _tool(observe, "Capture a live head camera frame. Returns an observation_id and shows you its RGB image.",
              ["camera"], camera=_choice("head")),
        _tool(find_object, "Find and segment objects of the requested English category and optional color in the latest "
              "observation. Returns object IDs, image boxes, scores, and a labeled image.",
              ["observation_id", "name"], observation_id=string, name=string, color={"type": ["string", "null"]}),
        _tool(measure_object, "Measure one detected object from its aligned mask and depth. Returns its world "
              "position and stores its 3D point cloud.", ["object_id"], object_id=string),
        _tool(generate_grasp_pose, "Use GraspGenX on a measured object. For each candidate, ik_arms lists arms with "
              "solutions at both endpoints. Returns a recommended candidate and arm. Repeat on the same object "
              "to check more candidates if remaining_unchecked_count is positive.",
              ["object_id"], object_id=string),
        _tool(check_motion, "Plan and collision-check motion for the chosen arm. Phase grasp needs one candidate_id "
              "and returns a plan with pregrasp and approach segments. Phase lift checks the currently grasped "
              "object and returns a plan with a lift segment. Planning leaves the arm in place.",
              ["phase", "arm"], phase=_choice("grasp", "lift"), arm=arm_name, candidate_id={"type": "integer"}),
        _tool(move_arm, "Execute one segment from a checked plan. Pregrasp reaches the staging pose, approach reaches "
              "the grasp pose with open jaws, and lift raises and briefly holds the object. Lift returns the simulator verdict.",
              ["plan_id", "segment"], plan_id=string, segment=_choice("pregrasp", "approach", "lift")),
        _tool(control_gripper, "Open or close the specified gripper. Closing requires an arm already at a checked "
              "grasp pose. This tool controls only the jaws.", ["arm", "command"], arm=arm_name,
              command=_choice("open", "close")),
    )
    return {tool.name: tool for tool in available}
