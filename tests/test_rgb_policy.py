"""Independent checks of the RGB-only input boundary, tool contract and episode memory."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from rgb_agent.policy import Agent, _parse
from rgb_agent.motion.self_mask import filter_mixed_returns
from rgb_agent.motion.kinematics import X5Planner


def obs():
    state = {s + "_arm_joint_state": np.zeros(6) for s in ("left", "right")}
    state.update({s + "_ee_joint_state": [1.] for s in ("left", "right")})
    return dict(state=state, extra_info={"detailed_instruction": "Inspect the view"},
                vision={"cam_head": {"color": np.zeros((16, 16, 3), np.uint8)}},
                instruction="DO NOT USE")


class Fake:
    def __init__(self, *calls):
        self.calls = iter(calls)
        self.contexts = []

    def choose(self, instruction, tools, history, image=None):
        assert "DO NOT USE" not in str([instruction, tools, history, image])
        self.contexts.append(history)
        return next(self.calls)

    def segment(self, image, prompt):
        mask = np.zeros(image.shape[:2], bool)
        mask[4:8, 4:8] = True
        return [dict(mask=mask, score=.9)]


@pytest.mark.parametrize("value", [
    '{"tool":"a","arguments":{}}{}', '{"tool":"a","tool":"b","arguments":{}}',
    '{"tool":"a","arguments":{"x":NaN}}', '{"tool":"a","arguments":{"x":1e999}}',
    '{"finish":1,"summary":"ok"}', '{"tool":"finish","summary":"done","arguments":{}}',
])
def test_invalid_message_never_executes(value):
    with pytest.raises(ValueError):
        _parse(value)


def test_single_fenced_json():
    assert _parse('```json\n{"tool":"observe","arguments":{"camera":"head"}}\n```')["tool"] == "observe"


def test_reset_ignores_unpermitted_observations():
    agent = Agent(Fake('{"finish":true,"summary":"stop"}'))
    data = obs()
    data["vision"]["cam_head"].update(depth="DO NOT USE", segmentation="DO NOT USE")
    data["state"]["object_pose"] = "DO NOT USE"
    agent.update_obs(data)
    a = agent.get_action()
    assert len(a) == 1 and len(a[0]) == 4
    agent.update_obs(data)
    assert len(agent.get_action()) == 1 and len(agent.trace) == 1
    assert all(v.dtype == np.float32 for v in a[0].values())
    agent.reset()
    assert not agent.history and not agent.finished and agent.frame is None
    assert agent._pending_obs is None
    del data["extra_info"]["detailed_instruction"]
    with pytest.raises(ValueError, match="detailed_instruction"):
        agent.update_obs(data)
        agent.decide()


def test_stale_frame_and_call_rejections():
    agent = Agent(Fake())
    data = obs()
    agent.update_obs(data)
    agent.call("observe", {"camera":"head"})
    match = agent.call("find_object", {"camera":"head", "query":"item"})
    key = match["objects"][0]["object_id"]
    agent.update_obs(data)
    with pytest.raises(ValueError, match="stale"):
        agent.call("measure_object", {"object_id":key})
    with pytest.raises(ValueError):
        agent.call("control_gripper", {"arm":"left_arm", "command":"close", "extra":1})
    with pytest.raises(ValueError):
        agent.call("tool_not_registered", {})
    with pytest.raises(ValueError, match="still open"):
        agent.call("plan_and_check", {"mode":"carry", "arm":"left_arm", "offset_cm":[0, 0, 1]})


def test_use_latest_observation_for_motion_feedback():
    agent = Agent(Fake('{"tool":"control_gripper","arguments":{"arm":"left_arm","command":"close"}}',
                       '{"finish":true,"summary":"done"}'))
    agent.update_obs(obs())
    chunk = agent.get_action()
    assert chunk[-1]["left_ee_joint_state"][0] == 0 and chunk[-1]["right_ee_joint_state"][0] == 1
    for action in chunk:
        agent.update_obs(dict(obs(), state=action))
    agent.get_action()
    feedback = [r for r in agent.history if "feedback" in r]
    assert len(feedback) == 1 and all(v==0 for v in feedback[0]["max_abs_joint_error"].values())


def test_no_invalid_hold():
    agent = Agent(Fake())
    data = obs()
    data["state"]["left_arm_joint_state"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        agent.update_obs(data)


def test_readonly_disables_actuation():
    agent = Agent(Fake(), readonly=True)
    agent.new_frame("Test", {}, {})
    with pytest.raises(ValueError, match="not available"):
        agent.call("move_arm", {"plan_id": "m1"})


def test_no_sensor_depth_reaches_fusion():
    o = obs()
    o["vision"]["cam_head"]["depth"] = np.full((16,16), 9.)
    a = Agent(Fake(), readonly=True)
    a.update_obs(o)
    a.call("observe", {"camera":"head"})
    key = a.call("find_object", {"camera":"head","query":"item"})["objects"][0]["object_id"]
    with patch("rgb_agent.geometry.estimate", return_value=({"head": np.ones((16,16))}, {"reason": "test"})):
        m = a.call("measure_object", {"object_id":key})
    assert m["target_points"] == 16 and m["background_points"] == 240
    assert np.max(np.abs(a.frame.target)) < 3


def test_sparse_robot_band_does_not_remove_dense_surfaces_or_far_points():
    p = X5Planner()
    x = p.fk("left_arm", np.zeros(6))[:3,3]
    cloud = np.vstack([x, np.full((16,3), x+.03), x+1])
    filtered = filter_mixed_returns(p, obs()["state"], cloud)
    np.testing.assert_allclose(filtered, cloud[1:])


def test_dynamic_tools_respect_preconditions_and_reset():
    agent = Agent(Fake())
    agent.update_obs(obs())
    agent._consume_observation()
    names = lambda: {t["name"] for t in agent.available_tools()}
    assert names() == {"observe", "plan_and_check", "control_gripper"}
    agent.call("observe", {"camera": "head"})
    assert "find_object" in names()
    agent.call("find_object", {"camera": "head", "query": "shape"})
    assert "measure_object" in names()
    assert "generate_grasp_pose" not in names()
    assert "move_arm" not in names()
    agent.update_obs(obs())
    agent._consume_observation()
    assert "measure_object" not in names()


@pytest.mark.parametrize("mode,cm,expected", [
    ("free", [3, 0, -4], [.03, 0, -.04]),
    ("carry", [0, -15, 0], [0, -.155, 0]),
    ("carry", [0, 0, 2], [0, 0, .021]),
    ("carry", [0, 0, 0], [0, 0, 0]),
])
def test_offset_units_and_minimum_motion(mode, cm, expected):
    agent = Agent(Fake())
    data = obs()
    data["state"]["right_ee_joint_state"] = [0.0]
    agent.update_obs(data)
    with patch.object(agent, "_scene", return_value=np.ones((5,3))), patch.object(
        agent.motion, "plan_and_check", return_value={"plan_id":"m1"}) as plan:
        agent.call("plan_and_check", dict(arm="right_arm", mode=mode, offset_cm=cm))
        np.testing.assert_allclose(plan.call_args.kwargs["offset_m"], expected)


def test_malformed_and_extra_data_are_rejected_before_execution():
    agent = Agent(Fake('{"tool":"observe","arguments":{"camera":"head"}}{}',
                       '{"finish":true,"summary":"No actions"}'))
    agent.update_obs(obs())
    with patch.object(agent, "call") as call:
        agent.decide()
        call.assert_not_called()
    assert "error" in agent.trace[0] and agent.finished


def test_repeated_failed_call_causes_hold_and_never_implies_success():
    bad = '{"tool":"move_arm","arguments":{"plan_id":"bad"}}'
    agent = Agent(Fake(bad,bad,bad))
    agent.update_obs(obs())
    actions = agent.get_action()
    assert len(actions) == 1 and agent.finished
    for k, v in actions[0].items():
        np.testing.assert_array_equal(v, obs()["state"][k])
    assert len(agent.trace)==3 and all("error" in event for event in agent.trace)
    assert not any(row.get("finish") for row in agent.history)


def test_one_fenced_non_actuating_request_can_have_an_explanation():
    body = '{"tool":"measure_object","arguments":{"object_id":"o1_0"}}'
    assert _parse("Inspect the selected object.\n```json\n" + body + "\n```") == _parse(body)


@pytest.mark.parametrize("raw", [
    'First {} then\n```json\n{"tool":"observe","arguments":{"camera":"head"}}\n```',
    'Plan\n```json\n{"tool":"plan_and_check","arguments":{}}\n``` and another call',
    'Two\n```json\n{"tool":"observe","arguments":{}}\n```\n```json\n{"tool":"observe","arguments":{}}\n```',
    'Example\n```json\n{"tool":"move_arm","arguments":{"plan_id":"m1"}}\n```',
    'Example\n```json\n{"tool":"control_gripper","arguments":{"command":"open"}}\n```',
    'Example\n```json\n{"finish":true,"summary":"done"}\n```',
])
def test_ambiguous_requests_rejected(raw):
    with pytest.raises(ValueError):
        _parse(raw)


def test_visible_motion_modes_and_observation_evidence():
    requests = [
        '{"tool":"plan_and_check","arguments":{"mode":"free","arm":"left_arm","offset_cm":[0,0,1]}}',
        '{"tool":"move_arm","arguments":{"plan_id":"m1"}}',
        '{"finish":true,"summary":"movement requested"}',
    ]
    model = Fake(*requests)
    agent = Agent(model)
    agent.update_obs(obs())
    agent._consume_observation()
    check = next(t for t in agent.available_tools() if t["name"] == "plan_and_check")
    assert check["arguments"]["mode"] == "free" and "grasp" not in check["description"]
    state = agent.state
    with patch.object(agent, "_scene", return_value=np.ones((4, 3))), patch.object(
        agent.motion, "plan_and_check", side_effect=lambda *_a, **_k: agent.motion._store(
            state, "left_arm", [np.zeros((1, 6))], None, [0, 0, .01])):
        agent.get_action()
    assert model.contexts[1][-1]["unexecuted_plan"]["plan_id"] == "m1"
    assert model.contexts[1][-1]["robot_now"]["left_arm"].get("motion_feedback") is None
    agent.update_obs(obs())
    agent.get_action()
    assert model.contexts[2][-1]["robot_now"]["left_arm"]["motion_feedback"]["mode"] == "free"
    assert model.contexts[2][-1]["unexecuted_plan"] is None
    agent.reset()
    assert agent.last_move is None and agent.plan_info() is None


def test_observe_advertises_only_other_images_and_refreshes():
    data = obs()
    data["vision"]["cam_right_wrist"] = {
        "color": np.zeros((16,16,3), np.uint8),
        "intrinsic_matrix": np.array([[16,0,8],[0,16,8],[0,0,1]], float),
        "extrinsic_matrix": np.eye(4),
    }
    agent = Agent(Fake())
    agent.update_obs(data)
    agent.call("observe", {"camera":"head"})
    def choices():
        return next(t for t in agent.available_tools() if t["name"] == "observe")["arguments"]["camera"]
    assert choices() == "right_wrist"
    agent.call("observe", {"camera":"right_wrist"})
    assert "observe" not in {t["name"] for t in agent.available_tools()}
    agent.update_obs(data)
    agent._consume_observation()
    assert set(choices().split(" | ")) == {"head", "right_wrist"}
