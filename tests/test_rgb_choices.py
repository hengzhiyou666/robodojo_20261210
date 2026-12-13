"""Exercise discrete Qwen bindings without a GPU or a benchmark layout."""
from pathlib import Path
import sys
import json

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from rgb_agent.choices import bind, options
from rgb_agent.policy import Agent
from rgb_agent.models import VisionModels


def rig():
    m = object.__new__(VisionModels)
    a = Agent(m)
    views = {k:dict(rgb=np.ones((4,4,3),np.uint8)) for k in ("head","left_wrist","right_wrist")}
    state = {side+"_arm_joint_state": np.zeros(6) for side in ("left","right")}
    state.update({side+"_ee_joint_state": np.ones(1) for side in ("left","right")})
    a.new_frame("test",views,state)
    return a


def test_no_repeated_camera_even_after_view_switch():
    a = rig()
    for name in ("right_wrist","head","left_wrist"):
        menu=options(a)
        assert all(x["camera"] not in a.observed for x in menu["observe"]["bindings"])
        a.call("observe",dict(camera=name))
    assert "observe" not in options(a)
    a.new_frame("test",a.frame.views,a.state)
    assert len(options(a)["observe"]["bindings"])==3


def test_qwen_can_choose_different_commands_and_arms_without_preset_order():
    a = rig()
    for key in ["observe","close","free","finish"]:
        def choose(text,image=None,allowed=None,tokens=None):
            if allowed is None:
                return "[2,0,1]" if key=="free" else "end"
            return key if key in allowed else allowed[-1]
        a.models._reply = choose
        raw, meta = a.models.select(a.instruction, options(a), [{}],None)
        assert meta["selected"] == key
        req = json.loads(raw)
        if key in ("close","free"):
            assert req["arguments"]["arm"]=="right_arm"
        if key == "observe":
            assert req["arguments"]["camera"]=="right_wrist"
        if key == "finish":
            assert req["finish"]


@pytest.mark.parametrize("x", ['[0,0,0]', '[1,2]', '["x",2,0]', '[NaN,0,1]', '[0,0,1]{}'])
def test_reject_malformed_translation_before_motion(x):
    a=rig()
    with pytest.raises(ValueError):
        bind(options(a),"free",0,x)
    assert a.motion.pending_id is None


def test_tool_inputs_expire_and_repeated_failed_plan_is_not_reissued():
    a=rig()
    assert {"carry","move","verify","plan"}.isdisjoint(options(a))
    a.frame.candidates={"confidence":np.ones(1)}
    assert len(options(a)["plan"]["bindings"])==3
    a.history.append(dict(frame=1, tool="plan_and_check",arguments={"mode":"grasp","arm":"auto","offset_cm":None},error="blocked"))
    assert "plan" not in options(a)
    a.reset()
    assert a.reference is None and not a.history and not a.observed
