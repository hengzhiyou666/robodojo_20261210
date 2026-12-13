"""Exercise the actual public XPolicyLab single-environment loop with synthetic data."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "2_harness"))
sys.path.insert(0, str(ROOT / "3_benchmark" / "RoboDojo"))
from rgb_agent.policy import Agent

deploy = pytest.importorskip("XPolicyLab.policy.demo_policy.deploy")


class SyntheticEndpoint:
    robot_action_dim_info = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
    action_type = "joint"

    def __init__(self):
        self.steps = 0
        self.state = {side+"_arm_joint_state": np.zeros(6) for side in ("left", "right")}
        self.state.update({side+"_ee_joint_state": np.ones(1) for side in ("left", "right")})

    def is_episode_end(self):
        return self.steps >= 14

    def take_action(self, action):
        self.state = action
        self.steps += 1

    def get_obs(self):
        rgb = np.zeros((16, 16, 3), np.uint8)
        return dict(state=self.state,
                    extra_info={"detailed_instruction": "Test actuator interface"},
                    vision={"cam_head": {"color": rgb}})


class DummyModel:
    def __init__(self):
        self.replies = iter(['{"tool":"control_gripper","arguments":{"arm":"left_arm","command":"close"}}',
                             '{"finish":true,"summary":"end of interface test"}'])

    def choose(self, *args, **kwargs):
        return next(self.replies)


class LocalClient:
    def __init__(self):
        self.agent = Agent(DummyModel())
        self.calls = []

    def call(self, func_name, **kwargs):
        self.calls.append(func_name)
        return getattr(self.agent, func_name)(**kwargs)


def test_public_single_episode_client():
    env, client = SyntheticEndpoint(), LocalClient()
    deploy.eval_one_episode(env, client)
    assert client.calls[0] == "reset"
    assert client.calls.count("update_obs") == env.steps == 14
    assert client.calls.count("get_action") == 2
    assert env.state["left_ee_joint_state"].item() == 0
    assert env.state["right_ee_joint_state"].item() == 1
    assert client.agent.finished
