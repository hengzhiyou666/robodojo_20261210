"""XPolicyLab client/server contract on synthetic observations only."""
import asyncio
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "3_benchmark" / "RoboDojo"
for folder in (ROOT / "2_harness", BENCH, BENCH / "XPolicyLab"):
    sys.path.insert(0, str(folder))
pytest.importorskip("XPolicyLab.utils.process_data")
from XPolicyLab.utils.process_data import encode_image_bit
from rgb_policy import model
from rgb_policy.deploy import eval_one_episode
from rgb_policy.observation import public_observation


def sample():
    state = {k+"_arm_joint_state": np.zeros(6, np.float32) for k in ("left", "right")}
    state.update({k+"_ee_joint_state": [1.] for k in ("left", "right")})
    state["object_poses"] = "forbidden"
    return dict(extra_info={"detailed_instruction": "Describe what you see.", "label": "forbidden"},
                env_idx=5, instruction="forbidden", state=state, vision={
                    "cam_head": {"color": np.full((16,16,3), [216,22,30], np.uint8),
                                 "depth": "forbidden", "approximate_depth": "forbidden",
                                 "labels": "forbidden"},
                    "debug_camera": {"color": "forbidden"}})


class ClientAgent:
    def __init__(self, max_turns):
        assert max_turns == 24
        self.reset()

    def reset(self):
        self.trace = []
        self.finished = False
        self.frames = []

    def update_obs(self, obs):
        assert "forbidden" not in str(obs)
        self.frames.append(obs)

    def get_action(self):
        self.trace.append(dict(model_ms=1))
        state = self.frames[-1]["state"]
        self.finished = len(self.trace) == 2
        return [{k: np.asarray(v, dtype=np.float32) for k,v in state.items()}
                for _ in range(1 if self.finished else 3)]


@pytest.fixture()
def adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("RGB_POLICY_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(model, "Agent", ClientAgent)
    return model.Model(dict(env_cfg_type="arx_x5", action_type="joint"))


def test_filtering_and_fail_closed():
    data = sample()
    data["vision"]["cam_head"]["intrinsic_matrix"] = np.diag([20,20,1])
    obs = public_observation(data)
    assert set(obs.keys()) == {"extra_info","state","vision"}
    assert set(obs["vision"]) == {"cam_head"}
    assert set(obs["vision"]["cam_head"]) == {"color","intrinsic_matrix"}
    assert "forbidden" not in str(obs)
    assert "depth" in data["vision"]["cam_head"]
    data["extra_info"].clear()
    with pytest.raises(ValueError, match="detailed_instruction"):
        public_observation(data)


def test_reset_journal_and_hold(tmp_path, adapter):
    previous = adapter.model
    for epoch in [1,2]:
        adapter.reset()
        adapter.reset()
        with pytest.raises(RuntimeError, match="fresh"):
            adapter.get_action()
        for steps in [3,25,25]:
            adapter.update_obs(sample())
            assert len(adapter.get_action()) == steps
        journal = tmp_path/f"episode_{epoch:04d}"/"agent_trace.jsonl"
        assert adapter.model is previous and "forbidden" not in journal.read_text()
        assert [e["turn"] for e in map(json.loads, journal.read_text().splitlines())
                if e["event"] == "response"] == [1,2]


class Endpoint:
    robot_action_dim_info = {"arm_dim": [6,6], "ee_dim": [1,1]}
    action_type = "joint"

    def __init__(self, encoded):
        self.encoding = encoded
        self.frames = self.steps = 0

    def get_obs(self):
        self.frames += 1
        obs = sample()
        if self.encoding:
            view = obs["vision"]["cam_head"]
            view["color"] = encode_image_bit(view["color"])
        return obs

    def is_episode_end(self):
        return self.steps >= 7

    def take_action(self, action):
        self.steps += 1
        assert self.steps <= 7


def test_only_decision_frames_cross_wire(adapter):
    class Loop:
        def call(self, func_name, obs=None):
            func = getattr(adapter,func_name)
            if obs is not None:
                assert "forbidden" not in str(obs)
                return func(obs)
            return func()
    env = Endpoint(False)
    eval_one_episode(env,Loop())
    assert env.steps == env.frames == 7
    assert len(adapter.model.frames) == 2


@pytest.mark.parametrize("encoded", [False, True])
def test_ws_roundtrip(adapter, encoded):
    pytest.importorskip("websockets.asyncio.server")
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig
    from client_server.ws.model_client import WsModelClient

    def run_client(url):
        env = Endpoint(encoded)
        with WsModelClient(url=url, evaluation_id="test", trial_id="test",
                           max_connect_attempts=1, request_timeout_s=5) as client:
            eval_one_episode(env, client)
        assert env.frames == env.steps == 7

    async def run():
        server = PolicyServer(adapter, PolicyServerConfig(host="127.0.0.1",port=0))
        await server.start()
        try:
            await asyncio.to_thread(run_client,server.url)
        finally:
            await server.stop()
    asyncio.run(run())
    assert len(adapter.model.frames) == 2
    rgb = adapter.model.frames[0]["vision"]["cam_head"]["color"]
    assert rgb.shape == (16,16,3) and rgb[0,0,0] > 200 and rgb[0,0,2] < 40


def test_real_agent_reused_across_synthetic_episodes(tmp_path, monkeypatch):
    """Exercise the actual runtime with only the learned model replaced."""

    class StubVision:
        def choose(self, instruction, tools, history, image=None):
            assert "forbidden" not in str([instruction, tools, history])
            return '{"finish":true,"summary":"Interface test only."}'

    monkeypatch.setenv("RGB_POLICY_RUN_DIR", str(tmp_path))
    monkeypatch.setattr("rgb_agent.models.VisionModels", StubVision)
    adapter = model.Model(dict(env_cfg_type="arx_x5", action_type="joint"))
    agent = adapter.model
    for instruction in ("Inspect near objects.", "Survey the workspace."):
        adapter.reset()
        obs = sample()
        obs["extra_info"]["detailed_instruction"] = instruction
        adapter.update_obs(obs)
        actions = adapter.get_action()
        assert len(actions) == 25 and agent is adapter.model
        assert agent.finished and agent.instruction == instruction
        assert len(agent.trace) == 1
