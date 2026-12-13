"""Single-environment server adapter for the RGB agent, with write-only traces."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.action_chunks import validate_action_chunk
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from rgb_agent.policy import Agent
from .observation import public_observation


def _array_data(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Unsupported trace type {type(value).__name__}")


class Model(ModelTemplate):
    """One persistent model owner. Episode content is reset before each trial."""

    def __init__(self, model_cfg):
        super().__init__()
        if model_cfg.get("eval_batch") or model_cfg["action_type"] != "joint":
            raise ValueError("The RGB policy supports single-environment joint control only")
        self.action_type = "joint"
        self.robot_action_dim_info = get_robot_action_dim_info(model_cfg["env_cfg_type"])
        self.model = Agent(max_turns=24)
        directory = os.environ.get("RGB_POLICY_RUN_DIR")
        self._log_root = Path(directory).absolute() if directory else None
        self._episode = 0
        self.reset()

    def reset(self):
        self.model.reset()
        self._record = None
        self._started = False
        self._ready = False
        self._hold = None

    def _write(self, **event):
        if self._record:
            line = json.dumps(event, ensure_ascii=False, default=_array_data, allow_nan=False)
            with self._record.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")

    def update_obs(self, obs):
        clean = public_observation(obs)
        if not self._started:
            # Both environment setup and eval_one_episode can call reset.
            # Start exactly one journal on the first delivered observation.
            self._episode += 1
            if self._log_root:
                directory = self._log_root / f"episode_{self._episode:04d}"
                directory.mkdir(parents=True, exist_ok=False)
                self._record = directory / "agent_trace.jsonl"
            self._started = True
            self._write(event="begin", **clean["extra_info"])
            print(f"[rgb] 第 {self._episode} 回合开始，收到 {len(clean['vision'])} 路 RGB 图像", flush=True)
        self.model.update_obs(clean)
        self._ready = True

    def get_action(self):
        if not self._ready:
            raise RuntimeError("A fresh public observation is required before requesting actions")
        self._ready = False
        if self._hold is not None:
            return self._hold_chunk()
        start = time.perf_counter()
        before = len(self.model.trace)
        try:
            actions = self.model.get_action()
            validate_action_chunk(actions, self)
        except Exception as error:
            self._write(event="error", message=str(error), exception=type(error).__name__)
            raise
        finally:
            for index, event in enumerate(self.model.trace[before:], start=before + 1):
                self._write(event="response", turn=index, response=event)
        if self.model.finished:
            # End of model generation does not terminate the evaluator.
            # Issue stationary commands in chunks; each still consumes an
            # ordinary control step and can be interrupted by the evaluator.
            self._hold = {key: np.array(value, copy=True) for key, value in actions[-1].items()}
            if len(actions) == 1:
                actions = self._hold_chunk()
            print("[rgb] 本回合已停止生成新动作，保持当前姿态，等待环境结束", flush=True)
        self._write(event="command", steps=len(actions), held=self.model.finished,
                    elapsed_ms=round((time.perf_counter() - start) * 1000), actions=actions)
        return actions

    def _hold_chunk(self):
        return [{key: value.copy() for key, value in self._hold.items()} for _ in range(25)]
