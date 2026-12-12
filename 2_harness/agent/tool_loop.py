"""Run one Qwen decision at a time against the registered tools."""

from dataclasses import dataclass
import json
import math
import re
from time import perf_counter_ns
from typing import Callable


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable

    def spec(self):
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def validate(self, arguments):
        properties = self.parameters["properties"]
        unknown = arguments.keys() - properties.keys()
        missing = set(self.parameters["required"]) - arguments.keys()
        if unknown:
            raise ValueError(f"未知参数 {', '.join(sorted(unknown))}")
        if missing:
            raise ValueError(f"缺少参数 {', '.join(sorted(missing))}")
        for name, value in arguments.items():
            rule = properties[name]
            accepted = rule["type"] if isinstance(rule["type"], list) else [rule["type"]]
            value_type = {str: "string", int: "integer", type(None): "null"}.get(type(value))
            if value_type not in accepted:
                raise ValueError(f"{name} 参数类型错误，需要 {' 或 '.join(accepted)}")
            if value_type == "string" and (not value.strip() or len(value) > 120):
                raise ValueError(f"{name} 必须是 1–120 字符的非空字符串")
            if "enum" in rule and value not in rule["enum"]:
                raise ValueError(f"{name} 可选值为 {', '.join(rule['enum'])}")


def _unique_keys(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"JSON 键重复 {key}")
        values[key] = value
    return values


def _parse_reply(raw):
    content = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", content, flags=re.I | re.S)
    if fenced:
        content = fenced[1]
    try:
        reply = json.loads(content, object_pairs_hook=_unique_keys,
                           parse_constant=_finite_number, parse_float=_finite_number)
    except json.JSONDecodeError as exc:
        if exc.msg == "Extra data":
            raise ValueError(f"第 {exc.lineno} 行还有额外内容，每轮只接受一个 JSON 请求") from exc
        raise
    if type(reply) is not dict:
        raise ValueError("回复必须是一个 JSON 对象")
    if reply.keys() == {"finish", "summary"} and reply["finish"] is True:
        if isinstance(reply["summary"], str) and reply["summary"].strip():
            return reply
    if reply.keys() == {"tool", "arguments"} and isinstance(reply["tool"], str) and isinstance(reply["arguments"], dict):
        return reply
    raise ValueError("回复须包含 tool 和 arguments，或 finish 和 summary")


def _finite_number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("JSON 数值必须有限")
    return value


def _elapsed_ms(start_ns):
    return (perf_counter_ns() - start_ns + 500_000) // 1_000_000


def run_tool_loop(context, registry, *, max_turns=36):
    tools = [tool.spec() for tool in registry.values()]
    history = []
    repeated_reads = 0
    with (context.run_dir / "tool_trace.jsonl").open("w", encoding="utf-8") as trace:
        for turn in range(1, max_turns + 1):
            observation = context.observation
            playback = context.playback
            steps = playback.steps if playback is not None else 0
            image = observation["model_image"] if observation and observation["physics_steps"] == steps else None
            started = perf_counter_ns()
            raw = context.model.choose(context.instruction, tools, history, image_path=image)
            model_ms = _elapsed_ms(started)
            context.log(f"──────── Qwen 第 {turn} 次回复 ────────")
            reply = None
            tool_ms = None
            finished = False
            try:
                reply = _parse_reply(raw)
            except ValueError as exc:
                result = {"ok": False, "error": f"工具请求格式错误 · {exc}"}
                context.log(f"{result['error']} [{model_ms}ms]")
            else:
                if "finish" in reply:
                    finished = context.passed
                    result = {"ok": finished}
                    if finished:
                        context.log(f"Qwen 完成任务：{reply['summary']} [{model_ms}ms]")
                    else:
                        result["error"] = "仿真尚未验证任务成功。请继续选择工具，或等待本回合达到轮数上限。"
                        context.log(f"Qwen 请求结束，仿真尚未验证任务成功 [{model_ms}ms]")
                else:
                    name, arguments = reply["tool"], reply["arguments"]
                    args_text = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
                    context.log(f"Qwen 选中工具：{name} {args_text} [{model_ms}ms]")
                    registered = registry.get(name)
                    if registered is None:
                        result = {"ok": False, "error": f"工具未注册 · {name}"}
                        context.log(result["error"])
                    else:
                        try:
                            registered.validate(arguments)
                        except ValueError as exc:
                            result = {"ok": False, "error": str(exc)}
                            context.log(f"{name}：参数校验失败，{exc}")
                        else:
                            context.log(f"Harness 调用 {name}")
                            started = perf_counter_ns()
                            try:
                                result = {"ok": True, **registered.handler(context, **arguments)}
                            except (KeyError, OSError, RuntimeError, ValueError) as exc:
                                result = {"ok": False, "error": str(exc)}
                            tool_ms = _elapsed_ms(started)
                            if result["ok"]:
                                context.log(f"{name}：执行成功 [{tool_ms}ms]")
                            else:
                                reason = result.get("error", "工具未返回原因")
                                context.log(f"{name}：执行失败，{reason} [{tool_ms}ms]")
            repeated_reads = repeated_reads + 1 if result.get("cached") else 0
            if repeated_reads:
                result["repeated_reads"] = repeated_reads
                # Recover the last actionable feedback without fabricating a model request.
                for earlier in reversed(history):
                    if (earlier["reply"] or {}).get("tool") in ("move_arm", "control_gripper", "check_motion"):
                        prior = earlier["result"]
                        result["last_motion_feedback"] = {
                            key: prior[key] for key in ("error", "arm", "plan_id", "remaining_segments",
                                                        "passed", "hint") if key in prior
                        }
                        break
            record = {"turn": turn, "reply": reply, "result": result}
            trace.write(json.dumps({**record, "raw": raw, "model_ms": model_ms, "tool_ms": tool_ms},
                                   ensure_ascii=False, allow_nan=False) + "\n")
            trace.flush()
            history.append(record)
            if finished:
                return {"turns": turn, "summary": reply["summary"]}
            if repeated_reads >= 5 and not context.passed:
                raise RuntimeError(f"第 {turn} 轮停止，连续 {repeated_reads} 次只读取相同观测或检测缓存，未获得新信息")
    raise RuntimeError(f"Qwen 在 {max_turns} 轮内未完成经仿真验证的任务")
