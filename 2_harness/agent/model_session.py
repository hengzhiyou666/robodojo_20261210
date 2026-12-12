"""Keep Qwen and SAM3 in their own Python environment during a simulator run."""

import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path


def chat_messages(instruction, tools, history, *, include_image):
    guided = os.environ.get("ROBODOJO_PICKUP_STRATEGY") == "guided"
    if guided:
        search = (
            'Use the head-first search protocol. Start with observe camera=head and find_object. '
            'Use short English categories and put any color in the color field only. '
            'Follow the latest search_stage, hint and view_hint. After a miss, clear_view withdraws '
            'one arm at a time, then retry the head. scan searches the table with a wrist. '
            'Use check_motion, then move_arm with the plan and the same segment, then observe again. '
            'Measure a detection. When the measurement requests inspect, use the nearest_arm to '
            'inspect that object once. After inspect repeat observe, find_object and measure_object '
            'with fresh IDs. With ready_for_grasps use generate_grasp_pose. Respect required_grasp_arm. '
        )
    else:
        search = (
            'The large panel is the chosen camera, with other synchronized cameras alongside it. '
            'Each find_object searches every available camera. Use a short English category, '
            'with any color in the color field only. For zero results try a simpler category without color '
            'and check the pictured color. Avoid repeating identical unsuccessful requests. '
            'Changing focus alone cannot move the camera. When a measured object needs a side view, '
            'consider one check_motion phase="inspect" with object_id and arm before selecting a grasp. '
            'Only move_arm segment="inspect" moves to the checked viewpoint. After motion use a fresh '
            'observation and new IDs for perception. Avoid repeated inspection if it adds no evidence. '
        )
    system = (
        'You are the tool-selection agent for a RoboDojo simulator. Make exactly one decision '
        'per reply. Output exactly one JSON object, with no markdown or other text. '
        'To call a tool use {"tool":"registered tool name","arguments":{...}}. '
        'To end the episode use {"finish":true,"summary":"outcome supported by simulator feedback"}. '
        'Use the registered tools and their argument schemas. Respect each tool\'s preconditions. '
        'Choose each new action yourself from the task and actual tool results. '
        'Copy object, observation, grasp candidate and plan identifiers from results. '
        + search +
        'For a grasp, prefer the current page\'s recommended_candidate_id with its recommended_arm. '
        'Choose an arm from that candidate\'s ik_arms: it has an IK solution at both the pregrasp and the grasp. '
        'Use check_motion to verify the path between poses. IDs are labels. '
        'For thin parts grip_width_mm estimates the width between the jaws and center_offset_mm is distance '
        'to the visible footprint center. Prefer a narrow, well-centered pinch. '
        'For tall objects prefer supported middle sections (grasp_height_fraction near 0.5) '
        'to a high, off-center rim. contact_pair_count measures geometric support, not force. '
        'If a grasp plan fails, try another untried candidate and arm combination from the results. '
        'Each motion invocation executes one checked segment. Use the segment and plan identifier '
        'returned by the planner. Gripper and arm movements are separate actions. '
        'A grasp plan ends at approach. To lift after a successful close at the grasp pose, '
        'request check_motion with phase="lift" and use the new plan ID. Observing again does not create a lift plan. '
        'Use the required height from the task and any clearance recommendation in tool feedback. '
        'If a tool reports failure, use its error and earlier results to choose a valid retry '
        'or another registered tool. Request finish only after a tool reports passed:true. '
        'Registered tools:\n' + _json(tools)
    )
    task = f"Task from RoboDojo: {instruction}\nLatest episode feedback, in order:\n{_json(history)}"
    if include_image:
        task = [
            {"type": "image"},
            {"type": "text", "text": task},
        ]
    return [{"role": "system", "content": system}, {"role": "user", "content": task}]


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class ModelSession:
    def __init__(self, project, run_dir, pump, *, timeout_s=180):
        self.project = Path(project).resolve()
        self.log_path = Path(run_dir).resolve() / "model_worker.log"
        self.pump = pump
        self.timeout_s = timeout_s
        self.process = None
        self.reader = None
        self.responses = queue.Queue()
        self.request_id = 0

    def __enter__(self):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        python = self.project / ".venv-qwen-p0/bin/python"
        worker = self.project / "2_harness/agent/model_session.py"
        with self.log_path.open("w", encoding="utf-8") as log:
            self.process = subprocess.Popen(
                [str(python), "-u", str(worker), str(self.project)],
                cwd=self.project, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=log, encoding="utf-8",
            )
        self.reader = threading.Thread(target=self._read_responses, daemon=True)
        self.reader.start()
        return self

    def __exit__(self, *_exc):
        process = self.process
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self.reader.join(timeout=1)
        process.stdout.close()
        self.process = None

    def _read_responses(self):
        try:
            for line in self.process.stdout:
                self.responses.put(json.loads(line))
        except (OSError, ValueError) as exc:
            self.responses.put(exc)
        finally:
            self.responses.put(None)

    def _request(self, method, **arguments):
        if self.process is None:
            raise RuntimeError("模型子进程尚未启动")
        self.request_id += 1
        request = _json({"id": self.request_id, "method": method, "arguments": arguments})
        try:
            self.process.stdin.write(request + "\n")
            self.process.stdin.flush()
        except OSError as exc:
            raise RuntimeError(f"无法向模型子进程发送 {method} 请求，详见 {self.log_path}") from exc

        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            try:
                response = self.responses.get(timeout=0.025)
                break
            except queue.Empty:
                self.pump()
        else:
            self.process.terminate()
            raise RuntimeError(f"模型子进程处理 {method} 超时，详见 {self.log_path}")
        if response is None:
            raise RuntimeError(f"模型子进程提前退出，详见 {self.log_path}")
        if isinstance(response, Exception):
            raise RuntimeError(f"无法读取模型子进程响应，详见 {self.log_path}") from response
        if not isinstance(response, dict) or response.get("id") != self.request_id:
            raise RuntimeError(f"模型子进程响应与请求编号不匹配，详见 {self.log_path}")
        if not response.get("ok"):
            raise RuntimeError(f"{response['error']}。模型日志 {self.log_path}")
        return response["result"]

    def choose(self, instruction, tools, history, image_path=None):
        return self._request(
            "choose", instruction=instruction, tools=tools, history=history,
            image_path=str(Path(image_path).resolve()) if image_path is not None else None,
        )

    def find(self, image_path, name, color, output_dir, *, camera="head"):
        return self._request(
            "find", image_path=str(Path(image_path).resolve()), name=name, color=color,
            output_dir=str(Path(output_dir).resolve()), camera=camera,
        )


class _ModelWorker:
    def __init__(self, project):
        self.project = project
        self.qwen = None
        self.sam3 = None

    def choose(self, instruction, tools, history, image_path):
        import torch
        from PIL import Image
        from find_object_demo import AutoModelForImageTextToText, AutoProcessor, generate

        if self.qwen is None:
            if not torch.cuda.is_available():
                raise RuntimeError("Qwen 模型环境无法访问 CUDA")
            checkpoint = self.project / "1_models/Qwen3.5-4B"
            processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
            model = AutoModelForImageTextToText.from_pretrained(
                checkpoint, dtype=torch.bfloat16, local_files_only=True,
            ).to("cuda").eval()
            self.qwen = model, processor
        image = None
        if image_path is not None:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
        messages = chat_messages(instruction, tools, history, include_image=image is not None)
        return generate(*self.qwen, messages, image=image)

    def find(self, image_path, name, color, output_dir, camera="head"):
        import torch
        from PIL import Image
        from find_object_demo import find_object, load_sam3

        if self.sam3 is None:
            self.sam3 = load_sam3()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        result = find_object(image, {"camera": camera, "name": name, "color": color}, output_dir, sam3=self.sam3)
        torch.cuda.empty_cache()
        return result


def _serve(worker, requests, responses):
    methods = {"choose": worker.choose, "find": worker.find}
    for line in requests:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request["id"]
            result = methods[request["method"]](**request["arguments"])
            reply = _json({"id": request_id, "ok": True, "result": result})
        except Exception as exc:
            traceback.print_exc()
            reply = _json({"id": request_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
        responses.write(reply + "\n")
        responses.flush()


if __name__ == "__main__":
    project = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(project / "2_harness"))
    # Keep stdout's pipe solely for responses. Backend output, including native logs, goes to stderr.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as responses:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdin.reconfigure(encoding="utf-8")
        _serve(_ModelWorker(project), sys.stdin, responses)
