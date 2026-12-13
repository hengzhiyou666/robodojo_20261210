"""Process-local, lazy inference workers in the DA3 and GraspGenX environments.

Each worker holds only its own model between calls. Each request has a separate
numeric NPZ message, sent over an inherited private socket, never a shared file.
The child exits on EOF even if the parent is forcibly terminated.
"""
from __future__ import annotations

import atexit
from io import BytesIO
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
from threading import Lock

import numpy as np


_PROGRAM = Path(__file__).resolve()
_ROOT = _PROGRAM.parents[2]
_PYTHON = {"depth": _ROOT / ".venv-da3/bin/python",
           "grasp": _ROOT / "5_references/GraspGenX/.venv/bin/python"}
_LIMIT = 128 * 1024 * 1024
_TIMEOUT = 90
_WORKERS = {}
_LOCK = Lock()


def _send(channel, payload):
    if not 0 < len(payload) <= _LIMIT:
        raise ValueError("Model message outside size limit")
    channel.sendall(struct.pack("!I", len(payload)))
    channel.sendall(payload)


def _receive(channel):
    def read(count):
        dest = bytearray(count)
        view = memoryview(dest)
        while view:
            n = channel.recv_into(view)
            if n == 0:
                raise EOFError("Model connection closed")
            view = view[n:]
        return dest

    count, = struct.unpack("!I", read(4))
    if not 0 < count <= _LIMIT:
        raise ValueError("Invalid model message length")
    return read(count)


def _encode(data):
    buf = BytesIO()
    if not data or any(np.asarray(arr).dtype.kind not in "iufb" for arr in data.values()):
        raise ValueError("Model requests and responses require numeric arrays")
    np.savez(buf, **data)
    return buf.getvalue()


def _decode(payload):
    if payload.startswith(b"ERROR "):
        raise RuntimeError(payload.decode("utf8", "replace"))
    with np.load(BytesIO(payload), allow_pickle=False) as arrays:
        return dict(arrays)


class _Worker:
    def __init__(self, name):
        self.owner = os.getpid()
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                   PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        env.pop("PYTHONPATH", None)
        self.channel, child = socket.socketpair()
        self.channel.settimeout(_TIMEOUT)
        with child:
            try:
                self.proc = subprocess.Popen(
                    [str(_PYTHON[name]), "-I", "-B", str(_PROGRAM), name, str(child.fileno())],
                    cwd=_ROOT, env=env, pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            except BaseException:
                self.channel.close()
                raise

    def close(self):
        self.channel.close()
        if self.owner == os.getpid():
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


@atexit.register
def close_workers():
    with _LOCK:
        while _WORKERS:
            _WORKERS.popitem()[1].close()


def infer(name, **arrays):
    """Run one request. Never retry a failed inference or reuse a stale reply."""
    if name not in _PYTHON:
        raise ValueError("Unknown model worker")
    with _LOCK:
        worker = _WORKERS.get(name)
        if worker and (worker.owner != os.getpid() or worker.proc.poll() is not None):
            _WORKERS.pop(name).close()
            worker = None
        if worker is None:
            worker = _WORKERS[name] = _Worker(name)
        keep = False
        try:
            _send(worker.channel, _encode(arrays))
            result = _decode(_receive(worker.channel))
            keep = os.environ.get("RGB_AGENT_REUSE_WORKERS", "1") != "0"
            return result
        except socket.timeout as exc:
            raise TimeoutError(f"{name} worker timed out after {_TIMEOUT}s") from exc
        except (EOFError, ConnectionError) as exc:
            raise RuntimeError(f"{name} worker disconnected (exit={worker.proc.poll()})") from exc
        finally:
            if not keep:
                _WORKERS.pop(name).close()


def _backend(name):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"{name} worker requires CUDA")
    mib = int(os.environ.get("RGB_AGENT_WORKER_LIMIT_MIB", "4096"))
    if mib <= 0:
        raise ValueError("Expected positive RGB_AGENT_WORKER_LIMIT_MIB")
    capacity = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, mib * 2**20 / capacity))
    sys.path.insert(0, str(_PROGRAM.parents[1]))
    if name == "depth":
        from rgb_agent.perception.depth import MetricDepth
        depth = MetricDepth()

        def predict(**data):
            return dict(depth_m=depth.predict(**data))
    elif name == "grasp":
        from rgb_agent.grasp.generator import generate as predict
    else:
        raise ValueError("Unknown model worker")
    return predict, torch.cuda.empty_cache


def _serve(name, channel):
    # Import and weight initialization can fail before the first request.
    # Delay initialization until after recv so the parent can read the error.
    predict = None
    while True:
        try:
            payload = _receive(channel)
        except EOFError:
            return
        try:
            if predict is None:
                predict, release = _backend(name)
            reply = _encode(predict(**_decode(payload)))
            del payload
            # Return temporary CUDA blocks for use by Qwen, SAM3 and the simulator.
            release()
        except Exception as exc:
            _send(channel, f"ERROR {name} {type(exc).__name__} {str(exc)[:900]}".encode())
            return
        _send(channel, reply)
        del reply


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[2])) as connection:
        _serve(sys.argv[1], connection)
