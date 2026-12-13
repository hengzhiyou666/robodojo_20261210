"""Model worker IPC and lifecycle. The fake backend never imports CUDA."""
import os
from pathlib import Path
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from rgb_agent import workers


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    workers.close_workers()
    entry = tmp_path / "fake.py"
    entry.write_text(f"""
import os, socket, sys, time
import numpy as np
sys.path.insert(0, {str(workers._PROGRAM.parents[1])!r})
from rgb_agent import workers

def backend(name):
    assert 'PYTHONPATH' not in os.environ
    assert os.environ['HF_HUB_OFFLINE'] == '1'
    def predict(x):
        if x.flat[0] == -1:
            raise RuntimeError('bad frame')
        if x.flat[0] == -2:
            os._exit(3)
        if x.flat[0] == -3:
            time.sleep(20)
        return dict(value=x+1, pid=np.array(os.getpid()))
    return predict, lambda: None

workers._backend = backend
with socket.socket(fileno=int(sys.argv[2])) as channel:
    workers._serve(sys.argv[1], channel)
""")
    monkeypatch.setattr(workers, "_PROGRAM", entry)
    monkeypatch.setattr(workers, "_PYTHON", dict(depth=sys.executable, grasp=sys.executable))
    monkeypatch.setenv("PYTHONPATH", "/bad_path")
    monkeypatch.setenv("RGB_AGENT_REUSE_WORKERS", "1")
    yield
    workers.close_workers()


def test_separate_models_warm_no_stale_results_and_shutdown(runtime):
    x = np.full((3, 480, 640, 3), 10, np.uint8)
    one = workers.infer("depth", x=x)
    x += 1
    two = workers.infer("depth", x=x)
    other = workers.infer("grasp", x=x)
    assert one["pid"] == two["pid"] != other["pid"]
    np.testing.assert_array_equal(one["value"], x)
    np.testing.assert_array_equal(two["value"], x+1)
    np.testing.assert_array_equal(two["value"], other["value"])
    procs = [w.proc for w in workers._WORKERS.values()]
    workers.close_workers()
    assert not workers._WORKERS
    assert all(p.poll() == 0 for p in procs)


@pytest.mark.parametrize("sentinel,message", [(-1,"bad frame"), (-2,"disconnected")])
def test_failed_worker_cannot_replay_a_previous_response(runtime, sentinel, message):
    first = workers.infer("depth", x=[1])
    with pytest.raises(RuntimeError, match=message):
        workers.infer("depth", x=[sentinel])
    assert not workers._WORKERS
    next_call = workers.infer("depth", x=[2])
    assert first["pid"] != next_call["pid"]
    assert next_call["value"][0] == 3


def test_reuse_can_be_disabled(runtime, monkeypatch):
    monkeypatch.setenv("RGB_AGENT_REUSE_WORKERS", "0")
    assert workers.infer("depth", x=[5])["value"][0] == 6
    assert not workers._WORKERS


def test_timeout_reaps_unresponsive_child(runtime, monkeypatch):
    monkeypatch.setattr(workers, "_TIMEOUT", 1)
    workers.infer("depth", x=[3])
    child = workers._WORKERS["depth"].proc
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="timed out"):
        workers.infer("depth", x=[-3])
    assert time.monotonic() - started < 10
    assert child.poll() is not None and not workers._WORKERS


def test_no_arbitrary_script_or_pickle(runtime):
    with pytest.raises(ValueError, match="Unknown"):
        workers.infer("other", x=[1])
    with pytest.raises(ValueError, match="numeric arrays"):
        workers.infer("depth", x=np.array([object()]))
    assert not workers._WORKERS


@pytest.mark.skipif(os.getenv("TEST_RGB_WORKERS_GPU") != "1", reason="opt-in local CUDA test")
def test_reuse_cuda_matches_first_inference():
    """Use only the independent texture render and a procedural cuboid."""
    from rgb_agent.bench.smoke import load_views
    from rgb_agent.geometry import estimate, generate

    root = Path(__file__).resolve().parents[1]
    views = load_views(root / "6_runs/rgb_scene_test/views.npz")
    rng = np.random.default_rng(0)
    target = rng.uniform(-.03, .03, (1800, 3))
    target[:, 2] = np.where(np.arange(len(target)) % 2, .03, -.03)
    background = rng.uniform(-.25, .25, (15000, 3))
    background[:, 2] = -.04
    try:
        for name, fn in (("depth", lambda: estimate(views)[0]),
                         ("grasp", lambda: generate(target, background))):
            start = time.perf_counter()
            first = fn()
            mid = time.perf_counter()
            second = fn()
            end = time.perf_counter()
            print(f"{name}: cold {mid-start:.3f}s, warm {end-mid:.3f}s")
            assert set(first) == set(second)
            for key, values in first.items():
                np.testing.assert_allclose(values, second[key], rtol=1e-4, atol=1e-5, equal_nan=True)
    finally:
        workers.close_workers()


def test_same_detection_keeps_id_only_within_its_snapshot():
    from rgb_agent.geometry import Snapshot
    from unittest.mock import Mock

    model = Mock()
    mask = np.eye(4, dtype=bool)
    model.segment.return_value = [dict(score=.9, mask=mask), dict(score=.8, mask=~mask)]
    views = {k: {"rgb": np.zeros((4,4,3), np.uint8)} for k in ("head", "left_wrist")}
    frame = Snapshot(views, 1, model)

    def ids(frame, camera="head", query="object"):
        return {o["object_id"] for o in frame.find(camera, query)["objects"]}

    first = ids(frame)
    assert len(first) == 2 and ids(frame) == first
    assert model.segment.call_count == 1 and len(frame.objects) == 2
    assert not first.intersection(ids(frame, "left_wrist"))
    assert not first.intersection(ids(frame, query="other object"))
    assert ids(frame) == first and len(frame.objects) == 6
    assert not first.intersection(ids(Snapshot(views, 2, model)))
