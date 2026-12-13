"""No simulator launch, model load, or real layout access in these tests."""

from pathlib import Path
import json
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
import rgb_launch as launch


@pytest.fixture()
def project(tmp_path, monkeypatch):
    benchmark = tmp_path / "3_benchmark/RoboDojo"
    config = benchmark / "env_cfg"
    (config / "camera").mkdir(parents=True)
    (config / "arx_x5.yml").write_text(
        "config_name: arx_x5\nconfig: {camera: rig}\n"
        "observation: {vision: {depth: true, approximate_depth: true, segmentation: true}}\n"
    )
    (config / "camera/rig.yml").write_text(
        "annotator: {common: {enabled: true, rgb_capture: {type: rgb}}}\n"
    )
    demo = benchmark / "XPolicyLab/policy/demo_policy"
    demo.mkdir(parents=True)
    for name in ("eval.sh", "setup_eval_env_client.sh"):
        (demo / name).touch()
    source = tmp_path / "2_harness/rgb_policy"
    source.mkdir(parents=True)
    for name in ("__init__.py", "observation.py", "model.py", "deploy.py", "setup_eval_policy_server.sh"):
        (source / name).touch()
    (source / "deploy.yml").write_text("policy_name: rgb_policy\neval_batch: true\n")
    layouts = benchmark / "Assets/Eval_Layout/RoboDojo/arx_x5/1"
    layouts.mkdir(parents=True)
    for i in range(30):
        # Placeholders deliberately have no JSON, labels, or coordinates.
        (layouts / f"general_pickup_{i}.json").write_text("opaque")
    monkeypatch.setattr(launch, "PROJECT", tmp_path)
    return tmp_path, benchmark


def test_staging_is_ephemeral_and_explicitly_rgb(project):
    root, benchmark = project
    ids = launch.select_layouts(layouts="28,5,12")
    assert ids == [5, 12, 28]
    files = launch.layout_files(benchmark, 1, ids)
    config = benchmark / "env_cfg/arx_x5.yml"
    before = config.read_bytes()
    with launch.stage(root, benchmark, files, 1, subset=True) as (policy, cfg):
        local = benchmark / "env_cfg" / (policy.name + ".yml")
        assert launch.read_yaml(local) == cfg
        assert cfg["observation"]["vision"] == {
            "shape": True, "depth": False, "approximate_depth": False,
            "intrinsic_matrix": True, "extrinsic_matrix": True,
        }
        assert (policy / "observation.py").is_file()
        assert yaml.safe_load((policy / "deploy.yml").read_text()) == {
            "policy_name": policy.name, "eval_batch": False,
        }
        queue = benchmark / "Assets/Eval_Layout/RoboDojo" / cfg["config_name"]
        assert {p.resolve() for p in (queue / "1").iterdir()} == set(files)
    assert not local.exists() and not policy.exists() and not queue.exists()
    assert config.read_bytes() == before and all(p.is_file() for p in files)


def test_altered_annotator_is_rejected(project):
    _, benchmark = project
    config = benchmark / "env_cfg"
    (config / "camera/rig.yml").write_text(
        "annotator: {common: {depth_capture: {type: distance_to_image_plane}}}\n")
    with pytest.raises(ValueError, match="RGB"):
        launch.rgb_config(config)


def test_default_thirty_read_official_file_only(project, monkeypatch):
    root, benchmark = project

    def fake_run(cmd, cwd, env, path, verbose):
        assert "--eval-num" in cmd and cmd[cmd.index("--eval-num")+1] == "30"
        assert cwd == benchmark and env["EVAL_ENV_TYPE"] == "sim" and env["ROBODOJO_EVAL_GUI"] == "0"
        assert env["RGB_POLICY_RUN_DIR"] == str(path.parent)
        plan = json.loads((path.parent / "plan.json").read_text())
        assert plan["config"]["config_name"] == "arx_x5"
        assert plan["requested"] == list(range(30))
        result = Path(plan["result_file"])
        result.parent.mkdir(parents=True)
        details = {i: dict(layout_id=i+1, success=i%3 > 0) for i in range(30)}
        result.write_text(json.dumps(dict(details=details, eval_time=30)))

    monkeypatch.setattr(launch, "run_with_log", fake_run)
    with pytest.raises(SystemExit) as status:
        launch.main(batch=True, argv=["--start-layout", "0", "--count", "30", "--headless"])
    assert status.value.code == 1
    data = json.loads(next((root / "6_runs").glob("*/summary.json")).read_text())
    assert data["passed"] == 20 and data["failed"] == 10 and not data["no_report"]
    assert data["rounds"][-1]["layout"] == 30  # simulator can replace an unstable start


def test_interruption_preserves_partial_results(project, monkeypatch):
    root, _ = project

    def abort(cmd, cwd, env, path, verbose):
        plan = json.loads((path.parent / "plan.json").read_text())
        result = Path(plan["result_file"])
        result.parent.mkdir(parents=True)
        result.write_text(json.dumps(dict(details={"0": dict(layout_id=1, success=True)}, eval_time=1)))
        raise KeyboardInterrupt

    monkeypatch.setattr(launch, "run_with_log", abort)
    with pytest.raises(SystemExit) as status:
        launch.main(batch=True, argv=["--layouts", "9,12,2", "--headless"])
    assert status.value.code == 130
    data = json.loads(next((root / "6_runs").glob("*/summary.json")).read_text())
    assert data["rounds"][0]["layout"] == 9
    assert data["no_report"] == 2 and data["failed"] == 0 and data["passed"] == 1
    assert not list((root / "3_benchmark/RoboDojo/env_cfg").glob("rgb_policy_*.yml"))


@pytest.mark.parametrize("argv", [
    ["--start-layout", "-1"], ["--count", "0"], ["--layouts", "1,1"],
    ["--layouts", "2,,3"], ["--layouts", "1,2", "--count", "1"], ["--layouts", "99"]
])
def test_invalid_layouts_rejected_before_start(project, argv):
    with pytest.raises(SystemExit) as status:
        launch.main(batch=True, argv=argv)
    assert status.value.code == 2
    assert not (project[0] / "6_runs").exists()


@pytest.mark.parametrize("bad", [
    dict(layout_id=0, success="false"), dict(layout_id=2, success=True),
    dict(layout_id=-1, success=False), dict(layout_id=True, success=False),
])
def test_malformed_official_results_rejected(bad):
    with pytest.raises(ValueError):
        launch.summarize(dict(details={"0": bad}, eval_time=1), [2,3], True)
