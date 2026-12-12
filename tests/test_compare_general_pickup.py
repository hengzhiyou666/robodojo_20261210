"""Offline tests for the paired evaluator. No simulator or model is launched."""

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

import compare_general_pickup as ab


def make_batch(folder, strategy, wins):
    """Write temporary synthetic tool events with repeated detections and failed lifts."""
    rows = []
    for layout in range(ab.N):
        directory = folder / f"round_{layout + 1:02d}"
        directory.mkdir(parents=True)
        goal = f"test target {layout}"
        passed = layout in wins
        rows.append(dict(round=layout + 1, layout=layout, instruction=goal, target=goal,
                         initial_xyz_m=[layout / 100, 0, 0.8], status="passed" if passed else "failed"))
        report = dict(layout=layout, strategy=strategy, instruction=goal, passed=passed,
                      robodojo_success=passed, error=None if passed else "Qwen 在 24 轮内未完成经仿真验证的任务")
        (directory / "pickup.json").write_text(json.dumps(report))
        calls = [("find_object", {}, {"count": 0}), ("find_object", {}, {"count": int(layout != 9)})]
        if layout < 9:
            calls += [("move_arm", {"segment": "inspect"}, {}),
                      ("generate_grasp_pose", {}, {"candidate_count": 2, "grasp_views": ["head", "left_wrist"]}),
                      ("check_motion", {"phase": "lift"}, {}),
                      ("move_arm", {"segment": "lift"}, {"passed": passed})]
        trace = [json.dumps(dict(turn=i, reply=dict(tool=name, arguments=args), result=dict(ok=True, **result)))
                 for i, (name, args, result) in enumerate(calls, 1)]
        (directory / "tool_trace.jsonl").write_text("\n".join(trace) + "\n")
    summary = dict(task="general_pickup", seed=1, strategy=strategy, total=len(rows), run_error=None,
                   no_report=0, passed=len(wins), failed=len(rows) - len(wins), rounds=rows)
    (folder / "summary.json").write_text(json.dumps(summary))


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        logger = patch.object(ab, "log")
        logger.start()
        self.addCleanup(logger.stop)

    def test_complete_pair_compares_per_episode_not_per_call(self):
        make_batch(self.folder / "A", "multiview", range(6))
        make_batch(self.folder / "B", "guided", range(1, 9))
        with patch.object(ab.subprocess, "run") as run:
            ab.main(["--compare-only", str(self.folder)])
            run.assert_not_called()
        result = json.loads((self.folder / "comparison.json").read_text())
        self.assertEqual(result["wins_by_layout"], {"A": [0], "B": [6, 7, 8]})
        self.assertEqual(result["ties"], 6)
        self.assertEqual(result["scores"]["A"]["detected"], 9)
        self.assertEqual(result["scores"]["A"]["fused"], 9)
        self.assertEqual(result["scores"]["A"]["lifted"], 9)
        self.assertEqual(result["scores"]["A"]["passed"], 6)
        self.assertEqual(result["scores"]["B"]["delta_vs_baseline_pp"], 30)
        self.assertEqual(result["delta_B_minus_A_pp"], 20)
        self.assertEqual(result["extra_strategy"], "guided")
        self.assertIsNone(ab.compare(self.folder, min_passed=9)["extra_strategy"])

    def test_missing_report_or_mismatched_layout_prevents_rating(self):
        make_batch(self.folder / "A", "multiview", range(8))
        make_batch(self.folder / "B", "guided", range(8))
        path = self.folder / "B" / "summary.json"
        original = json.loads(path.read_text())
        original["rounds"][2]["initial_xyz_m"][0] = 0.123
        path.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, "不一致"):
            ab.compare(self.folder)
        (self.folder / "B" / "round_03" / "pickup.json").unlink()
        with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit) as error:
            ab.main(["--compare-only", str(self.folder)])
        self.assertEqual(error.exception.code, 1)
        result = json.loads((self.folder / "comparison.json").read_text())
        self.assertFalse(result["complete"])
        self.assertNotIn("scores", result)

    def test_ordinary_failures_run_both_and_trigger_only_qualified_extra(self):
        def run(command, *, check):
            self.assertFalse(check)
            self.assertIn("--headless", command)
            strategy = command[command.index("--strategy") + 1]
            path = Path(command[command.index("--output-dir") + 1])
            make_batch(path, strategy, range(8 if strategy == "guided" else 4))
            return subprocess.CompletedProcess(command, 1)

        with patch.object(ab.subprocess, "run", side_effect=run) as child:
            ab.main(["--output-dir", str(self.folder), "--headless"])
            self.assertEqual(child.call_count, 3)
            extra = child.call_args.args[0]
            self.assertEqual(Path(extra[2]).name, "run_general_pickup_extra.py")
            self.assertIn("guided", extra)
            child.reset_mock()
            ab.main(["--output-dir", str(self.folder / "second"), "--headless", "--min-passed", "9"])
            self.assertEqual(child.call_count, 2)
            child.reset_mock()
            ab.main(["--output-dir", str(self.folder / "third"), "--headless", "--no-extra"])
            self.assertEqual(child.call_count, 2)

    def test_missing_runtime_is_not_a_zero_score(self):
        with patch.object(ab.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)) as child:
            with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                ab.main(["--output-dir", str(self.folder)])
            child.assert_called_once()
        result = json.loads((self.folder / "comparison.json").read_text())
        self.assertFalse(result["complete"])
        self.assertNotIn("extra_strategy", result)

    def test_failed_worker_invalidates_the_pair(self):
        make_batch(self.folder / "A", "multiview", range(8))
        make_batch(self.folder / "B", "guided", range(8))
        path = self.folder / "B" / "round_10" / "tool_trace.jsonl"
        with path.open("a") as stream:
            stream.write(json.dumps(dict(turn=3, result=dict(ok=False, error="CUDA out of memory"))) + "\n")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            ab.compare(self.folder)

    def test_partial_view_gpu_error_prevents_ranking(self):
        path = self.folder / "tool_trace.jsonl"
        event = dict(turn=1, reply={"tool": "find_object"},
                     result=dict(ok=True, count=1, unavailable={"right_wrist": "CUDA out of memory"}))
        path.write_text(json.dumps(event))
        with self.assertRaisesRegex(ValueError, "CUDA"):
            ab.trace_metrics(path)
