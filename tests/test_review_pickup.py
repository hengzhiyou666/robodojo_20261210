"""General Pickup offline review tests with portable synthetic batches."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
import review_general_pickup as review


def tool(name, args=None, ok=True, **result):
    return {"reply": {"tool": name, "arguments": args or {}}, "result": {"ok": ok, **result}}


class ReviewPickupTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def batch(self, name, layout, events, passed=False, **report):
        root = self.root / name
        directory = root / "round_01"
        directory.mkdir(parents=True)
        case = {"round": 1, "layout": layout, "target": "cup", "queue_index": 0,
                "status": "passed" if passed else "failed", "report": "/old/path/pickup.json"}
        (root / "summary.json").write_text(json.dumps({"task": "general_pickup", "total": 1, "rounds": [case]}))
        (directory / "pickup.json").write_text(json.dumps({"layout": layout, "passed": passed, **report}))
        (directory / "tool_trace.jsonl").write_text("".join(json.dumps(item) + "\n" for item in events))
        return root

    def test_merge_legacy_and_current_batches_and_preserve_lift_outcome(self):
        events = [tool("observe"), tool("find_object", count=0), tool("find_object", count=1),
                  tool("measure_object", valid_points=230), tool("generate_grasp_pose", candidate_count=4),
                  tool("check_motion", {"phase": "grasp"}), tool("control_gripper", {"command": "close"}),
                  tool("check_motion", {"phase": "lift"}), tool("move_arm", {"segment": "lift"}),
                  tool("observe"), {"reply": None, "result": {"ok": False}}]
        legacy = self.batch("legacy", 12, events)
        # The old per-round file stores queue index 0 rather than official layout 12.
        (legacy / "round_01/pickup.json").write_text(json.dumps(
            {"layout": 0, "passed": False, "minimum_hold_rise_m": 0.0968}))
        current = self.batch("current", 2, events, passed=True, queue_index=0)
        out = io.StringIO()
        with redirect_stdout(out):
            review.main([str(legacy), str(current), "--json"])
        data = json.loads(out.getvalue())
        self.assertEqual([r["layout"] for r in data["rounds"]], [2, 12])
        self.assertEqual(list(data["stages"].values()), [2, 2, 2, 2, 2, 2, 2, 1])
        self.assertEqual(data["rounds"][1]["stopped_at"], "passed")
        self.assertEqual(data["check_motion"]["lift"]["success"], 2)
        with redirect_stdout(out):
            review.print_review(data)
        self.assertIn("96.8 mm", out.getvalue())

    def test_count_shared_planner_failures_once_and_separate_phases(self):
        attempts = [
            {"phase": "grasp", "status": "failed", "stage": "approach", "collision": {"link": "camera"}},
            {"phase": "grasp", "status": "failed", "reason": "pregrasp 轨迹中 link8 与桌面重叠"},
            {"phase": "grasp", "status": "failed", "reason": "pregrasp 轨迹检查失败：trajectory_optimization_failed"},
            {"phase": "grasp", "status": "failed", "reason": "IK 失败"},
            {"phase": "inspect", "status": "success"},
        ]
        events = [tool("generate_grasp_pose", candidate_count=6)]
        events.extend(tool("check_motion", {"phase": a["phase"]}, ok=a["status"] == "success") for a in attempts)
        directory = self.batch("a", 4, events, planning_attempts=attempts)
        data = review.review([directory])
        self.assertEqual(data["rounds"][0]["stopped_at"], "grasp")
        self.assertEqual(data["grasp_failures"], {"pregrasp": 1, "approach": 1, "optimization": 1, "other": 1})
        self.assertEqual(data["check_motion"]["grasp"], {"total": 4, "success": 0, "failed": 4})
        self.assertEqual(data["check_motion"]["inspect"]["success"], 1)

    def test_reject_duplicate_actual_layout_even_across_directories(self):
        paths = [self.batch(name, 5, []) for name in ("a", "b")]
        with self.assertRaisesRegex(ValueError, "重复布局 5"):
            review.review(paths)

    def test_missing_report_and_invalid_identity_do_not_count_as_passed(self):
        missing = self.batch("missing", 4, [], passed=True)
        (missing / "round_01/pickup.json").unlink()
        mismatch = self.batch("mismatch", 8, [], passed=True, queue_index=3)
        trace = self.batch("trace", 9, [], passed=True)
        (trace / "round_01/tool_trace.jsonl").unlink()
        data = review.review([missing, mismatch, trace])
        self.assertEqual(data["no_report"], 2)
        self.assertEqual(data["trace_errors"], 1)
        self.assertEqual(data["stages"]["passed"], 1)
        self.assertEqual(data["stages"]["observe"], 0)

    def test_empty_detection_and_empty_candidate_page_are_not_success(self):
        a = self.batch("a", 1, [tool("observe"), tool("find_object", count=0)])
        b = self.batch("b", 2, [tool("measure_object", valid_points=42),
                                tool("generate_grasp_pose", candidate_count=0)])
        data = review.review([a, b])
        self.assertEqual([r["stopped_at"] for r in data["rounds"]], ["detect", "candidates"])
        self.assertEqual(data["stages"]["candidates"], 0)
