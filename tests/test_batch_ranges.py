"""Verify batch layout selection and queue/report identity without Isaac Sim."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

import run_general_pickup_batch as batch


class BatchRangesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.layouts = self.root / "3_benchmark/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/1"
        self.layouts.mkdir(parents=True)
        for i in range(30):
            target = {"category": "cup", "label": "target", "default_pos": [i / 100, 0.0, 0.8]}
            path = self.layouts / f"general_pickup_{i}.json"
            path.write_text(json.dumps({"Rigid": {"cup": [target]}}))
        project = patch.object(batch, "PROJECT", self.root)
        project.start()
        self.addCleanup(project.stop)

    def test_default_ten_and_repeated_categories_in_larger_batch(self):
        self.assertEqual(list(batch.select_layouts()), list(range(10)))
        paths, cases = batch.load_cases(self.layouts, batch.select_layouts(start=10, count=20))
        self.assertEqual(len(paths), 20)
        self.assertEqual([item["layout"] for item in cases], list(range(10, 30)))
        self.assertEqual([item["queue_index"] for item in cases], list(range(20)))
        self.assertEqual(cases[0]["target"], cases[1]["target"])
        with patch.object(batch, "require_runtime") as require_runtime, patch.object(batch, "log") as log:
            batch.main(["--list", "--start-layout", "0", "--count", "30"])
            require_runtime.assert_not_called()
            self.assertEqual(log.call_count, 30)

    def test_unsorted_selection_matches_seed_manager_numeric_queue(self):
        paths, cases = batch.load_cases(self.layouts, batch.select_layouts(layouts="28, 5,12"))
        self.assertEqual([path.name for path in paths],
                         ["general_pickup_5.json", "general_pickup_12.json", "general_pickup_28.json"])
        self.assertEqual([case["layout"] for case in cases], [5, 12, 28])
        self.assertEqual([case["round"] for case in cases], [1, 2, 3])
        for index, report in ((0, dict(passed=False, layout=5, queue_index=0)),
                              (2, dict(passed=True, layout=28, queue_index=2))):
            path = batch.round_report_path(self.root, index)
            path.parent.mkdir()
            path.write_text(json.dumps(report))
        result = batch.summarize(self.root, cases, 1.5, None)
        self.assertEqual([row["status"] for row in result["rounds"]], ["failed", "no_report", "passed"])
        self.assertEqual(result["strategy"], "multiview")
        self.assertEqual((result["passed"], result["failed"], result["no_report"]), (1, 1, 1))
        path.write_text(json.dumps(dict(passed=True, layout=28, queue_index=1)))
        result = batch.summarize(self.root, cases, 1.5, None)
        self.assertEqual(result["no_report"], 2)
        self.assertIn("不匹配", result["rounds"][2]["error"])

    def test_reject_invalid_selection_before_launch(self):
        with patch("sys.stderr", new=io.StringIO()), patch.object(batch, "require_runtime") as runtime:
            for flags in (["--count", "0"], ["--start-layout", "-1"], ["--layouts", "1,1"],
                          ["--layouts", "2,,3"], ["--layouts", "1,2", "--count", "2"],
                          ["--layouts", "3", "--start-layout", "0"], ["--layouts", "99"]):
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    batch.main(flags)
            runtime.assert_not_called()

    def test_simulator_exit_preserves_partial_results(self):
        def simulate(*args, **kwargs):
            plan = json.loads((kwargs["run_dir"] / kwargs["report_name"]).read_text())
            self.assertEqual([case["layout"] for case in plan["rounds"]], [5, 12])
            self.assertEqual(kwargs["variables"]["ROBODOJO_PICKUP_BATCH_SIZE"], "2")
            path = batch.round_report_path(kwargs["run_dir"], 0)
            path.parent.mkdir()
            path.write_text(json.dumps(dict(passed=True, layout=5, queue_index=0)))
            raise subprocess.CalledProcessError(23, "simulator")

        with patch.object(batch, "require_runtime"), patch.object(batch, "log"), \
                patch.object(batch, "run_task_episode", side_effect=simulate) as launch, \
                self.assertRaises(SystemExit) as exit_info:
            batch.main(["--layouts", "12,5", "--headless"])
        self.assertEqual(exit_info.exception.code, 1)
        launch.assert_called_once()
        result = json.loads(next((self.root / "6_runs").glob("*/summary.json")).read_text())
        self.assertIn("23", result["run_error"])
        self.assertEqual((result["passed"], result["failed"], result["no_report"]), (1, 0, 1))

    def test_interruption_preserves_requested_layouts_and_exit_code(self):
        with patch.object(batch, "require_runtime"), patch.object(batch, "log"), \
                patch.object(batch, "run_task_episode", side_effect=KeyboardInterrupt), \
                self.assertRaises(SystemExit) as exit_info:
            batch.main(["--start-layout", "21", "--count", "3", "--headless"])
        self.assertEqual(exit_info.exception.code, 130)
        result = json.loads(next((self.root / "6_runs").glob("*/summary.json")).read_text())
        self.assertEqual(result["no_report"], 3)
        self.assertEqual([row["layout"] for row in result["rounds"]], [21, 22, 23])
