"""Offline checks for disjoint General Pickup expansion layouts and queue IDs."""

from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

import run_general_pickup_extra as extra


class ExtraCasesTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.layouts = self.root / "3_benchmark/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/1"
        self.layouts.mkdir(parents=True)
        self.run_dir = self.root / "runs" / "extra"

    def scene(self, number):
        path = self.layouts / f"general_pickup_{number}.json"
        # A repeated category or identical position must not filter out a layout.
        path.write_text(json.dumps({"Rigid": {"cup": [{"label": "target", "category": "cup",
                                                       "default_pos": [0., -0.1, 0.8]}]}}))
        return path

    def test_disjoint_selection_by_number_without_screening(self):
        for i in reversed(range(32)):
            self.scene(i)
        self.scene(101)
        (self.layouts / "general_pickup_random_10.json").write_text("invalid scene")
        paths, cases = extra.load_extra_cases(self.layouts)
        self.assertEqual([case["layout"] for case in cases], list(range(10, 30)))
        self.assertEqual([case["queue_index"] for case in cases], list(range(20)))
        self.assertEqual([path.name for path in paths], [case["layout_file"] for case in cases])
        self.assertEqual(cases[0]["layout_sha256"], sha256(paths[0].read_bytes()).hexdigest())

    def test_skipped_round_preserves_original_layout_mapping(self):
        for i in (9, 11, 18, 102):
            self.scene(i)
        _, cases = extra.load_extra_cases(self.layouts)
        for index in (0, 2):
            path = self.run_dir / f"round_{index + 1:02d}" / "pickup.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"passed": index == 0, "layout": index}))
        result = extra.summarize_extra(self.run_dir, cases, 0.1, None, "guided")
        self.assertEqual([row["layout"] for row in result["rounds"]], [11, 18, 102])
        self.assertEqual([row["status"] for row in result["rounds"]], ["passed", "no_report", "failed"])
        self.assertEqual(result["strategy"], "guided")
        self.assertEqual(result["no_report"], 1)

    def test_preserves_existing_directory_and_rejects_empty_selection(self):
        self.scene(9)
        with self.assertRaises(ValueError):
            extra.load_extra_cases(self.layouts)
        self.assertEqual(extra.output_directory(self.run_dir), self.run_dir)
        (self.run_dir / "summary.json").write_text("prior run")
        with self.assertRaises(ValueError):
            extra.output_directory(self.run_dir)
        self.assertEqual((self.run_dir / "summary.json").read_text(), "prior run")

    def test_cli_uses_one_session_for_all_selected_layouts(self):
        paths = [self.scene(i) for i in (10, 17)]
        argv = ["extra", "--strategy", "guided", "--output-dir", str(self.run_dir), "--headless"]
        with patch.object(extra, "PROJECT", self.root), patch.object(extra, "require_runtime") as runtime, \
                patch.object(extra, "run_task_episode") as run, redirect_stdout(io.StringIO()):
            with patch.object(sys, "argv", [*argv, "--list"]):
                extra.main()
            runtime.assert_not_called()
            run.assert_not_called()
            self.assertFalse(self.run_dir.exists())
            with patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as status:
                extra.main()
            self.assertEqual(status.exception.code, 1)  # No simulated reports were produced.
        run.assert_called_once()
        settings = run.call_args.kwargs
        self.assertEqual(settings["eval_layouts"], paths)
        self.assertEqual(settings["variables"]["ROBODOJO_PICKUP_BATCH_SIZE"], "2")
        self.assertEqual(settings["variables"]["ROBODOJO_PICKUP_STRATEGY"], "guided")
        self.assertFalse(settings["gui"])
        report = json.loads((self.run_dir / "summary.json").read_text())
        self.assertEqual(report["no_report"], 2)
        self.assertEqual(report["rounds"][1]["layout_file"], paths[1].name)


if __name__ == "__main__":
    unittest.main()
