"""Exercise the guided strategy through the registered tools without GPU motion."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))

from tools.registry import pickup_registry
from tools.motion.check_motion import ViewUnavailable
from tools.perception.guided import nearest_arm
from agent.model_session import chat_messages


class GuidedSearchTests(TestCase):
    def setUp(self):
        self.results = []
        self.requests = []
        self.moves = []
        self.plans = {}
        self.blocked = set()
        self.ctx = SimpleNamespace(
            report={}, log=Mock(), measurements={}, observation=None, playback=None, strategy="guided",
            task_env=SimpleNamespace(robot_manager=SimpleNamespace(
                get_robot_by_arm_name=lambda name: SimpleNamespace(base_link=name),
                get_link_pose=lambda arm, link, **kw: [[-0.3 if link == "left_arm" else 0.3, -0.45, 0.765]])))
        self.n = 0

        def observe(ctx, camera, display_cameras):
            self.n += 1
            ctx.observation = {"id": f"obs_{self.n}", "physics_steps": 0}
            return {"observation_id": ctx.observation["id"], "views": list(display_cameras)}

        def find(ctx, observation_id, name, cameras):
            self.assertEqual(ctx.observation["id"], observation_id)
            self.requests.append(cameras)
            return {"count": self.results.pop(0)}

        def measure(ctx, object_id):
            ctx.measurements[object_id] = {}
            return {"surface_median_xyz_m": [-0.06, -0.15, 0.88], "views": list(self.requests[-1])}

        def check(ctx, phase, arm, **kwargs):
            if (phase, arm) in self.blocked:
                raise ViewUnavailable("blocked")
            plan = f"plan_{len(self.plans)+1}"
            self.plans[plan] = (phase, arm)
            return {"plan_id": plan}

        def move(ctx, segment, plan_id):
            action = self.plans[plan_id]
            self.assertEqual(action[0], segment)
            self.moves.append(action)
            return {"segment": segment, "arm": action[1]}

        self.grasps = Mock(return_value={"ok": True})
        def generate(ctx, object_id):
            return self.grasps(ctx.measurements[object_id]["required_arm"])

        functions = dict(observe=observe, find_object=find, measure_object=measure, check_motion=check,
                         move_arm=move, generate_grasp_pose=generate)
        for key, function in functions.items():
            function.__name__ = key
        with patch.multiple("tools.registry", **functions):
            self.tools = pickup_registry("guided")

    def call(self, tool, **kwargs):
        self.tools[tool].validate(kwargs)
        return self.tools[tool].handler(self.ctx, **kwargs)

    def capture(self):
        return self.call("observe", camera="head")["observation_id"]

    def find(self):
        return self.call("find_object", observation_id=self.ctx.observation["id"], name="cup")

    def motion(self, phase, arm, **kwargs):
        plan = self.call("check_motion", phase=phase, arm=arm, **kwargs)
        self.call("move_arm", segment=phase, plan_id=plan["plan_id"])
        self.capture()

    def test_head_hit_reruns_detection_with_nearer_wrist_then_locks_grasp(self):
        self.results = [1, 1]
        self.capture()
        self.find()
        result = self.call("measure_object", object_id="obj_1")
        self.assertEqual(result["nearest_arm"], "left_arm")
        with self.assertRaisesRegex(ValueError, "left_arm"):
            self.call("check_motion", phase="inspect", arm="right_arm", object_id="obj_1")
        with self.assertRaisesRegex(ValueError, "inspect"):
            self.call("generate_grasp_pose", object_id="obj_1")
        self.assertFalse(self.moves)
        self.motion("inspect", "left_arm", object_id="obj_1")
        self.find()
        self.call("measure_object", object_id="obj_2")
        self.call("generate_grasp_pose", object_id="obj_2")
        self.grasps.assert_called_once_with("left_arm")
        self.assertEqual(self.requests, [("head",), ("head", "left_wrist")])
        self.assertEqual(self.moves, [("inspect", "left_arm")])

    def test_both_arms_clear_before_head_retry_and_left_wrist_precedes_right(self):
        self.results = [0, 0, 0, 1]
        self.capture()
        self.find()
        with self.assertRaisesRegex(ValueError, "clear_view"):
            self.find()
        for arm in ("left_arm", "right_arm"):
            self.motion("clear_view", arm)
        self.find()
        with self.assertRaisesRegex(ValueError, "left_arm"):
            self.call("check_motion", phase="scan", arm="right_arm")
        for arm in ("left_arm", "right_arm"):
            self.motion("scan", arm)
            self.find()
        self.call("measure_object", object_id="obj_1")
        self.call("generate_grasp_pose", object_id="obj_1")
        self.assertEqual(self.requests, [("head",), ("head",), ("left_wrist",), ("right_wrist",)])
        self.grasps.assert_called_once_with("right_arm")

    def test_blocked_inspection_never_issues_motion_or_claims_a_wrist_image(self):
        self.results = [1]
        self.capture()
        self.find()
        self.call("measure_object", object_id="obj_1")
        self.blocked.add(("inspect", "left_arm"))
        with self.assertRaisesRegex(ValueError, "blocked"):
            self.call("check_motion", phase="inspect", arm="left_arm", object_id="obj_1")
        self.call("generate_grasp_pose", object_id="obj_1")
        self.assertFalse(self.moves)
        self.assertNotIn("inspection_arm", self.ctx.report)
        self.grasps.assert_called_once_with(None)

    def test_strategy_schema_isolation_and_nearest_arm(self):
        arm, _ = nearest_arm(self.ctx.task_env.robot_manager, [0.08, 0.12, 0.8])
        self.assertEqual(arm, "right_arm")
        tool = pickup_registry()["check_motion"]
        with self.assertRaises(ValueError):
            tool.validate(dict(phase="scan", arm="left_arm"))
        with patch.dict("os.environ", ROBODOJO_PICKUP_STRATEGY="guided"):
            prompt = chat_messages("test", [], [], include_image=False)[0]["content"]
        self.assertIn("clear_view", prompt)
        self.assertNotIn("every available camera", prompt)

    def test_duplicate_inspection_request_does_not_cancel_checked_plan(self):
        self.results = [1, 1]
        self.capture()
        self.find()
        self.call("measure_object", object_id="obj_1")
        args = dict(phase="inspect", arm="left_arm", object_id="obj_1")
        plan = self.call("check_motion", **args)
        with self.assertRaisesRegex(ValueError, plan["plan_id"]):
            self.call("check_motion", **args)
        self.assertFalse(self.moves)
        self.call("move_arm", segment="inspect", plan_id=plan["plan_id"])
        self.capture()
        self.find()
        self.requests[-1] = ("head",)
        result = self.call("measure_object", object_id="obj_2")
        self.assertFalse(result["side_view_contributed"])
        self.assertIn("fallback_reason", result)
