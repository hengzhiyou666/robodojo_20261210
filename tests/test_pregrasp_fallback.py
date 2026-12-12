"""Exercise the cuRobo adapter without loading Isaac Sim or a model."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from check_motion import plan_segment, recheck_segment


def tensor(data):
    values = np.asarray(data)
    cpu = NS(numpy=lambda: values)
    return NS(numel=lambda: values.size, count_nonzero=lambda: np.int64(np.count_nonzero(values)),
              detach=lambda: NS(cpu=lambda: cpu))


def pose(values):
    return NS(get_link_pose=lambda link: NS(get_pose_vector=lambda: tensor([values])))


def path(q):
    return {"status": "Success", "position": q, "velocity": np.zeros_like(q)}


class PregraspFallbackTest(unittest.TestCase):
    def setUp(self):
        self.start = np.zeros(2)
        self.goal = pose([0, 0, 0.1, 1, 0, 0, 0])
        self.fk = NS(tool_poses=pose([0, 0, 0.1, -1, 0, 0, 0]))
        # Failed IK is closer. Successful rows include a locked joint and are
        # in solver order rather than the arm's order.
        self.ik = NS(success=tensor([[False, True, True]]),
                     solution=tensor([[[0, 0, 0], [0.02, 1, 0.03], [0.021, 1, 0.03]]]))
        self.opt = NS(success=tensor([[False]]), position_error=tensor([[0.001]]),
                      rotation_error=tensor([[0.012]]), position_tolerance=0.005,
                      orientation_tolerance=0.05)
        limits = NS(joint_names=["a", "b"], position=tensor([[-1, -1], [1, 1]]),
                    velocity=tensor([[-2, -2], [2, 2]]))
        config = NS(interpolation_dt=0.01, position_tolerance=0.005, orientation_tolerance=0.05)
        motion = NS(ik_solver=NS(solve_pose=lambda goal: self.ik, joint_names=["b", "finger", "a"]),
                    trajopt_solver=NS(solve_pose=lambda: self.opt, config=config),
                    kinematics=NS(config=NS(kinematics_config=NS(joint_limits=limits))),
                    compute_kinematics=lambda state: self.fk)
        self.q = np.linspace(self.start, [0.03, 0.02], 4)
        self.planner = NS(motion_planner=motion, active_joints_name=["a", "b"], ee_link="link6",
                          _build_joint_state=lambda q: q, plan_path=self.plan_path,
                          plan_joint=Mock(return_value=path(self.q)))

    def plan_path(self, start, target, real_robot_pose):
        motion = self.planner.motion_planner
        motion.ik_solver.solve_pose(self.goal)
        motion.trajopt_solver.solve_pose()
        return {"status": "Fail"}

    def segment(self):
        result = plan_segment(self.planner, self.start, None, None, allow_joint_fallback=True)
        json.dumps(result, allow_nan=False)
        return result

    def test_only_after_pose_optimization_failure(self):
        result = plan_segment(self.planner, self.start, None, None)
        self.assertEqual(result["reason"], "trajectory_optimization_failed")
        self.planner.plan_path = lambda *args, **kw: path(self.q)
        self.assertEqual(self.segment()["status"], "success")
        self.planner.plan_path = self.plan_path
        self.ik.success = tensor([[False, False, False]])
        self.assertEqual(self.segment()["reason"], "no_collision_aware_ik_solution")
        self.planner.plan_joint.assert_not_called()

    def test_nearest_successful_ik_and_recheck(self):
        result = self.segment()
        self.assertEqual(result["status"], "success")
        np.testing.assert_allclose(self.planner.plan_joint.call_args.args[1], self.q[-1])
        diag = result["diagnostics"]
        self.assertEqual(diag["trajectory_optimization_attempts"][0]["pose_converged_seeds"], 1)
        self.assertEqual(diag["joint_fallback"]["status"], "success")
        self.planner._build_cspace_joint_values = lambda q: q
        self.planner.device_cfg = NS(to_device=lambda a: NS(unsqueeze=lambda _: a))
        validator = NS(validate=lambda _: np.array([False]))
        checked = recheck_segment(result, self.planner, validator, {}, [])
        self.assertEqual(checked["reason"], "joint_limit_or_self_collision_after_planning")

    def test_invalid_paths_rejected_and_similar_branches_not_retried(self):
        for bad, reason in (([0.08, 0], "discontinuous_joint_path"),
                            ([0.03, 0], "joint_path_out_of_bounds"),
                            ([float("nan"), 0], "invalid_or_discontinuous_trajectory")):
            with self.subTest(reason=reason):
                self.q[1] = bad
                result = self.segment()
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["diagnostics"]["joint_fallback"]["attempts"],
                                 [{"status": "failed", "reason": reason}])

    def test_fk_position_orientation_and_nan(self):
        for bad in ([0.006, 0, 0.1, 1, 0, 0, 0], [0, 0, 0.1, 0, 1, 0, 0],
                    [0, 0, 0.1, float("nan"), 0, 0, 0]):
            self.fk.tool_poses = pose(bad)
            self.assertEqual(self.segment()["status"], "failed")

    def test_two_distinct_solutions_at_most(self):
        self.ik.success = tensor([[True, True, True]])
        self.ik.solution = tensor([[[0.2, 1, 0.3], [0.02, 1, 0.03], [0.1, 1, 0.2]]])
        self.planner.plan_joint.return_value = {"status": "Fail"}
        self.assertEqual(self.segment()["status"], "failed")
        self.assertEqual(self.planner.plan_joint.call_count, 2)


if __name__ == "__main__":
    unittest.main()
