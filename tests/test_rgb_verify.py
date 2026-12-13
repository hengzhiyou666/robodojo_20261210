"""Independent, synthetic calibrated RGB plus predicted-Z fixtures."""
from pathlib import Path
import json
import sys
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_harness"))
from rgb_agent.geometry import Snapshot
from rgb_agent.verify import grasp_reference, verify_grasp


ARM = "left_arm"
SENSORS = ("head", "left_wrist")
QUERY = "visible object"


def pose(x=0., z=1.):
    hand = np.eye(4)
    hand[:3, 3] = (x - .145, 0., z)
    return hand


def synthetic(number=1, *, rise=0., hand_rise=None, color=(200, 80, 20),
              wrist_rise=None, command=0., shift=0, hand_shift=None):
    """The surface is orthogonal to the optical axis; wrist camera moves."""
    planner = Mock()
    planner.fk.return_value = pose(shift if hand_shift is None else hand_shift,
                                   1 + (rise if hand_rise is None else hand_rise))
    state = dict(left_arm_joint_state=np.zeros(6), left_ee_joint_state=np.array([command]))
    frame = Snapshot({}, number, Mock(), robot=(planner, state))
    frame.depths = {}
    for camera in SENSORS:
        z = 1 + (rise if camera == "head" or wrist_rise is None else wrist_rise)
        optical = np.eye(4)
        if camera == "left_wrist":
            optical[:3, 3] = (-.08 - shift, 0., -rise)
        d = z + optical[2, 3]
        cx = 65 + round((shift + optical[0, 3]) * 200/d)
        rgb = np.zeros((96, 128, 3), np.uint8)
        region = np.zeros(rgb.shape[:2], bool)
        region[43:54, cx-6:cx+7] = True
        rgb[region] = color
        frame.views[camera] = dict(rgb=rgb, world_to_optical=optical,
            K=np.array([[200.,0.,65.], [0.,200.,48.], [0.,0.,1.]]))
        frame.depths[camera] = np.where(region, d, np.nan)
        frame.detections[camera, QUERY] = [dict(mask=region, score=.9)]
        if number == 1:
            frame.masks[camera] = region
    if number == 1:
        frame.objects["oid"] = ("head", QUERY, frame.masks["head"])
        frame.measurement = "oid"
        frame.candidates = {"grasp_world": np.array([pose()])}
    return frame


def reference(frame=None):
    return grasp_reference(frame or synthetic(), arm=ARM, candidate_id=0)


def test_estimated_displacement_and_moving_camera():
    previous = synthetic()
    ref = reference(previous)
    previous.views["head"]["rgb"][:] = 0
    previous.candidates["grasp_world"][:] = 0
    frame = synthetic(2, rise=.085, shift=.045)
    result = verify_grasp(ref, frame, ARM)
    assert result["status"] == "motion_consistent"
    assert result["estimated_rise_m"] == pytest.approx(.085)
    np.testing.assert_allclose(result["displacement_xyz_m"], [.045, 0., .085], atol=.003)
    assert frame.measurement is None and not frame.objects
    assert "passed" not in result and "success" not in result
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("kwargs", [
    {}, {"command":1., "rise":.09}, {"rise":.09, "hand_rise":.04},
    {"color": (21, 55, 220), "rise":.17}, {"rise":.09, "wrist_rise":.18},
])
def test_unconfirmed_closure_never_sufficient(kwargs):
    result = verify_grasp(reference(), synthetic(2, **kwargs), ARM)
    assert result["status"] == "uncertain"
    json.dumps(result, allow_nan=False)


def test_arm_moves_but_object_stays_behind():
    result = verify_grasp(reference(), synthetic(2, hand_rise=.16), ARM)
    assert result["status"] == "separated" and result["estimated_rise_m"] == 0


def test_fully_occluded_target_skips_depth_inference():
    frame = synthetic(2, hand_rise=.2)
    frame.depths = None
    frame._depths = Mock(side_effect=AssertionError("unnecessary depth pass"))
    for cam in SENSORS:
        frame.detections[cam, QUERY] = []
    result = verify_grasp(reference(), frame, ARM)
    assert result["status"] == "uncertain" and "estimated_rise_m" not in result


def test_sparse_or_invalid_depth_never_confirms():
    frame = synthetic(2, rise=.12)
    frame.depths["head"].fill(np.nan)
    out = verify_grasp(reference(), frame, ARM)
    assert out["status"] == "uncertain" and len(out["matched_views"]) == 1
    frame.depths["left_wrist"].fill(np.inf)
    out = verify_grasp(reference(), frame, ARM)
    assert out["status"] == "uncertain" and "estimated_rise_m" not in out


def test_lookalikes_in_old_or_new_frame_rejected():
    old, new = synthetic(), synthetic(2, rise=.14)
    ref = reference(old)
    for frame in (old, new):
        for cam in SENSORS:
            dets = frame.detections[cam, QUERY]
            other = np.roll(dets[0]["mask"], 25, axis=1)
            frame.views[cam]["rgb"][other] = (200,80,20)
            frame.depths[cam][other] = 1.
            dets.append(dict(mask=other, score=.45))
    assert reference(old) is None
    out = verify_grasp(ref, new, ARM)
    assert out["status"] == "uncertain" and "ambiguous" in out["reason"]


def test_missing_and_stale_references():
    old = synthetic()
    assert grasp_reference(None) is None
    assert grasp_reference(synthetic(2)) is None
    assert grasp_reference(old, candidate_id=-1) is None
    assert grasp_reference(old, candidate_id=2) is None
    assert verify_grasp(reference(old), old, ARM)["status"] == "uncertain"
    frame = synthetic(2, rise=.08)
    assert verify_grasp(None, frame, ARM)["status"] == "uncertain"
    assert verify_grasp(reference(old), frame, "right_arm")["status"] == "uncertain"
    assert verify_grasp(grasp_reference(old), frame, ARM)["status"] == "uncertain"
    with pytest.raises(ValueError):
        verify_grasp(reference(old), frame, "bad")


@pytest.mark.parametrize("which", ["old", "new"])
def test_duplicate_camera_labels_cannot_confirm(which):
    old, new = synthetic(), synthetic(2, rise=.13)
    frame = old if which == "old" else new
    frame.views["left_wrist"] = frame.views["head"]
    frame.depths["left_wrist"] = frame.depths["head"]
    frame.detections["left_wrist", QUERY] = frame.detections["head", QUERY]
    if which == "old":
        frame.masks["left_wrist"] = frame.masks["head"]
    result = verify_grasp(reference(old), new, ARM)
    assert result["status"] == "uncertain" and "baseline" in result["reason"]
