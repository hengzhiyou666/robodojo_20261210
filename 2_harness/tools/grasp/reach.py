"""A fast necessary reach check for RoboDojo's fixed-base X5, before endpoint IK."""

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ArmGeometry:
    shoulder_center: np.ndarray
    shoulder_radius: float
    arm_length: float
    wrist_x: float

    def excess_m(self, poses, base_pose):
        """Minimum required reach minus the chain length, in base-frame metres."""
        poses = np.asarray(poses, dtype=float)
        flat = poses.reshape(-1, 7)
        heading = Rotation.from_quat(flat[:, [4, 5, 6, 3]])
        wrist = flat[:, :3] - heading.apply([self.wrist_x, 0, 0])
        base = np.asarray(base_pose, dtype=float)
        local = Rotation.from_quat(base[[4, 5, 6, 3]]).inv().apply(wrist - base[:3])
        delta = local - self.shoulder_center
        # Joint 1 rotates the shoulder on a circle. Even the closest point on
        # that unrestricted circle must be within one stretched chain length.
        radial = np.linalg.norm(delta[:, :2], axis=1) - self.shoulder_radius
        excess = np.hypot(radial, delta[:, 2]) - self.arm_length
        return excess.reshape(poses.shape[:-1])


def read_arm_geometry(urdf_path, base_link="base_link", tool_link="link6"):
    """Load the X5 reach bound only when the configured chain satisfies its assumptions."""
    try:
        root = ET.parse(Path(urdf_path)).getroot()
        chain = [root.find(f"joint[@name='joint{i}']") for i in range(1, 7)]
        links = [base_link, *(f"link{i}" for i in range(1, 6)), tool_link]
        for joint, parent, child in zip(chain, links[:-1], links[1:], strict=True):
            if (joint is None or joint.get("type") != "revolute"
                    or joint.find("parent").get("link") != parent or joint.find("child").get("link") != child):
                return None

        def vectors(elements, attribute):
            return np.asarray([[float(v) for v in e.get(attribute).split()] for e in elements])

        origins = [joint.find("origin") for joint in chain]
        xyz = vectors(origins, "xyz")
        rpy = vectors(origins, "rpy")
        axes = vectors([joint.find("axis") for joint in chain], "xyz")
        if any(v.shape != (6, 3) or not np.isfinite(v).all() for v in (xyz, rpy, axes)):
            return None
    except (OSError, TypeError, AttributeError, ValueError, ET.ParseError):
        return None

    # X5 joint 1 and joint 5 rotate around Z; joint 6 rotates around tool X.
    if not (np.allclose(axes[[0, 4, 5]], [[0, 0, 1], [0, 0, 1], [1, 0, 0]])
            and np.allclose(rpy[[0, 4], :2], 0) and np.allclose(rpy[5, 1:], 0)
            and np.isclose(xyz[5, 1], 0)):
        return None
    # Joint 5 preserves the Z offset in joint 6. The tool-X component is
    # subtracted from the requested pose in excess_m, using its actual orientation.
    last_link = xyz[4] + [0, 0, xyz[5, 2]]
    length = np.linalg.norm(xyz[2]) + np.linalg.norm(xyz[3]) + np.linalg.norm(last_link)
    center = xyz[0] + [0, 0, xyz[1, 2]]
    return ArmGeometry(center, np.linalg.norm(xyz[1, :2]), length, xyz[5, 0])


def candidate_arm_options(candidates, arm_models, preferred_arm):
    """Keep arm options for which neither endpoint is provably out of range."""
    if not candidates:
        return []
    poses = [[c["pregrasp_pose"], c["grasp_pose"]] for c in candidates]
    options = [[] for _ in candidates]
    for name in sorted(arm_models, key=lambda arm: arm != preferred_arm):
        geometry, base_pose = arm_models[name]
        # Leave a small margin for the planner's solver tolerances. An unknown
        # chain bypasses this shortcut and still has to pass both endpoint IKs.
        keep = (np.ones(len(candidates), dtype=bool) if geometry is None else
                (geometry.excess_m(poses, base_pose) <= 0.002).all(axis=1))
        for index in np.flatnonzero(keep):
            options[index].append(name)
    return options
