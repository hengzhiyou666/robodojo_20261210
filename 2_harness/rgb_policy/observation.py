"""Allow only current, public observations on the policy connection."""

_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
_FIELDS = ("color", "intrinsic_matrix", "extrinsic_matrix", "extrinsics_matrix")
_STATE = tuple(side + suffix for side in ("left", "right")
               for suffix in ("_arm_joint_state", "_ee_joint_state", "_ee_pose"))


def public_observation(obs):
    """Filter before transport and again on receipt, without decoding any image."""
    instruction = obs.get("extra_info", {}).get("detailed_instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Official detailed_instruction is required")
    vision, state = obs["vision"], obs["state"]
    views = {cam: {k: vision[cam][k] for k in _FIELDS if k in vision[cam]}
             for cam in _CAMERAS if cam in vision and "color" in vision[cam]}
    if not views:
        raise ValueError("Missing public RGB observations")
    return {
        "extra_info": {"detailed_instruction": instruction},
        "vision": views,
        "state": {k: state[k] for k in _STATE if k in state},
    }
