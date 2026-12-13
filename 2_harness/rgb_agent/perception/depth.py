"""Calibrated multi-view RGB depth using Depth Anything 3 on CUDA.

All camera transforms are world-to-optical, with translations in metres.
The model and optional dependencies are only loaded when predict() is called.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


_ROOT = Path(__file__).resolve().parents[3]
_SOURCE = _ROOT / "5_references" / "Depth-Anything-3" / "src"
_WEIGHTS = _ROOT / "1_models" / "DA3-BASE" / "model.safetensors"


def _centers(extrinsics):
    """Compute world coordinates of camera centres, C = -R.T @ t."""
    return -np.einsum("vij,vi->vj", extrinsics[:, :3, :3], extrinsics[:, :3, 3])


def _baseline_scale(known, predicted):
    """Robust scale for collinear cameras where full Sim(3) is undefined."""
    i, j = np.triu_indices(len(known), 1)
    actual = np.linalg.norm(known[i] - known[j], axis=1)
    estimated = np.linalg.norm(predicted[i] - predicted[j], axis=1)
    ok = (actual > 1e-6) & np.isfinite(estimated) & (estimated > 1e-6)
    if not ok.any():
        raise ValueError("No usable predicted baseline for metric depth")
    return float(np.median(actual[ok] / estimated[ok]))


def _load_model():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("MetricDepth requires CUDA. See perception/DEPTH.md")
    if not _WEIGHTS.is_file() or not (_SOURCE / "depth_anything_3/api.py").is_file():
        raise FileNotFoundError("Missing DA3 source or weights. See perception/DEPTH.md")
    if str(_SOURCE) not in sys.path:
        sys.path.insert(0, str(_SOURCE))

    from depth_anything_3.api import DepthAnything3
    from safetensors.torch import load_model

    class CalibratedDA3(DepthAnything3):
        def _align_to_input_extrinsics_intrinsics(
            self, extrinsics, intrinsics, prediction, align_to_input_ext_scale=True
        ):
            known = _centers(extrinsics.numpy())
            if np.linalg.matrix_rank(known - known[:1]) >= 2:
                return super()._align_to_input_extrinsics_intrinsics(
                    extrinsics, intrinsics, prediction, align_to_input_ext_scale
                )
            # A stereo pair still fixes scale even though rotation about its
            # baseline is unconstrained in the upstream Umeyama alignment.
            prediction.depth *= _baseline_scale(known, _centers(prediction.extrinsics))
            prediction.extrinsics = extrinsics[:, :3].numpy()
            prediction.intrinsics = intrinsics.numpy()
            return prediction

    model = CalibratedDA3(model_name="da3-base").cuda().eval()
    load_model(model, str(_WEIGHTS), strict=True, device=str(next(model.parameters()).device))
    return model


def _prepare(images, K, world_to_optical):
    images = np.asarray(images)
    K = np.array(K, dtype=np.float32, copy=True)
    poses = np.asarray(world_to_optical, dtype=np.float32)
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ValueError("images must have shape [V,H,W,3] and uint8 RGB values")
    v, h, w, _ = images.shape
    if v < 2 or not h or not w:
        raise ValueError("Metric depth needs at least two nonempty RGB views")
    if K.shape != (v, 3, 3) or poses.shape != (v, 4, 4):
        raise ValueError("Expected K [V,3,3] and world_to_optical [V,4,4]")
    if not np.isfinite(K).all() or not np.isfinite(poses).all():
        raise ValueError("Camera matrices must be finite")
    if (K[:, (0, 1), (0, 1)] <= 0).any() or not np.allclose(K[:, 2], [0, 0, 1]):
        raise ValueError("Expected positive focal lengths and homogeneous pinhole K")
    if not np.allclose(K[:, (0, 1), (1, 0)], 0):
        raise ValueError("Please rectify nonzero camera skew before inference")
    R = poses[:, :3, :3]
    if (not np.allclose(poses[:, 3], [0, 0, 0, 1])
            or not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-4)
            or not np.allclose(np.linalg.det(R), 1, atol=1e-4)):
        raise ValueError("world_to_optical must contain rigid camera transforms")
    centers = _centers(poses)
    if np.linalg.norm(centers - centers[:1], axis=1).max() <= 1e-6:
        raise ValueError("Metric depth needs a nonzero camera baseline in metres")

    # DA3 encodes field of view, assuming centered principal points. Shift
    # each image into a common padded canvas and undo this after inference.
    delta = np.array([w / 2, h / 2]) - K[:, :2, 2]
    if (np.abs(delta) > [w / 2, h / 2]).any():
        raise ValueError("Principal points must lie inside the image")
    shift = np.rint(delta).astype(int)
    dx, dy = np.abs(shift).max(axis=0)
    offsets = shift + [dx, dy]
    K[:, :2, 2] += offsets
    if dx or dy:
        padded = np.zeros((v, h + 2 * dy, w + 2 * dx, 3), dtype=np.uint8)
        for dst, src, (x, y) in zip(padded, images, offsets):
            dst[y:y + h, x:x + w] = src
        images = padded
    return images, K, poses, offsets


class MetricDepth:
    """One reusable GPU model per instance. Predictions are optical Z in metres."""

    def __init__(self):
        self._model = None

    def predict(self, images: np.ndarray, K: np.ndarray, world_to_optical: np.ndarray) -> np.ndarray:
        """Return float32 [V,H,W] Z from calibrated uint8 RGB [V,H,W,3]."""
        padded, K, poses, offsets = _prepare(images, K, world_to_optical)
        import cv2

        if self._model is None:
            self._model = _load_model()
        result = self._model.inference(
            image=list(padded),
            intrinsics=K,
            extrinsics=poses,
            align_to_input_ext_scale=True,
            process_res=504,
            process_res_method="upper_bound_resize",
        )
        z = np.array(result.depth, dtype=np.float32, copy=True)
        z[(z <= 0) | ~np.isfinite(z)] = np.nan
        if result.sky is not None:
            z[result.sky] = np.nan
        v, h, w, _ = images.shape
        out = np.empty((v, h, w), np.float32)
        for idx, (x, y) in enumerate(offsets):
            restored = cv2.resize(z[idx], padded.shape[2:0:-1], interpolation=cv2.INTER_NEAREST_EXACT)
            out[idx] = restored[y:y + h, x:x + w]
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        depth = MetricDepth().predict(data["images"], data["K"], data["world_to_optical"])
    with args.output.open("wb") as out:
        np.savez(out, depth_m=depth)


if __name__ == "__main__":
    main()
