"""Run a still-frame RGB test, outside any simulator. No motion or success claiming."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

from ..geometry import Snapshot
from ..models import VisionModels


def load_views(path):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"images", "K", "world_to_optical"}:
            raise ValueError("Expected only calibrated RGB")
        names = ["left_wrist", "head", "right_wrist"]
        return {k: dict(rgb=data["images"][i], K=data["K"][i],
                        world_to_optical=data["world_to_optical"][i], source="calibrated")
                for i, k in enumerate(names)}


def save(snapshot, out):
    out.mkdir(exist_ok=True, parents=True)
    tiles = []
    for name, view in snapshot.views.items():
        image = view["rgb"].copy()
        if name in snapshot.masks:
            sel = snapshot.masks[name]
            image[sel] = 0.45 * image[sel] + np.array([0, 120, 100])
        tiles.append(image)
    Image.fromarray(np.concatenate(tiles, axis=1)).save(out / "matches.png")
    if snapshot.target is not None:
        np.savez_compressed(out / "cloud.npz", target=snapshot.target, background=snapshot.background)
    if snapshot.candidates is not None:
        np.savez_compressed(out / "candidates.npz", **snapshot.candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--query", help="Direct perception and grasp component test")
    mode.add_argument("--instruction", help="Qwen selects tools autonomously")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    views = load_views(args.input)
    models = VisionModels()
    if args.query:
        frame = Snapshot(views, 1, models)
        found = frame.find("head", args.query)
        print(found)
        if len(found["objects"]) != 1:
            raise ValueError("Component smoke requires a unique visual match")
        oid = found["objects"][0]["object_id"]
        measured = frame.measure(oid)
        print(measured, frame.scale)
        grasps = frame.propose(oid, frame.background)
        report = dict(found=found, measured=measured, scale=frame.scale, grasps=grasps)
        print(grasps)
    else:
        from ..policy import Agent
        policy = Agent(models=models, readonly=True)
        policy.new_frame(args.instruction, views, {})
        policy.decide()
        frame = policy.frame
        report = dict(history=policy.history, scale=frame.scale, trace=policy.trace)
    save(frame, args.out)
    (args.out / "result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    if frame.candidates is None:
        raise RuntimeError("No generated grasp proposals")
    print("PASS · pose proposals only ·", args.out)


if __name__ == "__main__":
    main()
