"""Paired, independent RGB agent experiment. Only the proposal ordering changes."""
from __future__ import annotations

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import traceback
import time
from unittest.mock import patch

import numpy as np
from PIL import Image

from .. import geometry
from ..models import VisionModels
from ..policy import Agent, NoDecision
from .rig import Rig


def evaluate(seed, models, out, ranked, turns, metric, *, fixed_cameras=False):
    out.mkdir()
    rig = Rig(seed, fixed_cameras=fixed_cameras)
    agent = Agent(models)
    start = time.perf_counter()
    stop, steps, measurements = "budget", 0, []
    first = None
    original = geometry.generate

    def proposals(points, background):
        # One set of hypotheses per call. Reorder an identical array for the control.
        result = original(points, background)
        if not ranked:
            idx = np.argsort(-result["confidence"], kind="stable")
            result = {key: arr[idx] for key, arr in result.items()}
        return result

    try:
        with patch.object(geometry, "generate", proposals):
            while len(agent.trace) < turns:
                obs = rig.observe()
                if metric:
                    title = obs["extra_info"]["detailed_instruction"]
                    obs["extra_info"]["detailed_instruction"] = title.replace("from the table.", "by 10 cm and hold it there.")
                agent.update_obs(obs)
                if first is None:
                    digest = hashlib.sha256(obs["extra_info"]["detailed_instruction"].encode())
                    for view in obs["vision"].values():
                        for arr in view.values():
                            digest.update(np.asarray(arr).tobytes())
                    for arr in obs["state"].values():
                        digest.update(np.asarray(arr).tobytes())
                    first = digest.hexdigest()
                Image.fromarray(obs["vision"]["cam_head"]["color"]).save(out / f"frame_{steps}.png")
                actions = agent.decide(limit=turns - len(agent.trace))
                if not actions:
                    stop = "finish"
                    break
                for action in actions:
                    rig.step(action)
                    steps += 1
                measurements.append(dict(step=steps, **rig.score()))
    except NoDecision as exc:
        stop = str(exc)
    except Exception as exc:
        stop = "exception: " + str(exc)
        traceback.print_exc()
    finally:
        # Evaluation is outside the policy. Read the target height only here or in
        # the observer, and never use it to choose a tool, arm, action or stop time.
        hold = []
        if steps:
            for _ in range(13):
                rig.step(action)
                hold.append(rig.score()["rise_m"])
        final = rig.score()
        Image.fromarray(rig.observe()["vision"]["cam_head"]["color"]).save(out / "final.png")
        rig.close()
    row = dict(seed=seed, ranked=ranked, instruction=agent.instruction, first_frame=first, steps=steps, reason=stop,
               turns=len(agent.trace), elapsed=round(time.perf_counter()-start, 2),
               hold_min_m=min(hold, default=0), passed=(not stop.startswith("exception") and min(hold, default=0) >= (.10 if metric else .08)),
               model_finished=agent.finished, **final)
    (out / "trace.json").write_text(json.dumps(dict(row=row, history=agent.history,
        trace=agent.trace, observations=measurements), indent=2, ensure_ascii=False))
    return row


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--turns", type=int, default=18)
    parser.add_argument("--metric", action="store_true", help="Use explicit height in the synthetic instruction")
    parser.add_argument("--fixed-cameras", action="store_true",
                        help="Reproduce the old three-tripod setup instead of X5 head and moving wrists")
    parser.add_argument("--ranked-only",action="store_true",help="Evaluate with the normal scene-aware ordering only")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.rglob("*.py"))}
    (args.out / "protocol.json").write_text(json.dumps(dict(seeds=args.seeds, turns=args.turns, metric=args.metric, ranked_only=args.ranked_only,
        camera_rig="tripods" if args.fixed_cameras else "x5_head_and_wrists",
        hold_ticks=13, minimum_m=.10 if args.metric else .08, sha256=hashes), indent=2))
    rows = []
    models = VisionModels()
    for seed in args.seeds:
        for ranked in ([True] if args.ranked_only else [False, True]):
            row = evaluate(seed, models, args.out / f"{seed}_{int(ranked)}", ranked, args.turns, args.metric,
                           fixed_cameras=args.fixed_cameras)
            rows.append(row)
            print("[bench]", row, flush=True)
            (args.out / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
        if not args.ranked_only and rows[-1]["first_frame"] != rows[-2]["first_frame"]:
            raise RuntimeError("Unpaired starts")


if __name__ == "__main__":
    main()
