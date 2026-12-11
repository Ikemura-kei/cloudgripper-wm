"""Random arrange start scenes from the recorded robot20 sessions (2026-12-10, Kei: arrange arbitrary scenes from the
dataset): per episode, in random order, one frame taken with the arm parked out of the view (at PARK, top height: as
the arrange looks; a frame mid-primitive has the arm over the objects), every object seen and none off the glass.
Episodes of the files in --exclude (scene lists) are skipped. Prints the state files, space-separated, for
arrange_bench.py.

    PYTHONPATH=third_party/cloudgripper-api:. python scripts/debug/sample_arrange_scenes.py N SEED [--exclude LIST ...] [--root DIR]"""
import argparse
import glob
import random

import numpy as np

from cloudgripper_wm.perception.scene_tracker import load_states
from cloudgripper_wm.primitives import PARK


def parked(state) -> bool:
    return abs(state[0] - PARK[0]) < 0.02 and abs(state[1] - PARK[1]) < 0.02 and state[2] > 0.99


def main():
    a = argparse.ArgumentParser()
    a.add_argument("n", type=int); a.add_argument("seed", type=int)
    a.add_argument("--exclude", nargs="*", default=[])
    a.add_argument("--root", default="../../outputs/cloudgripper/robot20")
    args = a.parse_args()
    skip = {f.rsplit("/states", 1)[0] for x in args.exclude for f in open(x).read().split()}
    eps = [e for e in sorted(glob.glob(args.root.rstrip("/") + "/*/episodes/ep_*/states")) if e.rsplit("/states", 1)[0] not in skip]
    rng = random.Random(args.seed)
    rng.shuffle(eps)
    out = []
    for e in eps:
        st = np.load(e.rsplit("/states", 1)[0] + "/steps.npz")["state"]
        fs = [f for f in sorted(glob.glob(e + "/*.npz")) if int(f[-8:-4]) < len(st) and parked(st[int(f[-8:-4])])]
        if not fs:
            continue
        f = rng.choice(fs)
        S = load_states(f)
        if len(S) == 5 and all(d["status"] in ("on_glass", "stacked") and (d["status"] != "on_glass" or d.get("footprint_xy") is not None) for d in S.values()):
            out.append(f)
        if len(out) == args.n:
            break
    print(" ".join(out))


if __name__ == "__main__":
    main()
