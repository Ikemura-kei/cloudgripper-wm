"""Object tracks of recorded sessions, for calibrating the mock scene (Kei, 2026-12-10: fit the rope's stiffness, the
glass friction, the frame and the rigid contacts to the recordings).

    calib_tracks.py OUT_DIR SESSION...

One pickle per episode: {"pose": (F, 5) commanded pose per frame, "label": [F-1] step labels (frame k is seen before
step k, k+1 after it; blocked steps are not frames), "obj": [F] {name: (status, on, xy, footprint_xy)}}. Masks are
dropped. No robot or GPU."""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def one(args):
    ep, out = args
    from cloudgripper_wm.perception.scene_tracker import load_states
    f = out / f"{ep.parent.parent.name}_{ep.name}.pkl"
    if f.exists() or not (ep / "diag.jsonl").exists() or not (ep / "steps.npz").exists():
        return 0
    pose = np.load(ep / "steps.npz")["state"]
    label = {}
    for line in open(ep / "diag.jsonl"):
        r = json.loads(line)
        if not r["blocked"]:
            label[r["step"]] = r["label"]
    obj = []
    for k in range(len(pose)):
        p = ep / "states" / f"{k:04d}.npz"
        if not p.exists():
            obj.append(None)
            continue
        obj.append({n: (d.get("status"), d.get("on"), None if d.get("xy") is None else np.asarray(d["xy"], float),
                        None if d.get("footprint_xy") is None else np.asarray(d["footprint_xy"], np.float32))
                    for n, d in load_states(p).items()})
    pickle.dump({"pose": pose, "label": [label.get(k, "") for k in range(len(pose) - 1)], "obj": obj}, open(f, "wb"))
    return 1


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    eps = [(ep, out) for s in sys.argv[2:] for ep in sorted(Path(s, "episodes").glob("ep_*"))]
    with ProcessPoolExecutor(8) as ex:
        n = sum(ex.map(one, eps, chunksize=4))
    print(f"{n} episodes written to {out}")


if __name__ == "__main__":
    main()
