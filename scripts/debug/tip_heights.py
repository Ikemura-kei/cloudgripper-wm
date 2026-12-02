# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["sam2>=1.1.0", "torch", "torchvision", "numpy", "opencv-python", "huggingface_hub", "pyyaml",
#                 "scikit-learn", "requests", "websocket-client", "gymnasium"]
# ///
"""Tip height against the height command, open and closed, from the top (side) camera. The run MOVES THE ROBOT.

  export CLOUDGRIPPER_TOKEN=...
  uv run scripts/debug/tip_heights.py --out DIR              # the run: top frames and poses in DIR (~4 min)
  uv run scripts/debug/tip_heights.py --out DIR --analyze    # offline: heights from DIR's frames, and DIR/sheet.jpg

Over a free spot (FREE_MM from every object's outline), the gripper comes down from the top height to each z of Z,
closed (0.1) and then open (0.825), and the top view is saved after each. Offline, per frame: the tips' lowest yellow
row above the glass line (where the top view puts the tips' x, y on the glass; their reflection is below it). The
closed tips at z 0, 0.5 and 1.0 (Kei's ruler, 2026-11-25: 0.6, 13.5 and 27 mm) turn rows into mm; the open tips'
heights follow. sheet.jpg shows every detection: check it before taking the numbers (Kei, 2026-11-25).
Why (2026-12-02): the notch push at z 0.27 and 0.33 passed over a cube the closed-tip table puts below them."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "third_party/cloudgripper-api"), str(ROOT)]
Z = (0.0, 0.1, 0.21, 0.27, 0.33, 0.5, 1.0)
GRIPS = (0.1, 0.825)
RULER = {0.0: 0.6, 0.5: 13.5, 1.0: 27.0}  # closed tips, mm (collision_filter CELL20 Z_TO_TIP_MM)

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("--out", required=True)
p.add_argument("--robot", default="robot20")
p.add_argument("--analyze", action="store_true", help="no robot: heights from the frames in --out")
a = p.parse_args()
out = Path(a.out)


def run():
    from cloudgripper_wm import collision_filter as cf
    from cloudgripper_wm.envs.cloudgripper_env import CloudGripperEnv
    from cloudgripper_wm.envs.constants import PLAY_MAX_DELTA
    from cloudgripper_wm.envs.filtered_wrapper import FilteredCloudGripperWrapper
    from cloudgripper_wm.envs.robot_pool import RobotPool
    from cloudgripper_wm.primitives import Primitives
    out.mkdir(parents=True, exist_ok=True)
    RobotPool.configure([a.robot])
    env = FilteredCloudGripperWrapper(CloudGripperEnv(max_delta=PLAY_MAX_DELTA, dwell_time=0.5, reset_dwell_time=2.0), log_path=str(out / "blocked.jsonl"))
    try:
        env.reset()
        prim, u, tr = Primitives(env), env.unwrapped, env._tracker
        spot = prim._free_spot("tips")  # not an object: every object counts
        if spot is None:
            sys.exit("no free spot on the glass")
        # the tips side by side in the top view (apart along its rows), so neither hides the other
        ex, ey = (tr.top_px(np.add(spot, v)) - tr.top_px(spot) for v in ((0.05, 0), (0, 0.05)))
        rot = 0.0 if abs(ex[0]) >= abs(ey[0]) else 0.5
        poses = []
        for grip in GRIPS:
            if not prim.goto("tips: over the spot", z=1.0, rot=rot, grip=grip, **prim._cmd(spot, rot)):
                sys.exit("blocked going over the spot")
            for z in Z:
                if not (prim.goto("tips: up", z=1.0) and prim.goto(f"tips: down to {z}", z=z)):
                    sys.exit(f"blocked going down to {z} (grip {grip})")
                name = f"g{grip:.3f}_z{z:.2f}.png"
                cv2.imwrite(str(out / name), u._last_top_img)
                pose = u._target_pos.tolist()
                glass = [tr.top_px(f.mean(0)).tolist() for f in cf.finger_polys(pose)]  # each tip's x, y on the glass
                poses.append(dict(file=name, grip=grip, z=z, pose=pose, glass_px=glass))
                print(f"grip {grip} z {z}: saved {name}", flush=True)
        prim.goto("tips: up", z=1.0)
        (out / "poses.json").write_text(json.dumps(poses, indent=1))
    finally:
        env.close()


def analyze():
    poses = json.loads((out / "poses.json").read_text())
    rows, tiles = [], []
    for q in poses:
        img = cv2.imread(str(out / q["file"]))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        yel = cv2.inRange(hsv, (8, 110, 110), (32, 255, 255)) > 0
        g = np.array(q["glass_px"])  # the two tips on the glass
        gx0, gx1, gy = int(g[:, 0].min()) - 25, int(g[:, 0].max()) + 25, int(g[:, 1].mean())
        win = yel[max(0, gy - 400):gy, max(0, gx0):gx1]  # above the glass line only: the reflection is below it
        r = np.nonzero(win.any(1))[0]
        q["row"] = gy - (max(0, gy - 400) + int(r.max())) if len(r) else None  # px from the glass line up to the tips
        crop = img[max(0, gy - 400):gy + 60, max(0, gx0):gx1].copy()
        cv2.line(crop, (0, crop.shape[0] - 60), (crop.shape[1], crop.shape[0] - 60), (255, 0, 0), 1)  # glass line
        if q["row"] is not None:
            y = crop.shape[0] - 60 - q["row"]
            cv2.line(crop, (0, y), (crop.shape[1], y), (0, 0, 255), 1)  # tips' lowest yellow row
        cv2.putText(crop, f"g{q['grip']} z{q['z']}", (3, 15), 0, 0.45, (0, 0, 255), 1)
        tiles.append(cv2.resize(crop, (160, 230)))
        rows.append(q)
    closed = [(q["row"], RULER[q["z"]]) for q in rows if q["grip"] < 0.5 and q["z"] in RULER and q["row"] is not None]
    if len(closed) < 2:
        sys.exit("fewer than two closed reference heights found")
    b, c = np.polyfit(*zip(*closed), 1)  # mm = b * px + c
    print(f"scale {b:.3f} mm/px (closed references: {closed})")
    for q in rows:
        mm = None if q["row"] is None else b * q["row"] + c
        print(f"grip {q['grip']:.3f} z {q['z']:.2f}: {q['row']} px above the glass line -> {mm if mm is None else round(mm, 1)} mm")
    n = len(Z)
    cv2.imwrite(str(out / "sheet.jpg"), np.vstack([np.hstack(tiles[i:i + n]) for i in range(0, len(tiles), n)]))
    print(f"detections: {out / 'sheet.jpg'}")


analyze() if a.analyze else run()
