"""Fit the tip model (collision_filter TOOL_OFFSET, TOOL_OFFSET_TURNING, ROT_LAG_DEG) from recorded play episodes.
No robot. For every step with the tips low (z <= 0.25), both tip boxes are moved (angle error, shift along and across
the gripper axis) until they lie on the yellow tips in the base view; then the tips' midpoint is fitted as
commanded + TOOL_OFFSET + R(real angle) TOOL_OFFSET_TURNING + parallax (tips above the glass seen from the camera below).

  python scripts/debug/fit_tips.py ../../outputs/cloudgripper/robot20/play_2 [--lag 0.5,0:0.56,-9]

Prints the angle error by rotation (choose ROT_LAG_DEG from it, pass it as --lag) and the fitted offsets.
play_2 (2026-12-02): no lag up to rot 0.5, -5 to -9 deg (bin medians) from 0.55; offsets (-0.0062, -0.0100) and
(0.0110, 0.0207), midpoint error 1.1 mm median, 3.1 mm p90 (was 5 mm median with the 2026-11-25 values)."""
import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cloudgripper_wm import collision_filter as cf  # noqa: E402
from cloudgripper_wm.utils.coordinate_converter import CoordinateConverter  # noqa: E402

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("session", help="a play session folder (episodes/ep_*/diag.jsonl and frames/)")
p.add_argument("--robot", default="robot20")
p.add_argument("--lag", default="0.5,0:0.56,-9", help="ROT_LAG_DEG to fit the offsets with: rot,deg:rot,deg")
a = p.parse_args()
cf.use_cell(a.robot)
MM = cf.MM
conv = CoordinateConverter(str(ROOT / f"cloudgripper_wm/camera_params/cam-to-robot-points/camera-to-robot-cr{a.robot[5:]}.yaml"))
g = np.array([(x, y) for x in np.linspace(0, 0.9, 19) for y in np.linspace(0, 0.9, 19)])
H, _ = cv2.findHomography(np.float32(g), np.float32([conv.x_y_to_px_py(*q) for q in g]))  # robot x, y -> base px
to_px = lambda pts: cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(pts.shape)
u, v = np.meshgrid(np.linspace(-0.4, 0.4, 5), np.linspace(-0.4, 0.4, 9))  # points inside a tip box
U, V = u.ravel(), v.ravel()
dths, shifts = np.deg2rad(np.arange(-30, 31, 2)), np.arange(-8, 8.5, 1.0) * MM

rows = []  # rot, grip, x, y, z, share, measured midpoint x, y, angle error (deg)
for f in sorted(glob.glob(f"{a.session}/episodes/ep_*/diag.jsonl")):
    ep = Path(f).parent
    for line in open(f):
        d = json.loads(line)
        q = d["commanded"]
        frame = ep / f"frames/{d['step'] + 1:04d}_base_rect.jpg"  # the view after the step
        if q[2] > 0.25 or not frame.exists():
            continue
        yel = (cv2.inRange(cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2HSV), (8, 110, 110), (32, 255, 255)) > 0).astype(float)
        c0, sep = np.mean(cf.finger_polys(q), axis=(0, 1)), cf.sep_mm(q[4]) * MM
        best = (-1.0, None, 0.0)
        for dth in dths:  # ponytail: brute force, ~1 s a step; a coarse-to-fine search if sessions grow
            th = cf.turned(q[3]) + dth
            ax = np.array([np.cos(th), np.sin(th)])
            ac = np.array([-ax[1], ax[0]])
            for sa in shifts:
                for sc in shifts:
                    c = c0 + sa * ax + sc * ac
                    pts = np.concatenate([c + s * sep / 2 * ax + U[:, None] * cf.FINGER_MM[0] * MM * ax + V[:, None] * cf.FINGER_MM[1] * MM * ac for s in (-1, 1)])
                    px = np.round(to_px(pts)).astype(int)
                    if not ((px[:, 0] >= 0) & (px[:, 0] < yel.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < yel.shape[0])).all():
                        continue
                    share = yel[px[:, 1], px[:, 0]].mean()
                    if share > best[0]:
                        best = (share, c, np.rad2deg(cf.turned(q[3]) + dth - q[3] * np.pi))
        if best[1] is not None:
            rows.append((q[3], q[4], *q[:3], best[0], *best[1], best[2]))
r = np.array(rows)
r = r[r[:, 5] > 0.85]  # both boxes on yellow: a clean view of the tips
rot, grip, x, y, z, _, mx, my, dth = r.T
print(f"{len(r)} steps with both tips in view")
print("real minus commanded angle (deg) by rotation command:")
for lo in np.arange(0, 1, 0.1):
    m = (rot >= lo) & (rot < lo + 0.1)
    if m.any():
        print(f"  {lo:.1f}-{lo + 0.1:.1f}: n {m.sum():3d}  median {np.median(dth[m]):+5.1f}  IQR {np.percentile(dth[m], 25):+.0f}..{np.percentile(dth[m], 75):+.0f}")

lag = tuple(tuple(map(float, s.split(","))) for s in a.lag.split(":"))
th = rot * np.pi + np.deg2rad(np.interp(rot, *zip(*lag)))
h = np.array([cf.tip_mm(t) for t in z]) + np.where(grip > 0.5, 2.5, 0)  # open tips sit 2 to 3 mm higher
centre = np.array(conv.px_py_to_x_y(320, 240), float)  # image centre: parallax points away from it
A = np.zeros((2 * len(r), 5))
A[0::2, 0] = A[1::2, 1] = 1
A[0::2, 2], A[0::2, 3], A[1::2, 2], A[1::2, 3] = np.cos(th), -np.sin(th), np.sin(th), np.cos(th)
A[:, 4] = (h[:, None] * (centre - np.c_[x, y])).ravel()
b = (np.c_[mx, my] - np.c_[x, y]).ravel()
sol, *_ = np.linalg.lstsq(A, b, rcond=None)
err = np.linalg.norm((A @ sol - b).reshape(-1, 2), axis=1) / MM
print(f"with ROT_LAG_DEG={lag}:")
print(f"  TOOL_OFFSET=({sol[0]:.4f}, {sol[1]:.4f}), TOOL_OFFSET_TURNING=({sol[2]:.4f}, {sol[3]:.4f}), parallax {sol[4]:.4f} per mm of height")
print(f"  midpoint error {np.median(err):.1f} mm median, {np.percentile(err, 90):.1f} mm p90")
