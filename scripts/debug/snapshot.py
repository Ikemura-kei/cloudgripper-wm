# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["numpy", "opencv-python", "pyyaml", "scikit-learn", "requests", "websocket-client", "gymnasium"]
# ///
"""Both cameras of a cell as they are now, and the reported state. DOES NOT MOVE THE ROBOT (one getAllStates request).

  export CLOUDGRIPPER_TOKEN=...
  uv run scripts/debug/snapshot.py --out DIR [--robot robot20] [--layout robot20_bank_a]

Writes DIR/top.jpg, base.jpg (fisheye, as taken) and base_rect.jpg (rectified, as the tracker sees it); prints the
reported state. For looking at the cell from afar (2026-12-01: is the blue cube still in the slot?).
--layout NAME: also DIR/base_layout.jpg, the rectified view 2x with the outlines of task_layouts/NAME/start_layout.npz
drawn where each object belongs, for putting a scene back by hand (Kei, 2026-12-16: by eye alone it is not accurate
enough): place, run again, compare."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "third_party/cloudgripper-api"), str(ROOT)]
import json  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from client.cloudgripper_client import GripperRobot  # noqa: E402
from cloudgripper_wm.envs.safe_cloudgripper_wrapper import _calibration_paths  # noqa: E402
from cloudgripper_wm.utils.cloudgripper_image_processor import CloudGripperImageProcessor  # noqa: E402
from cloudgripper_wm.utils.coordinate_converter import CoordinateConverter  # noqa: E402

COLOURS = dict(cube_blue=(255, 150, 50), cube_white=(0, 255, 255), slot=(0, 0, 255), pan=(0, 255, 0), rope=(255, 0, 255))  # as the tracker's

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("--robot", default="robot20")
p.add_argument("--out", required=True)
p.add_argument("--layout", help="a folder of cloudgripper_wm/task_layouts: draw its start layout's outlines (base_layout.jpg)")
a = p.parse_args()

state, _, base, _, top, _ = GripperRobot(a.robot, os.environ["CLOUDGRIPPER_TOKEN"]).get_all_states()
if base is None or top is None:
    sys.exit("no pictures: the request failed")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out / "top.jpg"), top, [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite(str(out / "base.jpg"), base, [cv2.IMWRITE_JPEG_QUALITY, 95])
rect = CloudGripperImageProcessor(*_calibration_paths(a.robot)).undistort_fish_eye(base)
cv2.imwrite(str(out / "base_rect.jpg"), rect, [cv2.IMWRITE_JPEG_QUALITY, 95])
print(f"state: {state}\nwrote {out}/top.jpg, base.jpg, base_rect.jpg")
if a.layout:
    conv, k = CoordinateConverter(_calibration_paths(a.robot)[0]), 2
    big = cv2.resize(rect, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    meta = json.loads(str(np.load(ROOT / "cloudgripper_wm/task_layouts" / a.layout / "start_layout.npz")["meta"]))
    for n, d in meta.items():
        if d.get("footprint_xy") is None:
            continue
        px = np.int32([np.array(conv.x_y_to_px_py(x, y)) * k for x, y in d["footprint_xy"]])
        cv2.polylines(big, [px], True, (0, 0, 0), 4)
        cv2.polylines(big, [px], True, COLOURS.get(n, (255, 255, 255)), 2)
        cv2.putText(big, n, tuple(int(v) for v in px.min(0) - (0, 6)), 0, 0.5, COLOURS.get(n, (255, 255, 255)), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "base_layout.jpg"), big, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"wrote {out}/base_layout.jpg: where each object of {a.layout} belongs")
