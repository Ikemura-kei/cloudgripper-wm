# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["numpy", "opencv-python", "pyyaml", "scikit-learn", "requests", "websocket-client", "gymnasium"]
# ///
"""Both cameras of a cell as they are now, and the reported state. DOES NOT MOVE THE ROBOT (one getAllStates request).

  export CLOUDGRIPPER_TOKEN=...
  uv run scripts/debug/snapshot.py --out DIR [--robot robot20]

Writes DIR/top.jpg, base.jpg (fisheye, as taken) and base_rect.jpg (rectified, as the tracker sees it); prints the
reported state. For looking at the cell from afar (2026-12-01: is the blue cube still in the slot?)."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "third_party/cloudgripper-api"), str(ROOT)]
import cv2  # noqa: E402

from client.cloudgripper_client import GripperRobot  # noqa: E402
from cloudgripper_wm.envs.safe_cloudgripper_wrapper import _calibration_paths  # noqa: E402
from cloudgripper_wm.utils.cloudgripper_image_processor import CloudGripperImageProcessor  # noqa: E402

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("--robot", default="robot20")
p.add_argument("--out", required=True)
a = p.parse_args()

state, _, base, _, top, _ = GripperRobot(a.robot, os.environ["CLOUDGRIPPER_TOKEN"]).get_all_states()
if base is None or top is None:
    sys.exit("no pictures: the request failed")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out / "top.jpg"), top, [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite(str(out / "base.jpg"), base, [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite(str(out / "base_rect.jpg"), CloudGripperImageProcessor(*_calibration_paths(a.robot)).undistort_fish_eye(base),
            [cv2.IMWRITE_JPEG_QUALITY, 95])
print(f"state: {state}\nwrote {out}/top.jpg, base.jpg, base_rect.jpg")
