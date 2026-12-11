"""2D video of a supervised robot run (Kei, 2026-12-10: see the target layout and the current one): per step, the
camera views as recorded (DIR/check.mp4, the tracker's masks drawn), the scene as the tracker saw it after the step
(DIR/states/NNNN.npz; filled outlines, the gripper tips from DIR/poses.npy, the target's places dashed) and the target
layout. Writes DIR/arrange_2d.mp4. Offline, after `primitives_check.py --out DIR arrange[:LAYOUT]`.

    PYTHONPATH=third_party/cloudgripper-api:. python scripts/debug/arrange_robot_video.py DIR [LAYOUT] [--fps 8]

LAYOUT: a folder under cloudgripper_wm/task_layouts (default robot20_roomy).

`Live` is the same 2D view during the run (primitives_check.py arrange): a window updated every step, also written to
DIR/arrange_live.png."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from arrange_video import draw, short  # noqa: E402
from cloudgripper_wm import collision_filter as cf  # noqa: E402
from cloudgripper_wm.mock_scene import load_scene  # noqa: E402
from cloudgripper_wm.perception.scene_tracker import load_states  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class Live:
    """The arrange as it runs (Kei, 2026-12-10: is the planner doing a reasonable job?): the scene now (tips, places
    dashed), the scene the search predicts after the current move, the target, and the plan's moves. ~0.1 s a step."""

    def __init__(self, prim, T: dict, png: Path, window: bool = True) -> None:
        self.prim, self.T, self.png, self.window = prim, T, Path(png), window
        self.target = {n: SimpleNamespace(**t) for n, t in T.items()}
        self.fig = plt.figure(figsize=(15, 6), dpi=70)

    def show(self, label: str) -> None:
        from cloudgripper_wm import arrange_search as A
        S, plan, fig = self.prim.env.states, getattr(self.prim, "_arrange_plan", None) or [], self.fig
        fig.clf()
        fig.suptitle(f"{label}   |   score now {A.score(S, self.T):.2f} (0 = arranged)", fontsize=13)
        draw(fig.add_axes([0.01, 0.14, 0.32, 0.76]), S, self.T, self.prim.env.unwrapped._target_pos, "now (tracker), target places dashed")
        ax = fig.add_axes([0.34, 0.14, 0.32, 0.76])
        if plan:
            draw(ax, plan[0][1], self.T, None, f"after {short(plan[0][0])[:45]}, as predicted (score {A.score(plan[0][1], self.T):.2f})")
        else:
            ax.set_axis_off()
        draw(fig.add_axes([0.67, 0.14, 0.32, 0.76]), self.target, {}, None, "target")
        fig.text(0.01, 0.02, "plan: " + ("  ->  ".join(short(l)[:50] for l, _ in plan) or "(searching / none)"), fontsize=10, wrap=True)
        fig.canvas.draw()
        img = np.ascontiguousarray(np.asarray(fig.canvas.buffer_rgba())[..., 2::-1])  # BGR
        cv2.imwrite(str(self.png), img)
        if self.window:
            cv2.imshow("arrange 2D", img)
            cv2.waitKey(1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("dir"); a.add_argument("layout", nargs="?", default="robot20_roomy")
    a.add_argument("--fps", type=int, default=8)
    args = a.parse_args()
    d = Path(args.dir)
    cf.use_cell("robot20")
    lay = ROOT / "cloudgripper_wm/task_layouts" / args.layout / "start_layout.npz"
    T = load_states(lay)
    target = {n: SimpleNamespace(**t) for n, t in T.items()}
    files = sorted((d / "states").glob("*.npz"))
    poses = np.load(d / "poses.npy") if (d / "poses.npy").exists() else [None] * len(files)
    labels = json.loads((d / "labels.json").read_text()) if (d / "labels.json").exists() else [""] * len(files)
    cam = cv2.VideoCapture(str(d / "check.mp4"))
    fig = plt.figure(figsize=(16, 9), dpi=80)
    w, h = fig.canvas.get_width_height()
    out = d / "arrange_2d.mp4"
    writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(args.fps),
                               "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "23", str(out)], stdin=subprocess.PIPE)
    for i, f in enumerate(files):
        ok, img = cam.read()
        S = load_scene(f)
        fig.clf()
        fig.suptitle(f"{d.name}: step {i + 1} of {len(files)}   {labels[i] if i < len(labels) else ''}", fontsize=13)
        ax = fig.add_axes([0.01, 0.52, 0.98, 0.42])
        if ok:
            ax.imshow(img[..., ::-1])
        ax.set_axis_off()
        draw(fig.add_axes([0.08, 0.02, 0.4, 0.46]), S, T, poses[i] if i < len(poses) else None, "now (tracker), target places dashed")
        draw(fig.add_axes([0.54, 0.02, 0.4, 0.46]), target, {}, None, f"target: {args.layout}")
        fig.canvas.draw()
        writer.stdin.write(np.asarray(fig.canvas.buffer_rgba())[..., :3].tobytes())
    writer.stdin.close(); writer.wait()
    print(f"wrote {out} ({len(files)} steps)")


if __name__ == "__main__":
    main()
