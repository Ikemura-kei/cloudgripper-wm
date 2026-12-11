"""Video of an offline arrange (2026-12-10, Kei: planned and executed trials of the search arrange). The mock robot
runs the arrange toward a layout; before each move the search's plan is shown (left: the scene now; right: the best
three move sequences it simulated, one row each, after each move, with the score; the chosen first move in red), then
the move as the mock executes it, one frame per step (gripper tips drawn). --fps (20) and --plan-s (1 s) set the pace. Dashed outlines: the layout's places.

    PYTHONPATH=third_party/cloudgripper-api:. python scripts/debug/arrange_video.py OUT.mp4 LAYOUT (--scene NPZ | --task NAME)

LAYOUT: a folder under cloudgripper_wm/task_layouts, or a target scene file (.npz). --scene: arrange from a saved scene; --task: from the layout's start, run the seen task, then arrange back (the
demos' arrange). Runs the search's worker pool (ARRANGE_WORKERS, ~1 GB each). No robot or GPU."""
import argparse
import contextlib
import copy
import subprocess
import textwrap
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from types import SimpleNamespace

from cloudgripper_wm import arrange_search
from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm import seen_tasks
from cloudgripper_wm.mock_scene import load_scene, sim
from cloudgripper_wm.perception.scene_tracker import load_states

COL = dict(pan="tab:green", slot="tab:red", cube_blue="tab:blue", cube_white="goldenrod", rope="tab:purple")
FPS, PLAN_S = 20, 1.0  # frames a second; seconds each plan is shown (Kei 2026-12-10: faster; were 10 and 4)


def draw(ax, S, T, pose=None, title="", small=False):
    x0, y0, x1, y1 = cf.GLASS
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc="0.95", ec="navy", lw=1 if small else 3))
    for n, t in T.items():
        if t.get("footprint_xy") is not None:
            fp = np.asarray(t["footprint_xy"]); ax.fill(fp[:, 0], fp[:, 1], fill=False, ec=COL.get(n, "k"), ls="--", lw=1)
    for n in sorted(S, key=lambda n: n != "rope"):  # the rope under the rest
        s = S[n]
        if getattr(s, "footprint_xy", None) is None:
            continue
        fp = np.asarray(s.footprint_xy)
        ax.fill(fp[:, 0], fp[:, 1], fc=COL.get(n, "k"), alpha=0.5, ec=COL.get(n, "k"), lw=1.5, hatch=None if s.status == "on_glass" else "xx")
    if pose is not None:
        for f in cf.finger_polys(pose):
            ax.fill(f[:, 0], f[:, 1], fc="k" if pose[2] < 0.5 else "none", ec="k", lw=1)
    ax.set_aspect("equal"); ax.set_xlim(x0 - 0.03, x1 + 0.03); ax.set_ylim(y0 - 0.03, y1 + 0.03)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=7 if small else 11, wrap=True)


def short(label):
    return label.removeprefix("arrange: ")[:60]


def plan_rows(dec):
    """The best three sequences at the deepest level, each as [(label, states, score)] per move."""
    beams = dec["beams"]
    if not beams:
        return []
    at = {path: (S, f) for level in beams for path, S, f in level}
    return [[(path[i], *at.get(path[:i + 1], (None, np.nan))) for i in range(len(path))] for path, _, _ in beams[-1][:3]]


def frame(fig, writer):
    fig.canvas.draw()
    writer.stdin.write(np.asarray(fig.canvas.buffer_rgba())[..., :3].tobytes())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out"); a.add_argument("layout")
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--scene"); g.add_argument("--task")
    a.add_argument("--fps", type=int, default=FPS); a.add_argument("--plan-s", type=float, default=PLAN_S)
    args = a.parse_args()
    cf.use_cell("robot20")  # the frames are drawn after `sim` restores the module's numbers: without this, cell 23's
    # glass and tips (2026-12-10: every video until then drew the frame ~6 cm off; the scenes were right)
    lay = Path(args.layout)
    start = lay if lay.is_file() else lay / "start_layout.npz"  # a layout folder, or a target scene file (--scene only)
    T = load_states(start)
    scene = load_scene(args.scene or start)
    for o in scene.values():
        o.mask_top = o.top_ref_mask = None
    arrange_search.TRACE = trace = []
    events = []  # (decision index or -1 for the task, label, states, pose)
    t0 = time.time()
    u = {}  # the mock robot, for the pose; on_step goes through `sim`: `follow` wraps it (set after, it would not move the mock)
    rec = lambda label, blocked: blocked or events.append((len(trace) - 1, label, copy.deepcopy(dict(scene)), u["env"].unwrapped._target_pos.copy()))
    with sim(scene, on_step=rec) as (p, env):
        u["env"] = env
        events.append((-1, "start", copy.deepcopy(dict(env.states)), env.unwrapped._target_pos.copy()))
        if args.task:
            task = seen_tasks.load(lay / "tasks.json", args.task)
            start = copy.deepcopy(dict(env.states))
            ok = task["run"](p, start)
            env.look_again()
            print(f"task {args.task}: ran {ok}, goal reached {task['reached'](start, env.states)}", flush=True)
        n_task = len(events)
        left = p.arrange(T)
        end = copy.deepcopy(dict(env.states))
    print(f"arrange left {left}, {len(trace)} searches, {time.time() - t0:.0f} s", flush=True)

    fig = plt.figure(figsize=(16, 9), dpi=80)
    w, h = fig.canvas.get_width_height()
    writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(args.fps),
                               "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "23", args.out], stdin=subprocess.PIPE)
    Tn = T
    head = f"{'/'.join(Path(args.scene).parts[-4:]) if args.scene else 'task ' + args.task} -> {lay.name}"
    S0 = events[0][2]
    target = {n: SimpleNamespace(**{**t, "footprint_xy": t.get("footprint_xy")}) for n, t in T.items()}
    done = []  # labels of the moves done so far

    def page(S, pose, title, rows, chosen, plan_note=""):
        fig.clf()
        fig.suptitle(head, fontsize=13)
        draw(fig.add_axes([0.01, 0.03, 0.45, 0.86]), S, Tn, pose, title)
        draw(fig.add_axes([0.50, 0.60, 0.14, 0.28]), S0, Tn, None, "start", small=True)
        draw(fig.add_axes([0.66, 0.60, 0.14, 0.28]), target, {}, None, "target", small=True)
        lines = [f"{i + 1}. {short(l)[:30]}" for i, l in enumerate(done)][-16:]
        fig.text(0.81, 0.88, f"moves done: {len(done)}\n" + "\n".join(lines), fontsize=7.5, va="top", family="monospace")
        fig.text(0.50, 0.53, plan_note or ("plan (best 2 sequences in the mock; score after each move, 0 = arranged)" if rows else ""), fontsize=10)
        for r, row in enumerate(rows[:2]):
            for c, (label, St, f) in enumerate(row[:5]):
                ax = fig.add_axes([0.50 + c * 0.098, 0.25 - r * 0.25, 0.09, 0.19])
                if St is not None:
                    draw(ax, St, Tn, None, "\n".join(textwrap.wrap(f"{c + 1}. {short(label)}", 24)[:2]) + f"\nscore {f:.2f}", small=True)
                if c == 0 and label == chosen:
                    for sp in ax.spines.values():
                        sp.set_edgecolor("red"); sp.set_linewidth(3)
        frame(fig, writer)

    def hold(seconds):  # the last frame again, not drawn again
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].tobytes()
        for _ in range(round(args.fps * seconds) - 1):
            writer.stdin.write(buf)

    for i, (k, label, S, pose) in enumerate(events[:n_task]):
        page(S, pose, f"task step: {label}", [], None)
    rows, chosen = [], None
    for k, dec in enumerate(trace):
        if dec["beams"]:
            rows, chosen = plan_rows(dec), dec["chosen"]
        steps = [(label, S, pose) for kk, label, S, pose in events[n_task:] if kk == k]
        if not steps:  # a search that found nothing at this depth: the deeper one follows
            continue
        note = "" if dec["beams"] else f"following the plan: {short(dec['chosen'])}"
        page(dec["start"], None, f"move {len(done) + 1}: " + ("searched; chosen first move (red):\n" if dec["beams"] else "as planned:\n") + short(dec["chosen"] or ""), rows, chosen, note)
        hold(args.plan_s if dec["beams"] else args.plan_s / 2)
        done.append(dec["chosen"] or "")
        for label, S, pose in steps:
            page(S, pose, f"move {len(done)} (mock): {short(label)}", rows, chosen, note)
    verdict = "arranged" if not left else "NOT arranged: " + "; ".join(left)[:120]
    page(end, None, f"{verdict} in {len(done)} moves", [], None)
    hold(3)
    writer.stdin.close(); writer.wait()
    print(f"wrote {args.out}: {verdict}", flush=True)


if __name__ == "__main__":
    main()
