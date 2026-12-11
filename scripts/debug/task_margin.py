"""Seen-task numbers that fit from any start arrange may leave (Kei, 2026-12-08). arrange counts an object placed within
ARRANGE_TOL_MM (the slot and the pan within ARRANGE_TURN_DEG, the rope within ARRANGE_ROPE_MM, `rope_off_mm`), so a task's
fixed push or drag must fit from starts that far off the layout, not just from the layout itself (the mock, 2026-12-08:
push_slot's 20 mm push and rope_end_to_spot's drag fitted the layout and were refused after the arrange back).

Draws N starts: each rigid object shifted up to SHIFT_MM and the slot and pan turned up to TURN_DEG, the rope shifted up
to ROPE_SHIFT_MM and turned up to ROPE_TURN_DEG; draws where two rigid objects overlap are redrawn. Then scores each
candidate by the share of starts from which the filter would let it start (push_slot: every direction in 22.5 deg steps
at 15, 20, 25 mm; rope_end_to_spot: each rope end dragged 15, 20 or 25 mm in 12 directions). blue_next_to_rope has no
numbers (its spot is chosen at the start): its share is the starts where the cube can be grasped and a spot exists. Prints the best few and the task file's current numbers. No robot, no GPU.

    PYTHONPATH=third_party/cloudgripper-api:. python scripts/debug/task_margin.py cloudgripper_wm/task_layouts/robot20/tasks.json

ponytail: only whether the primitive's first checks pass (grasp spot, push plan, the rope's frame rule, the filter lowering the cube at the spot),
not that the whole primitive runs."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm import primitives as P
from cloudgripper_wm.envs.cloudgripper_env import CloudGripperEnv
from cloudgripper_wm.envs.constants import PLAY_MAX_DELTA
from cloudgripper_wm.envs.filtered_wrapper import FilteredCloudGripperWrapper
from cloudgripper_wm.envs.robot_pool import RobotPool
from cloudgripper_wm.seen_tasks import _rope_end

SHIFT_MM, TURN_DEG, ROPE_SHIFT_MM, ROPE_TURN_DEG = 12.0, 10.0, 8.0, 5.0
RIGID = ("pan", "slot", "cube_blue", "cube_white")


def _moved(s, v, deg):
    s = copy.copy(s)
    fp = np.asarray(s.footprint_xy, float)
    o, t = fp.mean(0), np.radians(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    s.footprint_xy = (fp - o) @ R.T + o + v
    s.xy = np.asarray(s.xy, float) - o @ np.eye(2) + o + v if deg == 0 else (np.asarray(s.xy, float) - o) @ R.T + o + v
    return s


def draws(layout: dict, n: int, rng) -> list[dict]:
    out = []
    while len(out) < n:
        S = dict(layout)
        for k, s in layout.items():
            if s.status != "on_glass" or getattr(s, "footprint_xy", None) is None:
                continue
            rigid = k != "rope"
            r = (SHIFT_MM if rigid else ROPE_SHIFT_MM) * np.sqrt(rng.uniform()) * cf.MM
            a = rng.uniform(0, 2 * np.pi)
            turn = TURN_DEG if k in ("slot", "pan") else (ROPE_TURN_DEG if k == "rope" else 0.0)
            S[k] = _moved(s, r * np.array([np.cos(a), np.sin(a)]), rng.uniform(-turn, turn))
        rig = [np.asarray(S[k].footprint_xy) for k in RIGID if k in S and S[k].status == "on_glass"]
        if all(P._gap_mm(a, b) > 1.0 for i, a in enumerate(rig) for b in rig[i + 1:]):
            out.append(S)
    return out


def fits(p, name: str, a: dict) -> bool:
    S = p.env.states
    if name == "push_slot":
        plan = p._push_plan("slot", np.asarray(a["direction"], float), float(a["mm"]), say=False)
        return plan is not None and not p._push_why("slot", plan)
    if name == "rope_end_to_spot":
        spot = np.asarray(a["spot"], float)
        k, e = _rope_end(S["rope"].footprint_xy, spot)
        sp = p._rope_spot(k)
        return not isinstance(sp, list) and p._rope_off_frame(sp[0], spot - e)
    if name == "blue_next_to_rope":
        from cloudgripper_wm.seen_tasks import rope_side_spot
        return any(p._lower(*sp).allowed for sp in p._grasp_spots("cube_blue", S["cube_blue"], lift=True)) and rope_side_spot(p) is not None
    raise KeyError(name)


def _inside(spot, mm: float = 10.0) -> bool:
    x0, y0, x1, y1 = cf.GLASS
    m = mm * cf.MM
    return x0 + m <= spot[0] <= x1 - m and y0 + m <= spot[1] <= y1 - m


def candidates(name: str, layout: dict) -> list[dict]:
    if name == "push_slot":
        return [dict(direction=[float(np.cos(t)), float(np.sin(t))], mm=mm) for t in np.radians(np.arange(0, 360, 22.5)) for mm in (15, 20, 25)]
    if name == "rope_end_to_spot":
        from cloudgripper_wm.primitives import _rope_path
        ends = [_rope_path(layout["rope"].footprint_xy, k)[0][1] for k in (0, 1)]
        spots = [e + r * cf.MM * np.array([np.cos(t), np.sin(t)]) for e in ends for r in (15, 20, 25) for t in np.radians(np.arange(0, 360, 30))]
        return [dict(spot=[float(v) for v in q]) for q in spots if _inside(q)]
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", help="task file (JSON)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--only", nargs="*", default=["push_slot", "rope_end_to_spot", "blue_next_to_rope"])
    args = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from reset_replay import load_scene
    spec = json.loads(Path(args.tasks).read_text())
    layout = load_scene(Path(args.tasks).parent / spec["layout"])
    starts = draws(layout, args.n, np.random.default_rng(0))
    tracker = SimpleNamespace(start=lambda b, t: layout, step=lambda b, t: layout, refresh=lambda b, t: layout)
    RobotPool.configure(["robot20"])
    env = FilteredCloudGripperWrapper(CloudGripperEnv(use_mock=True, dwell_time=0, reset_dwell_time=0, max_delta=PLAY_MAX_DELTA), tracker=tracker)
    try:
        env.reset()
        p = P.Primitives(env)
        for name in args.only:
            def share(a):
                ok = 0
                for S in starts:
                    env.states = S
                    ok += fits(p, name, a)
                env.states = layout
                return ok / len(starts), fits(p, name, a)
            now = share(spec.get(name, {}))
            ranked = sorted(((share(a), a) for a in candidates(name, layout)), key=lambda r: -r[0][0])
            print(f"{name}: current {spec.get(name)} fits {now[0] * 100:.0f}% of starts (layout itself: {now[1]})" if now else name)
            for (sh, at_layout), a in ranked[:5]:
                print(f"   {sh * 100:3.0f}%  layout {at_layout}  {json.dumps(a)}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
