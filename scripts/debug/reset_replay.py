"""Offline reset check (Kei, 2026-11-30: the reset must work by itself for most scenes): runs
`Primitives.reset_objects` on saved scenes on the mock robot, no robot or GPU. A scene is the tracker's states as
`scene_tracker.save_states` writes them: the collection keeps every scene its scene check found unfit
(`reset_scenes/` in the output folder), primitives_check.py keeps `scene_NN_*.npz`; the ones a reset failed on go to
`tests/data/reset_scenes/`, which the tests run.

    PYTHONPATH=third_party/cloudgripper-api:. python scripts/debug/reset_replay.py tests/data/reset_scenes/*.npz

The mock scene follows the primitives roughly (`follow`): a push, slide or carry moves that object's outline, a rope
drag moves the whole rope by the drag. That is the reset's own prediction, so a scene solved here can still fail on
the robot, but one not solved here fails there too. Prints each scene's problems before and after, the moves, and the
number solved.

ponytail: what a push takes along stays where it was, and the rope moves as one piece."""
from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np

from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm.envs.cloudgripper_env import CloudGripperEnv
from cloudgripper_wm.envs.constants import PLAY_MAX_DELTA
from cloudgripper_wm.envs.filtered_wrapper import FilteredCloudGripperWrapper
from cloudgripper_wm.envs.robot_pool import RobotPool
from cloudgripper_wm.primitives import CUBE_MM, Primitives


def load_scene(path) -> dict:
    """A saved scene as the objects the primitives read (footprint and centre as arrays)."""
    from cloudgripper_wm.perception.scene_tracker import load_states  # here: that module loads torch
    return {n: SimpleNamespace(**{k: (np.asarray(v) if k in ("footprint_xy", "xy") and v is not None else v) for k, v in d.items()})
            for n, d in load_states(path).items()}


def follow(p: Primitives, scene: dict) -> None:
    """Make the mock scene move with what `p` does: the pushed, slid or carried object's outline by the move, the rope
    by the gripper's travel between closing on it and letting go."""
    def move(n, v):
        s = scene[n]
        s.footprint_xy, s.xy = np.asarray(s.footprint_xy) + v, np.add(s.xy, v)

    push, slide, place, step = p.push, p.slide, p.place, p.on_step
    unit = lambda d: np.asarray(d, float) / np.linalg.norm(d)
    p.push = lambda n, d, mm, **kw: (ok := push(n, d, mm, **kw)) and (move(n, unit(d) * mm * cf.MM) or True) or ok
    p.slide = lambda n, d, mm: (ok := slide(n, d, mm)) and (move(n, unit(d) * mm * cf.MM) or True) or ok

    def place_(xy, tip_mm=None):
        held = [n for n in p.env.held if n in scene]
        ok = place(xy, tip_mm)
        if ok and held and scene[held[0]].xy is None:  # lifted out of the slot's notch: now on the glass at xy
            s = scene[held[0]]
            s.status, s.on, s.xy = "on_glass", None, np.asarray(xy, float)
            s.footprint_xy = s.xy + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * CUBE_MM / 2 * cf.MM
        elif ok and held:
            move(held[0], np.subtract(xy, scene[held[0]].xy))
        return ok
    p.place = place_

    clamp = {}
    def step_(label, blocked):
        if step:
            step(label, blocked)
        if blocked or not label.startswith(("rope drag", "rope press")):
            return
        if label in ("rope drag: close", "rope press: down"):
            clamp["at"] = p.u._target_pos[:2].copy()
        elif label.endswith(("let go", "rope press: up")) and "at" in clamp and "rope" in scene:
            move("rope", p.u._target_pos[:2] - clamp.pop("at"))
    p.on_step = step_


def replay(path, say: bool = True):
    """(problems before, problems after, moves done) of a reset on the saved scene at `path`."""
    scene = load_scene(path)
    tracker = SimpleNamespace(start=lambda b, t: scene, step=lambda b, t: scene, refresh=lambda b, t: scene)
    keep = {k: getattr(cf, k) for k in list(cf.CELL20) + ["_FRAME"]}
    RobotPool.configure(["robot20"])
    env = FilteredCloudGripperWrapper(CloudGripperEnv(use_mock=True, dwell_time=0, reset_dwell_time=0, max_delta=PLAY_MAX_DELTA), tracker=tracker)
    try:
        env.reset()
        log = []
        p = Primitives(env, on_step=lambda label, blocked: log.append((label, blocked)))
        follow(p, scene)
        before = p.scene_check()
        after = p.reset_objects() if before else before
        moves = list(dict.fromkeys(l.split(":")[0] for l, b in log if not b and not l.startswith("scene check")))
        if say:
            print(f"{path}: {before or 'fit'} -> {after or 'FIT'}; moves: {moves}", flush=True)
        return before, after, moves
    finally:
        env.close()
        for k, v in keep.items():
            setattr(cf, k, v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="+", help="saved scenes (.npz)")
    args = ap.parse_args()
    res = [replay(s) for s in args.scenes]
    unfit = [r for r in res if r[0]]
    print(f"solved {sum(not r[1] for r in unfit)} of {len(unfit)} unfit scenes ({len(res) - len(unfit)} were fit already)")
