"""Offline reset check (Kei, 2026-11-30: the reset must work by itself for most scenes): runs
`Primitives.reset_objects` on saved scenes on the mock robot, no robot or GPU. A scene is the tracker's states as
`scene_tracker.save_states` writes them: the collection keeps every scene its scene check found unfit
(`reset_scenes/` in the output folder), primitives_check.py keeps `scene_NN_*.npz`; the ones a reset failed on go to
`tests/data/reset_scenes/`, which the tests run.

    PYTHONPATH=third_party/cloudgripper-api:. python scripts/debug/reset_replay.py tests/data/reset_scenes/*.npz

The mock scene follows the primitives roughly (`follow`): a push, slide or carry moves that object's outline and
pushes what it meets along; a rope drag moves the rope near the grasp most and knocks what it then lies on. That is the reset's own prediction, so a scene solved here can still fail on
the robot, but one not solved here fails there too. Prints each scene's problems before and after, the moves, and the
number solved.

ponytail: no friction or turning (a pushed object only translates), the rope keeps no length; a guess of the robot."""
from __future__ import annotations

import argparse
from types import SimpleNamespace

import cv2
import numpy as np

from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm.envs.cloudgripper_env import CloudGripperEnv
from cloudgripper_wm.envs.constants import PLAY_MAX_DELTA
from cloudgripper_wm.envs.filtered_wrapper import FilteredCloudGripperWrapper
from cloudgripper_wm.envs.robot_pool import RobotPool
from cloudgripper_wm.primitives import CUBE_MM, Primitives, _gap_mm, _pan_handle

from cloudgripper_wm.mock_scene import _on, follow, load_scene  # noqa: F401 (moved there 2026-12-09)


def replay(path, say: bool = True, target=None):
    """(problems before, problems after, moves done) of a reset on the saved scene at `path`; with `target` (a saved
    scene's path) `Primitives.arrange` toward its layout instead (before: the objects away from their places)."""
    scene = path if isinstance(path, dict) else load_scene(path)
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
        if target is not None:
            from cloudgripper_wm.perception.scene_tracker import load_states
            goal = target if isinstance(target, dict) else load_states(target)
            before = [f"{n}: {s.status}" for n, s in scene.items() if goal.get(n, {}).get("status") == "on_glass" and (s.status != "on_glass"
                      or np.linalg.norm(np.subtract(goal[n]["xy"], s.xy)) / cf.MM > 15)]
            after = p.arrange(goal)
        else:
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
    ap.add_argument("--target", help="a saved scene: arrange toward its layout instead of resetting")
    args = ap.parse_args()
    res = [replay(s, target=args.target) for s in args.scenes]
    unfit = [r for r in res if r[0]]
    print(f"solved {sum(not r[1] for r in unfit)} of {len(unfit)} unfit scenes ({len(res) - len(unfit)} were fit already)")
