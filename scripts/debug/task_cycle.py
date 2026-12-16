"""N demos of one seen task on the mock (2026-12-08): arrange, task, arrange back, ... as `collect --kind task` runs them,
the mock scene following each move (reset_replay.follow). Prints what each arrange left and whether each task reached
its goal, then every arrange move. No robot or GPU.

    LAYOUT=robot20_roomy PYTHONPATH=third_party/cloudgripper-api:. python scripts/debug/task_cycle.py TASK N [v]

TASK: one of seen_tasks.TASKS; LAYOUT: a folder under cloudgripper_wm/task_layouts (default robot20); v: the full log."""
import sys, json, tempfile, contextlib, io, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import reset_replay as rr
from cloudgripper_wm import seen_tasks, collision_filter as cf
from cloudgripper_wm.envs.cloudgripper_env import CloudGripperEnv
from cloudgripper_wm.envs.constants import PLAY_MAX_DELTA
from cloudgripper_wm.envs.filtered_wrapper import FilteredCloudGripperWrapper
from cloudgripper_wm.envs.robot_pool import RobotPool
from cloudgripper_wm.primitives import Primitives
from cloudgripper_wm.play import Recorder, collect
if __name__ == "__main__":  # the arrange search spawns workers, which import this file again
    name, n = sys.argv[1], int(sys.argv[2])
    here = Path(".")
    import os; LAY = os.environ.get("LAYOUT", "robot20")
    task = seen_tasks.load(here / f"cloudgripper_wm/task_layouts/{LAY}/{os.environ.get('TASK_FILE', 'tasks.json')}", name)  # TASK_FILE: e.g. eval_tasks.json
    scene = rr.load_scene(here / f"cloudgripper_wm/task_layouts/{LAY}/start_layout.npz")
    for o in scene.values():
        o.mask_top = o.top_ref_mask = None
    tracker = SimpleNamespace(start=lambda b, t: scene, step=lambda b, t: scene, refresh=lambda b, t: scene)
    RobotPool.configure(["robot20"])
    env = FilteredCloudGripperWrapper(CloudGripperEnv(use_mock=True, dwell_time=0, reset_dwell_time=0, max_delta=PLAY_MAX_DELTA), tracker=tracker)
    out = Path(tempfile.mkdtemp())
    t0 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        env.reset()
        rec = Recorder(env, out)
        prim = Primitives(env, on_step=rec.step)
        rr.follow(prim, scene)
        check = lambda p, ref=None, out=None: (Path(out).mkdir(parents=True, exist_ok=True), ("pass", ["ok"]))[1]
        res = collect(prim, rec, out, n, np.random.default_rng(0), check=check, kind="task", task=task)
    ev = [json.loads(l) for l in (out / "session.jsonl").read_text().splitlines()]
    moves = [l.split("doing: ", 1)[1] for l in buf.getvalue().splitlines() if "doing: " in l]
    print(name, res, f"{time.time()-t0:.0f}s", [(e["kind"], e.get("left", e.get("reached"))) for e in ev if e["event"] == "episode_end"])
    for m in moves: print("   ", m)
    if len(sys.argv) > 3:
        for l in buf.getvalue().splitlines():
            if not any(k in l for k in ("dwell", "observe()", "Step completed", "Sending action", "[robot")): print("  |", l)
