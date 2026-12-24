# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["sam2>=1.1.0", "torch", "torchvision", "numpy", "opencv-python", "huggingface_hub", "pyyaml",
#                 "scikit-learn", "requests", "websocket-client", "gymnasium", "shapely", "matplotlib"]
# ///
"""Supervised run of play primitives (cloudgripper_wm/primitives.py) through the filtered env. MOVES THE ROBOT.

  export CLOUDGRIPPER_TOKEN=...
  uv run scripts/debug/primitives_check.py --out DIR PRIMITIVE [PRIMITIVE ...]

A PRIMITIVE is a name with its arguments after colons; they run in the order given, after one env reset (arm up,
home, open, then the park):
  goto:LABEL:x=0.3:z=1:grip=0.1  move the named axes to absolute values (Primitives.goto)
  scene_check                    is the scene fit for an episode? (park at the far side, look, list the problems)
  reset                          bring objects that are far from the glass centre back towards it
  push:pan:1,0:30                push the pan 30 mm along robot (x, y) = (1, 0)
  pick_place:cube_white:0.4,0.5  grasp the white cube and put it down at x 0.4, y 0.5
  slot_end:0.4,0.5[:30]          the slot by its end grasp only (one tip in the notch), its centre put at x 0.4, y 0.5,
                                 turned 30 deg (counter-clockwise) on the way (Primitives.carry_to)
  cube_into_slot:cube_blue       grasp the blue cube and drop it into the slot's notch
  cube_out_of_slot:cube_blue:push   get it out again: push (tips above the prongs), drop, swing or grasp
  rope_drag:0:0.1,0              grasp the rope near end 0 (or 1) and drag it by (0.1, 0)
  slide:pan:-1,0:20              clamp the pan where it lies and slide it 20 mm along (-1, 0) on the glass
  cube_onto_pan:cube_white       grasp the white cube and let it go just above the pan's round part
  cube_off_pan:cube_white        push it off the pan onto free glass (or cube_off_pan:cube_white:1,0 along (1, 0))
  rope_onto_slot:0               grasp the rope where it is nearest the slot, raise it, let it go over the slot
  rope_off_slot:0                grasp it there, raise it, carry it 30 mm away from the slot, put it down
  rope_press_drag[:20]           closed tips along the rope, pressed onto it, dragged 20 mm towards the centre
  rope_carry:-0.06,0.07:near=0.3,0.2  grasp the rope at the spot nearest (0.3, 0.2), raise it, carry it by (-0.06, 0.07), put it down
  arrange[:robot20_roomy]        bring the scene to a layout (cloudgripper_wm/task_layouts/NAME/start_layout.npz) by the
                                 search (ARRANGE_WORKERS worker processes, ~0.7 GB each); then
                                 a second window shows it in 2D (now, after the move as predicted, target, the plan;
                                 DIR/arrange_live.png too); scripts/debug/arrange_robot_video.py DIR NAME makes the 2D
                                 video (camera, now, target) afterwards

Every move is sent as delta actions within PLAY_MAX_DELTA (x, y 0.1, height 0.25, rotation 0.25, gripper 0.9 per
step). A window shows both views with the masks, the tips and each move's verdict. Watch it: Ctrl-C in the terminal stops
after the move in progress (the arm stays where it is). DIR gets check.mp4, blocked.jsonl and states/NNNN.npz (the
tracker's states after each step, as the filter judged the next one; video frame NNNN; scene_tracker.load_states);
the final pose is saved for teleop_filter.py; poses.npy and labels.json hold the commanded pose and the step's label after each step. --mock runs the same without robot or GPU on a made-up scene, to test a command line."""
import argparse
import json

import numpy as np
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "third_party/cloudgripper-api"), str(ROOT)]
from cloudgripper_wm.envs.cloudgripper_env import CloudGripperEnv  # noqa: E402
from cloudgripper_wm.envs.constants import PLAY_MAX_DELTA  # noqa: E402
from cloudgripper_wm.envs.filter_view import SessionView, mock_scene  # noqa: E402
from cloudgripper_wm.envs.filtered_wrapper import FilteredCloudGripperWrapper  # noqa: E402
from cloudgripper_wm.envs.robot_pool import RobotPool  # noqa: E402
from cloudgripper_wm.primitives import Primitives  # noqa: E402

def parse(spec):
    """'push:pan:1,0:30' -> ('push', ['pan', (1.0, 0.0), 30.0])"""
    name, *args = spec.split(":")
    conv = lambda v: tuple(map(float, v.split(","))) if "," in v else float(v) if v.replace(".", "", 1).lstrip("-").isdigit() else v
    kw = {k: conv(v) for k, v in (x.split("=", 1) for x in args if "=" in x)}
    args = [conv(v) for v in args if "=" not in v]
    if name in ("rope_drag", "rope_onto_slot", "rope_off_slot"):
        args[0] = int(args[0])
    return {"reset": "reset_objects"}.get(name, name), args, kw


assert parse("push:pan:1,0:30") == ("push", ["pan", (1.0, 0.0), 30.0], {}) and parse("rope_drag:0:0.1,0") == ("rope_drag", [0, (0.1, 0.0)], {})
assert parse("goto:a:x=0.3:z=1") == ("goto", ["a"], {"x": 0.3, "z": 1.0})
def slot_end(prim, xy, deg=0.0) -> bool:
    """carry_to by the first end-grasp spot the filter lets down; False if none."""
    from cloudgripper_wm.primitives import SLOT_END_OPEN
    s = prim._on_glass("slot")
    spots = [] if s is None else [sp for sp in prim._grasp_spots("slot", s, lift=True) if sp[2] == SLOT_END_OPEN]
    sp = next((sp for sp in spots if prim._lower(*sp).allowed), None)
    print(f"slot_end: {len(spots)} end spots, {'none' if sp is None else 'one'} the filter lets down", flush=True)
    return sp is not None and prim.carry_to("slot", np.asarray(xy, float), float(deg), spot=sp)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("primitives", nargs="+")
    p.add_argument("--robot", default="robot20")
    p.add_argument("--out", required=True)
    p.add_argument("--lost", action="append", default=[], metavar="NAME=X,Y",
                   help="an object the tracker cannot find, known (by eye) to be near robot X, Y: the filter takes it as a "
                        "lost object there (LOST_GROW_MM, LOST_TOP_MM) instead of blocking every move")
    p.add_argument("--mock", action="store_true", help="no robot, no GPU: mock client and a made-up scene")
    a = p.parse_args()
    todo = [parse(s) for s in a.primitives]
    unknown = [n for n, _, _ in todo if n not in ("goto", "scene_check", "reset_objects", "slide", "push", "pick_place", "cube_into_slot", "cube_out_of_slot", "rope_drag",
                                             "cube_onto_pan", "cube_off_pan", "rope_onto_slot", "rope_off_slot", "rope_press_drag", "rope_carry", "arrange", "slot_end")]
    if unknown:
        sys.exit(f"unknown primitive(s): {unknown}")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tracker = None
    if a.mock:
        from types import SimpleNamespace
        scene = mock_scene()
        tracker = SimpleNamespace(start=lambda b, t: scene, step=lambda b, t: scene, refresh=lambda b, t: scene)
    RobotPool.configure([a.robot])
    env = FilteredCloudGripperWrapper(CloudGripperEnv(max_delta=PLAY_MAX_DELTA, dwell_time=0 if a.mock else 0.5, reset_dwell_time=0 if a.mock else 2.0, use_mock=a.mock),
                                      log_path=str(out / "blocked.jsonl"), tracker=tracker)
    view = SessionView(env, out, window=not a.mock)
    t0 = time.time()
    try:
        env.reset()
        for spec in a.lost:  # 2026-12-04: both cubes in the notch, unaccounted, every move blocked
            name, xy = spec.split("=")
            if env.states[name].status == "unaccounted":
                env.states[name].lost_xy = np.array([tuple(map(float, xy.split(",")))])
        from cloudgripper_wm.perception.scene_tracker import save_states  # here: that module loads torch
        steps, n_step, poses, labels, live = out / "states", iter(range(10 ** 6)), [], [], None
        steps.mkdir(exist_ok=True)

        def on_step(label, blocked):  # prim_38: a step was refused on a reading no saved scene held
            view.show(label, blocked)
            poses.append(env.unwrapped._target_pos.copy())
            labels.append(f"{label}{' (BLOCKED)' if blocked else ''}")
            save_states(steps / f"{next(n_step):04d}.npz", env.states)
            if live is not None:
                live.show(labels[-1])

        prim = Primitives(env, on_step=on_step)
        if a.mock:  # the made-up scene follows the moves as the primitives predict
            from cloudgripper_wm.mock_scene import follow
            follow(prim, scene)
        for i, ((name, args, kw), spec) in enumerate(zip(todo, a.primitives)):
            if not a.mock:  # the scene as the primitive starts: replays a refusal offline (load_states)
                save_states(out / f"scene_{i:02d}_{name}.npz", env.states)
            if name == "arrange":
                from cloudgripper_wm.perception.scene_tracker import load_states
                from arrange_robot_video import Live  # scripts/debug, beside this file
                layout = args[0] if args else "robot20_roomy"
                T = load_states(ROOT / "cloudgripper_wm/task_layouts" / layout / "start_layout.npz")
                live = Live(prim, T, out / "arrange_live.png", window=not a.mock)
                result = prim.arrange(T)
                result = "arranged" if not result else "LEFT: " + "; ".join(result)
            elif name == "slot_end":  # Kei, 2026-12-11: does the slot lift by one end wall?
                result = slot_end(prim, *args)
            else:
                result = getattr(prim, name)(*args, **kw)
            if isinstance(result, list):  # scene_check: the problems
                result = "fit" if not result else "NOT FIT: " + "; ".join(result)
            print(f"== {spec}: {result if isinstance(result, (dict, str)) else 'done' if result else 'GIVEN UP'}", flush=True)
    finally:
        view.close(save_pose=not a.mock)
        if poses:
            np.save(out / "poses.npy", np.array(poses))
            (out / "labels.json").write_text(json.dumps(labels))
        print(f"{env.n_blocked} of {env.n_steps} steps blocked, {time.time() - t0:.0f} s in all; arm left at {env.unwrapped._target_pos}")
        env.close()


if __name__ == "__main__":  # the arrange search spawns workers, which import this file again
    main()
