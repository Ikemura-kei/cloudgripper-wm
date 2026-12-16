"""Seen tasks: dedicated demonstrations from one shared start layout (Kei, 2026-12-08; the analogue of the LIBERO
track's seen tasks). Each task is one primitive with a fixed goal; `play.collect(kind="task")` records per demo an
arrange episode (the scene brought to the start layout, `Primitives.arrange`) and then the task episode (start to
finish), both in our action space.

A task file (JSON) holds the start layout and the tasks' fixed numbers:
  {"layout": "start_layout.npz",                       # tracker states (scene_tracker.save_states), beside the file
   "push_slot": {"direction": [dx, dy], "mm": 30},     # the slot pushed that far
   "rope_end_to_spot": {"spot": [x, y]}}               # the rope's end nearer the spot dragged onto it
   "reach": {"poses": [[x, y], ...]},                  # gripper goal xy, cycled per demo (top height, turn 0, closed)
   "rearrange": {"blue_spot": [x, y], "slot_slide": {"direction": [dx, dy], "mm": 20}, "order": [0, 1, 2]}
blue_next_to_rope, white_into_slot and blue_onto_pan take no numbers. reach and rearrange (Kei, 2026-12-11 evening:
the seen-task set is reach, white_into_slot, blue_onto_pan, rearrange; 10 demos per task per seen layout): reach moves
only the gripper, from the park to the next of its goal poses (the pose cycles on each reached demo); rearrange from the
layout does three primitives (0 the white cube onto the pan, 1 the blue cube carried to a fixed spot, 2 the slot clamped and slid a
fixed distance; Kei, 2026-12-12: pushed, it turned 18-19 deg, beyond GOAL_DEG) in the spec's "order", else a random order (prim.rng; Kei, 2026-12-12: fixed order, random orders missed); each object within GOAL_MM / GOAL_DEG of its goal. blue_next_to_rope (Kei, 2026-12-09; replaces
blue_to_spot: on the 112 mm glass no fixed spot 40 mm or more from the cube kept room once arrange's tolerance shifted
its neighbours, best 44%) picks its spot from the scene at the start: of the places where the cube's outline would be
NEXT_MIN_MM to NEXT_MAX_MM from the rope and the filter lets it down, the one farthest from the cube (roomy layout, 50
perturbed starts: one fits in all, carry 57 to 95 mm, median 76)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cloudgripper_wm import collision_filter as cf

ROPE_GOAL_MM = 20.0  # the rope's end, measured ROPE_END_MM in from its tip (`_rope_path`'s first point)
NEXT_MIN_MM, NEXT_MAX_MM = 3.0, 8.0  # blue_next_to_rope: the cube's outline this far from the rope's (the spot chosen)
NEXT_GOAL_MM = 10.0  # ... and reached within this
GOAL_MM, GOAL_DEG = 10.0, 15.0  # reach and rearrange: within this of the goal (Kei, 2026-12-11)
PUSH_SHARE = 0.6     # a push counts when the slot moved at least this share of it along its direction


def _rope_end(fp, spot):
    """(end index, its point) of the rope end nearer `spot`."""
    from cloudgripper_wm.primitives import _rope_path
    ends = [_rope_path(fp, k)[0][1] for k in (0, 1)]
    k = int(np.argmin([np.linalg.norm(e - spot) for e in ends]))
    return k, ends[k]


def rope_side_spot(prim):
    """blue_next_to_rope's spot in the scene as it is now: beside the rope (NEXT_MIN_MM to NEXT_MAX_MM), the filter
    letting the cube down there (as arrange checks a carry), farthest from the cube: (spot, tips' axis rad to put it down
    with) or None. The cube
    may be turned on the carry (within 45 deg) to lie square to the rope there (demos_1, 2026-12-11: the blue cube lay
    25 deg off the rope's direction, and at every spot one open tip came down on the rope)."""
    from cloudgripper_wm import primitives as P
    from cloudgripper_wm.arrange_plan import _fits_at, _shifted
    S = prim.env.states
    home, rope = np.asarray(S["cube_blue"].xy, float), np.asarray(S["rope"].footprint_xy, float)
    sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * P.CUBE_MM / 2 * cf.MM
    x0, y0, x1, y1 = cf.GLASS
    g = 2.5 * cf.MM
    path = P._rope_path(rope, 0)
    pts, dirs = np.array([q for _, q, _ in path]), np.array([d for _, _, d in path])
    cube = np.asarray(S["cube_blue"].footprint_xy, float)
    cube = cube - cube.mean(0)  # centred on the spot, where `place` puts the tips (the tracker's xy is ~1 mm off it)
    face = P._rect_angle(cube)[0]
    qs = [q for q in (np.array([x, y]) for x in np.arange(x0, x1, g) for y in np.arange(y0, y1, g))
          if NEXT_MIN_MM <= P._gap_mm(q + sq, rope) <= NEXT_MAX_MM]
    for q in sorted(qs, key=lambda q: -np.linalg.norm(q - home)):
        a = 0.0 if not len(pts) else (dirs[np.argmin(np.linalg.norm(pts - q, axis=1))] - face + np.pi / 4) % (np.pi / 2) - np.pi / 4
        for t in ((0.0, a) if abs(a) > np.radians(3) else (0.0,)):
            R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            S2 = _shifted(S, {"cube_blue": lambda fp, R=R, q=q: cube @ R.T + q})
            th = _fits_at(prim, "cube_blue", S2) and _takes_back(prim, S2)
            if th is not None and th is not False:
                return q, th
    return None


def _takes_back(prim, S2):
    """The tips' axis (rad) to put the blue cube down with where S2 has it, if the arrange can take it back from there:
    EDGE_MM + 5 from the frame, and a grasp there the filter allows (demos_1, 2026-12-11: put by the rope 1 mm from the
    frame, no grasp fitted; three arranges failed); else None."""
    from cloudgripper_wm import primitives as P
    b = S2["cube_blue"]
    if prim._edge_mm("cube_blue", b) < P.EDGE_MM + 5:
        return None
    S0, prim.env.states = prim.env.states, S2
    try:
        spots = prim._grasp_spots("cube_blue", b, lift=True)
        if not any(prim._lower(*sp).allowed for sp in spots):
            return None
        # ... and room to let it go at the bottom whichever way it is held (episode 14: opening would push the rope
        # against the frame, the cube was dropped from higher up and landed 1 mm from the frame, later on it)
        def opens(c, th):  # lowered held, then opened (the space between the tips counts as the held cube's)
            rot = cf.rot_for(th)
            shut = [*prim._cmd(c, rot).values(), 0.0, rot, prim.closed]
            return cf.check([*shut[:2], 1.0, *shut[3:]], shut, S2, held=["cube_blue"]).allowed \
                and cf.check(shut, [*shut[:4], prim.open], S2, held=["cube_blue"]).allowed
        reach = lambda th: float(cf.turned(0.0)) <= th % np.pi <= float(cf.turned(1.0))  # the gripper turns 0 to ~171 deg
        return next((th % np.pi for c, th, _ in spots if reach(th) and opens(c, th)), None)
    finally:
        prim.env.states = S0


def _slot_goal(a: dict, start: dict) -> np.ndarray:
    d = np.asarray(a["slot_slide"]["direction"], float)
    return np.asarray(start["slot"].xy, float) + d / np.linalg.norm(d) * float(a["slot_slide"]["mm"]) * cf.MM


def _run(prim, name: str, a: dict, start: dict, last: dict) -> bool:
    if name == "reach":
        x, y = a["poses"][last.get("k", 0) % len(a["poses"])]
        ok = prim.goto("reach", x=x, y=y, z=1.0, rot=0.0, grip=prim.closed)
        last["xy"], last["target"] = np.asarray(prim.u._target_pos[:2], float), np.array([x, y])
        return ok
    if name == "rearrange":
        d = a["slot_slide"]["direction"]
        steps = [lambda: prim.cube_onto_pan("cube_white"), lambda: prim.pick_place("cube_blue", np.asarray(a["blue_spot"], float)),
                 lambda: prim.slide("slot", np.asarray(d, float), float(a["slot_slide"]["mm"]))]
        order = a.get("order") or (prim.rng.permutation(3) if prim.rng is not None else range(3))
        return all(steps[i]() for i in order)
    if name == "blue_next_to_rope":
        spot = rope_side_spot(prim)
        if spot is None or not prim.grasp("cube_blue"):
            return False
        q, th = spot  # held as it is if it can be put down so; else turned on the carry to the tips' axis th (mod 180)
        th0, r = float(cf.turned(prim.u._target_pos[3])), np.linspace(0.0, 1.0, 1001)
        d = (th - th0 + np.pi / 2) % np.pi - np.pi / 2
        rots = [float(np.interp(th0 + a, cf.turned(r), r)) for a in (d, d - np.pi * np.sign(d))
                if float(cf.turned(0.0)) <= th0 + a <= float(cf.turned(1.0))]
        rot = next((x for x in [float(prim.u._target_pos[3]), *rots] if prim._lets_down(q, x)), None)
        if rot is None or (rot != float(prim.u._target_pos[3]) and not prim.goto("blue_next_to_rope: turn", rot=rot)):
            return False
        return prim.place(q)
    if name == "white_into_slot":
        return prim.cube_into_slot("cube_white")
    if name == "blue_onto_pan":
        return prim.cube_onto_pan("cube_blue")
    if name == "push_slot":
        return prim.push("slot", np.asarray(a["direction"], float), float(a["mm"]))
    if name == "rope_end_to_spot":
        spot = np.asarray(a["spot"], float)
        k, e = _rope_end(start["rope"].footprint_xy, spot)
        return prim.rope_drag(k, tuple(spot - e), shorten=True)
    raise KeyError(name)


def _reached(name: str, a: dict, start: dict, now: dict, last: dict) -> bool:
    s = now
    if name == "reach":  # the commanded xy of the run just done (popped: the check before the next run finds none)
        xy = last.pop("xy", None)
        ok = xy is not None and np.linalg.norm(xy - last["target"]) / cf.MM <= GOAL_MM
        last["k"] = last.get("k", 0) + ok
        return ok
    if name == "rearrange":
        from cloudgripper_wm.primitives import _rect_angle
        w, b, sl = s["cube_white"], s["cube_blue"], s["slot"]
        turn = np.degrees((_rect_angle(sl.footprint_xy)[0] - _rect_angle(start["slot"].footprint_xy)[0] + np.pi / 2) % np.pi - np.pi / 2)
        return w.status == "stacked" and w.on == "pan" \
            and b.status == "on_glass" and np.linalg.norm(np.subtract(b.xy, a["blue_spot"])) / cf.MM <= GOAL_MM \
            and sl.status == "on_glass" and np.linalg.norm(np.subtract(sl.xy, _slot_goal(a, start))) / cf.MM <= GOAL_MM \
            and abs(turn) <= GOAL_DEG
    if name == "blue_next_to_rope":
        from cloudgripper_wm.primitives import _gap_mm
        b = s["cube_blue"]
        return b.status == "on_glass" and s["rope"].status == "on_glass" \
            and _gap_mm(np.asarray(b.footprint_xy), np.asarray(s["rope"].footprint_xy)) <= NEXT_GOAL_MM
    if name == "white_into_slot":
        return s["cube_white"].status == "stacked" and s["cube_white"].on == "slot" and bool(getattr(s["cube_white"], "in_notch", False))
    if name == "blue_onto_pan":
        return s["cube_blue"].status == "stacked" and s["cube_blue"].on == "pan"
    if name == "push_slot":
        d = np.asarray(a["direction"], float) / np.linalg.norm(a["direction"])
        moved = np.dot(np.subtract(s["slot"].xy, start["slot"].xy), d) / cf.MM
        return s["slot"].status == "on_glass" and moved >= PUSH_SHARE * float(a["mm"])
    if name == "rope_end_to_spot":
        if s["rope"].status != "on_glass":
            return False
        _, e = _rope_end(s["rope"].footprint_xy, np.asarray(a["spot"], float))
        return np.linalg.norm(e - np.asarray(a["spot"], float)) / cf.MM <= ROPE_GOAL_MM
    raise KeyError(name)


TASKS = ("blue_next_to_rope", "white_into_slot", "blue_onto_pan", "push_slot", "rope_end_to_spot", "reach", "rearrange")


def load(path, name: str, first_pose: int = 0) -> dict:
    """The task `name` from task file `path`: dict(name, layout (load_states), run(prim, start) -> bool,
    reached(start, now) -> bool), start and now being tracker states. first_pose: reach's pose counter at the start
    (a session continued: its reached demos so far, so a restart does not repeat a goal pose)."""
    from cloudgripper_wm.perception.scene_tracker import load_states  # here: that module loads torch
    if name not in TASKS:
        raise KeyError(f"{name}: not one of {TASKS}")
    path = Path(path)
    spec = json.loads(path.read_text())
    a, last = spec.get(name, {}), {"k": first_pose}  # last: reach's run -> reached (the commanded xy) and its pose counter
    return dict(name=name, layout=load_states(path.parent / spec["layout"]),
                run=lambda prim, start: _run(prim, name, a, start, last),
                reached=lambda start, now: _reached(name, a, start, now, last))
