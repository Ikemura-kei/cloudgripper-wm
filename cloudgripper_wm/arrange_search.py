"""Arrange by search (Kei, 2026-12-09: arrange must be robust before the task demos; the rule list of arrange_plan alone
loops on cluttered scenes, 0 of 31 play scenes toward the roomy layout; Kei 2026-11-30: search over primitives, no
per-scene rules). Before each arrange move a beam search over move sequences in the mock scene (`mock_scene.follow`,
the primitives' own prediction): from the scene as seen, each node's candidate moves (the rule's pick; per rigid
object its PER_GROUP best moves toward its place and aside; the rope's moves toward its place and dragged aside) are
played in the mock, the BEAM best children by `score` kept, DEPTH levels deep; the first move that led to the best
score, of those the robot offers now, is done on the robot, and the scene is looked at again before the next search (receding horizon: the mock's errors are
corrected by looking). `score` counts each object off its place by its distance and by what lies on its place, so a
move that clears a place counts even when it takes an object farther from its own (the buffer moves of rearrangement
planning). Scenes met before in this arrange are not searched again (a closed list), so the search does not lead back.

ponytail: the mock is the model (no friction, rigid pushes, a guessed rope); a beam, not complete A*.
Expansions run in WORKERS processes (spawned: the robot's own process holds the robot and CUDA)."""
from __future__ import annotations

import contextlib
import copy
import re
import io
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np

from cloudgripper_wm import arrange_plan as ap
from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm import primitives as P

DEPTH = 3           # moves looked ahead
BEAM = 6            # nodes kept per level
PER_GROUP = 2       # candidates kept per object and kind (toward its place, aside), by their predicted score
ROPE_ASIDE = 8      # rope dragged aside by its middle: directions ...
ROPE_ASIDE_MM = 25.0  # ... this far
ROPE_WEIGHT = 2.0   # the rope's distance counts this much more (the current cell, 2026-12-09: rigid objects shuffled
                    # for 20 moves while the rope stayed 28 mm off)
ROPE_TURN_AT = 0.7  # rope turn: grasped this share of the way from its centre to an end ...
ROPE_TURN_MM = (10.0, 20.0, 35.0)  # ... and dragged this far across its long axis
ROPE_CAP_MM = 150.0  # the rope's distance counts up to this (90, as for the rigid objects, left a rope 104 mm off with no
                    # move that counted: the tangled scene, 2026-12-10)
COVER_COST = 0.5    # score per object lying on another's place still to fill
PATH_COST = 0.3     # score per rigid object in the straight way of another to its place (its outline met a quarter,
                    # half or three quarters of the way; the blocking term of rearrangement planning): 2026-12-10,
                    # diag_1 episode 35: the slot was placed between the pan and the pan's place, and no move reached the
                    # pan's place again
FRAME_COST = 1.5    # score of a rigid object nearer the frame than P.EDGE_MM (its place farther): the scene check's
                    # problem, and with the frame behind it no push fits (2026-12-10, the tangled scene: rope drags put
                    # the pan against the frame under the rope, and no move reached it again)
ROPE_STUCK = 3.0    # score of a rope with no part P.ROPE_KEEP_MM in from the frame (no grasp fits along it: play_4
                    # episode 18; 2026-12-10, the tangled scene: a pan push carried the slot and rope into the corner,
                    # the rope along two sides of the frame, and nothing moved either again), as an object off the glass
MOVE_COST = 0.05    # score per move: of two that end as near, the shorter
ROPE_DRAG_COST = 0.6  # a rope move along the glass (drag, press, turn) pays this more than a lifted carry (Kei, 2026-12-10:
# promote rope carries; lifted, the rope moves and turns with the gripper, dragged it bends and pushes what it meets;
# 0.15 still let arrange_robot_5 drag the rope off its place twice, squeezing the others together)
CUBE_PUSH_COST = 0.3  # a cube pushed or slid pays this more than one carried (Kei, 2026-12-10: a direct carry is enough
# and lands where asked; pushes go 0.9 of the way and take others along)
REVISIT = 1.0       # score of a scene met before in this arrange
PLAN_KEEP_MM = 15.0  # the plan is followed while every object is within this of where it predicted (`choose`) ...
PLAN_MOVE_MM = 10.0  # ... and the robot offers its next move with each number (mm, deg) within this
NEAR_MM = 10.0      # a scene with every object within this of where it was in a scene met before, and no nearer the
# target, counts as met too (2026-12-10, the tangled scene: the pan slid aside and back 6 times, each time a few mm off
# the last, 12 of the 30 moves; keys rounded to 10 mm missed it)
DRAG_WEIGHT = 1.0   # a move that takes another rigid object farther from its place pays that again (its mm / 60, up to
                    # 90): what a push carries along is the mock's least sure prediction, and twice a slot push took the
                    # pan off its place into a spot no move reached again (play_3 episode 4, the arrange test, 2026-12-10)
UNPLACE_COST = 2.0  # ... and a placed object it takes off its place pays this more (2026-12-10, play_3 episode 4 again: with
                    # the frame and path costs, a slot by the frame scored 5.8, so a push that took it off the frame and
                    # the placed pan 46 mm away scored better, and the pan never came back)
SMALL_GAIN = 0.5    # a first search's best that gains less than this: the deeper tier is searched too, the better end
                    # taken (demos_1, 2026-12-11: a slot push gaining 0.15 was taken; four moves deeper the rope carried
                    # aside, the blue cube carried, the rope back reached 0.15 from 4.2; three arranges failed)
MIN_GAIN = 0.05     # a search that gets no nearer than this (one MOVE_COST: ~3 mm of a rigid object) ...
DEEP = ((5, 8),)  # ... is run once more this deep (depth, beam; each tier in turn) (beam 4 dropped shape_1 episode 17's way: rope and slot
# both moved, neither a gain alone, before the boxed-in white cube could be carried; 2026-12-10); nothing then either: a move that leaves the scene
STALL_SLACK = 1.0   # at most this much farther (a detour: about one object set aside; the tangled scene needed some; 0.1
                    # stopped play_3 episode 1, whose way on was a blocker moved aside, 2026-12-10) ...
ROPE_NEAR_MM = 10.0  # an object this near the rope or its place may be moved by a detour (`_stuck_and_blockers`)
DETOUR_MM = 5.0     # a detour must move a stuck object this far (or leave a placed one aside): `_changes`
DETOUR_ROOM = 2  # no detour in the last this many moves before NO_GAIN_MOVES stops the arrange
DETOURS_PER_OBJECT = 3  # an object is moved by at most this many detours in one arrange (2026-12-10, the tangled scene:
                        # the pan aside as a detour, back as progress, which restarts the stall count, six times over)
STALL_MOVES = 12    # ... this many times in a row; then the arrange stops (6 left the tangled scene unsolved; ARRANGE_ACTIONS caps all)
CLEAR_GRID_MM = 10.0  # rope carried to a clear spot (`_clear_carries`): its centre on this grid ...
CLEAR_TURNS = (0, 30, -30, 60, -60, 90)  # ... turned by these (deg) ...
CLEAR_KEEP = 3        # ... the best this many by the score
NO_GAIN_MOVES = 12    # the arrange stops after this many moves without a new best score (2026-12-10, arrange_robot_1 on
# the robot: 27 moves, the score went up and down between 10.5 and 15.4 and ended no nearer; the stall count above
# restarted with every move that got nearer than the scene before, not than the best met; on the mock, all67: 62
# of 67 arranged against 65 before; the 3 lost and diag_1 episode 90 stayed unarranged at 12 too, after 17 to 30 moves)
TRACE = None      # a list: each search appends dict(start, beams, chosen) for the planning videos (scripts/debug/arrange_video.py)
WORKERS = int(os.environ.get("ARRANGE_WORKERS", 8))  # each a mock env (~1-2 GB); 12 got the session OOM-killed (2026-12-09)


def score(S: dict, T: dict) -> float:
    """How far scene S is from layout T: per object 0 when placed (arrange's tolerances), else 1 + its distance (up
    to 90 mm, the rope ROPE_CAP_MM) / 60 mm (+0.5 for a slot or pan turned off) + COVER_COST for each other object (the rope too) on its
    place, + FRAME_COST nearer the frame than EDGE_MM; an object off the glass (stacked) 3; the rope with no part
    ROPE_KEEP_MM in from the frame + ROPE_STUCK."""
    c = 0.0
    on = {n: s for n, s in S.items() if s.status == "on_glass" and getattr(s, "footprint_xy", None) is not None}
    for n, t in T.items():
        if n not in S or t.get("status") != "on_glass":
            continue
        if n not in on:
            c += 3.0
            continue
        tfp = np.asarray(t["footprint_xy"], float)
        if n == "rope":
            d = P.rope_err_mm(on[n].footprint_xy, tfp)
            if not P.rope_placed(on[n].footprint_xy, tfp):
                inner = lambda fp: P.Primitives._edge_mm(None, "rope", SimpleNamespace(footprint_xy=fp))  # its part farthest in
                c += ROPE_STUCK if inner(on[n].footprint_xy) < P.ROPE_KEEP_MM <= inner(tfp) else 0.0
                c += ROPE_WEIGHT * (1 + min(d, ROPE_CAP_MM) / 60) + COVER_COST * sum(P._gap_mm(tfp, np.asarray(s.footprint_xy, float)) < 1.0 for m, s in on.items() if m != n)
            continue
        d, deg = ap._off(S, n, T)
        tol = ap.tol_mm(S, n, T)
        edge = lambda fp: P.Primitives._edge_mm(None, n, SimpleNamespace(footprint_xy=fp))
        if d > tol or abs(deg) > P.ARRANGE_TURN_DEG:
            c += FRAME_COST if edge(on[n].footprint_xy) < P.EDGE_MM <= edge(tfp) else 0.0
            if d > tol:
                fp = np.asarray(on[n].footprint_xy, float)
                v = np.asarray(t["xy"], float) - np.asarray(on[n].xy, float)
                c += PATH_COST * sum(min(P._gap_mm(fp + k * v, np.asarray(o.footprint_xy, float)) for k in (0.25, 0.5, 0.75)) < cf.CONTACT_MM
                                     for m, o in on.items() if m not in (n, "rope"))
            c += (1 + min(d, 90) / 60 if d > tol else 0.0) + (0.5 if abs(deg) > P.ARRANGE_TURN_DEG else 0.0)
            c += COVER_COST * sum(P._gap_mm(tfp, np.asarray(s.footprint_xy, float)) < ap.COVER_MM for m, s in on.items() if m != n)
    return c


def key(S: dict) -> tuple:
    """A scene rounded to 10 mm (centres) for 'met before' (5 mm let a cube be pushed aside and back)."""
    return tuple((n, s.status, *(np.round(np.asarray(s.footprint_xy, float).mean(0) / (10 * cf.MM)).astype(int) if s.status == "on_glass" and getattr(s, "footprint_xy", None) is not None else ()))
                 for n, s in sorted(S.items()))


def _outlines(S: dict) -> dict:
    """Each object's status and outline (on the glass), for _near_met."""
    return {n: (s.status, np.asarray(s.footprint_xy, float) if s.status == "on_glass" and getattr(s, "footprint_xy", None) is not None else None)
            for n, s in S.items()}


def _close(c: dict, m: dict, mm: float) -> bool:
    """Two scenes' `_outlines` within mm per object: the rope by its pose (centre and turn), the rest by their centres."""
    d = lambda n, a, b: P.rope_off_mm(a, b) if n == "rope" else np.linalg.norm(a.mean(0) - b.mean(0)) / cf.MM
    return m.keys() == c.keys() and all(c[n][0] == m[n][0] and (c[n][1] is None) == (m[n][1] is None) and
                                        (c[n][1] is None or d(n, c[n][1], m[n][1]) < mm) for n in c)


def _near_met(S: dict, T: dict, near) -> bool:
    """S is within NEAR_MM per object of a scene met before (`near`: (outlines, score) pairs) and scores no better."""
    c = _outlines(S)
    return any(_close(c, m, NEAR_MM) and score(S, T) >= ms - MIN_GAIN for m, ms in near)


def _like(a: str, b: str) -> float | None:
    """How unlike two move labels are (None: different moves): the same words, and each number within PLAN_MOVE_MM
    (mm, deg; angles mod 360) or 0.02 (robot coordinates) of the other's; the sum of the differences."""
    na, nb = (re.findall(r"-?\d+\.?\d*", x) for x in (a, b))
    if re.sub(r"-?\d+\.?\d*", "#", a) != re.sub(r"-?\d+\.?\d*", "#", b) or len(na) != len(nb):
        return None
    out = 0.0
    for x, y in zip(map(float, na), map(float, nb)):
        e = min(abs(x - y), abs(abs(x - y) - 360))
        if e > (PLAN_MOVE_MM if max(abs(x), abs(y)) >= 1 else 0.02):
            return None
        out += e
    return out


def _rope_off(S, T):
    """The rope's `rope_err_mm` from its place, 0 when `rope_placed`; None without a rope or its place."""
    r = S.get("rope")
    if "rope" not in T or r is None:
        return None
    if r.status != "on_glass":
        return np.inf
    return 0.0 if P.rope_placed(r.footprint_xy, T["rope"]["footprint_xy"]) else max(P.rope_err_mm(r.footprint_xy, T["rope"]["footprint_xy"]), P.ARRANGE_ROPE_MM + 1e-6)


def _tried(done):
    return lambda label: P.arrange_tried(done, label)


def _gen(p, T, tried, g) -> list:
    """The moves of generator g in p's scene: ("rule",), ("moves", name, aside), ("rope", cap, room), ("rope_aside",),
    ("rope_turn",): the rope swung toward its place's angle by a drag across it near an end; ("rope_lift",): the rope carried lifted (`rope_carry`, Kei 2026-12-10: it passes over what lies under it) by its
    middle toward its place (at most ARRANGE_MOVE_MM) and aside, and turned toward its place's angle on the way or
    in place."""
    S = p.env.states
    if g[0] == "stacked":  # a cube pushed off the pan wherever a push fits now (the arrange's own tries stop after two:
        # diag_1 episode 55, 2026-12-10: the rope and the white cube left no landing, and no move made room again)
        return [ap.Move(f"arrange: cube_off_pan {n}", lambda n=n: p.cube_off_pan(n), S, n, "place") for n in ("cube_blue", "cube_white")
                if n in S and S[n].status == "stacked" and (S[n].on == "pan" or (S[n].on or "").startswith("cube")) and sum(l == f"arrange: cube_off_pan {n}" for l, _ in (p._done or [])) < 3
                and not isinstance(p._off_pan_plan(n), str)]
    if g[0] == "rule":
        m = p._arrange_pick(T, tried, _rope_off(S, T))
        return [] if m is None or (m.name == "rope" and m.kind == "rope" and _rope_off(S, T) == 0) else [m]  # see _gens
    if g[0] == "moves":
        return sorted(ap.moves(p, T, tried, g[1], g[2], *g[3:]), key=lambda m: score(m.states, T))[:PER_GROUP]
    if g[0] == "rope":
        m = ap.rope_step(p, T, tried, g[1], g[2])
        return [] if m is None else [m]
    r = ap._on(S, "rope")
    if g[0] == "rope_press":  # no grasp fits anywhere along the rope (it lies along the frame): the closed tips pressed
        # onto it and dragged in (2026-12-10, play_4 episode 424: the rope along two sides of the frame had no move at all)
        if r is None or not isinstance(p._rope_spot(0), list):
            return []
        goal = np.asarray(T["rope"]["footprint_xy"], float).mean(0)
        labs = [(f"arrange: pressing the rope {mm:.0f} mm toward {w}", mm, to) for w, to in (("the centre", None), ("its place", goal))
                for mm in (P.ROPE_PRESS_MM, 2 * P.ROPE_PRESS_MM)]
        return [ap.Move(lab, lambda mm=mm, to=to: p.rope_press_drag(mm, toward=to), S, "rope", "rope") for lab, mm, to in labs if not tried(lab)]
    if r is None or isinstance(p._rope_spot(0), list):
        return []
    mid, out = ap._fp(r).mean(0), []
    if g[0] == "rope_turn":  # the stiff rope swung toward its place's long axis: a part near an end dragged across it
        fp = ap._fp(r)
        c, a, e = P.rope_axis(fp)
        d, _ = _rope_aim(fp, T)  # the turn wanted, deg counter-clockwise
        if d is None or abs(d) < P.ROPE_PLACE_DEG / 2:
            return []
        ax = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        nrm = np.array([-ax[1], ax[0]])
        proj = (P._outline_pts(fp) - c) @ ax
        for side, end in ((1, c + ax * proj.max() * ROPE_TURN_AT), (-1, c + ax * proj.min() * ROPE_TURN_AT)):
            for mm in ROPE_TURN_MM:
                v = side * np.sign(d) * nrm * mm * cf.MM
                label = f"arrange: turning the rope {np.sign(d) * 1:+.0f}: dragging near its {'+' if side > 0 else '-'} end {mm:.0f} mm across"
                if not tried(label) and p._rope_off_frame(end, v):
                    out.append(ap.Move(label, lambda v=v, end=end: p.rope_drag(0, tuple(v), near=end), S, "rope", "rope"))
        return out
    if g[0] == "rope_polish":  # one lifted carry to its best reachable pose (`polish`)
        fp = ap._fp(r)
        d, goal = _rope_aim(fp, T)
        c = P.rope_axis(fp)[0]
        v, d = goal - c, (d or 0.0)
        label = f"arrange: carrying the rope {np.linalg.norm(v) / cf.MM:.0f} mm to its best pose, turned {d:.0f} deg (lifted, polish)"
        if tried(label) or not p._rope_off_frame(c, v, d / 180):
            return []
        return [ap.Move(label, lambda v=v, d=d, c=c: p.rope_carry(tuple(v / P.ROPE_CARRY_SHARE), near=c, turn_deg=d, about=c), S, "rope", "rope")]
    if g[0] == "rope_lift":
        d, goal = _rope_aim(ap._fp(r), T)
        c = goal - mid
        mm = np.linalg.norm(c) / cf.MM
        if g[1:] and g[1]:  # aside only (the rope placed, `_gens`)
            d, mm = None, 0.0
        vs = ([(f"{min(mm, P.ARRANGE_MOVE_MM):.0f} mm by its middle (lifted)", c * min(1.0, P.ARRANGE_MOVE_MM / mm))] if mm > P.ROPE_PLACE_MM / 2 else []) \
            + [(f"{ROPE_ASIDE_MM:.0f} mm at {np.degrees(t):.0f} deg by its middle (lifted, aside)", np.array([np.cos(t), np.sin(t)]) * ROPE_ASIDE_MM * cf.MM)
               for t in np.arange(ROPE_ASIDE) * 2 * np.pi / ROPE_ASIDE]
        vs = [(what, v, 0.0) for what, v in vs if p._rope_off_frame(mid, v)]  # a shift onto the frame fails from any grasp spot
        if d is not None and abs(d) > P.ROPE_PLACE_DEG / 2:  # turned with the gripper while lifted (18 of 21 recorded carries)
            v = c * min(1.0, P.ARRANGE_MOVE_MM / mm) if mm > P.ROPE_PLACE_MM / 2 else np.zeros(2)
            vs += [(f"{np.linalg.norm(v) / cf.MM:.0f} mm by its middle, turned {d:.0f} deg (lifted)", v, d)]
            if np.any(v):
                vs += [(f"in place, turned {d:.0f} deg (lifted)", np.zeros(2), d)]
        if mm > P.ARRANGE_MOVE_MM:  # lifted, it may go all the way at once
            vs += [(f"{mm:.0f} mm to its place, turned {d or 0:.0f} deg (lifted)", c, d or 0.0)]
        vs += _clear_carries(p, T, r, mid)
        return [ap.Move(f"arrange: carrying the rope {what}", lambda v=v, t=t: p.rope_carry(tuple(v / P.ROPE_CARRY_SHARE), near=mid, turn_deg=t, about=mid), S, "rope", "rope")  # v: the rope's move
                for what, v, t in vs if not tried(f"arrange: carrying the rope {what}")]
    for t in np.arange(ROPE_ASIDE) * 2 * np.pi / ROPE_ASIDE:
        v = np.array([np.cos(t), np.sin(t)]) * ROPE_ASIDE_MM * cf.MM
        label = f"arrange: dragging the rope {ROPE_ASIDE_MM:.0f} mm at {np.degrees(t):.0f} deg by its middle (aside)"
        if not tried(label) and p._rope_off_frame(mid, v):
            out.append(ap.Move(label, lambda v=v: p.rope_drag(0, tuple(v), near=mid), S, "rope", "aside"))
    return out


def _rope_aim(fp, T) -> tuple:
    """(turn deg or None, centre) the rope is aimed at: its best-overlap pose (`rope_fit`) within ROPE_PLACE_MAX_MM,
    else its place's long axis and centre (no turn unless both are elongated)."""
    tfp = np.asarray(T["rope"]["footprint_xy"], float)
    if P.rope_off_mm(fp, tfp) <= P.ROPE_PLACE_MAX_MM:
        _, _, d, goal = P.rope_fit(fp, tfp)
        return d, goal
    _, a, e = P.rope_axis(fp)
    _, at, et = P.rope_axis(tfp)
    return ((at - a + 90) % 180 - 90 if min(e, et) >= P.ROPE_ELONG else None), tfp.mean(0)


def _clear_carries(p, T, r, mid) -> list:
    """Lifted rope carries to anywhere on the glass it lands clear (Kei, 2026-12-10, arrange_robot_1: the rope lay
    across the cell between the pan and its place, and no short carry landed clear, so none was ever offered): its
    centre on a CLEAR_GRID_MM grid, turned by CLEAR_TURNS, landing as rope_carry asks (ROPE_LAND_MM clear of every
    other object, or no nearer than now; `_rope_off_frame`); the CLEAR_KEEP best by the score with the rope there.
    [(what, delta, turn_deg)]. ponytail: the rope as one stiff piece turned about its middle, as `_rope_moved`."""
    fp = ap._fp(r)
    others = [(n, np.asarray(o.footprint_xy, float)) for n, o in p.env.states.items()
              if n != "rope" and o.status == "on_glass" and getattr(o, "footprint_xy", None) is not None]
    least = [min(P.ROPE_LAND_MM, P._gap_mm(fp, o)) for _, o in others]
    x0, y0, x1, y1 = cf.GLASS
    out = []
    for t in CLEAR_TURNS:
        for cx in np.arange(x0, x1, CLEAR_GRID_MM * cf.MM):
            for cy in np.arange(y0, y1, CLEAR_GRID_MM * cf.MM):
                v = np.array([cx, cy]) - mid
                if np.linalg.norm(v) / cf.MM < ROPE_ASIDE_MM or not p._rope_off_frame(mid, v, t / 180):
                    continue
                moved = p._rope_moved(mid, v, t / 180)
                if all(P._gap_mm(moved, o) >= g for (_, o), g in zip(others, least)):
                    S2 = {**p.env.states, "rope": SimpleNamespace(**{**vars(r), "footprint_xy": moved})}
                    out.append((score(S2, T), v, t))
    out.sort(key=lambda c: c[0])
    return [(f"{np.linalg.norm(v) / cf.MM:.0f} mm at {np.degrees(np.arctan2(v[1], v[0])):.0f} deg by its middle, turned {t:.0f} deg (lifted, to a clear spot)", v, float(t))
            for _, v, t in out[:CLEAR_KEEP]]


POLISH_MM = 6.0   # once arranged, a rigid object farther than this from its place ... (Kei, 2026-12-10, arrange_robot_4:
POLISH_DEG = 8.0  # ... or the slot / pan turned more than this, gets one move right onto it: the white cube, slid aside
# for the pan's turn, stayed 14 mm off, inside ARRANGE_TOL_MM, and was never put back)
POLISH_RIGID = ("cube_white", "cube_blue")  # the rigid objects polished: a slot or pan slide or push turns it and takes
# neighbours along on the robot (demos_1, 2026-12-11: a pan polish took the arranged scene apart again; Kei asked for
# the cubes right on their places and the rope's overlap)
POLISH_ROPE = 25.0  # ... and the rope farther than this (mm, or deg) from its best reachable pose (`rope_fit`) one lifted carry there
# (4 until 2026-12-16: as ROPE_PLACE_MM now, so a placed rope is not carried again; rope carries knocked the pan on the robot)


def _rope_errs(S, T):
    """(mm, deg) of the rope from its best reachable pose, or None."""
    r = ap._on(S, "rope")
    if r is None or "rope" not in T:
        return None
    _, mm, deg, _ = P.rope_fit(ap._fp(r), np.asarray(T["rope"]["footprint_xy"], float))
    return mm, abs(deg)


def polish(p, T, tried):
    """One move putting an object that is placed but visibly off (POLISH_MM, POLISH_DEG, POLISH_ROPE) nearer its place,
    or None: the move gaining most, predicted (in the search's workers) to leave everything placed and nothing else
    farther off. An object is polished once an arrange (`_arrange_polished`)."""
    S = p.env.states
    done = p.__dict__.setdefault("_arrange_polished", set())
    todo = []
    for n in ap.RIGID:
        if n in done or n not in POLISH_RIGID or ap._on(S, n) is None or T.get(n, {}).get("status") != "on_glass":
            continue
        d, deg = ap._off(S, n, T)
        if d > POLISH_MM or (n in ("slot", "pan") and abs(deg) > POLISH_DEG):
            todo.append((n, ("moves", n, False, (POLISH_MM, POLISH_DEG)), d + (abs(deg) if n in ("slot", "pan") else 0.0)))
    e = _rope_errs(S, T) if "rope" not in done else None
    if e is not None and max(e) > POLISH_ROPE:
        todo.append(("rope", ("rope_polish",), max(e)))
    if not todo:
        return None
    seen = copy.deepcopy(getattr(p, "_arrange_seen", {}))
    jobs = [(dict(S), T, list(p._done or []), [g], seen) for _, g, _ in todo]
    best = None
    for (n, g, err), children in zip(todo, _executor().map(_expand, jobs)):
        gain_n = None
        for label, S2, _, (_, knocked) in children:
            worse = any(ap._off(S2, m, T)[0] > ap._off(S, m, T)[0] + 1.0 for m in ap.RIGID if m != n and ap._on(S, m) is not None and m in T)
            e0, e2 = _rope_errs(S, T), _rope_errs(S2, T)
            worse = worse or (n != "rope" and e0 is not None and (e2 is None or max(e2) > max(e0) + 2.0))
            if score(S2, T) > 0 or knocked or worse:  # everything stays placed, nothing else farther off
                continue
            if n == "rope":
                e2 = _rope_errs(S2, T)
                after = np.inf if e2 is None else max(e2)
            else:
                d2, deg2 = ap._off(S2, n, T)
                after = d2 + (abs(deg2) if n in ("slot", "pan") else 0.0)  # mm and degrees alike
            gain = err - after
            if gain >= 3.0 and (gain_n is None or gain > gain_n[0]):
                gain_n = (gain, n, g, label)
        if gain_n is not None and (best is None or gain_n[0] > best[0]):  # nothing helps it now: tried again after
            # another polish move (the white cube's grasp blocked by the rope until the rope's polish)
            best = gain_n
    if best is None:
        return None
    done.add(best[1])
    offered = {m.label: m for m in _gen(p, T, tried, best[2])}  # the robot's own move of that label
    return offered.get(best[3])


def _gens(S, T):
    gs = [("rule",)] + ([("stacked",)] if any(getattr(s, "status", None) == "stacked" and getattr(s, "on", None) == "pan" for s in S.values()) else [])
    for n in ap.RIGID:
        if ap._on(S, n) is not None and T.get(n, {}).get("status") == "on_glass":
            gs += [("moves", n, False), ("moves", n, True)]
    if "rope" in T and _rope_off(S, T) == 0:  # placed: left alone, only moved aside to make room (Kei, 2026-12-11,
        # arrange_robot_6: a drag of the placed rope before the pan push, undone by the push)
        gs += [("rope_aside",), ("rope_lift", True)]
    elif "rope" in T:
        gs += [("rope", P.ARRANGE_MOVE_MM, True), ("rope", ap.ROPE_TOUCH_MM, False), ("rope_aside",), ("rope_lift",), ("rope_turn",), ("rope_press",)]
    return gs


def _expand(args) -> list:
    """Children of a node from some of its generators: [(label, states after, done after, drag)], drag: the mm
    (/60) by which the move took other rigid objects farther from their places, times DRAG_WEIGHT. The moves are generated
    once in one mock, and each is played from the node's scene restored (the scene's objects copied back, nothing
    held), not from a fresh mock: generating is the slow part (2026-12-09: up to 2.6 s per object for the aside moves
    against 0.4 s for playing one)."""
    states, T, done, gens, seen = args
    from cloudgripper_wm.mock_scene import sim
    P.ARRANGE_SEARCH = False
    out = []
    scene = copy.deepcopy(states)
    with contextlib.redirect_stdout(io.StringIO()), sim(scene) as (p, env):
        p._done, p._arrange_target = list(done), T
        p._arrange_seen = copy.deepcopy(seen)  # the robot's: an object is not moved aside back where it was (arrange_plan.moves)
        for n in ap.RIGID:  # ... nor where it is (the robot's rule pick notes it first: a 7 mm aside push was planned
            if ap._on(states, n) is not None:  # here and refused there, 2026-12-10)
                p._arrange_seen.setdefault(n, []).append(np.asarray(states[n].xy, float))
        tried = _tried(p._done)
        ms = [m for g in gens for m in _gen(p, T, tried, g)]
        off = lambda S, n: min(ap._off(S, n, T)[0], 90.0)
        others = lambda m: [n for n in ap.RIGID if n != m.name and n in T and ap._on(states, n) is not None]
        for m in ms:
            scene.clear()
            scene.update(copy.deepcopy(states))
            env.held = []  # nothing in the grasp at the node
            p.env.look_again()
            p._done = list(done)
            p._did(m.label, m.run)
            p.env.look_again()
            drag = DRAG_WEIGHT * sum(max(0.0, off(env.states, n) - off(states, n)) for n in others(m)) / 60
            drag += ROPE_DRAG_COST if m.name == "rope" and "carrying the rope" not in m.label else 0.0
            drag += CUBE_PUSH_COST if m.name.startswith("cube") and m.label.startswith(("arrange: pushing", "arrange: sliding")) else 0.0
            knocked = frozenset(n for n in others(m) if off(states, n) <= P.ARRANGE_TOL_MM < off(env.states, n))  # at its
            # place (turned or not) before, not after: UNPLACE_COST if still so where the plan ends (`_search`)
            out.append((m.label, copy.deepcopy(dict(env.states)), list(p._done), (drag, knocked)))
    return out


_pool = None


def _one_thread():
    """One thread a worker: OpenCV's own pool ignores the variables in _executor: 32 threads a worker, load 180 and half the CPU in the kernel (2026-12-10)."""
    import cv2
    cv2.setNumThreads(1)


def _executor():
    global _pool
    if _pool is None:
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread a worker (2026-12-10:
            os.environ.setdefault(k, "1")  # numpy's own threads in every worker put the load at 149 on 32 cores)
        _pool = ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"), initializer=_one_thread)
    return _pool


def _moved(label: str) -> str:
    """The object a move's label names first (a cube before the pan: 'cube_off_pan cube_blue')."""
    return next((n for n in ("cube_blue", "cube_white", "slot", "pan", "rope") if n in label), "")


def _search(p, T, f, depth_max, beam, met=frozenset(), near=()):
    """Beam search from p's scene: (beams per level, first label -> best (f, depth) after it, first label -> best
    plain score after it, drag included)."""
    level = [((), dict(p.env.states), list(p._done or []), (0.0, frozenset()))]  # (labels so far, states, done,
    # (drag so far, objects knocked off their places so far))
    pen = lambda S, dk: dk[0] + UNPLACE_COST * sum(ap._off(S, n, T)[0] > P.ARRANGE_TOL_MM for n in dk[1])  # 2026-12-10,
    # play_3 episode 2: a slot push that took the placed white cube along, then the cube carried back, paid the 2 for good
    beams, firsts, best, leaf = [], {}, {}, {}
    seen = getattr(p, "_arrange_seen", {})
    for depth in range(1, depth_max + 1):
        kids = []
        jobs = [(k, (S, T, d, [g], seen)) for k, (_, S, d, _) in enumerate(level) for g in _gens(S, T)]  # one generator a job: all workers busy from the first level
        for (k, _), children in zip(jobs, _executor().map(_expand, [a for _, a in jobs])):
            kids += [(level[k][0] + (label,), S, d, (level[k][3][0] + dr[0], level[k][3][1] | dr[1])) for label, S, d, dr in children if key(S) not in met and not _near_met(S, T, near)]  # a scene
            # met before in this arrange is not searched from again (2026-12-10, diag_1 episode 35: the detours were the
            # white cube aside and back, again and again)
        if not kids:
            break
        kids = [(*k, f(k[1], depth) + pen(k[1], k[3]), score(k[1], T) + pen(k[1], k[3])) for k in kids]  # + (f, plain score), each once
        uniq = {}
        for k in sorted(kids, key=lambda k: k[4]):
            uniq.setdefault(key(k[1]), k)
        ranked = list(uniq.values())
        keep = ranked[:beam]
        have = {_moved(k[0][0]) for k in keep}
        for k in ranked[beam:]:  # + the best path of each object whose first move is not in the beam: an object moved
            # aside first scores worst at depth 1 (2026-12-10, diag_1 episode 35: slot aside, pan to its place, slot back)
            if _moved(k[0][0]) not in have:
                keep.append(k)
                have.add(_moved(k[0][0]))
        level = [k[:4] for k in keep]
        beams.append([(k[0], k[1], k[4]) for k in keep])
        for path, S, _, _, fv, sc in keep:
            firsts[path[0]] = min(firsts.get(path[0], (np.inf, 0)), (fv, depth))
            if sc < best.get(path[0], np.inf):
                best[path[0]], leaf[path[0]] = sc, S
        if beams[-1][0][2] - MOVE_COST * depth <= 0:  # placed (f of a placed scene: the moves' cost only)
            break
    return beams, firsts, best, leaf


def _stuck_and_blockers(p, T) -> set:
    """The objects not placed and what is in their way: named by the filter at their clamp spots, met on their
    straight way to their place, or lying on it (the moves a detour may make; 2026-12-10, diag_1 episode 129: 20
    detours shuffled the cubes while the pan, 66 mm off, never moved)."""
    S = p.env.states
    out = set()
    for n in ap._todo(S, T):
        if ap._placed(S, n, T):
            continue
        out.add(n)
        s = ap._on(S, n)
        if s is None:
            continue
        for sp in p._grasp_spots(n, s, lift=False):
            v = p._lower(*sp)
            out |= (set() if v.allowed else (P._blockers(v.reason, n) or set()))
        fp, way = ap._fp(s), np.asarray(T[n]["xy"], float) - np.asarray(s.xy, float)
        out |= {m for m in S if m != n and ap._on(S, m) is not None and (
            min(P._gap_mm(fp + k * way, ap._fp(S[m])) for k in (0, 0.25, 0.5, 0.75, 1.0)) < ROPE_NEAR_MM)}  # on its way or
        # by it now (2026-12-10, cover_1 episode 39: the slot against the stuck pan was no detour candidate)
    if "rope" in T and (_rope_off(S, T) or 0) > P.ARRANGE_ROPE_MM:  # the rope, and what lies by it or on its place
        # (2026-12-10, tests/data/arrange/white_in_notch: the white cube by the rope had to go aside first)
        out.add("rope")
        r, tfp = ap._on(S, "rope"), np.asarray(T["rope"]["footprint_xy"], float)
        out |= {m for m in S if m != "rope" and ap._on(S, m) is not None and min(
            P._gap_mm(tfp, ap._fp(S[m])), P._gap_mm(ap._fp(r), ap._fp(S[m])) if r is not None else np.inf) < ROPE_NEAR_MM}
    return out


def _changes(S0, S1, T) -> bool:
    """Does the scene S1 (where a detour's plan ends) differ from S0 in a way that may help: an object not placed in
    S0 moved DETOUR_MM, or one placed in S0 is set aside (a buffer)? (2026-12-10, play_4 episode 424: with a 1.0
    slack, 11 detours took a placed object aside and back while the white cube and the rope never moved.)"""
    c = lambda S, n: np.asarray(S[n].footprint_xy, float).mean(0) if ap._on(S, n) is not None else None
    for n in [*ap._todo(S0, T), *(["rope"] if "rope" in T else [])]:
        a, b = c(S0, n), c(S1, n)
        if a is None or b is None:
            continue
        placed0 = (_rope_off(S0, T) <= P.ARRANGE_ROPE_MM) if n == "rope" else ap._placed(S0, n, T)
        if not placed0 and np.linalg.norm(b - a) / cf.MM >= DETOUR_MM:
            return True
        if placed0 and n != "rope" and not ap._placed(S1, n, T):
            return True
    return False


def choose(p, T: dict, tried, rule=None):
    """The first move of the best sequence the beam search finds from the scene as seen, or None: the arrange stops.
    First moves are ranked by the best score reached after them; taken is the best one that the robot's own
    Primitives also offer now and that leads MIN_GAIN nearer (2026-12-10: the workers plan from the arm at home, the
    robot from where its arm is; play_3 episode 4: the better first move was not offered, the next one, predicted to
    leave the scene worse, pushed the slot into the pan and took the pan 46 mm off its place for good). `rule` is
    unused (the rule's pick is one of the generators). Nothing found: searched once more per DEEP tier; nothing
    either: the best move leaving the scene at most STALL_SLACK farther (then twice that, then any: a detour), up to
    STALL_MOVES in a row, then None (2026-12-10: with the pan and rope stuck, the search carried the cubes aside and back for 25 moves; the
    tangled scene needed a few detours)."""
    met = p.__dict__.setdefault("_arrange_met", set())
    met.add(key(p.env.states))
    f = lambda S, depth: score(S, T) + MOVE_COST * depth + (REVISIT if key(S) in met else 0.0)
    now = score(p.env.states, T)
    best_met, since = p.__dict__.get("_arrange_best", (np.inf, 0))
    p._arrange_best = (now, 0) if now < best_met - MIN_GAIN else (best_met, since + 1)
    if p._arrange_best[1] >= NO_GAIN_MOVES:
        print(f"arrange search: {NO_GAIN_MOVES} moves without a new best (best {best_met:.2f}, now {now:.2f}): stopping", flush=True)
        return None
    near = p.__dict__.setdefault("_arrange_near", [])
    near.append((_outlines(p.env.states), now))
    offered = {m.label: m for g in _gens(p.env.states, T) for m in _gen(p, T, tried, g)}  # on the robot
    plan = p.__dict__.pop("_arrange_plan", None) or []
    nxt = min(((v, lab) for lab in offered if len(plan) >= 2 and (v := _like(plan[1][0], lab)) is not None), default=(None, None))[1]
    if nxt is not None and _close(_outlines(p.env.states), _outlines(plan[0][1]), PLAN_KEEP_MM) and score(plan[-1][1], T) <= now - MIN_GAIN:
        # the scene about as predicted and the plan still ahead: its next move (or the same move as the robot offers
        # it now) without a new search (2026-12-10, play_3 episode 2: the 5-move plan's first move was done, and the
        # next search, its beam narrow, no longer found the rest; Kei, 2026-12-11, arrange_robot_6: each new plan
        # forgot the last; an exact match of scene and label almost never held on the robot)
        p._arrange_plan = [(nxt, plan[1][1]), *plan[2:]]
        print(f"arrange search: as planned, next {nxt.removeprefix('arrange: ')} ({len(plan) - 2} more)", flush=True)
        if TRACE is not None:
            TRACE.append(dict(start=copy.deepcopy(dict(p.env.states)), beams=[], chosen=nxt))
        return offered[nxt]
    held = None  # a pick of small gain, while the deeper tier is searched (`SMALL_GAIN`)
    for depth_max, beam in ((DEPTH, BEAM), *DEEP):
        beams, firsts, best, leaf = _search(p, T, f, depth_max, beam, met, near[:-1])  # the scene now left out: a short detour stays possible
        ranked = [lab for lab in sorted(firsts, key=firsts.get) if lab in offered]
        pick = next((lab for lab in ranked if best[lab] <= now - MIN_GAIN), None)
        if held is not None and (pick is None or best[pick] >= held[3][held[0]]):  # the deeper search found no better end
            pick, beams, firsts, best, leaf = held
        if pick is None and (depth_max, beam) == ((DEPTH, BEAM), *DEEP)[-1] and p.__dict__.get("_arrange_stalls", 0) < STALL_MOVES \
                and p._arrange_best[1] < NO_GAIN_MOVES - DETOUR_ROOM:  # a detour needs moves left to pay off (2026-12-10,
            # arrange_robot_1's scene on the mock: at 2.18 the last allowed move was a detour to 10.16, and the arrange stopped there)
            mine = _stuck_and_blockers(p, T)  # a detour moves what is stuck or in its way, and changes something: the
            # move itself or its best plan (2026-12-10, white_in_notch: the rope dragged aside, then back in its best plan)
            first = {pa[0]: S1 for pa, S1, _ in (beams[0] if beams else [])}  # no move at all: no beam (play_4 episode 406 crashed, 2026-12-10)
            per = p.__dict__.setdefault("_arrange_detours", {})  # detours per object in this arrange
            useful = lambda lab: _changes(p.env.states, first[lab], T) or _changes(p.env.states, leaf[lab], T)
            for slack in (STALL_SLACK, 2 * STALL_SLACK, np.inf):  # the wider slack only when nothing fits the first
                # (2026-12-10, diag_1 episode 122: the rope along the frame, its end against the placed pan, had no move
                # at all, and the pan aside cost 1.45); any useful one last, rather than stop (play_3 episode 2: the
                # slot's only push took the placed white cube along, +3.0; the cube was carried back after it)
                pick = next((lab for lab in ranked if best[lab] <= now + slack and offered[lab].name in mine and useful(lab)
                             and per.get(offered[lab].name, 0) < DETOURS_PER_OBJECT), None)
                if pick is not None:
                    break
            if pick is not None:
                per[offered[pick].name] = per.get(offered[pick].name, 0) + 1
                p._arrange_stalls = p.__dict__.get("_arrange_stalls", 0) + 1
                print(f"arrange search: nothing gets nearer; detour {p._arrange_stalls} of {STALL_MOVES}", flush=True)
        elif pick is not None:
            p._arrange_stalls = 0
            if now - best[pick] < SMALL_GAIN and (depth_max, beam) != ((DEPTH, BEAM), *DEEP)[-1] and held is None:
                held = (pick, beams, firsts, best, leaf)
                print(f"arrange search: best {best[pick]:.2f} at depth {depth_max} is a small gain (now {now:.2f}): searching deeper", flush=True)
                continue
        if TRACE is not None:
            TRACE.append(dict(start=copy.deepcopy(dict(p.env.states)), beams=copy.deepcopy(beams), chosen=pick))
        if pick is not None:
            break
        print(f"arrange search: nothing {depth_max} moves deep that the robot offers now gets nearer (score {now:.2f}, "
              f"best {min(best.values(), default=np.inf):.2f}, {sum(lab in offered for lab in firsts)} of {len(firsts)} first moves offered)", flush=True)
    else:
        return None
    (fb, db) = firsts[pick]
    better = [lab for lab in firsts if firsts[lab] < firsts[pick] and lab not in offered]
    skipped = len(better)
    at = {path: S for level in beams for path, S, _ in level}
    fv = {pa: v for level in beams for pa, _, v in level}
    path = min((pa for pa in fv if pa[0] == pick), key=lambda pa: (fv[pa], len(pa)))
    p._arrange_plan = [(path[i], at[path[:i + 1]]) for i in range(len(path))]  # (move, scene predicted after it)
    print(f"arrange search: best {fb:.2f} at depth {db}, first move {pick.removeprefix('arrange: ')}"
          + (f" ({skipped} better not offered now: " + "; ".join(lab.removeprefix('arrange: ') for lab in better)[:300] + ")" if skipped else ""), flush=True)
    return offered[pick]
