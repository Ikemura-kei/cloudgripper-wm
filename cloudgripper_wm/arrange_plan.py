"""Arrange planner (Kei, 2026-12-08): the move `Primitives.arrange` makes next to bring the scene to a layout.

tasks_test (2026-12-08) showed why the old one-object-at-a-time order fails: every slot push took the rope and both
cubes along and turned the slot 30 to 60 deg, a rope drag knocked the blue cube 26 mm off its place, and after 10 moves
three objects were still off. A two-move search (tried the same day) could not untangle that scene either: the pan
against the slot, the rope on the frame, no clamp spot for either and every push driving the chain into the frame.
So the usual rearrangement scheme, spread then place (`step`, one move per look):

1. The rope first, roughly (`rope_step`; Kei: a rope moved far disturbs everything it sweeps, and lifted at the top
   height, 22 mm, most of it still drags): moved by its middle when its centre is off, else its ends dragged, until its
   `rope_off_mm` is ROPE_ROUGH_MM. When no grasp fits along it, what is in its way is moved first (a cube carried
   aside, else a push: `room_for_rope`; Kei: clear the objects near the rope first).
2. Place, cleanly: an object off its place whose place is free is taken there by a move that touches nothing else
   (a cube carried; the pan and the slot clamped and slid, then turned; the pan and the slot before the cubes).
   Pushes only when nothing clean is left. An object whose move to its place is refused because of another (named in
   the filter's reasons) gets that one moved aside first (a cube carried aside, put back later).
3. Spread: otherwise the object with the most `_faults` (touching another rigid object, near the frame, lying on
   another's place) gets the aside move (carried, clamped and slid, or pushed ROOM_PUSH_MM) that leaves the scene with
   the fewest faults, ties to the move that touches least; never back where it has been in this arrange.
4. Small rope touch-ups (ROPE_TOUCH_MM) at the end.

ponytail: a move's outcome is the moved object's outline shifted (or turned); what it takes along is counted, not
moved; the look after every move makes up for it."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm import primitives as P

ROPE_ROUGH_MM = 25.0   # 1: the rope placed first to within this (`rope_off_mm`)
ROPE_SHIFT_MM = 10.0   # ... moved by its middle while its centre is this far off, else by its ends
ROPE_TOUCH_MM = 15.0   # 4: rope corrections at most this long
FREE_GAP_MM = 5.0      # spread: a rigid object this far from every other rigid object
FRAME_GAP_MM = P.EDGE_MM + 5  # ... and from the frame
PLACE_GAP_MM = 3.0     # a cube carried to its place: its outline at least this far from every other object
COVER_MM = 8.0         # a place is free when no other rigid object comes this near it (the open tips go down beside
                       # it: tasks_test's scene, the slot 3.3 mm from the white cube's place, no grasp fitted)
CROWD_MM = 30.0        # a cube on the pan that no push takes off: objects this near the pan are moved aside
BACK_MM = 5.0          # an aside move does not take an object back within this of where it was in this arrange
ASIDE = 8              # aside moves: directions
ASIDE_MM = (P.ROOM_PUSH_MM, 2 * P.ROOM_PUSH_MM)  # ... and lengths (25 mm left the slot on the pan's place)
RIGID = ("pan", "slot", "cube_blue", "cube_white")


@dataclass
class Move:
    label: str
    run: Callable[[], bool]
    states: dict                 # the predicted scene after it
    name: str = ""
    kind: str = ""               # "place", "turn", "aside", "push_place"
    touches: list = field(default_factory=list)  # other objects it takes along


PAN_TURN_MAX_DEG = 45.0  # the pan turned at most this much per move (`moves`)


def _on(S, n):
    s = S.get(n)
    return s if s is not None and s.status == "on_glass" and getattr(s, "footprint_xy", None) is not None else None


def _fp(s) -> np.ndarray:
    return np.asarray(s.footprint_xy, float)


def _shifted(S, moves: dict) -> dict:
    """S with each named object's outline and centre moved: {name: vector} or {name: callable(footprint) -> footprint}."""
    out = dict(S)
    for n, v in moves.items():
        s = copy.copy(S[n])
        fp = _fp(s)
        s.footprint_xy = v(fp) if callable(v) else fp + v
        s.xy = np.asarray(s.footprint_xy).mean(0) if callable(v) else np.asarray(s.xy, float) + v
        out[n] = s
    return out


def _off(S, n, T) -> tuple[float, float]:
    """(mm from its place, deg turned from it; 0 for the cubes); inf when not on the glass."""
    s = _on(S, n)
    if s is None:
        return np.inf, 0.0
    d = float(np.linalg.norm(np.subtract(T[n]["xy"], s.xy)) / cf.MM)
    deg = P.turn_error_deg(s.footprint_xy, T[n]["footprint_xy"]) if n in ("slot", "pan") else 0.0
    return d, ((deg + 90) % 180 - 90 if n == "slot" else deg)  # the slot is the same turned 180 deg (Slot.stl)


def _todo(S, T):
    return [n for n in RIGID if n in S and T.get(n, {}).get("status") == "on_glass"]


def tol_mm(S, n, T) -> float:
    """How near its place rigid object n must be to count as placed: ARRANGE_TOL_MM, or ARRANGE_CROWD_TOL_MM while a
    rigid neighbour lies more than ARRANGE_GAP_SLACK_MM nearer it than in the layout T (each within the tolerance,
    the two together can close a gap the task's grasps need)."""
    s = _on(S, n)
    if s is None or n not in T:
        return P.ARRANGE_TOL_MM
    for m in RIGID:
        o = _on(S, m)
        if m == n or o is None or T.get(m, {}).get("status") != "on_glass":
            continue
        want = P._gap_mm(np.asarray(T[n]["footprint_xy"], float), np.asarray(T[m]["footprint_xy"], float))
        if P._gap_mm(np.asarray(s.footprint_xy, float), np.asarray(o.footprint_xy, float)) < want - P.ARRANGE_GAP_SLACK_MM:
            return P.ARRANGE_CROWD_TOL_MM
    return P.ARRANGE_TOL_MM


def _placed(S, n, T) -> bool:
    d, deg = _off(S, n, T)
    return d <= tol_mm(S, n, T) and abs(deg) <= P.ARRANGE_TURN_DEG


def _covered(S, n, T) -> list:
    """The objects (the rope aside) lying on `n`'s place."""
    tfp = np.asarray(T[n]["footprint_xy"], float)
    return [m for m in S if m not in (n, "rope") and _on(S, m) is not None and P._gap_mm(tfp, _fp(S[m])) < COVER_MM]


def _faults(p, S, T, n) -> int:
    """What keeps rigid object `n` (off its place) from being moved cleanly: touching another rigid object, near the
    frame, lying on the place of another object still off its own."""
    s = _on(S, n)
    if s is None or _placed(S, n, T):
        return 0
    fp = _fp(s)
    others = [m for m in RIGID if m != n and _on(S, m) is not None]
    return (any(P._gap_mm(fp, _fp(S[m])) < FREE_GAP_MM for m in others)
            + (p._edge_mm(n, s) < FRAME_GAP_MM)
            + sum(P._gap_mm(fp, np.asarray(T[m]["footprint_xy"], float)) < COVER_MM for m in _todo(S, T) if m != n and not _placed(S, m, T)))


def _free_place(p, S, T, n):
    """The shortest shift (x, y) that puts rigid object `n` FREE_GAP_MM from every other rigid object, COVER_MM from
    the places of the others still off theirs and FRAME_GAP_MM from the frame, or None (a 5 mm grid over the glass)."""
    fp = _fp(S[n])
    x0, y0, x1, y1 = cf.GLASS
    others = [_fp(S[m]) for m in RIGID if m != n and _on(S, m) is not None]
    places = [np.asarray(T[m]["footprint_xy"], float) for m in _todo(S, T) if m != n and not _placed(S, m, T)]
    g = np.arange(-60, 61, 5) * cf.MM
    for v in sorted(((a, b) for a in g for b in g), key=lambda v: np.hypot(*v)):
        q = fp + v
        if q[:, 0].min() - x0 < FRAME_GAP_MM * cf.MM or x1 - q[:, 0].max() < FRAME_GAP_MM * cf.MM \
                or q[:, 1].min() - y0 < FRAME_GAP_MM * cf.MM or y1 - q[:, 1].max() < FRAME_GAP_MM * cf.MM:
            continue
        if all(P._gap_mm(q, o) >= FREE_GAP_MM for o in others) and all(P._gap_mm(q, t) >= COVER_MM for t in places):
            return np.array(v)
    return None


def _swept(S, n, v) -> list:
    """The objects `n`'s outline meets on its way along v (other than itself)."""
    fp = _fp(S[n])
    return [m for m in S if m != n and _on(S, m) is not None
            and min(P._gap_mm(fp + k * v, _fp(S[m])) for k in (0.25, 0.5, 0.75, 1.0)) < cf.CONTACT_MM]


def _fits_at(p, n, S2) -> bool:
    """Can cube `n` be put down where it is in S2: its outline PLACE_GAP_MM from every other object and the open tips
    let down beside it there (as `place` will lower them)?"""
    fp = _fp(S2[n])
    if any(P._gap_mm(fp, _fp(o)) < PLACE_GAP_MM for m, o in S2.items() if m != n and _on(S2, m) is not None):
        return False
    S0, p.env.states = p.env.states, S2
    try:
        return any(p._lower(*sp).allowed for sp in p._grasp_spots(n, S2[n], lift=True))
    finally:
        p.env.states = S0


def _slot_carry(p, S, n, s, xy, deg):
    """(grasp spot, predicted scene) of carrying the slot to centre xy, turned deg: the first spot whose tips can go
    down now and, the slot held, be let down (to the height it was taken at) and opened at the aim `carry_to` takes, as
    `place` checks it; None: no spot fits."""
    for c, th, g in p._grasp_spots(n, s, lift=True):
        if not p._lower(c, th, g).allowed:
            continue
        tips, rot = p._carry_aim(n, s, c, cf.rot_for(th), xy, deg)
        a = float(cf.turned(rot)) - float(cf.turned(cf.rot_for(th)))
        S2 = _shifted(S, {n: lambda fp, c=c, a=a, tips=tips: (fp - c) @ P._rot2(a).T + tips})
        fp = _fp(S2[n])
        if any(P._gap_mm(fp, _fp(o)) < PLACE_GAP_MM for m, o in S2.items() if m != n and _on(S2, m) is not None):
            continue
        S0, H0, p.env.states, p.env.held = p.env.states, p.env.held, S2, [n]
        try:
            fits = p._lets_down(tips, rot, p._down_z(c, th, g))
        finally:
            p.env.states, p.env.held = S0, H0
        if fits:
            return (c, th, g), S2
    return None


def moves(p, T, tried, n, aside: bool, tol=None) -> list[Move]:
    """The moves of rigid object `n` the filter allows now: towards its place (and its turn), or aside (`aside`).
    `tried(label)`: True for a move not to plan again. tol: (mm, deg) below which it is not moved toward its place or
    turned (default `tol_mm`, ARRANGE_TURN_DEG; the polish passes tighter ones)."""
    S = p.env.states
    tol_d, tol_deg = tol or (tol_mm(S, n, T), P.ARRANGE_TURN_DEG)
    s = _on(S, n)
    if s is None:
        return []
    d, deg = _off(S, n, T)
    goal = np.asarray(T[n]["xy"], float)
    to = goal - np.asarray(s.xy, float)
    out = []
    if aside:
        dirs = [(np.array([np.cos(t), np.sin(t)]), mm, "aside") for t in np.arange(ASIDE) * 2 * np.pi / ASIDE for mm in ASIDE_MM]
        free = _free_place(p, S, T, n)  # a swap (each on the other's place) needs one parked clear of all places
        if free is not None and np.linalg.norm(free) > 0:
            mm = np.linalg.norm(free) / cf.MM
            dirs += [(free / np.linalg.norm(free), k, "aside") for k in sorted({min(mm, P.ARRANGE_MOVE_MM), mm / 2})]
    else:
        # the whole way, or short of it (within the tolerance, or half): a full push of the slot back took the rope and
        # a cube along against the frame, 15 of its 20 mm fitted (push_slot, 2026-12-08)
        dirs = [(to / np.linalg.norm(to), mm, "place") for mm in sorted({min(d, P.ARRANGE_MOVE_MM), max(d - 10, 5.0), d / 2}, reverse=True)] \
            if d > tol_d else []
    ok_frame = lambda S2: p._edge_mm(n, S2[n]) >= P.EDGE_MM
    clamp = next(((c, th, g) for c, th, g in p._grasp_spots(n, s, lift=False) if p._lower(c, th, g).allowed), None)
    seen = [*getattr(p, "_arrange_seen", {}).get(n, []), np.asarray(s.xy, float)]  # nor where it is: a search worker
    # plans with that rule, and a robot offering 2 and 5 mm asides cut the 25 mm ones the search chose from its best
    # PER_GROUP (2026-12-10, tests/data/arrange/white_in_notch: "better not offered now", then stuck)
    for u, mm, kind in dirs:
        v = u * mm * cf.MM
        if kind == "aside" and any(np.linalg.norm(np.asarray(s.xy, float) + v - q) < BACK_MM * cf.MM for q in seen):
            continue  # back where it was in this arrange (the pan slid aside one way and back, 2026-12-08)
        deg_s = f"{np.degrees(np.arctan2(u[1], u[0])):.0f} deg"
        if clamp is not None and not (kind == "place" and n in P.PLAY_CARRY):  # a cube is carried to its place
            label = f"arrange: sliding {n} {mm:.0f} mm at {deg_s} ({kind})"
            c, th, g = clamp
            rot = cf.rot_for(th)
            down = [*p._cmd(c, rot).values(), 0.0, rot, p.closed]
            if not tried(label) and not p._shoves_along(n, u, mm, S) and cf.check(down, [*p._cmd(np.asarray(c) + v, rot).values(), 0.0, rot, p.closed], S, [n]).allowed:
                S2 = _shifted(S, {n: v})
                if ok_frame(S2):
                    out.append(Move(label, lambda u=u, mm=mm: p.slide(n, u, mm), S2, n, kind, _swept(S, n, v)))
        label = f"arrange: pushing {n} {mm:.0f} mm at {deg_s} ({kind})"
        plan = None if tried(label) else p._push_plan(n, u, mm, say=False)
        if plan is not None and n in P.PLAY_CARRY and plan[3] == P.OVER_ROPE_TIP_MM:  # no cube pushed over the rope
            plan = None  # (demos_1, 2026-12-11: at 10.5 mm the tips passed over the blue cube three times; at 9 they
            # caught the rope, arrange_robot_7): it is carried or pushed another way
        if plan is not None and not p._push_why(n, plan):
            rot, start, end, tip = plan
            z = P.z_for_tip(tip)
            ig = ("rope",) if tip == P.OVER_ROPE_TIP_MM else ()  # over the rope (Primitives.push)
            chain = [m for m in cf.check([*p._cmd(start, rot).values(), z, rot, p.closed], [*p._cmd(end, rot).values(), z, rot, p.closed], S, ignore=ig).pushed if m != n]
            S2 = _shifted(S, {n: v})
            if ok_frame(S2):
                out.append(Move(label, lambda u=u, mm=mm: p.push(n, u, mm), S2, n, "push_" + kind, chain))
    if n in P.PLAY_CARRY and any(p._lower(*sp).allowed for sp in p._grasp_spots(n, s, lift=True)):
        if aside:
            avoid = [np.asarray(T[m]["footprint_xy"], float) for m in _todo(S, T) if m != n]
            spot = p._free_spot(n, avoid=avoid)
            label = f"arrange: carrying {n} aside to {np.round(spot, 3) if spot is not None else None}"
            if spot is not None and not tried(label):
                out.append(Move(label, lambda spot=spot: p.pick_place(n, spot), _shifted(S, {n: spot - np.asarray(s.xy, float)}), n, "aside"))
        elif d > tol_d:
            label = f"arrange: carrying {n} to its place"
            if not tried(label) and _fits_at(p, n, _shifted(S, {n: to})):
                out.append(Move(label, lambda: p.pick_place(n, goal), _shifted(S, {n: to}), n, "place"))
    if n == "slot":  # carried (Kei, 2026-12-11: the slot can be carried too; slot_carry_1): to its place, turned on
        # the way, or aside to a spot clear of the other places (Kei: slot and pan on each other's place, one parked)
        free = _free_place(p, S, T, n) if aside else None
        for kind, to_xy, turn in ([("place", goal, deg)] if d > tol_d or abs(deg) > tol_deg else []) if not aside else \
                ([("aside", np.asarray(s.xy, float) + free, 0.0)] if free is not None and np.linalg.norm(free) > 0 else []):
            label = f"arrange: carrying {n} to its place, turned {turn:.0f} deg" if kind == "place" else \
                f"arrange: carrying {n} aside to {np.round(to_xy, 3)}"
            if not tried(label) and (m := _slot_carry(p, S, n, s, to_xy, turn)) is not None:
                sp, S2 = m
                out.append(Move(label, lambda sp=sp, to_xy=to_xy, turn=turn: p.carry_to(n, to_xy, turn, spot=sp), S2, n, kind))
    if not aside and n in ("slot", "pan") and abs(deg) > tol_deg:  # wherever it is: by its place the room may
        # be gone (layout C: the slot along the rope, both clamp spots on the rope); no clamp spot: the grasp makes room
        # first (`_unblock`: the rope dragged away, put back by the touch-ups)
        if n == "pan":  # a big turn slips in the clamp (demos_1, 2026-12-11: the gripper turned 87 deg, the pan 18): in parts
            deg = float(np.clip(deg, -PAN_TURN_MAX_DEG, PAN_TURN_MAX_DEG))
        label = f"arrange: turning {n} {deg:.0f} deg" + ("" if clamp is not None else ", room made first")
        t = np.radians(deg)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        o = _fp(s).mean(0)
        S2 = _shifted(S, {n: lambda fp: (fp - o) @ R.T + o})
        clear = all(P._gap_mm(_fp(S2[n]), _fp(S[m])) >= P.TURN_CLEAR_MM for m in S if m not in (n, "rope") and _on(S, m) is not None)
        if not tried(label) and clear and ok_frame(S2):
            out.append(Move(label, lambda: p.turn(n, deg), S2, n, "turn"))
    return out


EXACT_GAIN = 0.9  # exact_move: the scene's score (arrange_search.score) must fall by this much: the object's own term (at least 1) gone, nothing else worse


def exact_move(p, T, tried) -> Move | None:
    """One move that puts a rigid object right onto its place, taken before any search (Kei, 2026-12-14: the search
    moved a cube aside and back when it could be carried there at once): of the carries to the place that the filter
    allows now (the cubes, the slot turned on the way; `moves`' "place" moves), the one leaving the scene's score lowest,
    when it falls by EXACT_GAIN (the object placed, no other object's cost higher). None: the search decides."""
    from cloudgripper_wm.arrange_search import score
    S = p.env.states
    now, best = score(S, T), None
    for n in RIGID:
        if _on(S, n) is None or T.get(n, {}).get("status") != "on_glass":
            continue
        if any(f" {n} " in label and "(aside)" in label for label, _ in (p._done or [])):  # moved aside by the search
            continue  # this arrange: not undone (bank_a white_into_slot ep 18, 2026-12-14: slot pushed aside, carried back, slid aside, ...)
        for m in moves(p, T, tried, n, False):
            if m.kind == "place" and m.label.startswith("arrange: carrying") and (sc := score(m.states, T)) <= now - EXACT_GAIN \
                    and (best is None or sc < best[0]):
                best = (sc, m)
    return None if best is None else best[1]


def step(p, T, tried) -> Move | None:
    """The next rigid move: place cleanly, else spread, else place by a push; None when nothing helps."""
    S = p.env.states
    seen = p.__dict__.setdefault("_arrange_seen", {})
    for n in RIGID:
        if _on(S, n) is not None:
            seen.setdefault(n, []).append(np.asarray(S[n].xy, float))
    off = [n for n in _todo(S, T) if not _placed(S, n, T)]
    if not off:
        return None
    # 2: place an object whose place is free, by a move that takes nothing along (the rope aside)
    # The pan and the slot before the cubes, by a push if nothing cleaner (a cube is easily carried aside and back;
    # placed first it is in their way: push_slot's slot back, 2026-12-08)
    rigid_touch = lambda m: any(x != "rope" for x in m.touches)
    pushes = []
    for big in (True, False):
        for n in off:
            if (n in P.PLAY_CARRY) == big:
                continue
            ms = moves(p, T, tried, n, aside=False)
            if _covered(S, n, T):  # its place taken: only a turn (it checks its own room)
                ms = [m for m in ms if m.kind == "turn"]
            clean = [m for m in ms if not m.kind.startswith("push") and not rigid_touch(m)]
            if clean:  # a turn first (the room for it may be gone by the place), else the carry or slide nearest the place
                return min(clean, key=lambda m: (m.kind != "turn", _off(m.states, n, T)[0] + 0.1 * len(m.touches)))
            pushes += [m for m in ms if m.kind.startswith("push") and not rigid_touch(m)]
        if big and pushes:
            return min(pushes, key=lambda m: _off(m.states, m.name, T)[0])
    # a place push that takes no other rigid object along (the slot turns under pushes: last)
    if pushes:
        return min(pushes, key=lambda m: _off(m.states, m.name, T)[0])
    # a cube in the way of an object's move to its place (its push or its clamp): carried aside first, put back later
    # (Kei, 2026-12-08: plan which object to move first; push_slot's slot back blocked by the blue cube's place)
    for n in off:
        if _covered(S, n, T):
            continue
        own = None
        for b in _blockers(p, S, T, n):
            # a placed object is moved for another only when that one has no move of its own (white_into_slot on the
            # mock, 2026-12-08: the placed slot was pushed off for the cube beside it, and the rope then kept it off)
            if _placed(S, b, T) and (own := own if own is not None else moves(p, T, tried, n, aside=True)):
                continue
            ms = moves(p, T, tried, b, aside=True)
            carry = [m for m in ms if m.label.startswith(f"arrange: carrying {b} aside")]
            if carry:
                return carry[0]
            # the pan or the slot (or a cube with no carry): the aside move leaving it farthest from n, taking no
            # other rigid object along (the white cube wedged between the pan and the rope, 2026-12-08)
            ms = [m for m in ms if not any(x not in ("rope", n) for x in m.touches)]
            if ms:
                return max(ms, key=lambda m: (P._gap_mm(_fp(m.states[b]), _fp(S[n])), not m.kind.startswith("push")))
    # a place taken by another object off its own (a swap: each on the other's place, or a chain): the one on it
    # parked off it, on no place still to fill, taken even when the faults do not drop (the buffer of rearrangement
    # planning; roomy layout 2026-12-08: 6 of 21 stuck arranges were such cycles, spread found no move that lowered
    # the faults). The move freeing the place most, and touching no other rigid object, first; carries before pushes.
    places = lambda m: [np.asarray(T[k]["footprint_xy"], float) for k in off if k != m]
    for n in sorted(off, key=lambda n: n in P.PLAY_CARRY):
        tfp = np.asarray(T[n]["footprint_xy"], float)
        for b in [b for b in _covered(S, n, T) if b in off]:
            gap0 = P._gap_mm(tfp, _fp(S[b]))
            ms = [m for m in moves(p, T, tried, b, aside=True) if not any(x not in ("rope", b) for x in m.touches)]
            score = lambda m: (P._gap_mm(tfp, _fp(m.states[b])) >= COVER_MM,
                               -sum(P._gap_mm(_fp(m.states[b]), q) < COVER_MM for q in places(b)),
                               m.label.startswith("arrange: carrying"), not m.kind.startswith("push"),
                               P._gap_mm(tfp, _fp(m.states[b])))
            ms = [m for m in ms if P._gap_mm(tfp, _fp(m.states[b])) > gap0 + 1]
            if ms:
                return max(ms, key=score)
    # 3: spread: the object with the most faults, the aside move leaving the fewest
    total = lambda S2: sum(_faults(p, S2, T, m) for m in off)
    now = total(S)
    for n in sorted(off, key=lambda n: -_faults(p, S, T, n)):
        if not _faults(p, S, T, n) and not _covered(S, n, T):
            continue
        ms = moves(p, T, tried, n, aside=True)
        # what stands on the place of another object off its own counts as a fault too (moved off it: one fewer)
        ms = [(total(m.states), m.kind.startswith("push"), len([x for x in m.touches if x != "rope"]), len(m.touches), i, m) for i, m in enumerate(ms)]
        best = min(ms, default=None)
        if best is not None and best[0] < now:
            return best[-1]
    # a cube with no move, the rope against it or on its place: the rope dragged away from both (rope_end_to_spot on
    # the mock, 2026-12-08: the drag knocked the white cube 17 mm off and lay on its place); the touch-ups put it back
    rope = _on(S, "rope")
    for n in off:
        s = _on(S, n)
        if n not in P.PLAY_CARRY or s is None or rope is None or moves(p, T, tried, n, aside=False):
            continue
        tfp = np.asarray(T[n]["footprint_xy"], float)
        if min(P._gap_mm(_fp(s), _fp(rope)), P._gap_mm(tfp, _fp(rope))) < COVER_MM:
            at = (np.asarray(s.xy, float) + np.asarray(T[n]["xy"], float)) / 2
            label = f"arrange: making room for {n}, dragging the rope away from it"
            if not tried(label):
                return Move(label, lambda at=at: p.rope_drag(0, (P.ROOM_PUSH_MM * cf.MM, 0.0), away_from=at), S, "rope", "aside")
    # no clamp spot and no push: slid anyway, its grasp makes room first (`_unblock`; the rope against the pan)
    for n in off:
        if _covered(S, n, T) or n in P.PLAY_CARRY:
            continue
        s, (d, _) = _on(S, n), _off(S, n, T)
        if s is None or d <= tol_mm(S, n, T):
            continue
        to = np.asarray(T[n]["xy"], float) - np.asarray(s.xy, float)
        u, mm = to / np.linalg.norm(to), min(d, P.ARRANGE_MOVE_MM)
        label = f"arrange: sliding {n} {mm:.0f} mm towards its place, room made first"
        if not tried(label):
            return Move(label, lambda n=n, u=u, mm=mm: p.slide(n, u, mm), S, n, "place")
    return None


def _blockers(p, S, T, n) -> list:
    """The rigid objects named in why `n`'s push towards its place, its clamp spots and (a cube) its grasp spots are
    refused; cubes first."""
    s, (d, _) = _on(S, n), _off(S, n, T)
    if s is None or d <= tol_mm(S, n, T):
        return []
    to = np.asarray(T[n]["xy"], float) - np.asarray(s.xy, float)
    spots = p._grasp_spots(n, s, lift=False) + (p._grasp_spots(n, s, lift=True) if n in P.PLAY_CARRY else [])
    why = [p._lower(c, th, g).reason for c, th, g in spots]
    plan = p._push_plan(n, to / np.linalg.norm(to), min(d, P.ARRANGE_MOVE_MM), say=False)
    why += [] if plan is None else [p._push_why(n, plan)]
    return [c for c in (*P.PLAY_CARRY, "slot", "pan") if c != n and _on(S, c) is not None and any(c in w for w in why)]


def room_for_stack(p, cube: str, tried) -> Move | None:
    """A cube on the pan that no push takes off (`_off_pan_plan`: it would land at the frame or on another object):
    the aside move of a rigid object within CROWD_MM of the pan after which a push fits, the one taking least along
    (diag_1 episode 55's scene)."""
    S = p.env.states
    pan = _on(S, "pan")
    if pan is None:
        return None
    best = None
    for n in RIGID:
        if n in ("pan", cube) or _on(S, n) is None or P._gap_mm(_fp(S[n]), _fp(pan)) > CROWD_MM:
            continue
        for m in moves(p, {**{k: {"xy": S[k].xy, "footprint_xy": S[k].footprint_xy, "status": "on_glass"} for k in RIGID if _on(S, k)}}, tried, n, aside=True):
            S0, p.env.states = p.env.states, m.states
            try:
                fits = not isinstance(p._off_pan_plan(cube), str)
            finally:
                p.env.states = S0
            key = (m.kind.startswith("push"), len(m.touches))
            if fits and (best is None or key < best[0]):
                best = (key, m)
    rope = _on(S, "rope")
    if best is None and rope is not None and P._gap_mm(_fp(rope), _fp(pan)) <= CROWD_MM:  # the rope dragged away from the pan
        at = np.asarray(pan.xy, float)
        d = _fp(rope).mean(0) - at
        S2 = _shifted(S, {"rope": d / max(np.linalg.norm(d), 1e-9) * P.ROOM_PUSH_MM * cf.MM})
        label = f"arrange: making room off the pan, dragging the rope away from it"
        S0, p.env.states = p.env.states, S2
        try:
            fits = not isinstance(p._off_pan_plan(cube), str)
        finally:
            p.env.states = S0
        if fits and not tried(label):
            return Move(label, lambda: p.rope_drag(0, (P.ROOM_PUSH_MM * cf.MM, 0.0), away_from=at), S2, "rope", "aside")
    return None if best is None else best[1]


def room_for_rope(p, tried) -> Move | None:
    """No grasp fits anywhere along the rope: a cube in the way carried aside (after which a grasp fits), else a
    push of what is under the tips (`_rope_room`)."""
    S = p.env.states
    reasons = p._rope_spot(0)
    if not isinstance(reasons, list):
        return None
    names = {m for r in reasons if "onto " in r for m in r.split("onto ", 1)[1].split(", ") if m != "rope"}
    for n in sorted(names & set(P.PLAY_CARRY)):
        s = _on(S, n)
        spot = None if s is None else p._free_spot(n)
        label = f"arrange: making room on the rope, carrying {n} aside to {np.round(spot, 3) if spot is not None else None}"
        if spot is not None and not tried(label) and not isinstance(p._rope_spot(0, _shifted(S, {n: spot - np.asarray(s.xy, float)})), list):
            return Move(label, lambda n=n, spot=spot: p.pick_place(n, spot), S, n, "aside")
    room = p._rope_room(reasons, 0)
    if room is not None:
        label = f"arrange: making room on the rope, pushing {room[0]}"
        if not tried(label):
            return Move(label, lambda: p.push(room[0], room[1], P.ROOM_PUSH_MM), S, room[0], "aside")
    return None


def rope_step(p, T, tried, cap_mm: float, room: bool = True) -> Move | None:
    """One rope move toward its place: by its middle while its centre is ROPE_SHIFT_MM off, else its ends
    (`_rope_shape_move`); at most cap_mm. `room`: when no grasp fits along it, move what is in the way (not for the
    touch-ups at the end: that pushed the placed slot away again)."""
    S = p.env.states
    s = _on(S, "rope")
    if s is None or "rope" not in T:
        return None
    if isinstance(p._rope_spot(0), list):
        return room_for_rope(p, tried) if room else None
    tfp = np.asarray(T["rope"]["footprint_xy"], float)
    c = tfp.mean(0) - _fp(s).mean(0)
    mm = np.linalg.norm(c) / cf.MM
    if mm > ROPE_SHIFT_MM:
        v = c * min(1.0, cap_mm / mm)
        label = f"arrange: moving the rope {min(mm, cap_mm):.0f} mm by its middle"
        if not tried(label):
            mid = _fp(s).mean(0)
            return Move(label, lambda: p.rope_drag(0, tuple(v), near=mid), S, "rope", "rope")
    lr = p._rope_shape_move(tfp, cap_mm)
    return None if lr is None or tried(lr[0]) else Move(lr[0], lr[1], S, "rope", "rope")
