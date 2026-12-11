"""The mock scene as the primitives' model (moved from scripts/debug/reset_replay.py, 2026-12-09): `follow` makes a
mock env's scene move with what the primitives do; `sim` builds such a scene and its Primitives. Used offline
(reset_replay, task_cycle, tests) and by the arrange search (`arrange_search`: rollouts in the mock)."""
from __future__ import annotations

import math
import contextlib
import copy
from types import SimpleNamespace

import cv2
import numpy as np

from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm.primitives import CUBE_MM, ROPE_CARRY_SHARE, ROPE_ON_FRAME_MM, ROPE_SHARE, Primitives, _gap_mm, _pan_handle, _rect_angle, turn_result

ROPE_SEG_MM = 3.0  # the rope as a chain along its centre line, links this long (2026-12-09; was its outline's points,
# each moved by exp(-distance / 50 mm) of the drag: few, far-apart outline points made the rope a triangle, and the
# arrange search placed the pan and slot on it)


def rope_line(fp) -> np.ndarray | None:
    """The rope's centre line from end 0 to end 1 (`_rope_path`, which starts ROPE_END_MM in from each end: carried on
    to the ends along the end directions), resampled every ROPE_SEG_MM; None when no path is found."""
    from cloudgripper_wm.primitives import ROPE_END_MM, _rope_path
    path = _rope_path(fp, 0)
    if len(path) < 2:
        return None
    q = np.array([pt for _, pt, _ in path], float)
    ext = lambda a, b: a + (a - b) / max(np.linalg.norm(a - b), 1e-9) * ROPE_END_MM * cf.MM
    q = np.vstack([ext(q[0], q[1]), q, ext(q[-1], q[-2])])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.arange(0, d[-1] + 1e-12, ROPE_SEG_MM * cf.MM)
    return np.c_[np.interp(t, d, q[:, 0]), np.interp(t, d, q[:, 1])]


def rope_outline(line: np.ndarray, width: float) -> np.ndarray:
    """The outline of a rope `width` wide (robot units) along `line`; of several pieces, the largest (2026-12-10:
    play_4 episode 470's rope after a carry buffered to a MultiPolygon and the arrange crashed)."""
    from shapely.geometry import LineString
    line = np.asarray(line, float)
    g = LineString(line[np.isfinite(line).all(1)]).buffer(width / 2, quad_segs=4)
    g = max(getattr(g, "geoms", [g]), key=lambda q: q.area)
    return np.asarray(g.exterior.coords, float)[:-1]


ROPE_WALL_MM = 1.5  # the frame stops the rope's outline this far beyond the glass's edge (robot20 recordings, 2026-12-10:
# the tracker's rope outline reaches 1.6 mm beyond it at the 99th percentile, 3.1 at most; from below, a part on the frame
# is not seen)
ROPE_WIDTH_MM = 8.0  # the rope's thickness, for the wall


def walled(line: np.ndarray, g: int, wall_mm: float = ROPE_WALL_MM) -> np.ndarray:
    """The rope's centre line with the frame as a wall (Kei, 2026-12-10: the rope bends only where the frame stops it):
    links whose outline would pass ROPE_WALL_MM beyond the glass's edge are put back on the wall, then the link lengths restored outward
    from the grasped link g, each put back again (3 passes): the part at the frame slides along it and bends there."""
    x0, y0, x1, y1 = cf.GLASS
    w = (wall_mm - ROPE_WIDTH_MM / 2) * cf.MM
    lo, hi = np.array([x0 - w, y0 - w]), np.array([x1 + w, y1 + w])
    if np.all((line >= lo) & (line <= hi)):
        return line
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    out = np.clip(line, lo, hi)
    for _ in range(3):
        _relink(out, g, seg, lo, hi)
    return out


def _relink(q: np.ndarray, g: int, seg: np.ndarray, lo=None, hi=None) -> np.ndarray:
    """q's link lengths put back to `seg` outward from link g, in place, each point kept within [lo, hi] when given
    (plain floats: per-point numpy calls were 12% of an arrange search, 2026-12-11)."""
    pts, s = q.tolist(), seg.tolist()
    for rng, prev in ((range(g + 1, len(pts)), -1), (range(g - 1, -1, -1), 1)):
        for i in rng:
            (px, py), (x, y), n = pts[i + prev], pts[i], s[i - 1] if prev == -1 else s[i]
            ex, ey = x - px, y - py
            r = max(math.sqrt(ex * ex + ey * ey), 1e-12)  # as np.linalg.norm, bit for bit (** 0.5 is not)
            x, y = px + ex / r * n, py + ey / r * n
            if lo is not None:
                x, y = min(max(x, lo[0]), hi[0]), min(max(y, lo[1]), hi[1])
            pts[i] = [x, y]
    q[:] = pts
    return q


def rope_shove(line: np.ndarray, g: int, v) -> np.ndarray:
    """The rope as one stiff piece (Kei, 2026-12-10: the real rope hardly bends unless the frame stops it) moved so
    that link g goes by v, turned about it by the angle (2 deg steps, up to 90 either way) with the least sliding
    along the glass (the links' travel summed: quasi-static, even friction)."""
    c, v = line[g], np.asarray(v, float)
    def turned(t):
        return (line - c) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + c
    t = min(np.radians(np.arange(-90, 91, 2)), key=lambda t: np.linalg.norm(turned(t) + v - line, axis=1).sum())
    return walled(turned(t) + v, g)


def rope_drag(line: np.ndarray, g: int, v) -> np.ndarray:
    """The rope dragged at link g by the gripper's travel v: `rope_shove` by ROPE_SHARE of v. Recorded drags on robot20
    (235, 2026-12-10; scripts/debug/rope_model_check.py): chamfer to the rope seen after, median 3.5 mm, 90th
    percentile 7.4 mm (unmoved 7.2 / 12.6; the bending chain it replaces 3.4 / 8.0, but that wound the rope round the
    pan over many planned moves; the best stiff fit, 1.8 / 3.4, says the rope does keep its shape).

    The frame stops it (`walled`).

    ponytail: the real rope can ride onto the 6.25 mm frame (prim_40); here it never does"""
    return rope_shove(line, g, ROPE_SHARE * np.asarray(v, float))


ROPE_STOPS = ("slot", "pan")  # a rope dragged along the glass does not pass through these (Kei, 2026-12-10,
# arrange_robot_2: the one-jump model put the rope at its end pose and only then pushed out what it lay on, so a drag
# took it across the slot and the pan to their far side; on the robot the slot stopped it); cubes it pushes ahead
TURN_SQUEEZE_MM = 2.0  # an object turned, pushed or slid this deep into the rope (pushed out as far as it goes): a turn fails, a push or slide stops there
ROPE_STEP_MM = 2.0  # the drag followed this much of the grasp's travel at a time
ROPE_STEP_TURNS = np.radians(np.arange(-6, 6.01, 0.25))  # each step's turns about the grasp (`rope_step`)


def rope_walls(scene: dict, held, width: float, skip=()) -> list:
    """The ROPE_STOPS objects on the glass (not held, not in `skip`), each grown by the rope's half width, as paths."""
    from matplotlib.path import Path as MPath
    from shapely.geometry import Polygon
    return [MPath(np.asarray(Polygon(np.asarray(s.footprint_xy, float)).buffer(width / 2).exterior.coords))
            for m, s in scene.items() if m in ROPE_STOPS and m not in skip and _on(s) and m not in held]


def rope_step(line: np.ndarray, g: int, d, walls: list) -> np.ndarray | None:
    """One small step of the stiff rope: link g moved by d and the rope turned about it (ROPE_STEP_TURNS) by the angle
    with the least sliding along the glass (as `rope_shove`); links that step would take into a wall (`rope_walls`)
    are held where they were and the link lengths restored outward from g: the rope bends round the contact, as at the
    frame (`walled`). None when link g itself would go in. A link already inside one (the tracker's outlines touch)
    is held only when it would go toward the object's middle (2026-12-10: moving freely, a drag took the rope 6 mm into
    the slot). Recorded drags (2026-12-10, chamfer median / 90th pct): this 3.5 / 8.3 mm; the free turn that
    takes no link in first (the rope swung about the contact), bending only when none: 3.7 / 9.4; up to 30 deg, no
    bending: 4.1 / 11.8."""
    c, d = line[g], np.asarray(d, float)
    co, si = np.cos(ROPE_STEP_TURNS), np.sin(ROPE_STEP_TURNS)
    qs = np.matmul(line - c, np.stack([np.stack([co, si], -1), np.stack([-si, co], -1)], 1)) + c + d  # (turns, links, 2)
    best = qs[int(np.argmin(np.linalg.norm(qs - line, axis=2).sum(1)))]  # the turn that slides it least
    inside = [w.contains_points(line) for w in walls]
    deeper = lambda q, w: np.einsum("ij,ij->i", q - line, w.vertices.mean(0) - line) > 0  # toward its middle
    into = lambda q: np.any([w.contains_points(q) & (~i | deeper(q, w)) for w, i in zip(walls, inside)], axis=0) if walls else np.zeros(len(q), bool)
    q = best.copy()
    stuck = into(q)
    if stuck[g]:
        return None
    q[stuck] = line[stuck]
    return _relink(q, g, np.linalg.norm(np.diff(line, axis=0), axis=1))


def rope_drag_through(scene: dict, held, line: np.ndarray, width: float, g: int, v, push_out) -> np.ndarray:
    """`rope_drag` followed along the way, ROPE_STEP_MM of the grasp's travel at a time (`rope_step`, the frame as a
    wall after each: `walled`); `push_out()` after each step pushes what the rope then lies on. Stops where no step is
    free (the grasped part itself against the pan or slot: the rope slips in the tips). The rope's line where it ends.

    Recorded drags of play_3/play_4 (227; scratchpad drag_eval, 2026-12-10): chamfer to the rope seen after, median
    3.5 mm, 90th percentile 8.3 (the one-jump `rope_drag`: 3.7 / 8.4).

    ponytail: the rope never rides onto the pan or slot"""
    v = ROPE_SHARE * np.asarray(v, float)
    n = max(1, int(np.ceil(np.linalg.norm(v) / (ROPE_STEP_MM * cf.MM))))
    walls = rope_walls(scene, held, width)
    for _ in range(n):
        q = rope_step(line, g, v / n, walls)
        if q is None:
            break
        line = walled(q, g)
        push_out(line)
    return line


def _rope_chain(r):
    """(line, width) of the rope state r, kept on it while its outline is the one they were made from."""
    if getattr(r, "_chain_of", None) is not r.footprint_xy:
        fp = np.asarray(r.footprint_xy, float)
        line = rope_line(fp)
        if line is None:
            return None
        area = 0.5 * abs(np.dot(fp[:, 0], np.roll(fp[:, 1], -1)) - np.dot(fp[:, 1], np.roll(fp[:, 0], -1)))
        length = np.sum(np.linalg.norm(np.diff(line, axis=0), axis=1))
        r._chain = (line, area / max(length, 1e-9))
    return r._chain


def _set_rope(r, line, width):
    r.footprint_xy = rope_outline(line, width)
    r.xy = r.footprint_xy.mean(0)
    r._chain, r._chain_of = (line, width), r.footprint_xy


def load_scene(path) -> dict:
    """A saved scene as the objects the primitives read (footprint and centre as arrays)."""
    from cloudgripper_wm.perception.scene_tracker import load_states  # here: that module loads torch
    return {n: SimpleNamespace(**{k: (np.asarray(v) if k in ("footprint_xy", "xy") and v is not None else v) for k, v in d.items()})
            for n, d in load_states(path).items()}


PUSH_SHARE = 0.9  # a pushed object moves this share of the distance the push asks (2026-12-10, scripts/debug/calib_push.py
# over 580 recorded pushes: 0.89 (slot) to 0.94 (white cube), median; clamped pan slides 0.98, taken as all of it)
SLOT_TURN = 0.73  # a pushed slot turns toward lying along the push: SLOT_TURN * sin(2 phi) deg per mm moved, phi the push's
# direction from its long axis (2026-12-10, 248 recorded pushes: |turn| median 12 deg, 9 left; at 45-60 deg ~25 deg a push)
ROPE_CARRY_TURN = 0.5  # a carried rope turns this share of the gripper's turn (2026-12-11, 55 demos_1 arrange carries: median
# rope error 15.4 mm at 1, 14.3 at 0.5, 17.3 at 0; turned over 10 deg: 17.4 / 15.8 / 24.0; it often slips in the grasp)
PAN_TURN = (-0.19, -1.33, -1.72, -0.64, 0.59, 0.6, -0.39, -0.2, 0.97, 1.6, 1.05, 0.65)  # a pushed pan's turn, deg per mm
# moved, by the push's direction from its handle in 30 deg bins from 0 (counter-clockwise +; 2026-12-10, 202 recorded
# pushes: |turn| median 17 deg, 11 left on held-out ones; cubes turn 1-2 deg: none)


def push_turn_rate(n, fp, v) -> float:
    """Degrees (counter-clockwise) per mm a pushed object turns (`SLOT_TURN`, `PAN_TURN`), 0 for the rest."""
    a = np.arctan2(v[1], v[0])
    if n == "slot":
        return float(-SLOT_TURN * np.sin(2 * (a - _rect_angle(fp)[0])))
    if n == "pan":
        u = _pan_handle(fp)[1]
        if u is None:
            return 0.0
        phi = np.degrees(a - np.arctan2(u[1], u[0])) % 360
        c = np.arange(12) * 30 + 15
        return float(np.interp(phi, np.r_[c - 360, c, c + 360], np.r_[PAN_TURN, PAN_TURN, PAN_TURN]))
    return 0.0


def _on(s) -> bool:
    return s.status == "on_glass" and getattr(s, "footprint_xy", None) is not None


def follow(p: Primitives, scene: dict, push_off: bool = True) -> None:
    """Make the mock scene move with what `p` does: the pushed, slid or carried object's outline by the move, and
    what a push or slide meets pushed out ahead of it (chains up to 3 deep; the rope only where it is met); the rope
    by the gripper's travel between closing on it and letting go, as one stiff piece (`rope_drag`), knocking what it then lies on out of its way. `push_off=False`: a cube pushed out of the
    notch or off the pan stays where it was (a push that does not get it out)."""
    def move(n, v):
        s = scene[n]
        s.footprint_xy, s.xy = np.asarray(s.footprint_xy) + v, np.add(s.xy, v)

    def push_out(mover, u, depth, skip=()):
        poly = np.asarray(scene[mover].footprint_xy, float)
        for m, s in scene.items():
            if m == mover or m in skip or not _on(s) or m in p.env.held:
                continue
            fp = np.asarray(s.footprint_xy, float)
            if m == "rope":  # only the links the mover is on (with the rope's half width) are pushed, to its edge
                chain = _rope_chain(s)
                if chain is None:
                    continue
                line, width = chain
                line = line.copy()
                inside = lambda q: cv2.pointPolygonTest(poly.astype(np.float32).reshape(-1, 1, 2), (float(q[0]), float(q[1])), True) >= -width / 2
                hit = [i for i, q in enumerate(line) if inside(q)]
                k = 0
                walls = rope_walls(scene, p.env.held, width, skip=(mover,))
                while hit and k < 80:  # stiff: shoved as one piece at the link met deepest, 0.5 mm at a time, not into
                    # the pan or slot (2026-12-10, Kei: a slide shoved the rope through them); stopped there, it stays under the mover
                    g = max(hit, key=lambda i: cv2.pointPolygonTest(poly.astype(np.float32).reshape(-1, 1, 2), (float(line[i][0]), float(line[i][1])), True))
                    q = rope_step(line, g, u * 0.5 * cf.MM, walls)
                    if q is None:
                        break
                    line = walled(q, g)
                    hit, k = [i for i, q in enumerate(line) if inside(q)], k + 1
                if k:
                    _set_rope(s, line, width)
                continue
            if _gap_mm(poly, fp) >= 0.5:
                continue
            k = 0
            while _gap_mm(poly, fp + u * k * 0.5 * cf.MM) < 0.5 and k < 120:
                k += 1
            move(m, u * k * 0.5 * cf.MM)
            if depth < 3:
                push_out(m, u, depth + 1)

    def rope_depth(n):  # how deep (mm) object n lies in the rope, 0 apart
        r = scene.get("rope")
        if n == "rope" or r is None or not _on(r) or "rope" in p.env.held or not _on(scene[n]):
            return 0.0
        return max(0.0, -_gap_mm(np.asarray(scene[n].footprint_xy, float), np.asarray(r.footprint_xy, float)))

    def spin(n, deg):  # turned about its outline's centre
        s, t = scene[n], np.radians(deg)
        o = np.asarray(s.footprint_xy, float).mean(0)
        m = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        s.footprint_xy, s.xy = (np.asarray(s.footprint_xy, float) - o) @ m.T + o, (np.asarray(s.xy, float) - o) @ m.T + o

    def shove(n, v, turns=False):  # moved in steps of at most 3 mm; what it meets is pushed out ahead of it (2026-12-08: a push
        # takes along); it stops where the rope cannot get out of its way (2026-12-10: the slot was pushed into a rope
        # held by the frame and the pan). turns: a pushed slot or pan turns as recorded (`push_turn_rate`)
        v = np.asarray(v, float)
        k = max(1, int(np.ceil(np.linalg.norm(v) / (3 * cf.MM))))
        for _ in range(k):
            d0 = rope_depth(n)
            move(n, v / k)
            dt = push_turn_rate(n, scene[n].footprint_xy, v) * np.linalg.norm(v / k) / cf.MM if turns else 0.0
            spin(n, dt)
            push_out(n, v / np.linalg.norm(v), 0)
            if rope_depth(n) > max(d0, TURN_SQUEEZE_MM):
                spin(n, -dt)
                move(n, -v / k)
                break

    push, slide, place, step = p.push, p.slide, p.place, p.on_step
    unit = lambda d: np.asarray(d, float) / np.linalg.norm(d)
    p.push = lambda n, d, mm, **kw: (ok := push(n, d, mm, **kw)) and (shove(n, unit(d) * mm * PUSH_SHARE * cf.MM, turns=True) or True) or ok
    p.slide = lambda n, d, mm: (ok := slide(n, d, mm)) and (shove(n, unit(d) * mm * cf.MM) or True) or ok

    def place_(xy, tip_mm=None, rot=None):
        held = [n for n in p.env.held if n in scene]
        ok = place(xy, tip_mm, rot=rot)
        if ok and held and (scene[held[0]].xy is None or scene[held[0]].status == "stacked"):  # lifted out of the notch or off the pan: on the glass at xy
            s = scene[held[0]]
            s.status, s.on, s.xy = "on_glass", None, np.asarray(xy, float)
            s.footprint_xy = s.xy + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * CUBE_MM / 2 * cf.MM
        elif ok and held and "pose" in clamp:  # rigid with the tips: turned about where they hold it, then carried
            # (2026-12-11: the slot is held on one wall, off its centre; was its centre set to xy)
            g, now, s = clamp["pose"], p.u._target_pos, scene[held[0]]
            t = float(cf.turned(now[3])) - float(cf.turned(g[3]))
            m = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            c0, c1 = (np.vstack(cf.finger_polys(q)).mean(0) for q in (g, now))
            s.footprint_xy = (np.asarray(s.footprint_xy) - c0) @ m.T + c1
            s.xy = (np.asarray(s.xy) - c0) @ m.T + c1
        elif ok and held:
            move(held[0], np.subtract(xy, scene[held[0]].xy))
        return ok
    p.place = place_

    # stacking (2026-12-08, the seen tasks white_into_slot and blue_onto_pan on the mock): a cube put into the notch
    # or onto the pan is "stacked" on it; one pushed off lands just beside what it was on, on the side facing the
    # glass centre, when the primitive looks again (the free spot nearest the centre was the cube's own place in the
    # roomy layout: too kind). ponytail: where a push-out really leaves the cube is not modelled.
    def stack(f, on, notch):
        def run(cube, *a, **kw):
            ok = f(cube, *a, **kw)
            if ok:
                s, o = scene[cube], scene[on]
                c = np.asarray(o.xy if notch else _pan_handle(o.footprint_xy)[0], float)
                s.status, s.on, s.in_notch, s.xy = "stacked", on, notch, c
                s.footprint_xy = c + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * CUBE_MM / 2 * cf.MM
            return ok
        return run
    p.cube_into_slot = stack(p.cube_into_slot, "slot", True)
    p.cube_onto_pan = stack(p.cube_onto_pan, "pan", False)

    look = p.env.look_again
    def unstack(f):
        def run(cube, *a, **kw):
            def look_():  # only after a push-out step (the primitive also looks after making room)
                s = scene[cube]
                if s.status == "stacked" and not p.env.held and clamp.pop("pushed_off", None) == cube:
                    o = np.asarray(scene[s.on].footprint_xy, float)
                    x0, y0, x1, y1 = cf.GLASS
                    u = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - o.mean(0)
                    u = u / max(np.linalg.norm(u), 1e-9)
                    reach = np.max(o @ u) - o.mean(0) @ u  # how far the object reaches that way
                    spot = o.mean(0) + u * (reach + (CUBE_MM / 2 + 3) * cf.MM)
                    if spot is not None:
                        s.status, s.on, s.in_notch, s.xy = "on_glass", None, False, np.asarray(spot, float)
                        s.footprint_xy = s.xy + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * CUBE_MM / 2 * cf.MM
                return look()
            p.env.look_again = look_
            try:
                return f(cube, *a, **kw)
            finally:
                p.env.look_again = look
        return run
    p.cube_out_of_slot = unstack(p.cube_out_of_slot)
    p.cube_off_pan = unstack(p.cube_off_pan)

    turn, grasp = p.turn, p.grasp
    def grasp_(n, *a, **kw):
        ok = grasp(n, *a, **kw)
        clamp["pose"] = p.u._target_pos.copy()
        return ok
    p.grasp = grasp_

    def turn_(n, deg):  # the clamped object turns with the tips about their midpoint
        ok = turn(n, deg)
        keep = copy.deepcopy(scene.get("rope"))
        if ok:
            g = clamp["pose"]
            t = turn_result(n, float(cf.turned(p.u._target_pos[3])) - float(cf.turned(g[3])))  # overshoots the tips (TURN_OVER)
            m = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            s = scene[n]
            o = np.asarray(s.footprint_xy).mean(0)  # about its centre, as turn carries it
            s.footprint_xy = (np.asarray(s.footprint_xy) - o) @ m.T + o
            s.xy = (np.asarray(s.xy) - o) @ m.T + o
            r = scene.get("rope")  # the rope is soft (turn checks no clearance to it): pushed out of the turned
            # outline, away from its centre (2026-12-10: the slot was turned onto the rope and left there)
            chain = _rope_chain(r) if r is not None and _on(r) and "rope" not in p.env.held else None
            if chain is not None:
                poly = np.asarray(s.footprint_xy, np.float32).reshape(-1, 1, 2)
                hit = [q for q in chain[0] if cv2.pointPolygonTest(poly, (float(q[0]), float(q[1])), True) >= -chain[1] / 2]
                if hit:
                    u = np.mean(hit, axis=0) - o
                    push_out(n, u / max(np.linalg.norm(u), 1e-12), 0)
                    if _gap_mm(np.asarray(s.footprint_xy, float), np.asarray(r.footprint_xy, float)) < -TURN_SQUEEZE_MM:
                        # the rope could not get out of the way (the frame or the pan behind it): the turn is stopped,
                        # predicted as not done (2026-12-10: the slot turned onto a rope against the frame)
                        s.footprint_xy = (np.asarray(s.footprint_xy) - o) @ m + o
                        s.xy = (np.asarray(s.xy) - o) @ m + o
                        vars(r).clear()
                        vars(r).update(vars(keep))  # in place: the env's states hold this object
                        return False
        return ok
    p.turn = turn_

    clamp = {}
    def step_(label, blocked):
        if step:
            step(label, blocked)
        if push_off and not blocked and label.endswith(": push") and (" out of slot (push)" in label or " off pan" in label):
            clamp["pushed_off"] = label.split(" ", 1)[0]
        if blocked or not label.startswith(("rope drag", "rope press", "rope carry", "rope off slot", "rope onto slot")):
            return
        if label in ("rope drag: close", "rope press: down", "rope carry: close", "rope off slot: close", "rope onto slot: close"):
            clamp["at"] = p.u._target_pos[:2].copy()
            clamp["tips"] = np.vstack(cf.finger_polys(p.u._target_pos)).mean(0)  # the grasp point: between the tips
            clamp["rot"] = float(p.u._target_pos[3])
        elif label.endswith("let go") and not label.startswith("rope drag") and "at" in clamp and "rope" in scene:
            # lifted: moved as one piece by ROPE_CARRY_SHARE of the carry, turned with the gripper about the grasp
            # (recorded: median 6.6 mm off unturned; 18 of 21 turned with the gripper), over what lies under it
            # (nothing pushed)
            v = p.u._target_pos[:2] - clamp.pop("at")
            r = scene["rope"]
            chain = _rope_chain(r)
            if chain is not None:
                line, tips = chain[0], clamp.pop("tips")
                g = int(np.argmin(np.linalg.norm(line - tips, axis=1)))
                t = ROPE_CARRY_TURN * (float(cf.turned(p.u._target_pos[3])) - float(cf.turned(clamp.pop("rot"))))
                line = (line - line[g]) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + line[g]
                _set_rope(r, walled(line + ROPE_CARRY_SHARE * v, g, ROPE_ON_FRAME_MM), chain[1])  # put down, it may lie on the
                # frame as far as rope_carry allows (2026-12-10: walled at the glass's edge, a carried rope was folded into a U)
        elif label.endswith(("let go", "rope press: up")) and "at" in clamp and "rope" in scene:
            at = clamp.pop("at")
            v = p.u._target_pos[:2] - at
            r = scene["rope"]
            chain = _rope_chain(r)
            if chain is None:
                return
            line, width = chain
            g = int(np.argmin(np.linalg.norm(line - clamp.pop("tips"), axis=1)))  # the link nearest the grasp
            if np.linalg.norm(v) > 0:
                u = v / np.linalg.norm(v)
                def step_out(q):
                    _set_rope(r, q, width)
                    push_out("rope", u, 1, skip=ROPE_STOPS)
                _set_rope(r, rope_drag_through(scene, p.env.held, line, width, g, v, step_out), width)
    p.on_step = step_


@contextlib.contextmanager
def sim(scene: dict, push_off: bool = True, on_step=None):
    """(Primitives, env) on the mock robot whose scene is `scene` (moved by `follow`); the cell's filter numbers
    restored after."""
    from cloudgripper_wm.envs.cloudgripper_env import CloudGripperEnv
    from cloudgripper_wm.envs.constants import PLAY_MAX_DELTA
    from cloudgripper_wm.envs.filtered_wrapper import FilteredCloudGripperWrapper
    from cloudgripper_wm.envs.robot_pool import RobotPool
    tracker = SimpleNamespace(start=lambda b, t: scene, step=lambda b, t: scene, refresh=lambda b, t: scene)
    keep = {k: getattr(cf, k) for k in list(cf.CELL20) + ["_FRAME"]}
    RobotPool.configure(["robot20"])
    env = FilteredCloudGripperWrapper(CloudGripperEnv(use_mock=True, dwell_time=0, reset_dwell_time=0, max_delta=PLAY_MAX_DELTA), tracker=tracker)
    env._proc = copy.copy(env._proc)  # its own: the processor is shared per cell (filtered_wrapper._processor), the robot's too
    env._proc.undistort_fish_eye = lambda img: img  # the scene's tracker ignores the pictures
    try:
        env.unwrapped.command_gap = 0.0  # no waiting between commands to the mock (42% of the search's time, 2026-12-10)
        env.unwrapped.robot.failure_rate = 0.0  # the mock client drops 1% of requests: a model that plans must not (2026-12-10:
        # a dropped command in a rollout made predictions random, and one in the offline arrange ended it, cover_1 episode 51)
        env.reset()
        p = Primitives(env, on_step=on_step)
        follow(p, scene, push_off)
        yield p, env
    finally:
        env.close()
        for k, v in keep.items():
            setattr(cf, k, v)
