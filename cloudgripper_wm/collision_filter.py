"""Collision filter (cell 23 by default, `use_cell("robot20")` for cell 20): decides whether one commanded move may jam the gripper.

    verdict = check(pose0, pose1, states)   # poses [x, y, z, rotation / 180, gripper], states from SceneTracker

Blocked (these jam and break the gripper):
  - pushing an object, or a chain of touching objects, that the frame stops from moving;
  - a finger meeting the frame itself;
  - lowering a finger onto an object or the frame;
  - opening the gripper into the frame, or into an object that the frame stops (cell 20; closing is a grasp, and
    an object clamped between the tips may be lowered and let go);
  - any move but straight up while an object is unaccounted for.
Allowed: pushing a free object (reported in `verdict.pushed`), and everything that touches nothing.

Pure geometry on a 0.5 mm grid in robot x, y; no GPU, no camera. Use the COMMANDED pose: the robot's reported
x, y trail the arm by seconds to minutes.

The numbers below are for cell 23 with its gripper stuck open (2026-11-24); CELL20 further down holds cell 20's.
All were measured in one or two base camera images. Check them with the overlay of scripts/debug/perception_replay.py before trusting a new setup.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import functools
import cv2
import numpy as np

MM = 1 / 140.0  # robot units per mm (the 0 to 1 range spans 140 mm)

# Glass interior in robot x, y: SceneTracker's CELLS["robot23"]["glass"] pixel rectangle through the cell's
# camera-to-robot fit. Outside it is the frame.
GLASS = (0.100, 0.111, 0.892, 0.873)  # x0, y0, x1, y1
# Frame height above the glass, from its CAD model: the parent repo's assets/"Part Studio 1 - Part 1.stl" (one half
# of the frame) is 6.25 mm thick; Kei read 6 mm in CAD (2026-11-24). That is level with the tips' lowest point
# (6 mm), so with CLEAR_MM the fingers count as touching the frame below about z 0.12 and pass over it above.
# ponytail: assumes the frame lies flat on the glass with nothing under it
FRAME_MM = 6.25

# Finger tips seen from below, gripper stuck open. Measured 2026-11-24 at rotation 9 deg and 2026-11-23 at 0 deg.
# The gripper is off its servo and stays where it is put by hand: open on the morning of 2026-11-24, closed by Kei
# that afternoon (tips 7 mm apart). The default stays the open value because it is the wider, more cautious one;
# pass the real spacing (--finger-sep-mm 7 in the debug scripts) while it is closed.
FINGER_SEP_MM = 23.0   # centre to centre, along the gripper axis (robot x at rotation 0)
FINGER_MM = (5.5, 9.5)  # one tip: along the axis, across it
# Midpoint of the tips minus the commanded x, y. In the base image the tips sit 8 to 11 px (x) and 0 to -19 px (y)
# from the commanded pose's pixel; the y part grows with the distance from the image centre, so it is read as
# parallax of tips 13 mm above the glass, not as a real offset, and left out.
# ponytail: three images, one rotation, and CONTACT_MM no longer covers the doubt. If contact comes early from one
# side and late from the opposite one, correct it here. If the offset turns with the gripper, rotate it here.
TOOL_OFFSET = (0.020, 0.0)

# Tip height above the glass against the height command, measured by Kei with a ruler on 2026-11-24 (gripper
# closed by hand; 0.5 measured twice, once arriving from above and once from below). The tips never reach the glass.
# TODO after the gripper repair (Kei, 2026-11-24): measure these three heights again, and FINGER_SEP_MM, FINGER_MM
# and TOOL_OFFSET with them. Until then these numbers stand.
# ponytail: measured with the fingers closed; if the open fingers' tips sit higher or lower, they are off
Z_TO_TIP_MM = ((0.0, 6.0), (0.5, 15.0), (1.0, 22.0))  # interpolated in between
CLEAR_MM = 2.0  # a tip less than this above an object's top counts as touching it (ruler and height error)
HELD_BELOW_MM = 0.6  # a held object's bottom below the tips' (grasped from the glass: the tips are 0.6 mm up at z 0)

# Sideways: a finger this close to an object counts as touching it. Tuned by eye in the teleop (Kei, 2026-11-24,
# gripper closed): at 4 the filter reported contact two steps before the real one, at 1.5 it was "kind of neat so far".
CONTACT_MM = 1.5
# Lowering: an object this close to a finger, seen from above, counts as under it. It must stay small or the open
# fingers cannot go down around a cube: the gap is 17.5 mm, a cube 10 mm wide and 14.1 mm across its diagonal, so
# 1.5 mm lets a cube through at any angle if it is centred within 0.2 mm, and a cube square to the fingers within
# 2.2 mm. ponytail: that trusts FINGER_SEP_MM, FINGER_MM and TOOL_OFFSET to about 1 mm, which three images do not
# give; measure them on the repaired gripper before the first real lowering around a cube.
LOWER_MM = 1.5
JAM_MM = 2.0      # an object this close to the frame, after the push, counts as stopped by it (5 blocked too early; same tuning)
ROPE_LOCAL_MM = 25.0  # only this much rope around the fingers is treated as pushed: the rest just bends
LOST_GROW_MM = 12.0  # an object lost from both views stays an obstacle where it was last known, grown by this much
# (a 10 mm cube from its centre: half its diagonal and some 5 mm for a position placed from the top view)
LOST_TOP_MM = 19.0  # ... and this tall: under the tips at the top height (22 mm less CLEAR_MM), so moves up there pass over
# it, above a cube on the glass, on the pan or in the notch. ponytail: a cube lost while on a cube or on the slot outside
# the notch stood taller (20, 26 mm); one carried off unnoticed in the tips is not where it was last known
STACK_GROW_MM = 10.0  # an object with a cube stacked on it grows by this much all round (one cube: see _obstacles)
SLOT_NOTCH_MM, SLOT_FLOOR_MM = 13.5, 5.0  # the slot's notch (Slot.stl, stored upside down): 13.5 mm along its length between
# the two 6 mm end walls, open across its 15 mm width, floor 5 mm up. An empty notch: a tip in it only has to clear the
# floor (Kei, 2026-12-11: one tip in the notch, the slot grasped by an end wall)
NOTCH_STACK_TOP_MM = 18.5  # a cube in the slot's notch: on its 5 mm floor, tilted at most until it wedges between
                           # the 13.5 mm walls (10 (cos t + sin t) <= 13.5), so its top is at most 5 + 13.5 mm
CHANNEL_SHARE = 0.5  # a cube on the slot not in the notch, with this share of its top view inside the slot's outline:
CHANNEL_STACK_TOP_MM = 19.2  # partly in the channel, tilted out of its open end (2026-12-01): at most on the 5 mm floor
                             # and on edge, 5 + 10 sqrt 2. Less inside: lying on the slot, 16 + 10 mm
SAMPLES = 8       # poses rasterised along one move

_PX = 280  # grid cells per robot unit (0.5 mm)
_LO, _N = -0.15, 364  # the grid covers -0.15 to 1.15


# Cell 20 (2026-11-25, working gripper). use_cell("robot20") puts these in place of the cell 23 values above.
CELL20 = dict(
    # SceneTracker's CELLS["robot20"]["glass"] through cell 20's camera-to-robot fit.
    # ponytail: the frame's inner corners are rounded (about 8 mm); the rectangle lets a finger into them
    GLASS=(0.043, 0.052, 0.842, 0.845),
    # Tip spacing (centre to centre) against the gripper command, from the tips' outer edges in base pictures at
    # z 0 (outputs/cloudgripper/robot20/scene1/fing_*): 14.2 mm outer to outer closed at 0.1, 32.3 mm open at 0.825.
    # Wider (2026-11-27, in the air, top view, as ratios to 0.825): 28.7 mm at 0.9, 29.7 mm at 1.0; the linkage flattens
    # (a straight line through the first two would say 32 mm). np.interp clamps past the last point: keep it measured.
    GRIP_TO_SEP_MM=((0.1, 9.0), (0.825, 27.5), (0.9, 28.7), (1.0, 29.7)),
    # ponytail: tip and finger body are the same yellow, so the inner edges may include body: the boxes may be up
    # to about 1 mm too deep along the axis and too wide across it, which is the cautious side
    FINGER_MM=(5.0, 10.5),
    # Tips' midpoint minus the commanded x, y: a fixed part plus a part that turns with the gripper (the rotation
    # axis is not at the commanded point), and the gripper's real angle (ROT_LAG_DEG). Fitted on play_2 (2026-12-02):
    # both tips located in the base view at 193 low steps, rotations 0.1 to 1.0, with the camera's parallax for tips
    # above the glass fitted along; the tips' error went from 3 to 6 mm (median, the 2026-11-25 values (0.0125, 0.0075)
    # and (-0.0044, 0.0085), from four pictures at 0 and 90 deg) to 1.1 mm, p90 3.1 mm. The rest varies from step
    # to step (servo and gears, Kei): plans still need margin. Refit: scripts/debug/fit_tips.py on a play session.
    TOOL_OFFSET=(-0.0062, -0.0100),
    TOOL_OFFSET_TURNING=(0.0110, 0.0207),
    # Real angle minus commanded (deg) against the rotation command: none up to 0.5 (90 deg), then the gripper stops
    # about 9 deg short (play_2: -5 to -12 deg, medians per tenth from 0.55 to 1.0; the notch pushes of episodes 4 and 9, at 0.86
    # and 0.9, put the tip beside the notch). rot_for() commands past it.
    ROT_LAG_DEG=((0.5, 0.0), (0.56, -9.0)),
    # Kei's ruler, gripper closed at 0.1: the tips all but reach the glass.
    Z_TO_TIP_MM=((0.0, 0.6), (0.5, 13.5), (1.0, 27.0)),
)
TOOL_OFFSET_TURNING = (0.0, 0.0)  # cell 23: not measured
ROT_LAG_DEG = ((0.0, 0.0),)  # cell 23: not measured
GRIP_TO_SEP_MM = None  # cell 23: the gripper does not move, FINGER_SEP_MM holds


def use_cell(robot: str) -> None:
    """Switch the module to this cell's numbers (only robot20 differs from the defaults; call once, at start)."""
    global _FRAME
    if robot == "robot20":
        globals().update(CELL20)
        _FRAME = _frame()


def sep_mm(grip: float) -> float:
    return FINGER_SEP_MM if GRIP_TO_SEP_MM is None else float(np.interp(grip, *zip(*GRIP_TO_SEP_MM)))


@dataclass
class Verdict:
    allowed: bool
    reason: str  # "free", "pushes <names>", or why it is blocked
    pushed: list[str] = field(default_factory=list)  # objects the move touches, with those they touch in turn
    fingers: list[np.ndarray] = field(default_factory=list)  # two (4, 2) polygons at pose1, robot x, y (for drawing)
    held: list[str] = field(default_factory=list)  # objects in the grasp after this move: pass them to the next check


def tip_mm(z: float) -> float:
    return float(np.interp(z, *zip(*Z_TO_TIP_MM)))


def turned(rot):
    """The gripper axis' real angle (radians) at rotation command `rot` (0 to 1, or an array of them)."""
    return np.asarray(rot) * np.pi + np.deg2rad(np.interp(rot, *zip(*ROT_LAG_DEG)))


def rot_for(angle) -> float:
    """The rotation command (0 to 1) that puts the gripper axis at `angle` (radians, taken mod pi). Past the last
    angle the gripper reaches, the nearer end."""
    a, r = float(angle) % np.pi, np.linspace(0.0, 1.0, 1001)
    top = float(turned(1.0))
    return 0.0 if a > top and np.pi - a < a - top else float(np.interp(a, turned(r), r))


def finger_polys(pose) -> list[np.ndarray]:
    """The two finger tips as (4, 2) polygons in robot x, y."""
    return list(fingers_many(np.asarray(pose, float)[None])[0])


def fingers_many(poses) -> np.ndarray:
    """finger_polys for (P, 5) poses at once: (P, 2, 4, 2) (2026-12-10: one call per pose was 15% of the arrange search)."""
    poses = np.asarray(poses, float)
    th = turned(poses[:, 3])
    co, si = np.cos(th), np.sin(th)
    tx, ty = TOOL_OFFSET_TURNING
    c = poses[:, :2] + np.asarray(TOOL_OFFSET, float) + np.stack([co * tx - si * ty, si * tx + co * ty], -1)
    ax, across = np.stack([co, si], -1), np.stack([-si, co], -1)
    a, b = FINGER_MM[0] / 2 * MM * ax, FINGER_MM[1] / 2 * MM * across
    corners = np.stack([a + b, a - b, -a - b, -a + b], 1)  # (P, 4, 2)
    sep = (np.full(len(poses), FINGER_SEP_MM) if GRIP_TO_SEP_MM is None else np.interp(poses[:, 4], *zip(*GRIP_TO_SEP_MM))) / 2 * MM
    return np.stack([c[:, None] + s * (sep[:, None] * ax)[:, None] + corners for s in (-1, 1)], 1)


def _raster(polys) -> np.ndarray:
    m = np.zeros((_N, _N), np.uint8)
    for p in polys:  # image row = x, column = y; any consistent choice works
        cv2.fillPoly(m, [np.round((np.asarray(p, float)[:, ::-1] - _LO) * _PX).astype(np.int32)], 1)
    return m


def _outline_raster(footprint_xy) -> np.ndarray:
    """_raster of one outline, cached (read-only): the same outlines are rasterised at every check of a move and across
    an arrange search (2026-12-11: 6% of it)."""
    fp = np.ascontiguousarray(footprint_xy, float)
    return _outline_raster_b(fp.tobytes(), fp.shape)


@functools.lru_cache(maxsize=128)  # 132 KB each: 17 MB a process
def _outline_raster_b(b: bytes, shape: tuple) -> np.ndarray:
    m = _raster([np.frombuffer(b).reshape(shape)])
    m.setflags(write=False)
    return m


def _grow(m: np.ndarray, mm: float) -> np.ndarray:
    r = int(round(mm * MM * _PX))
    x, y, w, h = cv2.boundingRect(m)  # only the part it can reach (2026-12-10: the whole grid each time was 19% of a search)
    out = np.zeros_like(m)
    if w == 0:
        return out
    x0, y0, x1, y1 = max(x - r - 1, 0), max(y - r - 1, 0), min(x + w + r + 1, m.shape[1]), min(y + h + r + 1, m.shape[0])
    sub = m[y0:y1, x0:x1]
    if r > 10:  # a big disc kernel is slow (ROPE_LOCAL_MM: 15 of a check's 17 ms); the distance transform takes 0.3 ms
        out[y0:y1, x0:x1] = cv2.distanceTransform((sub == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= r + 0.5
    else:
        out[y0:y1, x0:x1] = cv2.dilate(sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return out


def _frame() -> np.ndarray:
    m = np.ones((_N, _N), np.uint8)
    x0, y0, x1, y1 = (int(round((v - _LO) * _PX)) for v in GLASS)
    m[x0:x1, y0:y1] = 0
    return m


_FRAME = _frame()


def _obstacles(states, held=()) -> tuple[dict, dict]:
    """Rasterised footprints and top heights (mm) of everything a finger can meet, by object name. Held objects are
    none: they move with the fingers (lifted, the tracker sees them "stacked" on whatever they are carried over;
    prim_12, 2026-11-26, that grew the slot under a carried cube and blocked the carry and the release).

    ponytail: a held object's own outline is taken as inside the fingers' (true for a cube or the slot held low);
    the pan held by its handle sticks out up to 16 mm, unchecked."""
    tops = {n: s.height_mm for n, s in states.items() if n not in held and s.status == "on_glass" and s.footprint_xy is not None}
    masks = {n: _outline_raster(states[n].footprint_xy) for n in tops}
    for n, s in states.items():
        if n in held or (s.status == "stacked" and s.on in held):  # in the grasp, or on what is: moves with it
            continue
        if s.status == "stacked" and s.on in tops:
            # "stacked on X" only means off the glass and touching X in the top view: the cube may also lean
            # beside X (on the rope, say). So X gets the cube's height and grows by a cube all round; not for a cube
            # the top view puts inside the slot's outline (in its notch it cannot lean beside the slot).
            if getattr(s, "in_notch", False):
                tops[s.on] = max(tops[s.on], NOTCH_STACK_TOP_MM)
            elif s.on == "slot" and getattr(s, "notch_share", 0.0) >= CHANNEL_SHARE:  # it may stick out: grown
                tops[s.on] = max(tops[s.on], CHANNEL_STACK_TOP_MM)
                masks[s.on] = _grow(masks[s.on], STACK_GROW_MM)
            else:
                tops[s.on] += s.height_mm
                masks[s.on] = _grow(masks[s.on], STACK_GROW_MM)
        elif s.status == "unaccounted" and getattr(s, "lost_xy", None) is not None:
            masks[n], tops[n] = _grow(_raster([s.lost_xy]), LOST_GROW_MM), LOST_TOP_MM
        elif s.status in ("stacked", "off_glass") and getattr(s, "inferred_xy", None) is not None:
            # off the glass and on nothing we see from below (on the frame, most likely): an obstacle of its own
            # where the top view puts it. ponytail: that position is rough, hence the generous square, and the
            # height assumes it rests on something as tall as the frame
            r = (STACK_GROW_MM + 5) * MM * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
            masks[n], tops[n] = _raster([np.array(s.inferred_xy) + r]), FRAME_MM + s.height_mm
    return masks, tops


def _chain(first: list[str], masks: dict) -> list[str]:
    """`first` plus every object that touches one of them, and so on: they move together."""
    chain = list(first)
    for n in chain:
        chain += [o for o, m in masks.items() if o not in chain and (m & _grow(masks[n], CONTACT_MM)).any()]
    return chain


def _jammed(chain: list[str], masks: dict, d_cells, extra_mm: float = 0.0) -> str | None:
    """The first object of `chain` that the frame would stop if all were shifted by d_cells (grid cells, x, y).

    It ends up deeper in the frame's margin than it was: sliding along the frame is not a jam.
    """
    shift = np.float32([[1, 0, d_cells[1]], [0, 1, d_cells[0]]])
    for n in chain:
        moved = cv2.warpAffine(masks[n], shift, (_N, _N), flags=cv2.INTER_NEAREST)
        before, after = (int((_grow(m, JAM_MM + a) & _FRAME).sum()) for m, a in ((masks[n], 0.0), (moved, extra_mm)))
        if after > before + 10:  # 10 cells of raster noise
            return n
    return None


def _clamped(pose, masks: dict, tops: dict) -> list[str]:
    """Objects the tips clamp at `pose`: the gripper is commanded narrower than the object, so BOTH tips as drawn
    overlap it (the real ones are stopped by it), and the tips are clearly below its top. Closed tips hovering
    just above a cube overlap it in the same way: hence the height condition, and hence `held` is only set by a
    closing move (see check)."""
    tip, (a, b) = tip_mm(pose[2]), (_raster([f]) for f in finger_polys(pose))
    return [n for n, m in masks.items() if tops[n] > tip + CLEAR_MM and (m & a).any() and (m & b).any()]


def _hull(a, b) -> np.ndarray:
    return cv2.convexHull(np.float32(np.vstack([a, b]))).reshape(-1, 2)


def notch_frame(states):
    """(centre, along its length, across) of the slot's empty notch on the glass, in robot x, y; None otherwise."""
    s = states.get("slot")
    if s is None or s.status != "on_glass" or s.footprint_xy is None \
            or any(getattr(o, "on", None) == "slot" and o.status == "stacked" for o in states.values()):
        return None
    (_, _), (w, h), a = cv2.minAreaRect(np.float32(s.footprint_xy) * 1000)
    a = np.deg2rad(a if w >= h else a + 90)
    return np.asarray(s.xy, float), np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])


def _notch_cavity(states, masks):
    """Raster of the slot's empty notch (within its outline), or None."""
    f = notch_frame(states)
    if f is None or "slot" not in masks:
        return None
    c, u, w = f
    poly = np.array([c + su * u * SLOT_NOTCH_MM / 2 * MM + sw * w * 20 * MM for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return _raster([poly]) & masks["slot"]


def check(pose0, pose1, states, held=(), soft=(), ignore=()) -> Verdict:
    """May the arm go from pose0 to pose1? `states` is SceneTracker's {name: ObjectState}.

    `held`: the objects in the grasp, which are no obstacle to lowering or to letting go. The caller keeps them:
    pass the previous sent move's `verdict.held` (a closing move adds what it clamps, an opening move empties it).
    Without it a grasped object can be carried but not put down again.
    `soft`: objects the tips may come down onto (the rope, Kei 2026-12-02); they are pushed and jam as any other.
    `ignore`: no obstacle at all, but not in the grasp either: the object a primitive pushes on purpose (a cube out of
    the slot's notch or off the pan; as `held` it was taken to fill the space between the open tips, prim_46).

    The move is taken as the env sends it: x, y first, then z, then rotation, then the gripper.
    """
    pose0, pose1 = np.asarray(pose0, float), np.asarray(pose1, float)
    v = Verdict(False, "", fingers=finger_polys(pose1))
    missing = [n for n, s in states.items() if s.status == "unaccounted" and getattr(s, "lost_xy", None) is None
               and n not in held and n not in ignore]  # lost with a last known place: an obstacle there (_obstacles)
    up = pose1[2] > pose0[2] and np.allclose(np.delete(pose1, 2), np.delete(pose0, 2))
    if missing and not up:  # straight up meets nothing; staying down is worse (play_1 episode 4: the arm stayed at the slot)
        v.reason = f"blocked: {', '.join(missing)} unaccounted for"
        return v
    held = [n for n in held if n in states]
    masks, tops = _obstacles(states, [*held, *(n for n in ignore if n in states)])

    # the fingers along the move: x, y at the old rotation, then the turn at the new x, y; the gripper stays as it was
    end = pose1.copy(); end[4] = pose0[4]
    mid = pose0.copy(); mid[:2] = end[:2]
    path = [pose0 + (mid - pose0) * t for t in np.linspace(0, 1, SAMPLES)]
    path += [mid + (end - mid) * t for t in np.linspace(0, 1, SAMPLES)[1:]] if end[3] != pose0[3] else []
    fs = fingers_many(path)
    swept = _raster([_hull(a, b) for p, q in zip(fs, np.concatenate([fs[1:], fs[-1:]])) for a, b in zip(p, q)])
    reach = _grow(swept, CONTACT_MM)
    if "rope" in masks:
        masks["rope"] = masks["rope"] & _grow(swept, ROPE_LOCAL_MM)  # not in place: the raster is cached

    # lowering: nothing may be under a finger that ends below its top
    tip0, tip1 = tip_mm(pose0[2]), tip_mm(pose1[2])
    under = _grow(_raster(finger_polys(end)), LOWER_MM)
    if tip1 < tip0:
        cav = _notch_cavity(states, masks) if "slot" in masks and "slot" not in held else None
        solid = lambda n, m: m & ~cav if n == "slot" and cav is not None else m  # the notch is open down to its floor
        hit = [n for n, m in masks.items() if n not in held and n not in soft and tops[n] > tip1 - CLEAR_MM and (solid(n, m) & under).any()]
        if cav is not None and "slot" not in hit and SLOT_FLOOR_MM > tip1 - CLEAR_MM and (cav & under).any():
            hit.append("slot")  # down onto the notch's floor
        if FRAME_MM > tip1 - CLEAR_MM and (_FRAME & under).any():
            hit.append("the frame")
        if held:  # what is held fills the space between the tips, its bottom HELD_BELOW_MM below theirs
            between = _grow(_raster([_hull(*finger_polys(end))]), LOWER_MM)
            bottom = tip1 - HELD_BELOW_MM
            hit += [n for n, m in masks.items() if n not in hit and n not in soft and tops[n] > bottom - CLEAR_MM and (m & between).any()]
            if "the frame" not in hit and FRAME_MM > bottom - CLEAR_MM and (_FRAME & between).any():
                hit.append("the frame")
        if hit:
            v.reason = f"blocked: lowering {', '.join(held) + ' ' if held else ''}onto {', '.join(hit)}"
            return v

    # sideways: the lowest the tips get decides what they can touch
    tip = min(tip0, tip1)
    if tip - CLEAR_MM < FRAME_MM and (_FRAME & reach).any():
        v.reason = "blocked: finger against the frame"
        return v
    chain = _chain([n for n, m in masks.items() if tops[n] > tip - CLEAR_MM and (m & reach).any()], masks)
    # would the frame stop any of them? Shift each by the travel (a turn pushes any way: grow by the arc instead)
    arc = abs(end[3] - pose0[3]) * np.pi * (sep_mm(pose0[4]) / 2 + FINGER_MM[0])
    n = _jammed(chain, masks, (end[:2] - pose0[:2]) * _PX, arc)
    if n:
        v.reason = f"blocked: pushes {', '.join(chain)} with {n} against the frame"
        return v

    # the gripper, last and at the final pose. Closing on an object is a grasp and allowed. Opening pushes what the
    # tips meet outwards along the gripper axis: blocked if that is the frame, or an object the frame would stop.
    half = (sep_mm(pose1[4]) - sep_mm(pose0[4])) / 2 * MM
    if half:
        axis = np.array([np.cos(turned(pose1[3])), np.sin(turned(pose1[3]))])
        for side, a, b in zip((-1, 1), finger_polys(end), v.fingers):
            path_g = _grow(_raster([_hull(a, b)]), CONTACT_MM)
            if half > 0 and tip1 - CLEAR_MM < FRAME_MM and (_FRAME & path_g).any():
                v.reason = "blocked: finger opening against the frame"
                return v
            met = [n for n, m in masks.items() if n not in held and tops[n] > tip1 - CLEAR_MM and (m & path_g).any()]
            if half > 0:
                met = _chain(met, masks)
                n = _jammed(met, masks, side * half * axis * _PX)
                if n:
                    v.reason = f"blocked: opening pushes {', '.join(met)} with {n} against the frame"
                    return v
            chain += [n for n in met if n not in chain]
    v.allowed, v.pushed = True, chain
    v.held = [] if half > 0 else held + [n for n in _clamped(pose1, masks, tops) if n not in held] if half < 0 else held
    v.reason = f"pushes {', '.join(chain)}" if chain else "free"
    return v
