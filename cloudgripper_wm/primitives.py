"""Scripted play primitives on the filtered env: push, reset to the centre, grasp and place, cube into the slot,
rope drag. THEY MOVE THE ROBOT.

    env = FilteredCloudGripperWrapper(CloudGripperEnv(...)); env.reset()
    prim = Primitives(env)
    prim.reset_objects()                       # make the scene fit: one planned move at a time, checked after each
    prim.push("pan", (1, 0), 30)               # 30 mm along +x
    prim.pick_place("cube_white", (0.4, 0.5))
    prim.cube_into_slot("cube_blue")
    prim.rope_drag(0, (0.1, 0.0))              # grasp the rope near one end and drag it

Every primitive is a list of absolute moves. Each move is sent through `env.step` as delta actions within the env's
per-axis step limit (`constants.PLAY_MAX_DELTA`), the interface the world model uses, and the collision filter
judges each step. A primitive returns True if all its moves were sent. If the filter blocks one, the primitive is given up:
the arm goes to the top height and False is returned; the caller picks the next primitive (Kei, 2026-11-25).
Positions are read once, when the primitive starts, from `env.states`.

Written for cell 20 and its five objects. ponytail, all of it untested on the robot as of 2026-11-25:
- heights, approach distance and waiting times below are first guesses to tune in supervised runs;
- a primitive given up while holding an object drops it from the top height;
- taking a cube or the rope out of the slot, and the rope into the slot, are not written yet.
"""
from __future__ import annotations

import copy
import re
from types import SimpleNamespace
from typing import Callable

import cv2
import numpy as np

from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm.envs.filtered_wrapper import CELL_PARK

CENTRE = (0.44, 0.45)      # middle of cell 20's glass, robot x, y
CENTRE_RADIUS = 0.15       # reset: objects farther than this (21 mm) from CENTRE are pushed back to it
PUSH_TIP_MM = 3.0          # tip height while pushing an object that stands clear of the frame
OVER_FRAME_TIP_MM = 8.6    # ... and when the push starts over the frame (6.25 mm): only objects 10 mm and taller
OVER_ROPE_TIP_MM = 10.6    # ... and when it starts on the rope (8 mm, soft: CLEAR_MM + 0.6 over it): only objects 4 mm
                           # taller, the slot (16 mm). play_1: the slot lay in the rope's bend, the rope or the pan under
                           # every start (Kei, 2026-11-27: pushing the slot should be possible)
APPROACH_MM = 10.0         # a push starts this far behind the object
SLOT_DROP_MM = 3.0         # a cube is let go with the tips this far above the slot's top (its bottom 2.4 mm above;
                           # the filter wants CLEAR_MM between a held object's bottom and what is under it)
EDGE_SHIFT_MM = 2.0        # grasping a cube that lies against the frame: the tips go this far towards the glass
GRIP_LEVELS = (0.1, 0.45, 0.6, 0.825, 1.0)  # the only gripper commands (Kei, 2026-12-03): closed, rope grasp,
                           # rope fallback and pan handle, open, wide clamp; the training data stores the level index
WIDE_OPEN = 1.0            # widest gripper command: 29.7 mm between tip centres, 24.7 mm between the tips (2026-11-27);
                           # only for the pan's 20 mm round part, the cell's range stays at 0.825 for everything else
PAN_HANDLE_MM = (15.5, 13.0, 11.0, 17.0)  # centre of the pan's round part to where the handle is held, tried in this order; Pan.stl: handle from 10 to 21 mm out
PAN_OFFSET_MM = (1.5, 3.0)  # round-part clamp off its centre (Kei, 2026-11-30, assets/pan_grasp.png): the chord
                   # between the tips is shorter than the 20 mm diameter, so the wide-open tips fit where a centred clamp
                   # does not (prim_31: pan 6.5 mm from the frame, no centred spot even with the pan alone). The tips meet
                   # the rim at asin(offset / 10 mm), 9 and 17 deg off square: small, so that friction holds the squeeze.
                   # ponytail: friction not measured; if the pan squirts out of the clamp, keep 1.5 only
PAN_HANDLE_OPEN = (0.6,)  # ... with the usual opening first, then this (21.8 mm between tip centres; 0.55 dropped for GRIP_LEVELS; the 8 mm
                   # handle needs about 18). The pan 8.5 mm from the frame (play_1 episodes 9-10): at the usual opening
                   # the frame-side tip came down on the frame. At 7 mm (episode 11) nothing fits: a person
ROOM_PUSH_MM = 25.0  # making room: how far an object in the way is pushed (also half that) or the rope dragged
RESET_ACTIONS = 8  # reset: actions, each followed by a scene check, before the problems are left to a person
RESET_PUSH_MM = 30.0  # reset: the longer of the two push lengths tried (prim_31: a 30 mm push almost along the frame, 10 deg
                      # off it, was the one move that fit the pan 6.5 mm from the frame; it ends 12 mm from it)
UNBLOCK_MARGIN_MM = 1.0  # making room: a moved object counts as out of the tips' way this far beyond the filter's margin
                         # (tracked outlines are about 1 mm large); the filter has the last word when the move is tried
UNBLOCK_TRIES = 10  # making room: candidate moves asked of the filter, best predicted first
ROPE_STEP_MM = 8.0  # rope grasp: points tried every this far along the whole rope (`_rope_path`)
ROPE_OPEN = 0.45  # rope grasp: the gripper opens this far only (17.9 mm between tip centres, ~13 mm between the tips for an
                  # 8 mm rope): fully open (22.5 mm gap) the far tip came down on the pan or slot beside the rope (play_1
                  # episode 9). ponytail: spacing interpolated from GRIP_TO_SEP_MM; measure it if grasps miss
ROPE_END_MM = 20.0  # ... starting this far in from either end (Kei, 2026-11-27: thinner at the tip; was 12)
ROPE_HIDDEN_END_MM = 6.0  # ... or this far from an end that touches another object: the rope goes on out of sight there
                          # (onto the slot, under the pan; prim_34: 42 mm of rope seen, the only fits 8 to 12 mm from that end)
ROPE_GRASP_WAYS = ((0, ROPE_OPEN), (0, 0.6), (15, ROPE_OPEN), (-15, ROPE_OPEN), (30, 0.6), (-30, 0.6))  # rope grasp: (turn off
                  # square across the rope, deg; opening), in this order: turned, the tips stand closer to the rope and
                  # need more room (2026-12-01, the turns that fitted prim_33/34's scenes); 0.6 (was 0.55, GRIP_LEVELS; ~15.5 mm between the
                  # tips) for a rope tracked wider than ~7 mm, which with ROPE_JITTER_MM no longer fits at ROPE_OPEN
ROPE_KEEP_MM = 20.0  # rope moves: some part of the rope stays this far from the frame (play_4: 14 mm left no grasp spot)
ROPE_PRESS_MM = 20.0  # rope press-drag (`rope_press_drag`): how far the pressed part is dragged towards CENTRE
ROPE_ON_FRAME_MM = 10.0  # rope moves: how far onto the frame the rope may end, moved as one piece (`_rope_off_frame`;
                         # Kei, 2026-12-02: on the frame is fine, just not that far; prim_40's carry: 24 mm). First guess
ROPE_JITTER_MM = 0.5  # rope grasp: a spot is taken only if it fits with the rope's outline grown this much (one cell of
                      # the filter's grid). The rope's tracked outline moves between looks with the rope still (prim_36:
                      # 99% of it within 0.7 mm, one cell diagonally, at most 1.1); a spot that fitted by less (turned 15
                      # deg, tips beside the rope) was stopped on the way down ("lowering onto rope"), twice. 1.0 would
                      # also drop the frame-corner spot that worked there
PLAY_TWIST = (0.15, 0.4)  # play rope twist: the gripper turned this much (27 to 72 deg) while it clamps the rope
SLOT_TOP_MM, SLOT_FLOOR_MM = 16.0, 5.0  # Slot.stl (stored upside down): walls' top, notch floor; the notch is 13.5 mm
                           # wide and 11 mm deep, so a seated cube's top (15 mm) is below the walls
# Cube out of slot by pushing: the height command for the open tip in the notch (cube from 5 to 15 mm, floor 5 mm).
# Z_TO_TIP_MM was measured with the fingers closed; open they sit 2 to 3 mm higher (Kei, 2026-11-26). Tried: z 0 hit
# the slot's base under the notch (prim_19: tip below 5 mm), z 0.27 passed over the cube (prim_18: above 15 mm,
# where the table + 3 mm says 10.5). 0.15 is in the middle: table + 2.5 mm gives 7 mm, and if the arm stops higher
# when lowered from above, as 0.27 suggests, there are 8 mm to spare before it misses.
# 0.15 met the cube low (prim_41/42, side view: tip near the notch floor): the cube slid, yawed, wedged between the
# walls and dragged the slot 12 and 17 mm. Kei (2026-12-02): push higher, so the cube tips over the open end and rolls
# off instead of sliding. 0.21: halfway to 0.27, which passed over the cube.
# 0.21 stayed above the cube's middle: prim_49 (2026-12-03), two pushes, the cube still in the notch (Kei: a bit lower).
# ponytail: one guess between two results (0.15 wedged, 0.21 too high); tip_heights.py measures the real height
NOTCH_PUSH_Z = 0.18
# ... and higher when the tip cannot come down at NOTCH_PUSH_Z beside the slot (Kei, 2026-12-02: over the frame or the
# pan, a bit above their height, it still meets the cube). Tried 0.27 and 0.33 (by the closed-tip table 7.6 and 9.1 mm):
# 0.33 passed over the cube (prim_47, side view: the tip at the slot's top), as 0.27 did in prim_18; 0.21 meets it.
# The table is far off for the open tips lowered from above: heights to add once they are measured
NOTCH_PUSH_ZS = (NOTCH_PUSH_Z,)
NOTCH_PUSH_PAST_MM = 8.0   # the push ends with the cube's back face this far past the slot's side (2 mm left it on
                           # the edge, prim_20)
NOTCH_ROOM_ROUNDS = 2  # cube out of the slot by pushing: objects moved out of the tips' way first, one a round
NOTCH_PUSH_TRIES = 2       # pushes while the cube is still seen in the notch afterwards, each planned afresh from the
                           # park's look. Was 3, then 1: prim_21 (2026-11-26) carried the slot between tries, unattended,
                           # and a finger pressed on the slot's edge (play never carries it: move_slot False). 2 (Kei,
                           # 2026-12-02): prim_41 pushed the cube off-centre, it yawed, wedged and stayed in the notch
NOTCH_PUSH_GAP_MM = 4.0    # ... and it comes down this far from the slot's side (2 mm was refused in prim_17: the tracked
                           # outline is about 1 mm larger than the slot, and the filter adds LOWER_MM)
SLOT_WALL_MM = 9.75        # centre of either 6 mm wall from the slot's centre, along its length (where it is grasped)
SWINGS = 2                 # cube out of slot by swinging: turns to and fro
LIFT_RISE_PX = 40           # grasp: a lifted object rises at least this much in the top view (the slot rose ~100 px)
DROP_PX = 50                # before lowering: a held object this far from where the carry should have put it was dropped
FREE_MM = 22.0             # reset: a cube is put down at least this far from every other object's outline
FREE_MIN_MM = 18.0         # ... or this far when no place is that free
PARK = CELL_PARK["robot20"]  # scene check: the arm looks from here at the top height, as the reset's first look
EDGE_MM = 10.0             # scene check: closest a rigid object may lie to the frame (the rope: some part of it farther).
                           # ponytail: first guess (a tip is 5 mm, plus the filter's margins); tune in supervised runs
PLAY_WEIGHTS = dict(pick_place=2, cube_into_slot=2, cube_out_of_slot=2, push=1, rope_drag=1, slide=2,  # play: kinds (Kei, 2026-11-27)
                    cube_onto_pan=2, cube_off_pan=2, rope_onto_slot=1, rope_off_slot=1)  # and their undoing (Kei, 2026-12-01)
CUBE_MM = 10.0  # a cube's side
PAN_DROP_MM = 3.0  # a cube is let go with the tips this far above the pan's top (as SLOT_DROP_MM)
PAN_PUSH_TIP_MM = 10.0  # pushing a cube off the pan: tips this far up, 3 mm above the 7 mm pan, below the cube's top (17)
OFF_PAN_MM = 3.0  # ... until the cube's near face is this far past the pan's outline
ROPE_REACH_MM = 40.0  # play offers rope_off_slot while the rope comes this close to the slot (outline to outline; the glass is 112 mm across)
ROPE_OFF_MM = 30.0  # rope off the slot: carried this far away from the slot, raised (Kei: raise and drag)
PLAY_OBJECTS = dict(cube_blue=2, cube_white=2, slot=0.5, pan=1, rope=1)  # play: the object is drawn by these weights
                   # among those with a candidate (Kei, 2026-12-02: grasping cubes more often; play_2 episodes 0-7 drew 4
                   # cube grasps against 23 pushes and slides. The slot's one play primitive is a push: 11 of ~40)
PLAY_RESTORE = 0.6  # play: when a cube is in the notch or on the pan, or the rope over the slot, the primitive that takes
                    # it off is drawn first this often (Kei, 2026-12-02: play_2's white cube stayed in the slot for 9
                    # episodes); nothing that failed is drawn again in that episode (`failed`)
PLAY_HOLD = (0.4, 0.3, 0.3)  # play: after a cube went into the notch or onto the pan, or the rope onto the slot, 0, 1 or 2
                             # primitives drawn before the one that undoes it can be (Kei, 2026-12-03: visit those states
                             # while other things move; play_3 always undid it next)
PLAY_NOTCH_PUSH = 0.2  # play: a cube in the notch is taken out by the notch push this often (when it fits), else lifted out
                       # (Kei, 2026-12-03: lift-out first, push sometimes; since 2026-11-26 every push failed, mostly by
                       # sliding or turning the slot, and the lift-out took the cube out each time it could reach it)
PLAY_UNSURE = 0.25  # play: rope_off_slot's weight when the top view does not put the rope over the slot (only near it;
                    # Kei, 2026-12-02: drawn 11 times in 8 episodes)
PLAY_SLIDE = ("pan",)  # play slide (clamped where it lies, moved along the glass): the pan, the one object not carried (Kei,
                       # 2026-11-27: play_1 never used it; by the frame it has no push, and contacts took it 10 -> 7 mm)
PLAY_CARRY = ("cube_blue", "cube_white")  # play pick_place: cubes only until the slot and pan grasps have run supervised
PLAY_PUSH_MM, PLAY_DRAG_MM = (10.0, 40.0), (10.0, 30.0)  # play: push and rope-drag distances, drawn uniformly
# Play only (Primitives.rng set; Kei, 2026-11-27: varied actions for the world model): each move's step limit is this
# fraction of the env's, drawn per move; each step's moving axes are scaled by 1 +- STEP_NOISE (the last step lands on
# the target); moves at the top height on different axes are merged into one with probability MERGE_P.
STEP_SCALE, STEP_NOISE, MERGE_P = (0.3, 1.0), 0.2, 0.5
PUSH_CLEAR_MM = 5.0  # a push comes down at least this far from every object but the one it pushes. The filter's own
                     # margin (LOWER_MM, 1.5 mm, small so that open tips go down around a cube) let the closed tips onto
                     # the white cube's corner behind the pan (play_1, 2026-11-27). First guess


def _clear_of(p, outlines, mm: float) -> bool:
    """Is point p (robot x, y) farther than mm from every outline (robot x, y polygons), edges included?"""
    q = tuple(float(v) for v in np.asarray(p, float) / cf.MM)
    return all(cv2.pointPolygonTest(np.float32(np.asarray(o, float) / cf.MM), q, True) < -mm for o in outlines)


def _gap_mm(a, b) -> float:
    """Shortest distance (mm) between two outlines (robot x, y polygons), negative when a corner of one is inside the
    other. ponytail: two outlines that cross without a corner inside either read as apart; the filter's raster
    check catches overlaps, this only measures clearance."""
    a, b = (np.float32(np.asarray(o, float) / cf.MM) for o in (a, b))
    return float(min(-max(cv2.pointPolygonTest(b, tuple(map(float, p)), True) for p in a),
                     -max(cv2.pointPolygonTest(a, tuple(map(float, p)), True) for p in b)))


def _blockers(reason: str, name: str) -> set | None:
    """The objects a filter or push-check reason names as in the tips' way, or None when it names something that
    cannot be moved out of the way (the frame, `name` itself) or no object at all."""
    if "lowering onto " in reason:
        b = set(reason.split("lowering onto ", 1)[1].split(", "))
    elif m := re.search(r"come down [-\d.]+ mm from (\w+)", reason):
        b = {m.group(1)}
    elif m := re.search(r" touches ([\w, ]+)$", reason):  # `_notch_push`: what the slot would push along
        b = set(m.group(1).split(", "))
    else:
        return None
    return None if b & {"the frame", name} else b


def _twisted(rot: float, twist: float) -> float:
    """The rotation command after turning by `twist`, the other way if that leaves the range."""
    return rot + twist if 0.0 <= rot + twist <= 1.0 else rot - twist


def _grown(footprint_xy, mm: float) -> np.ndarray:
    """The outline grown by `mm` all round (on the filter's grid)."""
    c = max(cv2.findContours(cf._grow(cf._raster([footprint_xy]), mm), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)[:, 0]
    return c[:, ::-1] / cf._PX + cf._LO  # grid (column y, row x) back to robot (x, y)


def _rope_path(footprint_xy, end: int = 0, others=()) -> list:
    """[(mm along the rope from end `end`, point (robot x, y), rope direction there (rad))], every ROPE_STEP_MM from
    ROPE_END_MM in from that end to ROPE_END_MM from the other (ROPE_HIDDEN_END_MM for an end within 3 mm of one of
    the outlines `others`: not the rope's tip, the rope goes on out of sight there; the rope over them is cut out, the
    largest piece kept). Measured along the rope, through
    its outline filled at 0.5 mm (bends and U shapes included): the ends are the two points farthest apart that way;
    each point is the most central one at that distance, its direction the main axis of the central cells within 6 mm
    along the rope."""
    from collections import deque
    fp = np.asarray(footprint_xy, float) / cf.MM * 2  # half millimetres
    lo = fp.min(0) - 4
    m = np.zeros(tuple(np.ceil(fp.max(0) - lo + 4).astype(int)[::-1]), np.uint8)
    cv2.fillPoly(m, [np.round(fp - lo).astype(np.int32)], 1)
    for o in others:  # where the rope lies over another object, from below that object is seen, and no rope to take
        cv2.fillPoly(m, [np.round(np.asarray(o, float) / cf.MM * 2 - lo).astype(np.int32)], 0)  # (prim_39: the rope's
    k, lab, stats, _ = cv2.connectedComponentsWithStats(m)  # mask ran across the slot, whose width passed for its middle)
    if k < 2:
        return []
    m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)  # the longest piece
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    cells = np.argwhere(m)  # (row, col)
    index = {tuple(c): i for i, c in enumerate(cells)}

    def walk(start):  # distances (half mm) through the filled outline, 8 neighbours
        d = np.full(len(cells), np.inf)
        d[start], q = 0.0, deque([start])
        while q:
            i = q.popleft()
            r, c = cells[i]
            for dr, dc, w in ((0, 1, 1), (1, 0, 1), (0, -1, 1), (-1, 0, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)):
                j = index.get((r + dr, c + dc))
                if j is not None and d[i] + w < d[j]:
                    d[j] = d[i] + w
                    q.append(j)
        return d
    a = int(np.argmax(walk(int(np.argmax(dt[cells[:, 0], cells[:, 1]])))))  # one end: farthest from the most central cell
    da = walk(a)
    b = int(np.argmax(np.where(np.isfinite(da), da, -1)))  # the other: farthest from that one
    d = (da if end == 0 else walk(b)) / 2  # mm from end `end`
    length = float(da[b]) / 2
    xy = lambda i: (cells[i][::-1] + lo) / 2 * cf.MM
    margin = [ROPE_END_MM if _clear_of(xy(e), others, 3.0) else ROPE_HIDDEN_END_MM for e in ((a, b) if end == 0 else (b, a))]
    core = dt[cells[:, 0], cells[:, 1]] >= 0.6 * dt.max()
    out = []
    for k in np.arange(margin[0], length - margin[1] + 1, ROPE_STEP_MM):
        near = core & (np.abs(d - k) <= 1.0)
        if not near.any():
            continue
        i = np.flatnonzero(near)[np.argmax(dt[cells[near, 0], cells[near, 1]])]
        win = cells[core & (np.abs(d - k) <= 6.0)][:, ::-1].astype(float)  # (x, y) half millimetres
        v = np.linalg.svd(win - win.mean(0), full_matrices=False)[2][0] if len(win) > 2 else np.array([1.0, 0.0])
        out.append((float(k), xy(i), float(np.arctan2(v[1], v[0]))))
    return out


def z_for_tip(mm: float) -> float:
    """The height command that puts the tips `mm` above the glass (inverse of collision_filter.tip_mm)."""
    z, t = zip(*cf.Z_TO_TIP_MM)
    return float(np.interp(mm, t, z))


def _rect_angle(footprint_xy) -> tuple[float, float]:
    """Direction (rad) of the fitted rectangle's long side in robot x, y, and its long / short ratio."""
    (_, _), (w, h), a = cv2.minAreaRect(np.float32(footprint_xy) * 1000)
    return (np.deg2rad(a) if w >= h else np.deg2rad(a + 90)) % np.pi, max(w, h) / max(min(w, h), 1e-6)


def _pan_handle(footprint_xy) -> tuple[np.ndarray, np.ndarray]:
    """Centre of the pan's round part and the handle's direction (unit vector), robot x, y. The round part's centre
    is the outline's most inward point; the outline's centre of area lies from there towards the handle."""
    fp = np.asarray(footprint_xy, float) / cf.MM * 4  # quarter millimetres
    lo = fp.min(0) - 8
    m = np.zeros(tuple(np.ceil(fp.max(0) - lo + 8).astype(int)[::-1]), np.uint8)
    cv2.fillPoly(m, [np.round(fp - lo).astype(np.int32)], 1)
    disc = np.array(cv2.minMaxLoc(cv2.GaussianBlur(cv2.distanceTransform(m, cv2.DIST_L2, 5), (0, 0), 2))[3], float)
    mo = cv2.moments(m, binaryImage=True)
    u = np.array([mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]]) - disc
    n = np.linalg.norm(u)
    return (disc + lo) / 4 * cf.MM, (u / n if n > 2 else None)  # under half a millimetre: no handle seen (mask cut short)


class Primitives:
    def __init__(self, env, on_step: Callable[[str, bool], None] | None = None) -> None:
        """`env`: a FilteredCloudGripperWrapper after reset. `on_step(label, blocked)`: called after every move."""
        self.env, self.u, self.on_step = env, env.unwrapped, on_step
        self.open, self.closed = self.u._gripper_range[1], self.u._gripper_range[0]
        self.surprise: str | None = None  # set when the cameras contradict the plan (not lifted, dropped, closed on
                                          # nothing): the collection runs a self-check next; the caller clears it
        self._done: list | None = None  # reset: (move, ok) done in this reset (`_skip`)
        self.failed: set = set()  # play: (primitive, object) that failed in this episode (`collect` clears it)
        self.hold = 0  # play: draws left before an undo may be drawn (PLAY_HOLD; set by `collect`)
        self.rng = None  # play sets it: varied step sizes and merged moves (STEP_SCALE); None: equal steps, one axis group a move

    # ------------------------------------------------------------------ moves
    def goto(self, label: str, x=None, y=None, z=None, rot=None, grip=None) -> bool:
        """Move the named axes to absolute values, in equal delta steps within the env's per-axis limit (with `rng`:
        a limit drawn per move and noisy steps), each through the filter; False as soon as one step is blocked."""
        target = np.array([v if v is not None else p for v, p in zip((x, y, z, rot, grip), self.u._target_pos)], np.float32)
        target[:2] = np.clip(target[0], *self.u._x_range), np.clip(target[1], *self.u._y_range)  # as the env will clip
        # the gripper too (play_4 episode 67, 2026-12-03: a blocked pan grasp left it at 1.0, above robot20's 0.825 once
        # its widened range was restored; the next move kept 1.0 as its target, the env clipped every step back to 0.825
        # and the park was sent for ever)
        target[4] = np.clip(target[4], *self.u._gripper_range)
        if not np.isclose(target[4], GRIP_LEVELS, atol=1e-4).any():
            raise ValueError(f"{label}: gripper {target[4]:.3f} is not one of GRIP_LEVELS {GRIP_LEVELS}")
        limit = self.u.max_delta * (self.rng.uniform(*STEP_SCALE) if self.rng is not None else 1.0)
        limit[4] = self.u.max_delta[4]  # the gripper is binary (Kei, 2026-11-27): all of it in the first step, as far as
        # the env's limit allows (0.9: every level change in one step, so no value between levels; Kei, 2026-12-03)
        while (n := int(np.ceil((np.abs(target - self.u._target_pos) / limit).max() - 1e-6))) > 0:
            delta = (target - self.u._target_pos) / n  # what is left, in n equal steps: the last ends exactly on target
            if self.rng is not None and n > 1:
                delta = np.clip(delta * self.rng.uniform(1 - STEP_NOISE, 1 + STEP_NOISE, 5), -self.u.max_delta, self.u.max_delta)
            delta[4] = np.clip(target[4] - self.u._target_pos[4], -self.u.max_delta[4], self.u.max_delta[4])
            # wait long enough for the arm to arrive before the next picture: the filter trusts the commanded pose
            wait, self.u.dwell_time = self.u.dwell_time, step_wait(self.u, delta)
            before = self.env.n_blocked
            try:
                self.env.step(delta)
            finally:
                self.u.dwell_time = wait
            blocked = self.env.n_blocked > before
            if self.on_step:
                self.on_step(label, blocked)
            if blocked:
                return False
        return True

    def _run(self, name: str, moves: list[tuple[str, dict]]) -> bool:
        if self.rng is not None:  # play: neighbouring moves at the top height on different axes, sometimes as one (the
            merged, z = [], float(self.u._target_pos[2])  # tips are 27 mm up there: nothing to meet)
            for label, kw in moves:
                if merged and z >= 1.0 and "z" not in kw and "z" not in merged[-1][1] and not (kw.keys() & merged[-1][1].keys()) and self.rng.random() < MERGE_P:
                    merged[-1] = (f"{merged[-1][0]} + {label}", {**merged[-1][1], **kw})
                else:
                    merged.append((label, kw))
                z = kw.get("z", z)
            moves = merged
        for label, kw in moves:
            if not self.goto(f"{name}: {label}", **kw):
                self._give_up(name)
                return False
        return True

    def _give_up(self, name: str) -> None:
        """Arm to the top height, empty-handed. What is held at the bottom is let go where it is (it rests on the
        glass); what is held higher up is put back where it was picked up (that spot was free), after the drop check;
        only if the filter refuses that is it dropped from the top height. prim_28: a cube given up over the pan was
        dropped onto it from the top height."""
        if self.env.held and self.u._target_pos[2] < 0.5:
            self._let_go(f"{name}: given up")
        self.goto(f"{name}: given up, raising", z=1.0)
        back = getattr(self, "_lifted", None)
        if self.env.held and back is not None and self._still_held(f"{name}: given up") and self.env.held:
            x, y = back[1]
            if self.goto(f"{name}: given up, back where it was taken", x=float(x), y=float(y)) and \
                    self.goto(f"{name}: given up, down", z=0.0) and self._let_go(f"{name}: given up"):
                self.goto(f"{name}: given up, up", z=1.0)
                return
            self.goto(f"{name}: given up, raising", z=1.0)
        if self.env.held:
            self.goto(f"{name}: given up, dropping {', '.join(self.env.held)}", grip=self.open)

    def _reclose(self, name: str) -> bool:
        """Send the closed command again (Kei, 2026-11-26: a gripper stopped by a wide object gets a fresh command), as
        one zero step: the env sends only changed axes, so the gripper axis is marked unsent. Was an ease-off to 0.15
        and a close; 0.15 is not in GRIP_LEVELS (Kei, 2026-12-03)."""
        self.u._last_sent_pos[4] = np.inf
        wait, self.u.dwell_time = self.u.dwell_time, 1.0 * wait_scale(self.u)
        before = self.env.n_blocked
        try:
            self.env.step(np.zeros(5, np.float32))
        finally:
            self.u.dwell_time = wait
        blocked = self.env.n_blocked > before
        if self.on_step:
            self.on_step(f"{name}: close again", blocked)
        return not blocked

    def _let_go(self, name: str) -> bool:
        """Open the gripper here; if the filter blocks that (a tip would push a neighbour against the frame), go up
        a step at a time and open as soon as it is allowed: the object drops from there (Kei, 2026-11-25)."""
        grip = ROPE_OPEN if self.env.held == ["rope"] else self.open  # play_3: opened fully, the rope's tips hit the frame (4x)
        while not self.goto(f"{name}: let go", grip=grip):
            if self.u._target_pos[2] >= 1.0 or not self.goto(f"{name}: no room to open, up a step", z=min(1.0, float(self.u._target_pos[2]) + 0.25)):
                return False
        return True

    def _cmd(self, tips_xy, rot: float) -> dict:
        """The commanded x, y that puts the tips' midpoint at tips_xy with the gripper at `rot` (0 to 1)."""
        th = cf.turned(rot)
        turn = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ cf.TOOL_OFFSET_TURNING
        x, y = np.asarray(tips_xy, float) - cf.TOOL_OFFSET - turn
        return dict(x=float(x), y=float(y))

    def _on_glass(self, name: str, say: bool = True):
        s = self.env.states.get(name)
        if s is not None and s.status == "on_glass" and s.footprint_xy is not None:
            return s
        if say:
            print(f"{name} is not on the glass ({'not in the scene' if s is None else s.status + (' on ' + s.on if s.on else '')}): nothing done", flush=True)
        return None

    # ------------------------------------------------------------------ primitives
    def _push_plan(self, name: str, direction, dist_mm: float, say: bool = True, onto_rope: bool = False, offset_mm: float = 0.0):
        """(rot, tips start, tips end, tip height mm) for a push of `name`, or None when it cannot be done. offset_mm:
        the push line this far beside the centre (across the direction, to its left)."""
        s = self._on_glass(name, say)
        if s is None:
            return None
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        c, fp = np.array(s.xy) + np.array([-d[1], d[0]]) * offset_mm * cf.MM, np.asarray(s.footprint_xy)
        back = float(((c - fp) @ d).max())  # how far the object reaches behind its centre
        rot = cf.rot_for(np.arctan2(d[1], d[0]) + np.pi / 2)
        x0, y0, x1, y1 = cf.GLASS
        m = cf.CLEAR_MM * cf.MM

        def inside(p):  # both closed tips over the glass, clear of the frame
            t = np.concatenate(cf.finger_polys([*self._cmd(p, rot).values(), 0, rot, self.closed]))
            return x0 + m <= t[:, 0].min() and t[:, 0].max() <= x1 - m and y0 + m <= t[:, 1].min() and t[:, 1].max() <= y1 - m

        # the run-up is shortened when the frame is close behind the object (pan 17 mm from the frame, 2026-11-26)
        # ... or when the arm cannot reach the full run-up over the frame (tips 3.8 mm behind the command at 90 deg)
        (ax, bx), (ay, by) = self.u._x_range, self.u._y_range
        reach = lambda p: (q := self._cmd(p, rot)) and ax <= q["x"] <= bx and ay <= q["y"] <= by
        starts = [c - d * (back + (cf.FINGER_MM[1] / 2 + a) * cf.MM) for a in (APPROACH_MM, 6.0, 3.0)]
        # ... and when the full one would come down near another object (prim_44: the pan against the slot's back)
        others = [o.footprint_xy for n, o in self.env.states.items() if n not in (name, "rope") and getattr(o, "footprint_xy", None) is not None]
        clear = lambda p: all(_gap_mm(f, o) >= PUSH_CLEAR_MM for f in cf.finger_polys([*self._cmd(p, rot).values(), 0, rot, self.closed]) for o in others)
        start = next((p for p in starts if inside(p) and clear(p)), next((p for p in starts if inside(p)), next((p for p in starts if reach(p)), starts[0])))
        end = c + d * (dist_mm * cf.MM - back - cf.FINGER_MM[1] / 2 * cf.MM)
        tip = PUSH_TIP_MM
        if not inside(start):  # the push starts over the frame
            if s.height_mm < 10:
                if say:
                    print(f"push {name}: the frame is right behind it and it is too low to catch from over the frame: nothing done", flush=True)
                return None
            tip = OVER_FRAME_TIP_MM
        rope = self.env.states.get("rope") if name != "rope" else None
        # the slot's notch is open on both long sides from 5 mm up (13.5 mm wide, a cube in it): up there only its ends,
        # within 45 deg of its length, are solid wall
        solid = name != "slot" or abs(np.cos(np.arctan2(d[1], d[0]) - _rect_angle(fp)[0])) >= np.cos(np.pi / 4)
        on_rope = not onto_rope and getattr(rope, "footprint_xy", None) is not None and \
            min(_gap_mm(f, rope.footprint_xy) for f in cf.finger_polys([*self._cmd(start, rot).values(), 0, rot, self.closed])) < PUSH_CLEAR_MM
        if on_rope and s.height_mm >= OVER_ROPE_TIP_MM + 4 and solid:
            tip = max(tip, OVER_ROPE_TIP_MM)  # the tips come down over the rope and meet the object's wall
        elif on_rope:
            # through the rope (Kei, 2026-11-27): the tips come down behind the rope's far edge, low, and push the rope
            # into the object. The rope's outline within the tips' width (+ PUSH_CLEAR_MM) of the push line counts
            loop = np.vstack([rope.footprint_xy, rope.footprint_xy[:1]])
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]
            t = np.arange(0, arc[-1], cf.MM)
            r = np.c_[np.interp(t, arc, loop[:, 0]), np.interp(t, arc, loop[:, 1])] - c  # every 1 mm
            half = (cf.sep_mm(self.closed) / 2 + cf.FINGER_MM[0] + PUSH_CLEAR_MM) * cf.MM
            band = r[np.abs(r @ np.array([-d[1], d[0]])) <= half]
            back = max(back, float(-(band @ d).min(initial=np.inf)))  # how far the rope reaches behind the centre
            start = next((p for p in (c - d * (back + (cf.FINGER_MM[1] / 2 + a) * cf.MM) for a in (APPROACH_MM, 6.0, 3.0)) if inside(p)), None)
            if start is None:
                if say:
                    print(f"push {name}: the rope is behind it and no room behind the rope: nothing done", flush=True)
                return None
            tip = PUSH_TIP_MM
        if not (reach(start) and reach(end)):
            if say:
                print(f"push {name}: the arm cannot reach behind it (outside its range): nothing done", flush=True)
            return None
        return rot, start, end, tip

    def _push_fits(self, name: str, plan, say: bool = False, onto_rope: bool = False) -> bool:
        """Does the filter allow the lowering behind `name` and the push itself, as the scene is now, with the tips
        coming down PUSH_CLEAR_MM from every other object they could meet (not one they stay CLEAR_MM above)?
        onto_rope: the tips may come down onto the rope (it is soft); the push itself is checked as always."""
        return not self._push_why(name, plan, say, onto_rope)

    def _push_down(self, plan) -> list:
        """The pose at the bottom behind the object, where the closed tips come down for a push."""
        rot, start, _, tip = plan
        return [*self._cmd(start, rot).values(), z_for_tip(tip), rot, self.closed]

    def _push_why(self, name: str, plan, say: bool = False, onto_rope: bool = False) -> str:
        """Why the push `plan` of `name` may not be done ("" when it may): see `_push_fits`."""
        rot, start, end, tip = plan
        over, z = [*self._cmd(start, rot).values(), 1.0, rot, self.closed], z_for_tip(tip)
        down = [*over[:2], z, rot, self.closed]
        why = ""
        for n, s in self.env.states.items():  # first: it is cheap, the filter's checks are not (~16 ms each)
            if not why and n != name and not (onto_rope and n == "rope") and getattr(s, "footprint_xy", None) is not None and s.height_mm > tip - cf.CLEAR_MM:
                g = min(_gap_mm(f, s.footprint_xy) for f in cf.finger_polys(down))
                why = f"the tips would come down {g:.1f} mm from {n} (needs {PUSH_CLEAR_MM:.0f})" if g < PUSH_CLEAR_MM else ""
        for a, b, soft in ((over, down, ("rope",) if onto_rope else ()), (down, [*self._cmd(end, rot).values(), z, rot, self.closed], ())):
            v = cf.check(a, b, self.env.states, soft=soft) if not why else None
            why = why or ("" if v.allowed else v.reason)
        if why and say:
            print(f"push {name}: {why}, not tried", flush=True)
        return why

    def push(self, name: str, direction, dist_mm: float, onto_rope: bool = False, offset_mm: float = 0.0) -> bool:
        """Push `name` by dist_mm along `direction` (robot x, y) with the closed gripper held across the direction.
        Asked of the filter first (`_push_fits`): one it would stop is not tried, nothing moves (play_1: two pushes
        went down and were stopped on the way). onto_rope: the tips may come down onto the rope, it is soft (Kei,
        2026-12-02: rather than a hand moving things); the push itself is checked as always. offset_mm: see _push_plan."""
        plan = self._push_plan(name, direction, dist_mm, onto_rope=onto_rope, offset_mm=offset_mm)
        if plan is None or not self._push_fits(name, plan, say=True, onto_rope=onto_rope):
            return False
        rot, start, end, tip = plan
        label = f"push {name}"
        if not self._run(label, [("up", dict(z=1.0)), ("close", dict(grip=self.closed)), ("turn", dict(rot=rot)), ("behind it", self._cmd(start, rot))]):
            return False
        self.env.soft = ("rope",) if onto_rope else ()  # the filter lets the tips down onto it
        try:
            ok = self._run(label, [("down", dict(z=z_for_tip(tip)))])
        finally:
            self.env.soft = ()
        return ok and self._run(label, [("push", self._cmd(end, rot)), ("up", dict(z=1.0))])

    def _fingers(self, c, th: float, grip: float) -> list:
        """The tips' outlines at the bottom, midpoint c, gripper axis th (rad), opened to grip."""
        rot = cf.rot_for(th)
        return cf.finger_polys([*self._cmd(c, rot).values(), 0.0, rot, grip])

    def _lower(self, c, th: float, grip: float):
        """The filter's verdict on going straight down to the glass at midpoint c, axis th, opened to grip."""
        rot = cf.rot_for(th)
        over = [*self._cmd(c, rot).values(), 1.0, rot, grip]
        return cf.check(over, [*over[:2], 0.0, rot, grip], self.env.states)

    def _did(self, label: str, run: Callable[[], bool]) -> bool:
        """Run a reset or room-making move and note it (`_done`, during a reset). True: it was tried."""
        print(f"{label}", flush=True)
        ok = run()
        if self._done is not None:
            self._done.append((label, ok))
        return True

    def _skip(self, label: str) -> bool:
        """Not planned again in this reset: a move that failed, or one done twice already (the scene did not change as
        predicted; in the mock's still scene a carry was planned 8 times over)."""
        done = self._done or []
        return (label, False) in done or sum(l == label for l, _ in done) >= 2

    def _unblock(self, name: str, ways) -> bool:
        """Every way to act on `name` is blocked. `ways`: (the tips' outlines where they would come down, the reason
        they may not, the clearance they need from others, mm). Moves one object out of the way of as many of them as
        it can (Kei, 2026-11-30: reset problem solving automatic for most scenes, not case by case). Candidates: each
        object a reason names (a way blocked by the frame or by `name` itself is left out), pushed ROOM_PUSH_MM or half
        that in 12 directions and ending EDGE_MM + 5 mm from the frame; a carried cube also taken to a free spot; the
        rope dragged away from the blocked ways. The outcome is predicted by moving that object's outline; ranked by
        (ways freed, ways with that object out of them), the best UNBLOCK_TRIES are asked of the filter in that order
        and the first that fits is done: True. False: nothing fits, nothing moved. The caller looks again and plans
        again (grasp: its spots once more; reset: its next step).

        ponytail: one object at a time, predicted as a rigid outline shift (what a push takes along, rotation and the
        rope's bending are ignored); the closed loop makes up for it, as long as each move helps on its own.
        A move that ends touching `name`, or what it stands on, is not one (prim_37's scene: the pan pushed against the
        slot the cube was to be pushed out of; the push would then have taken the pan and the rope along)."""
        ways = [(f, b, mm) for f, r, mm in ways if (b := _blockers(r, name))]
        st = self.env.states.get(name)
        base = st.on if st is not None and st.status == "stacked" else name
        base_fp = getattr(self.env.states.get(base), "footprint_xy", None)
        x0, y0, x1, y1 = cf.GLASS
        m = (EDGE_MM + 5) * cf.MM
        inside = lambda fp: fp[:, 0].min() > x0 + m and fp[:, 0].max() < x1 - m and fp[:, 1].min() > y0 + m and fp[:, 1].max() < y1 - m
        ranked = []
        for n in sorted({n for _, b, _ in ways for n in b}):
            s = self._on_glass(n, say=False)
            if s is None:
                continue
            fp = np.asarray(s.footprint_xy)
            if n == "rope":  # dragged away from where it blocks (rope_drag picks the spot and the direction)
                at = np.mean([np.concatenate(f).mean(0) for f, b, _ in ways if n in b], axis=0)
                d = np.asarray(s.xy, float) - at
                moves = [(f"{name}: making room, dragging the rope away from {np.round(at, 3)}", d / max(np.linalg.norm(d), 1e-9) * ROOM_PUSH_MM * cf.MM,
                          lambda at=at: self.rope_drag(0, (ROOM_PUSH_MM * cf.MM, 0.0), away_from=at), lambda at=at: not isinstance(self._rope_spot(0, near=at), list))]
            else:
                moves = []
                for t in np.arange(0, 2 * np.pi, np.pi / 6):
                    for mm in (ROOM_PUSH_MM, ROOM_PUSH_MM / 2):
                        d = np.array([np.cos(t), np.sin(t)])
                        plan = lambda n=n, d=d, mm=mm: self._push_plan(n, d, mm, say=False)
                        moves.append((f"{name}: making room, pushing {n} {mm:.1f} mm at {np.degrees(t):.0f} deg", d * mm * cf.MM,
                                      lambda n=n, d=d, mm=mm: self.push(n, d, mm),
                                      lambda n=n, plan=plan: (p := plan()) is not None and not self._push_why(n, p)))
                spot = self._free_spot(n) if n in PLAY_CARRY else None
                if spot is not None:
                    moves.append((f"{name}: making room, carrying {n} to {np.round(spot, 3)}", spot - np.asarray(s.xy, float),
                                  lambda n=n, spot=spot: self.grasp(n, make_room=0) and self.place(spot),
                                  lambda n=n, s=s: any(self._lower(*sp).allowed for sp in self._grasp_spots(n, s, lift=True))))
            for label, v, run, fits in moves:
                moved = fp + v
                if self._skip(label) or (n != "rope" and not inside(moved) and self._edge_mm(n, SimpleNamespace(footprint_xy=moved)) < self._edge_mm(n, s)) \
                        or (base_fp is not None and _gap_mm(moved, base_fp) <= cf.CONTACT_MM + 1):
                    continue
                out = [b for f, b, mm in ways if n in b and min(_gap_mm(p, moved) for p in f) > mm]
                if out:
                    ranked.append(((sum(b == {n} for b in out), len(out)), label, run, fits))
        ranked.sort(key=lambda r: r[0], reverse=True)
        for _, label, run, fits in ranked[:UNBLOCK_TRIES]:
            if fits():
                return self._did(label, run)
        return False

    def _reset_step(self, name: str) -> bool:
        """One reset action for `name`, named by the scene check; True when one was done (it may have failed: it is
        then not planned again in this reset). The rope is dragged in from either end. A rigid object: of the moves
        of it the filter allows now (slid, clamped where it lies, from the first clamp spot that fits, towards the
        centre or up to 60 deg off; a carried cube taken to a free spot; pushed the distance it needs or
        RESET_PUSH_MM in 24 directions), the one predicted to bring it nearest EDGE_MM + 5 mm from the frame (any
        farther counts the same), then the shortest (a carry counts as 100 mm). None allowed: `_unblock` moves what is
        in the way of most of them."""
        s = self._on_glass(name, say=False)
        if s is None:
            return False
        fp, edge = np.asarray(s.footprint_xy), self._edge_mm(name, s)
        inward = np.subtract(CENTRE, s.xy) / max(np.linalg.norm(np.subtract(CENTRE, s.xy)), 1e-9)
        mm = max(10.0, EDGE_MM + 10 - edge)
        if name == "rope":
            if isinstance(self._rope_spot(0), list):  # no grasp anywhere: pressed and dragged in (play_4 episode 18)
                label = "reset: pressing the rope and dragging it in"
                return not self._skip(label) and self._did(label, self.rope_press_drag)
            for end in (0, 1):
                label = f"reset: dragging the rope {mm:.0f} mm in from end {end}"
                if not self._skip(label):
                    return self._did(label, lambda: self.rope_drag(end, tuple(inward * mm * cf.MM)))
            return False
        after = lambda v: min(self._edge_mm(name, SimpleNamespace(footprint_xy=fp + v)), EDGE_MM + 5)  # past it: all as good
        turn = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ inward
        options, blocked = [], []
        for c, th, grip in self._grasp_spots(name, s, lift=False):
            v = self._lower(c, th, grip)
            if not v.allowed:
                blocked.append((self._fingers(c, th, grip), v.reason, cf.LOWER_MM + UNBLOCK_MARGIN_MM))
                continue
            rot = cf.rot_for(th)
            down = [*self._cmd(c, rot).values(), 0.0, rot, self.closed]
            for d in map(turn, np.radians([0, 30, -30, 60, -60])):
                if cf.check(down, [*self._cmd(np.asarray(c) + d * mm * cf.MM, rot).values(), 0.0, rot, self.closed], self.env.states, [name]).allowed:
                    options.append((after(d * mm * cf.MM), -mm, f"reset: sliding {name} {mm:.0f} mm", lambda d=d: self.slide(name, d, mm)))
                    break
            spot = self._free_spot(name) if name in PLAY_CARRY else None
            if spot is not None:
                options.append((after(spot - np.asarray(s.xy, float)), -100.0, f"reset: carrying {name} to {np.round(spot, 3)}", lambda: self.pick_place(name, spot)))
            break  # the clamp takes the first spot that fits
        for t in np.arange(0, 2 * np.pi, np.pi / 12):
            d = np.array([np.cos(t), np.sin(t)])
            for length in sorted({mm, RESET_PUSH_MM}):
                plan = self._push_plan(name, d, length, say=False)
                if plan is None:
                    continue
                why = self._push_why(name, plan)
                if why:
                    blocked.append((cf.finger_polys(self._push_down(plan)), why, PUSH_CLEAR_MM + UNBLOCK_MARGIN_MM))
                else:
                    options.append((after(d * length * cf.MM), -length, f"reset: pushing {name} {length:.0f} mm at {np.degrees(t):.0f} deg",
                                    lambda d=d, length=length: self.push(name, d, length)))
        options = [o for o in options if o[0] > edge + 2 and not self._skip(o[2])]
        if options:
            _, _, label, run = max(options, key=lambda o: o[:2])
            return self._did(label, run)
        return self._unblock(name, blocked)

    def _free_spot(self, name: str) -> np.ndarray | None:
        """The place nearest CENTRE, EDGE_MM + 10 mm from the frame, that is at least FREE_MM from every other object's
        outline (edges included; prim_28: corners only put a cube on the pan's edge), else FREE_MIN_MM (prim_46: four
        objects on the glass left no place 22 mm from all; the open tips reach 16 mm from the cube's centre, and the
        place itself is asked of the filter), or None: no free place."""
        others = [np.asarray(s.footprint_xy) for n, s in self.env.states.items() if n != name and getattr(s, "footprint_xy", None) is not None]
        x0, y0, x1, y1 = cf.GLASS
        m = (EDGE_MM + 10) * cf.MM
        ring = [np.array(CENTRE) + r * np.array([np.cos(t), np.sin(t)]) for r in (0, 0.07, 0.14, 0.21, 0.28, 0.35) for t in np.arange(0, 2 * np.pi, np.pi / 8)]
        ring = [p for p in ring if x0 + m < p[0] < x1 - m and y0 + m < p[1] < y1 - m]
        return next((p for mm in (FREE_MM, FREE_MIN_MM) for p in ring if _clear_of(p, others, mm)), None)

    def reset_objects(self) -> list[str]:
        """Make the scene fit for play (Kei, 2026-11-27: with as little moving as possible; 2026-11-30: automatic for
        most scenes, not solved case by case): one action at a time for the first object the scene check names that
        has one (`_reset_step`: a move of it, or of what blocks every move of it), then the scene is checked again; at
        most RESET_ACTIONS actions. Returns the problems left (none: fit). An object not on the glass cannot be brought
        back here: it stays a problem, for a person. The pan is never carried (by its handle it tilts), only slid or
        pushed. `scripts/debug/reset_replay.py` runs this on saved scenes offline."""
        problems = self.scene_check()
        self._done = []
        try:
            for _ in range(RESET_ACTIONS):
                if not any(self._reset_step(p.split(":")[0]) for p in problems):  # the first object with an action
                    break
                problems = self.scene_check()
        finally:
            self._done = None
        return problems

    def _edge_mm(self, name: str, s) -> float:
        """How far (mm) `s` lies from the frame: its nearest point; for the rope its farthest point (scene check)."""
        x0, y0, x1, y1 = cf.GLASS
        p = np.atleast_2d(s.footprint_xy)
        d = np.min([p[:, 0] - x0, x1 - p[:, 0], p[:, 1] - y0, y1 - p[:, 1]], axis=0) / cf.MM
        return float(d.max() if name == "rope" else d.min())

    def scene_check(self) -> list[str]:
        """Is the scene fit for a play episode (Kei, 2026-11-27)? Parks the arm at PARK, looks again, and returns the
        problems, none when fit: every object accounted for, on the glass or stacked on one that is (a cube in the
        slot's notch, or read as on the slot without it: play_1 episode 13 stopped on a seated cube the tracker missed
        in the notch; Kei: only what needs a person stops play); no rigid object within EDGE_MM of the frame; the rope only when all of it is (Kei: it is dragged from wherever along it
        the tips fit, so a rope with any part well inside is fine). On problems the caller runs reset_objects (it fixes
        what is named here, checking again after each), then stops for a person if problems are left."""
        from cloudgripper_wm.perception.scene_tracker import INVENTORY  # here: that module loads torch
        park = lambda: self.goto("scene check: up", z=1.0) and self.goto("scene check: park", x=PARK[0], y=PARK[1])
        # blocked: look again from here, then once more (play_4 episodes 97 and 129, 2026-12-04: a cube on the glass,
        # lost from below, read as stacked on the slot, 26 mm, above the tips at the top height; the look that would
        # have found it comes after the park)
        if not park() and (self.env.look_again() is None or not park()):
            return ["could not park: the filter blocked the move"]
        states, problems = self.env.look_again(), []
        for name in INVENTORY:
            s = states.get(name)
            if s is None or s.status not in ("on_glass", "stacked"):
                problems.append(f"{name}: {'not tracked' if s is None else s.status + (' on ' + s.on if s.on else '')}")
            elif s.status == "on_glass":
                edge = self._edge_mm(name, s)
                if edge < EDGE_MM:
                    problems.append(f"{name}: {edge:.0f} mm from the frame (needs {EDGE_MM:.0f})")
                elif name == "rope" and edge < ROPE_KEEP_MM and not problems and isinstance(spot := self._rope_spot(0), list) \
                        and self._rope_room(spot, 0) is None:
                    problems.append("rope: no grasp spot anywhere along it")  # play_4 episode 18: along the frame
        return problems

    def _random_spot(self, name: str, rng) -> np.ndarray | None:
        """A random place on the glass for `name`, EDGE_MM + 10 mm from the frame and FREE_MM from every other object's
        outline, or None when 50 draws find none."""
        others = [np.asarray(s.footprint_xy) for n, s in self.env.states.items() if n != name and getattr(s, "footprint_xy", None) is not None]
        x0, y0, x1, y1 = cf.GLASS
        m = (EDGE_MM + 10) * cf.MM
        for _ in range(50):
            p = rng.uniform((x0 + m, y0 + m), (x1 - m, y1 - m))
            if _clear_of(p, others, FREE_MM):
                return p
        return None

    def random_primitive(self, rng) -> tuple[str, tuple] | None:
        """A primitive and random arguments that the scene allows now, or None: the kind by PLAY_WEIGHTS among the
        kinds that have a candidate, then one of its candidates. Targets keep objects EDGE_MM + 5 mm from the frame,
        so that play does not leave something where no primitive can recover it (the pan by the frame, prim_26)."""
        st = self.env.states
        on = lambda n: n in st and st[n].status == "on_glass" and st[n].footprint_xy is not None
        cubes = ("cube_blue", "cube_white")
        notch = [n for n in cubes if n in st and st[n].status == "stacked" and st[n].on == "slot" and getattr(st[n], "in_notch", False)]
        x0, y0, x1, y1 = cf.GLASS
        m = (EDGE_MM + 5) * cf.MM
        inside = lambda fp: fp[:, 0].min() > x0 + m and fp[:, 0].max() < x1 - m and fp[:, 1].min() > y0 + m and fp[:, 1].max() < y1 - m
        unit = lambda t: np.array([np.cos(t), np.sin(t)])
        cand = {k: [] for k in PLAY_WEIGHTS}
        for n in PLAY_CARRY:
            spot = self._random_spot(n, rng) if on(n) else None
            if spot is not None:
                cand["pick_place"].append((n, tuple(float(v) for v in spot)))
        if on("slot") and not notch:
            cand["cube_into_slot"] += [(n,) for n in cubes if on(n)]
        # lifted out (it makes room itself), or now and then pushed when that fits (its tries end in the lift-out too)
        cand["cube_out_of_slot"] += [(n, "push" if rng.random() < PLAY_NOTCH_PUSH and self._notch_push_fits(n) else "grasp") for n in notch]
        def chain(n):  # n and the rigid objects touching it, and so on: a push may move them all (play_1 episode 8: a
            out = [n]  # slot push took the pan along to 9 mm from the frame, and the scene check stopped the collection)
            for m in out:
                out += [o for o in st if o not in out and o != "rope" and on(o) and _gap_mm(st[m].footprint_xy, st[o].footprint_xy) < cf.CONTACT_MM + 1]
            return out
        for n in ("cube_blue", "cube_white", "slot", "pan"):
            moved = chain(n) if on(n) else []
            for _ in range(8 if on(n) else 0):  # directions drawn until one the filter allows (play_1: two were stopped)
                d, dist = unit(rng.uniform(0, 2 * np.pi)), float(rng.uniform(*PLAY_PUSH_MM))
                plan = self._push_plan(n, d, dist, say=False) if all(inside(np.asarray(st[m].footprint_xy) + d * dist * cf.MM) for m in moved) else None
                if plan is not None and self._push_fits(n, plan):
                    cand["push"].append((n, tuple(float(v) for v in d), dist))
                    break
        for n in PLAY_SLIDE:  # any direction that keeps it and what touches it in; by the frame that is away from it.
            moved = chain(n) if on(n) else []  # Not asked of the filter here: the grasp makes room first if it must
            for _ in range(8 if on(n) else 0):
                d, dist = unit(rng.uniform(0, 2 * np.pi)), float(rng.uniform(*PLAY_PUSH_MM))
                if all(inside(np.asarray(st[m].footprint_xy) + d * dist * cf.MM) for m in moved):
                    cand["slide"].append((n, tuple(float(v) for v in d), dist))
                    break
        # a cube onto the pan (nothing on it yet) and off it again (Kei, 2026-12-01)
        on_pan = [n for n in cubes if n in st and st[n].status == "stacked" and st[n].on == "pan"]
        if on("pan") and not on_pan:
            cand["cube_onto_pan"] += [(n,) for n in PLAY_CARRY if on(n)]
        cand["cube_off_pan"] += [(n,) for n in on_pan if not isinstance(self._off_pan_plan(n), str)]
        end = int(rng.integers(2))
        spot = self._rope_spot(end) if on("rope") else []
        if on("rope") and on("slot") and not isinstance(spot, list):  # the rope over the slot and off it (Kei, 2026-12-01).
            # Seen from below, a rope over the slot is hidden there (prim_34: its visible part ended 27 mm away), so
            # "off" is offered whenever the rope is within ROPE_REACH_MM of the slot, "onto" while they do not touch
            gap = _gap_mm(st["rope"].footprint_xy, st["slot"].footprint_xy)
            if gap <= ROPE_REACH_MM:
                cand["rope_off_slot"].append((end,))
            if gap > cf.CONTACT_MM + 1 and not notch and not isinstance(self._onto_slot_spot(end), list):  # into an empty
                cand["rope_onto_slot"].append((end,))  # notch: over a seated cube the rope hides it (prim_39)
        if on("rope") and (not isinstance(spot, list) or self._rope_room(spot, end)):  # a spot fits, or a push makes one
            # a drag, or a twist and then the drag holding it (Kei, 2026-12-02: a twist alone springs back), half and
            # half: which first, then drawn until the rope ends clear of the frame (spot unknown yet: rope_drag
            # checks). Drawn together, the frame check took mostly plain drags (play_2: 1 twist in 5)
            for twisting in ((True, False) if rng.integers(2) else (False,)):
                draws = [(unit(rng.uniform(0, 2 * np.pi)) * rng.uniform(*PLAY_DRAG_MM) * cf.MM,
                          float(rng.uniform(*PLAY_TWIST)) if twisting else 0.0) for _ in range(8)]
                fits = [(d, tw) for d, tw in draws if isinstance(spot, list) or self._rope_off_frame(spot[0], d, _twisted(spot[1], tw) - spot[1])]
                if fits:
                    cand["rope_drag"].append((end, tuple(float(v) for v in fits[0][0]), fits[0][1]))
                    break
        # a cube in the notch or on the pan, the rope over the slot: taken off first, PLAY_RESTORE of the time. Else the
        # object first, by PLAY_OBJECTS among those with a candidate, then one of its candidates by PLAY_WEIGHTS (Kei,
        # 2026-11-27: with the kind first, play_1 episode 5 moved only the white cube, the one carried object)
        obj = lambda k, a: "rope" if k.startswith("rope") else a[0]
        undo = ("cube_out_of_slot", "cube_off_pan", "rope_off_slot")
        # nothing that failed in this episode is drawn again (play_4 episodes 139-168, 2026-12-04: in a cluttered scene
        # the same refused grasp was drawn up to 3 times an episode, and 9 of 40 episodes recorded no step)
        pool = [(k, a) for k in PLAY_WEIGHTS for a in cand[k] if (k, obj(k, a)) not in self.failed]
        held_back = [(k, a) for k, a in pool if k not in undo] if self.hold > 0 else pool
        self.hold = max(0, self.hold - 1)
        pool = held_back or pool  # nothing else to do: the undo after all
        if not pool:
            return None
        over = getattr(st.get("rope"), "over", None) == "slot"
        restore = [(k, a) for k, a in pool if k in undo[:2] or (k == "rope_off_slot" and over)]
        if restore and rng.random() < PLAY_RESTORE:
            return restore[rng.integers(len(restore))]
        objs = sorted({obj(k, a) for k, a in pool})
        w = np.array([PLAY_OBJECTS.get(o, 1) for o in objs], float)
        o = objs[rng.choice(len(objs), p=w / w.sum())]
        mine = [(k, a) for k, a in pool if obj(k, a) == o]
        w = np.array([PLAY_WEIGHTS[k] * (PLAY_UNSURE if k == "rope_off_slot" and not over else 1.0) for k, _ in mine], float)
        return mine[rng.choice(len(mine), p=w / w.sum())]

    def _grasp_spots(self, name: str, s, lift: bool = True, along_mm: float | None = None) -> list:
        """Where the tips may go down around `name` (state `s`), in the order tried: (midpoint, gripper axis rad,
        opening). `lift=False` (a clamp at the bottom) adds the pan's round part."""
        c = np.array(s.xy, float)
        if name == "pan":
            disc, u = _pan_handle(s.footprint_xy)
            # tips either side of the handle; nearer the round part when the handle's end is at the frame
            # (no handle seen: round part only, every direction)
            a = 0.0 if u is None else np.arctan2(u[1], u[0])
            spots = [] if u is None else [(disc + u * k * cf.MM, a + np.pi / 2, g) for g in (self.open, *PAN_HANDLE_OPEN) for k in PAN_HANDLE_MM]
            # round part, for a clamp only (it does not lift, prim_27): a fan of directions off the handle (along it,
            # a tip lands on the handle); the filter picks
            fan = [1 / 2, 3 / 8, -3 / 8, 1 / 4, -1 / 4, 1 / 8, -1 / 8] + ([] if u is not None else [0])
            spots += [] if lift else [(disc, a + t, WIDE_OPEN) for t in np.pi * np.array(fan)]
            spots += [] if lift else [(disc + h * cf.MM * np.array([-np.sin(t), np.cos(t)]), t, WIDE_OPEN)
                                      for h in (k * sg for k in PAN_OFFSET_MM for sg in (1, -1)) for t in a + np.arange(0, np.pi, np.pi / 18)]
        elif name == "slot":  # across its 15 mm width, on one of its walls (the middle is only the 5 mm base under the notch)
            a = _rect_angle(s.footprint_xy)[0]
            spots = [(c + k * cf.MM * np.array([np.cos(a), np.sin(a)]), a + np.pi / 2, self.open)
                     for k in ([along_mm] if along_mm is not None else [SLOT_WALL_MM, -SLOT_WALL_MM])]
        else:
            # Near the frame the tips go along it: the open tips reach 16 mm either way and would be over the frame
            # otherwise. Right against it they also go EDGE_SHIFT_MM towards the glass (the wide side of a tip would
            # be over the frame): they still hold 8 of the cube's 10 mm. In a corner neither direction fits.
            th = _rect_angle(s.footprint_xy)[0] % (np.pi / 2)
            x0, y0, x1, y1 = cf.GLASS
            reach, near = 19 * cf.MM, 7 * cf.MM
            at_x, at_y = c[0] < x0 + reach or c[0] > x1 - reach, c[1] < y0 + reach or c[1] > y1 - reach
            ths = [th, th + np.pi / 2]  # the cube's two side directions
            if at_x != at_y:  # one frame side: the direction along that side first
                ths.sort(key=lambda t: abs(np.sin(t)) if at_x else abs(np.cos(t)), reverse=True)
            c += EDGE_SHIFT_MM * cf.MM * np.array([int(c[0] < x0 + near) - int(c[0] > x1 - near), int(c[1] < y0 + near) - int(c[1] > y1 - near)])
            spots = [(c, t, self.open) for t in ths]
        return spots

    def grasp(self, name: str, make_room: int = 1, along_mm: float | None = None, lift: bool = True) -> bool:
        """Open, go down around `name`, close, lift. A cube is taken with the tips along one of its sides, the pan
        by its handle (8 mm wide). `lift=False`: stop once it is clamped, at the bottom (`slide`); the pan may then
        also be clamped by its round part (20 mm) with the gripper opened to WIDE_OPEN (24.7 mm between the tips; 22.5
        at the usual open is too little) when no handle spot fits, as with the handle at the frame (Kei, 2026-11-27;
        prim_26). It does not lift that way (prim_27: rose 5 px), so a lifting grasp never takes it."""
        self._lifted = None
        s = self._on_glass(name)
        if s is None:
            return False
        spots = self._grasp_spots(name, s, lift, along_mm)
        # Ask the filter before moving: take the first spot and direction in which the open tips can go down around the cube
        # (another may put a tip on the rope or a neighbour). If none can, give up without moving.
        ways = []
        for c, th, grip in spots:
            rot = cf.rot_for(th)
            verdict = self._lower(c, th, grip)
            if verdict.allowed:
                break
            ways.append((self._fingers(c, th, grip), verdict.reason, cf.LOWER_MM + UNBLOCK_MARGIN_MM))
        else:
            # clutter: move what is in the way of most spots (`_unblock`), then try again (rounds left: make_room)
            if make_room and self._unblock(name, ways):
                return self.grasp(name, make_room=make_room - 1, lift=lift)
            print(f"grasp {name}: no room for the tips ({ways[-1][1] if ways else 'no spot for it'}), not tried", flush=True)
            return False
        rng0 = self.u._gripper_range
        self.u._gripper_range = (rng0[0], max(rng0[1], grip))  # the round-part grasp only: the env clips to the range
        try:
            ok = self._run(f"grasp {name}", [("up", dict(z=1.0)), ("open", dict(grip=grip)), ("turn", dict(rot=rot)),
                                              ("over it", self._cmd(c, rot)), ("down", dict(z=0.0)), ("close", dict(grip=self.closed))]) and self._reclose(f"grasp {name}")
        finally:
            self.u._gripper_range = rng0
        if ok and name not in self.env.held:  # closed on nothing
            self.surprise = f"grasp {name}: closed on nothing"
            self._let_go(f"grasp {name}: nothing between the tips")  # open first: if the filter missed it, it stays down
            self.goto(f"grasp {name}: nothing between the tips, raising", z=1.0)  # (play_1 episode 7: the rope came up)
            return False
        if not lift:
            return ok
        before = self._top_c(name)
        if ok and not self.goto(f"grasp {name}: lift", z=1.0):
            self._give_up(f"grasp {name}")
            return False
        # did it come up? In the top view a lifted object rises (about 100 px for the slot, prim_21). prim_21: the slot
        # slipped out on the lift, "holding slot" stayed, and the arm was later lowered onto it.
        after = self._top_c(name)
        if ok and before is not None and after is not None:
            print(f"grasp {name}: rose {before[1] - after[1]:.0f} px in the top view (needs {LIFT_RISE_PX})", flush=True)
        if ok and before is not None and after is not None and before[1] - after[1] < LIFT_RISE_PX:
            print(f"grasp {name}: it did not come up (top view: {before[1] - after[1]:.0f} px), letting go", flush=True)
            self.surprise = f"grasp {name}: did not come up"
            self.goto(f"grasp {name}: not lifted, opening", grip=self.open)  # opening also clears "holding"
            return False
        self._lifted = (after, np.array(self.u._target_pos[:2], float)) if ok else None
        return ok

    def slide(self, name: str, direction, dist_mm: float) -> bool:
        """Clamp `name` where it lies (the grasp's spots, and its wide opening for the pan's round part), slide it
        dist_mm along `direction` on the glass, let go and go up (Kei, 2026-11-27). The pan's round part does not
        lift (prim_27: it rose 5 px), but it can be slid away from the frame, after which a grasp or a push has room;
        a loose clamp still moves it, the tip behind it pushing."""
        if not self.grasp(name, lift=False):
            return False
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        x, y = np.asarray(self.u._target_pos[:2], float) + d * dist_mm * cf.MM
        return self._run(f"slide {name}", [("slide", dict(x=float(x), y=float(y))), ("let go", dict(grip=self.open)), ("up", dict(z=1.0))])

    def _top_c(self, name: str):
        """Centre of `name`'s top-view mask (x, y px), or None."""
        m = getattr(self.env.states.get(name), "mask_top", None)
        return None if m is None or not m.any() else np.argwhere(m)[:, ::-1].mean(0)

    def _still_held(self, label: str) -> bool:
        """Before lowering what is held: is it still where a held object should be after the carry? A drop shows
        as the object far below that place in the top view. If it was dropped, "holding" is cleared (the filter
        then sees it as an obstacle again) and False is returned. Unknown (no top-view mask) counts as held."""
        tr, held = self.env._tracker, list(self.env.held)
        if not held or getattr(self, "_lifted", None) is None or not hasattr(tr, "top_px"):
            return True
        c0, xy0 = self._lifted
        c1 = self._top_c(held[0])
        if c0 is None or c1 is None:
            return True
        expect = c0 + tr.top_px(self.u._target_pos[:2]) - tr.top_px(xy0)
        print(f"{label}: {held[0]} is {np.round(c1 - expect)} px from where the carry should have put it (allowed {DROP_PX})", flush=True)
        if abs(c1[1] - expect[1]) <= DROP_PX and abs(c1[0] - expect[0]) <= DROP_PX:
            return True
        print(f"{label}: {held[0]} is not where it should be in the gripper (top view, {c1 - expect} px off): dropped", flush=True)
        self.env.held = []
        self.surprise = f"{label}: {held[0]} dropped"
        return False

    def place(self, xy, tip_mm: float | None = None) -> bool:
        """Carry what is held to tips position `xy`, lower (to the glass, or to tip_mm), let go, raise. xy None (no
        free place): given up, what is held goes back where it was taken."""
        if xy is None:
            print("place: no free place", flush=True)
            self._give_up("place")
            return False
        rot = float(self.u._target_pos[3])
        if not self._run("place", [("carry", self._cmd(xy, rot))]):
            return False
        if not self._still_held("place"):
            return False
        if not self._run("place", [("down", dict(z=0.0 if tip_mm is None else z_for_tip(tip_mm)))]):
            return False
        if not self._let_go("place"):
            self._give_up("place")
            return False
        return self.goto("place: up", z=1.0)

    def pick_place(self, name: str, xy) -> bool:
        if xy is None:
            print(f"pick_place {name}: no free place to put it, not tried", flush=True)
            return False
        return self.grasp(name) and self.place(xy)

    def cube_into_slot(self, cube: str) -> bool:
        """Grasp the cube and let it go just above the slot's notch, tips along the notch (the slot's short side).

        The slot stands with its notch up (16 mm tall): the cube is dropped with the tips SLOT_DROP_MM above its top, as
        low as the filter lets a held cube go over the slot."""
        slot = self._on_glass("slot")
        if slot is None or not self.grasp(cube):
            return False
        rot = cf.rot_for(_rect_angle(slot.footprint_xy)[0] + np.pi / 2)
        return self._run(f"{cube} into slot", [("turn", dict(rot=rot)), ("over the slot", self._cmd(slot.xy, rot))]) \
            and self._still_held(f"{cube} into slot") \
            and self._run(f"{cube} into slot", [("down", dict(z=z_for_tip(slot.height_mm + SLOT_DROP_MM)))]) \
            and self._let_go(f"{cube} into slot") and self.goto(f"{cube} into slot: up", z=1.0)

    def _notch_push_fits(self, cube: str) -> bool:
        """The notch push fits now, or only neighbours are in its tips' way (`cube_out_of_slot` moves them first)."""
        ways = []
        return not isinstance(self._notch_push(cube, ways), str) or any(_blockers(r, cube) and "slot" not in r for _, r, _ in ways)

    def _slot_room(self, cube: str, way=None) -> bool:
        """No notch push (or `way`: the lift-out plan) fits where the slot is: push the slot (the cube in its notch goes
        along, the tips at PUSH_TIP_MM meet its base) ROOM_PUSH_MM or half that, in 12 directions, those towards the
        glass centre first, to where one fits as predicted (slot and cube shifted), the first the filter allows (Kei,
        2026-12-02: prim_44, the pan and the rope at both notch ends). None fits: the same with the tips allowed onto
        the rope (Kei: no hand moving things). True: pushed."""
        way = way or self._notch_push
        states, slot = self.env.states, self.env.states["slot"]
        inward = np.subtract(CENTRE, slot.xy)
        dirs = sorted((np.array([np.cos(t), np.sin(t)]) for t in np.arange(0, 2 * np.pi, np.pi / 6)), key=lambda d: -float(d @ inward))
        for onto_rope, d in [(o, d) for o in (False, True) for d in dirs]:  # the tips onto the rope only if nothing else fits
            # the push line beside the centre too, the closed tips (14 mm) still on the slot's back face (prim_44: the
            # pan against one side of it); an off-centre push turns it a little, the look afterwards sees where it went
            w = float(np.ptp((np.asarray(slot.footprint_xy) - slot.xy) @ np.array([-d[1], d[0]]))) / cf.MM
            for mm, off in [(mm, off) for off in (0.0, 3.0, -3.0, 6.0, -6.0, 9.0, -9.0) if abs(off) <= w / 2 - 4 for mm in (ROOM_PUSH_MM, ROOM_PUSH_MM / 2)]:
                plan = self._push_plan("slot", d, mm, say=False, onto_rope=onto_rope, offset_mm=off)
                if plan is None or self._push_why("slot", plan, onto_rope=onto_rope):
                    continue
                v, moved = d * mm * cf.MM, dict(states)
                for n in ("slot", cube):
                    moved[n] = copy.copy(states[n])
                    for k in ("xy", "footprint_xy", "inferred_xy"):
                        if getattr(moved[n], k, None) is not None:
                            setattr(moved[n], k, np.asarray(getattr(moved[n], k), float) + v)
                self.env.states = moved
                try:
                    fits = not isinstance(way(cube), str)
                finally:
                    self.env.states = states
                if fits:
                    print(f"{cube}: making room, pushing the slot {mm:.1f} mm at {np.degrees(np.arctan2(d[1], d[0])):.0f} deg"
                          f"{f', {off:+.0f} mm beside its centre' if off else ''}{', the tips onto the rope' if onto_rope else ''}", flush=True)
                    return self.push("slot", d, mm, onto_rope=onto_rope, offset_mm=off) if onto_rope or off else self.push("slot", d, mm)
        return False

    def _lift_out_plan(self, cube: str, ways: list | None = None):
        """(slot centre, rot, z) for lifting `cube` out of the notch: the open tips come down at its two open ends,
        beside the slot, to SLOT_FLOOR_MM + 2.5 (they may come down onto the rope), or why not. `ways`: the blocked way
        is appended as `_unblock` takes it."""
        slot = self._on_glass("slot", say=False)
        if slot is None:
            return "the slot is not seen on the glass"
        c, a = np.array(slot.xy, float), _rect_angle(slot.footprint_xy)[0]
        rot, z = cf.rot_for(a + np.pi / 2), z_for_tip(SLOT_FLOOR_MM + 2.5)  # tips across the slot's length
        over = [*self._cmd(c, rot).values(), 1.0, rot, self.open]
        v = cf.check(over, [*over[:2], z, rot, self.open], self.env.states, soft=("rope",))
        if v.allowed:
            return c, rot, z
        if ways is not None:
            ways.append((v.fingers, v.reason, cf.LOWER_MM + UNBLOCK_MARGIN_MM))
        return v.reason

    def _notch_push(self, cube: str, ways: list | None = None):
        """(start pose, end pose, rot, z) for pushing `cube` out of the slot's notch with one open tip, or why not.
        `ways`: each blocked way is appended as `_unblock` takes it."""
        slot, cs = self._on_glass("slot", say=False), self.env.states.get(cube)
        if slot is None or cs is None or not (cs.status == "stacked" and cs.on == "slot" and getattr(cs, "in_notch", False)):
            return "it is not seen in the slot's notch"
        c, a = np.array(slot.xy, float), _rect_angle(slot.footprint_xy)[0]
        along, notch, mm = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)]), cf.MM
        d0 = notch if np.dot(np.subtract(CENTRE, c), notch) >= 0 else -notch  # out of the end facing the glass centre first
        rot = cf.rot_for(a)  # tip axis along the slot's length: each tip is 5 mm across the notch
        half = cf.FINGER_MM[1] / 2  # a tip reaches this far along the push
        (ax, bx), (ay, by) = self.u._x_range, self.u._y_range
        reason = ""
        # the other tip beside one end of the slot or the other, out of either open end: the first the filter allows
        # (prim_43: from the centre's side the other tip would have come down on the pan either way); higher only if
        # none fits at NOTCH_PUSH_Z
        for z, d, side in [(z, d, side) for z in NOTCH_PUSH_ZS for d, side in ((d0, 1), (d0, -1), (-d0, 1), (-d0, -1))]:
            mid = along * side * cf.sep_mm(self.open) / 2 * mm  # tips' midpoint from the tip in the notch
            start, end = c - d * (7.5 + half + NOTCH_PUSH_GAP_MM) * mm + mid, c + d * (7.5 + NOTCH_PUSH_PAST_MM - half) * mm + mid  # cube's back face this far out
            p0 = [*self._cmd(start, rot).values(), 1.0, rot, self.open]
            p1, p2 = [*p0[:2], z, rot, self.open], [*self._cmd(end, rot).values(), z, rot, self.open]
            v = cf.check(p0, p1, self.env.states, soft=("rope",), ignore=(cube,))  # the soft rope does not stop the tip coming down (Kei, prim_45)
            v = cf.check(p1, p2, self.env.states, ignore=(cube,)) if v.allowed else v  # as it is done
            if v.allowed and all(ax <= q[0] <= bx and ay <= q[1] <= by for q in (p0, p2)):
                return p0, p2, rot, z
            if not v.allowed and ways is not None and z == NOTCH_PUSH_Z:
                ways.append((v.fingers, v.reason, cf.LOWER_MM + UNBLOCK_MARGIN_MM))
                # the slot would take what touches it against the frame (prim_45: the pan, and the blue cube beyond
                # it): those are in the way too, until they are clear of the slot (Kei, 2026-12-02: clear them first)
                touching = [n for n, o in self.env.states.items() if n not in ("slot", cube) and getattr(o, "footprint_xy", None) is not None
                            and _gap_mm(slot.footprint_xy, o.footprint_xy) <= cf.CONTACT_MM + 1]
                if "against the frame" in v.reason and "slot" in v.reason and touching:
                    ways.append(([np.asarray(slot.footprint_xy)], f"blocked: the slot touches {', '.join(touching)}", cf.CONTACT_MM + 1 + UNBLOCK_MARGIN_MM))
                    # ... and what the chain reaches beyond them (prim_45: the blue cube behind the pan, in the corner)
                    if m := re.search(r"pushes ([\w, ]+) with \w+ against the frame", v.reason):
                        beyond = [n for n in m.group(1).split(", ") if n not in ("slot", cube, *touching) and self.env.states.get(n) is not None]
                        for n in beyond:
                            ways.append(([np.asarray(slot.footprint_xy)], f"blocked: the slot touches {n}", cf.CONTACT_MM + 1 + UNBLOCK_MARGIN_MM))
            reason = v.reason if not v.allowed else "outside the arm's range"
        return f"no room for the tips ({reason})"

    def cube_out_of_slot(self, cube: str, way: str = "push", tries: int = NOTCH_PUSH_TRIES, move_slot: bool = False) -> bool:
        """Get a cube out of the slot's notch (Slot.stl: 13.5 mm wide, open at both ends along the slot's width,
        floor 5 mm up, walls 16 mm; a seated cube's top is 1 mm below them). Four ways, to be compared (Kei, 2026-11-26):
          push   one open tip, its 5 mm side across the notch (4.25 mm to spare each side), goes along the notch
                 at NOTCH_PUSH_Z and pushes the cube out of either open end; the other tip runs beside the slot's end.
                 Pushed NOTCH_PUSH_TRIES times while it stays in the notch, then the grasp way (also when a push again
                 does not fit)
          drop   grasp the slot, carry it to a free spot, let it fall from the top: the cube bounces out
          swing  grasp the slot at one end, turn the gripper to and fro at the top height: the cube slides out
          grasp  open tips beside the notch's open ends, closed into the notch on the cube (+-1.5 mm across it)"""
        slot, cs = self._on_glass("slot"), self.env.states.get(cube)
        if slot is None or cs is None or not (cs.status == "stacked" and cs.on == "slot" and getattr(cs, "in_notch", False)):
            print(f"{cube} out of slot: it is not seen in the slot's notch: nothing done", flush=True)
            return False
        c, a = np.array(slot.xy, float), _rect_angle(slot.footprint_xy)[0]
        along, notch = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        mm = cf.MM
        if way == "push":
            ways = []
            plan = self._notch_push(cube, ways)
            # the tips come down on neighbours (prim_37: the white cube and the pan at the slot's end): move them, one
            # a round, as a grasp does (`_unblock`); never the slot, the cube is in it
            for _ in range(NOTCH_ROOM_ROUNDS):
                if not (isinstance(plan, str) and self._unblock(cube, [w for w in ways if "slot" not in (_blockers(w[1], cube) or {"slot"})])):
                    break
                ways = []
                plan = self._notch_push(cube, ways)
            # still no room: push the slot itself where the notch push fits, look again (Kei, 2026-12-02)
            if isinstance(plan, str) and self._slot_room(cube) and self.goto(f"{cube} out of slot: to the park to look", x=PARK[0], y=PARK[1]):
                self.env.look_again()
                plan = self._notch_push(cube)
            if isinstance(plan, str) and not move_slot:
                print(f"{cube} out of slot (push): {plan}, not tried (move_slot=True carries the slot out first)", flush=True)
                # a push again that does not fit: lift it out instead (Kei, 2026-12-02; prim_43: the other tip on the pan)
                return self.cube_out_of_slot(cube, "grasp") if tries < NOTCH_PUSH_TRIES else False
            if isinstance(plan, str):  # no room where the slot is (its notch towards the frame): carry it out first
                print(f"{cube} out of slot (push): {plan}; moving the slot first", flush=True)
                if not (self.pick_place("slot", self._free_spot("slot")) and self.goto(f"{cube} out of slot: to the park to look", x=PARK[0], y=PARK[1])):
                    return False
                self.env.look_again()
                plan = self._notch_push(cube)
            if isinstance(plan, str):
                print(f"{cube} out of slot (push): {plan}, not tried", flush=True)
                return False
            p0, p2, rot, z = plan
            name = f"{cube} out of slot (push)"
            ok = self._run(name, [("up", dict(z=1.0)), ("open", dict(grip=self.open)), ("turn", dict(rot=rot)), ("behind it", dict(x=p0[0], y=p0[1]))])
            if ok:
                # from here the tip acts on the cube: the filter takes it as held, as in cube_off_pan (the plan was
                # checked from the park, where nothing hides it). prim_38: with the arm low beside the slot the top
                # view read the cube out of the notch, the slot counted 10 mm larger, and the last step down was refused
                self.env.ignore, self.env.soft = (cube,), ("rope",)  # ... and the tip may come down onto the soft rope
                try:                                               # (Kei, 2026-12-02, prim_45: the table puts the tip at 6 mm)
                    ok = self.goto(f"{name}: down", z=z)
                    self.env.soft = ()  # the push itself: the rope as always (not against the frame)
                    ok = ok and self.goto(f"{name}: push", x=p2[0], y=p2[1])
                finally:
                    self.env.ignore, self.env.soft = (), ()
                if not ok:  # stopped on the way: look all the same, then push again or lift it out (prim_46)
                    self._give_up(name)
                ok = self.goto(f"{name}: up", z=1.0)
        elif way == "drop":
            ok = self.grasp("slot") and self.place(self._free_spot("slot"), tip_mm=cf.tip_mm(1.0))
        elif way == "swing":
            spot = self._free_spot("slot")
            if spot is None or not (self.grasp("slot", along_mm=SLOT_WALL_MM) and self.goto(f"{cube} out of slot (swing): carry", **self._cmd(spot, float(self.u._target_pos[3])))):
                return False
            r0 = float(self.u._target_pos[3])
            for k in range(SWINGS):  # 90 deg each way, in steps of the play step limit
                r1 = r0 + 0.5 if r0 + 0.5 <= 1.0 else r0 - 0.5
                if not (self.goto(f"{cube} out of slot (swing) {k + 1}", rot=r1) and self.goto(f"{cube} out of slot (swing) {k + 1} back", rot=r0)):
                    self._give_up(f"{cube} out of slot (swing)")
                    return False
            ok = self.place(spot)  # back at the carry's rotation: the tips are over the spot again
        elif way == "grasp":
            label, ways = f"{cube} out of slot (grasp)", []
            plan = self._lift_out_plan(cube, ways)
            # the tips come down beside the slot: room is made as for the notch push, neighbours first, one a round,
            # then the slot pushed (prim_50: two pushes had shoved the slot against the pan, boxed in by the blue cube
            # and the rope, and the tip over the pan was blocked on the way down)
            for _ in range(NOTCH_ROOM_ROUNDS):
                if not (isinstance(plan, str) and self._unblock(cube, [w for w in ways if "slot" not in (_blockers(w[1], cube) or {"slot"})])):
                    break
                ways = []
                plan = self._lift_out_plan(cube, ways)
            if isinstance(plan, str) and self._slot_room(cube, self._lift_out_plan) and self.goto(f"{cube} out of slot: to the park to look", x=PARK[0], y=PARK[1]):
                self.env.look_again()
                plan = self._lift_out_plan(cube)
            if isinstance(plan, str):
                print(f"{label}: {plan}, not tried", flush=True)
                return False
            c, rot, z = plan
            ok = self._run(label, [("up", dict(z=1.0)), ("open", dict(grip=self.open)), ("turn", dict(rot=rot)), ("over it", self._cmd(c, rot))])
            self.env.soft = ("rope",)  # the tips may come down onto the soft rope (Kei, 2026-12-02)
            try:
                ok = ok and self._run(label, [("down", dict(z=z))])
            finally:
                self.env.soft = ()
            ok = ok and self._run(label, [("close", dict(grip=self.closed))])
            if ok:  # the filter's clamp test names the slot (its outline is round the tips); the cube is what they hold.
                self.env.held = [cube]  # prim_49: "holding slot", and place's drop check then found the slot left behind
            ok = ok and self._run(label, [("lift", dict(z=1.0))])
            if ok:  # for place's drop check (grasp() sets it; left from an earlier grasp it compared the wrong place)
                self._lifted = (self._top_c(cube), np.array(self.u._target_pos[:2], float))
            ok = ok and self.place(self._free_spot(cube))
        else:
            raise ValueError(f"way must be push, drop, swing or grasp, not {way!r}")
        # did it come out? From the park, where the arm hides nothing (the tracker only knows after looking again;
        # from home, over the slot, the arm hid a seated cube on 2026-12-01)
        if not (ok and self.goto(f"{cube} out of slot: to the park to look", x=PARK[0], y=PARK[1])):
            return False
        st = self.env.look_again()[cube]
        out = st.status in ("on_glass", "off_glass")  # off_glass: seen from above only, not on the slot (prim_47: the
        if not out:                                   # white cube put down over the gantry rail, missed from below)
            print(f"{cube} out of slot ({way}): still {st.status}{' on ' + st.on if st.on else ''} afterwards", flush=True)
            if way == "push" and getattr(st, "in_notch", False):  # moved but not out: push again, then lift it out (Kei,
                # 2026-12-02: pushes work sometimes; prim_41-43 the cube slid, jammed and took the slot along)
                return self.cube_out_of_slot(cube, way, tries - 1, move_slot) if tries > 1 else self.cube_out_of_slot(cube, "grasp")
        return out

    def cube_onto_pan(self, cube: str) -> bool:
        """Grasp the cube and let it go PAN_DROP_MM above the middle of the pan's round part (Kei, 2026-12-01); it
        is then "stacked on pan" and `cube_off_pan` takes it off. A blocked move puts it back where it was taken."""
        pan = self._on_glass("pan")
        if pan is None or not self.grasp(cube):
            return False
        return self.place(_pan_handle(pan.footprint_xy)[0], tip_mm=pan.height_mm + PAN_DROP_MM)

    def _off_pan_plan(self, cube: str, direction=None):
        """(rot, tips start, tips end, cube's landing point) of a push of `cube` off the pan, or why not. `direction`
        None: the first of eight, starting towards CENTRE, that the filter allows and that lands on free glass."""
        pan, cs = self._on_glass("pan", say=False), self.env.states.get(cube)
        if pan is None or cs is None or not (cs.status == "stacked" and cs.on == "pan"):
            return "it is not seen on the pan"
        fp = np.asarray(pan.footprint_xy, float)
        c = np.asarray(cs.inferred_xy if getattr(cs, "inferred_xy", None) is not None else _pan_handle(fp)[0], float)
        half_tip, half_cube = cf.FINGER_MM[1] / 2, CUBE_MM / 2
        others = [np.asarray(o.footprint_xy) for n, o in self.env.states.items() if n not in ("pan", cube) and getattr(o, "footprint_xy", None) is not None]
        x0, y0, x1, y1 = cf.GLASS
        m = (EDGE_MM + half_cube) * cf.MM
        t0 = np.arctan2(CENTRE[1] - c[1], CENTRE[0] - c[0])
        dirs = [np.asarray(direction, float) / np.linalg.norm(direction)] if direction is not None else \
            [np.array([np.cos(t0 + k * np.pi / 4), np.sin(t0 + k * np.pi / 4)]) for k in (0, 1, -1, 2, -2, 3, -3, 4)]
        z, reason = z_for_tip(PAN_PUSH_TIP_MM), "no direction"
        for d in dirs:
            back, front = float(((c - fp) @ d).max()), float(((fp - c) @ d).max())  # the pan behind and ahead of the cube
            rot = cf.rot_for(np.arctan2(d[1], d[0]) + np.pi / 2)
            # down beside the pan, outside the filter's margin round a pan with a cube on it; the cube ends past the pan
            start = c - d * (back + (cf.STACK_GROW_MM + half_tip + cf.LOWER_MM + 1) * cf.MM)
            land = c + d * (front + (OFF_PAN_MM + half_cube) * cf.MM)
            end = land - d * (half_cube + half_tip) * cf.MM
            if not (x0 + m <= land[0] <= x1 - m and y0 + m <= land[1] <= y1 - m and _clear_of(land, others, half_cube + 5)):
                reason = "it would land at the frame or on another object"
                continue
            over = [*self._cmd(start, rot).values(), 1.0, rot, self.closed]
            down, last = [*over[:2], z, rot, self.closed], [*self._cmd(end, rot).values(), z, rot, self.closed]
            (ax, bx), (ay, by) = self.u._x_range, self.u._y_range
            if not all(ax <= q[0] <= bx and ay <= q[1] <= by for q in (over, last)):
                reason = "outside the arm's range"
                continue
            v = cf.check(over, down, self.env.states, [cube])  # the cube moves with the tips: as held (cube_off_pan)
            v = cf.check(down, last, self.env.states, [cube]) if v.allowed else v
            if v.allowed:
                return rot, start, end, land
            reason = v.reason
        return f"no push fits ({reason})"

    def cube_off_pan(self, cube: str, direction=None) -> bool:
        """Push a cube stacked on the pan off it onto free glass (Kei, 2026-12-01): the closed tips come down beside
        the pan and sweep across it PAN_PUSH_TIP_MM up (`_off_pan_plan`), then the arm looks again from PARK. True when
        the cube is then on the glass. During the sweep the filter takes the cube as held: pushed ahead of the tips, it
        moves with them, and the pan under it is the 7 mm the tips pass over (prim_33: as a 17 mm pan grown by a cube,
        every sweep was predicted to push the pan, one into the frame).

        ponytail: the cube's own path is not checked, only where it lands."""
        plan = self._off_pan_plan(cube, direction)
        if isinstance(plan, str):
            print(f"{cube} off pan: {plan}, not tried", flush=True)
            return False
        rot, start, end, _ = plan
        if not self._run(f"{cube} off pan", [("up", dict(z=1.0)), ("close", dict(grip=self.closed)), ("turn", dict(rot=rot)),
                                             ("beside the pan", self._cmd(start, rot))]):
            return False
        self.env.ignore = (cube,)  # pushed on purpose: no obstacle (not held: that fills the space between the tips)
        try:
            ok = all(self.goto(f"{cube} off pan: {label}", **kw) for label, kw in
                     (("down", dict(z=z_for_tip(PAN_PUSH_TIP_MM))), ("push", self._cmd(end, rot))))
        finally:
            self.env.ignore = ()
        ok = self.goto(f"{cube} off pan: up", z=1.0) and ok
        if not (ok and self.goto(f"{cube} off pan: to the park to look", x=PARK[0], y=PARK[1])):
            return False
        st = self.env.look_again()[cube]
        if st.status != "on_glass":
            print(f"{cube} off pan: still {st.status}{' on ' + st.on if st.on else ''} afterwards", flush=True)
        return st.status == "on_glass"

    def _rope_spot(self, end: int, states=None, near=None, accept=None):
        """(tips' midpoint, rot, mm from end `end`, opening) of the first spot where the filter lets the open tips go
        down around the rope in `states` (default: the scene now), or, when none does, the list of its reasons. Spots:
        every ROPE_STEP_MM along the whole rope (`_rope_path`) from end `end` (nearest `near` first, when given) (Kei,
        2026-12-01: any free point will do), asked of the filter with the rope ROPE_JITTER_MM larger. The ways of
        ROPE_GRASP_WAYS in turn, each at every spot before the next way: a straight grasp anywhere before a turned one
        (prim_36 and prim_37: the turned grasps near the slot passed the plan, and both were stopped on the way down).
        `accept(p, rot)`: the move that follows is possible from there (`_rope_off_frame`)."""
        states = self.env.states if states is None else states
        others = [o.footprint_xy for n, o in states.items() if n != "rope" and getattr(o, "footprint_xy", None) is not None]
        spots = _rope_path(states["rope"].footprint_xy, end, others)
        rope = copy.copy(states["rope"])
        rope.footprint_xy = _grown(rope.footprint_xy, ROPE_JITTER_MM)
        states = {**states, "rope": rope}
        if near is not None:
            spots.sort(key=lambda sp: float(np.linalg.norm(sp[1] - np.asarray(near, float))))
        (ax, bx), (ay, by) = self.u._x_range, self.u._y_range
        reasons = []
        for turn, grip in ROPE_GRASP_WAYS:
            for k, p, along in spots:
                rot = cf.rot_for(along + np.pi / 2 + np.deg2rad(turn))
                over = [*self._cmd(p, rot).values(), 1.0, rot, grip]
                if not (ax <= over[0] <= bx and ay <= over[1] <= by):
                    reasons.append("outside the arm's range")
                    continue
                verdict = cf.check(over, [*over[:2], 0.0, rot, grip], states)
                if verdict.allowed and accept is not None and not accept(p, rot):
                    reasons.append(f"the rope would end over {ROPE_ON_FRAME_MM:.0f} mm onto the frame")
                elif verdict.allowed:
                    return p, rot, k, grip
                else:
                    reasons.append(verdict.reason)
        return reasons

    def _rope_room(self, reasons: list[str], end: int):
        """(object, direction) of a ROOM_PUSH_MM push after which the open tips fit somewhere along the rope, or None.
        The objects under the tips (`_rope_spot`'s reasons), most often first, each in eight directions starting
        with the one towards CENTRE; taken when the push fits and the rope has a spot with that object moved (Kei,
        2026-11-27: in play_1 the slot lay in the rope's bend, the frame outside it; towards the centre is often
        not possible there, the push would come down on the rope).
        ponytail: only the pushed object's outline is moved, as in _unblock; what it pushes along is ignored."""
        names = [n for r in reasons if "onto " in r for n in r.split("onto ", 1)[1].split(", ") if n != "rope"]
        for n in sorted(set(names), key=names.count, reverse=True):
            s = self._on_glass(n, say=False)
            if s is None:
                continue  # "the frame", or not on the glass
            t0 = np.arctan2(CENTRE[1] - s.xy[1], CENTRE[0] - s.xy[0])
            for k in (0, 1, -1, 2, -2, 3, -3, 4):
                d = np.array([np.cos(t0 + k * np.pi / 4), np.sin(t0 + k * np.pi / 4)])
                plan = self._push_plan(n, d, ROOM_PUSH_MM, say=False)
                if plan is None or not self._push_fits(n, plan):
                    continue
                moved = dict(self.env.states)
                moved[n] = copy.copy(s)
                moved[n].footprint_xy = np.asarray(s.footprint_xy) + d * ROOM_PUSH_MM * cf.MM
                if not isinstance(self._rope_spot(end, moved), list):
                    return n, tuple(float(v) for v in d)
        return None

    def rope_drag(self, end: int, delta_xy, twist: float = 0.0, away_from=None) -> bool:
        """Grasp the rope near end 0 or 1 (tips across the rope), turn the gripper by `twist` (rotation command, 1 =
        180 deg; the other way if that leaves the range; Kei, 2026-11-27), then drag it by delta_xy at the glass with
        the twist held (Kei, 2026-12-02: twisted alone, the rope springs back), let go. `away_from` (x, y): clearing room there, the spot
        nearest it is taken and the rope dragged |delta_xy| straight away from it (Kei: clear the space near the pan). The grasp point is the first that `_rope_spot` finds (anywhere along the rope); none:
        nothing is done."""
        if self._on_glass("rope") is None:
            return False
        spot = self._rope_spot(end, near=away_from)
        room = self._rope_room(spot, end) if isinstance(spot, list) and away_from is None else None
        if room:
            print(f"rope drag: no room for the tips along the rope, making room by pushing {room[0]}", flush=True)
            if self.push(room[0], room[1], ROOM_PUSH_MM):
                spot = self._rope_spot(end)
        if isinstance(spot, list):
            why = "; ".join(f"{r} ({spot.count(r)}x)" for r in dict.fromkeys(spot))
            print(f"rope drag: no room for the tips anywhere along the rope ({len(spot)} spots: {why}), not tried", flush=True)
            return False
        p, rot, k, grip = spot
        if away_from is not None:  # straight away from it, else up to 90 deg off: the first drag the filter allows
            t0, r = np.arctan2(*(p - np.asarray(away_from, float))[::-1]), np.linalg.norm(delta_xy)
            down = [*self._cmd(p, rot).values(), 0.0, rot, self.closed]
            dirs = [r * np.array([np.cos(t0 + a * np.pi / 4), np.sin(t0 + a * np.pi / 4)]) for a in (0, 1, -1, 2, -2)]
            delta_xy = next((v for v in dirs if self._rope_off_frame(p, v) and cf.check(down, [*self._cmd(p + v, rot).values(), 0.0, rot, self.closed], self.env.states, ["rope"]).allowed), None)
            if delta_xy is None:
                print(f"rope drag: no drag away from {np.round(away_from, 3)} fits at {k:.0f} mm from the end, not tried", flush=True)
                return False
        r1 = _twisted(rot, twist)
        if not self._rope_off_frame(p, delta_xy, r1 - rot):
            print(f"rope drag: the rope would end over {ROPE_ON_FRAME_MM:.0f} mm onto the frame, not tried", flush=True)
            return False
        ok = self._run("rope drag", [("up", dict(z=1.0)), ("open", dict(grip=grip)), ("turn", dict(rot=rot)),
                                     (f"over the rope {k:.0f} mm from the end", self._cmd(p, rot)), ("down", dict(z=0.0)), ("close", dict(grip=self.closed))])
        if ok and "rope" not in self.env.held:
            # the filter's clamp test missed it: under the fingers the rope's mask breaks up and only its largest
            # piece is kept. The tips were put across the rope and closed at the glass: it is held. play_1 episode 7:
            # "nothing between the tips", the closed gripper rose with the rope in it and carried it into the next
            # primitives
            self.env.held = [*self.env.held, "rope"]
        q = p + np.asarray(delta_xy, float)
        moves = ([("twist", dict(**self._cmd(p, r1), rot=r1))] if twist else []) + ([("drag", self._cmd(q, r1))] if np.any(delta_xy) else [])
        return ok and self._run("rope drag", moves) \
            and self._let_go("rope drag") and self.goto("rope drag: up", z=1.0)

    def _rope_moved(self, p, delta, turn: float = 0.0) -> np.ndarray:
        """The rope's outline after its grasp point `p` moves by `delta` and turns by `turn` (rotation command, 1 =
        180 deg), all of it as one piece."""
        t = turn * np.pi
        r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        return (np.asarray(self.env.states["rope"].footprint_xy, float) - p) @ r.T + p + np.asarray(delta, float)

    def _rope_off_frame(self, p, delta, turn: float = 0.0) -> bool:
        """Does the rope, grasped at `p` and moved by `delta` (turned by `turn`), end at most ROPE_ON_FRAME_MM onto
        the frame, or no farther onto it than it is now? Kei, 2026-12-02: the rope on the frame is fine, not that far:
        grasped in the middle and carried far, its other end landed well onto the frame (prim_40: grasped 68 mm from an
        end and carried 30 mm towards the corner where that end lay; 24 mm onto it as predicted here).

        ponytail: the rope moves as one piece in this; really the far part trails or swings round, so it errs both ways"""
        near = lambda fp: self._edge_mm("", SimpleNamespace(footprint_xy=fp))  # its nearest point (the rope's own reading is its farthest)
        now = near(self.env.states["rope"].footprint_xy)  # "no farther" spares the outline's jitter: a rope lying across
        moved = self._rope_moved(p, delta, turn)
        if near(moved) < min(-ROPE_ON_FRAME_MM, now - ROPE_JITTER_MM):  # the glass touches both sides
            return False
        # nor all of it along the frame (play_4 episode 18, 2026-12-03: carried off the slot to lie along the frame, 1
        # to 14 mm from it; no grasp fit anywhere on it and nothing moved it again: the tips cannot pass over the 6.25
        # mm frame low enough to pinch the 8 mm rope): its farthest point stays ROPE_KEEP_MM in, or no nearer than now
        far = lambda fp: self._edge_mm("rope", SimpleNamespace(footprint_xy=fp))
        return far(moved) >= min(ROPE_KEEP_MM, far(self.env.states["rope"].footprint_xy))

    def rope_press_drag(self, mm: float = ROPE_PRESS_MM) -> bool:
        """For a rope no grasp fits anywhere along (play_4 episode 18, 2026-12-03: along the frame, 1 to 14 mm from it):
        the closed tips, turned to lie along the rope, come down onto it (at the lowest height the tips are 6 mm up and
        press the 8 mm rope 2 mm into the glass; `soft`) and drag it `mm` towards CENTRE, then rise. Tried at the
        spots along the rope farthest from the frame first, the first whose way down and drag the filter allows.

        ponytail: friction untested on the robot (2026-12-03); if the tips slide over the rope, nothing lower is
        possible (height 0 is the lowest)"""
        s = self._on_glass("rope")
        if s is None:
            return False
        others = [o.footprint_xy for n, o in self.env.states.items() if n != "rope" and getattr(o, "footprint_xy", None) is not None]
        x0, y0, x1, y1 = cf.GLASS
        spots = sorted(_rope_path(s.footprint_xy, 0, others), key=lambda sp: -min(sp[1][0] - x0, x1 - sp[1][0], sp[1][1] - y0, y1 - sp[1][1]))
        (ax, bx), (ay, by) = self.u._x_range, self.u._y_range
        for k, c, along in spots:
            rot = cf.rot_for(along)  # the tips in a line along the rope
            d = np.subtract(CENTRE, c) / max(np.linalg.norm(np.subtract(CENTRE, c)), 1e-9)
            over = [*self._cmd(c, rot).values(), 1.0, rot, self.closed]
            down, end = [*over[:2], 0.0, rot, self.closed], [*self._cmd(c + d * mm * cf.MM, rot).values(), 0.0, rot, self.closed]
            if not all(ax <= v[0] <= bx and ay <= v[1] <= by for v in (over, end)):
                continue
            if cf.check(over, down, self.env.states, soft=("rope",)).allowed and cf.check(down, end, self.env.states, soft=("rope",), ignore=("rope",)).allowed:
                ok = self._run("rope press", [("up", dict(z=1.0)), ("close", dict(grip=self.closed)), ("turn", dict(rot=rot)), ("over it", self._cmd(c, rot))])
                self.env.soft, self.env.ignore = ("rope",), ("rope",)
                try:
                    ok = ok and self._run("rope press", [("down", dict(z=0.0)), ("drag", self._cmd(c + d * mm * cf.MM, rot))])
                finally:
                    self.env.soft, self.env.ignore = (), ()
                return self.goto("rope press: up", z=1.0) and ok
        print("rope press: no spot along the rope where the closed tips may come down and drag it in, not tried", flush=True)
        return False

    def _rope_grasp(self, label: str, p, rot: float, k: float, grip: float = ROPE_OPEN) -> bool:
        """Open to `grip`, come down across the rope at `p` and close on it (held from then on)."""
        ok = self._run(label, [("up", dict(z=1.0)), ("open", dict(grip=grip)), ("turn", dict(rot=rot)),
                               (f"over the rope {k:.0f} mm from the end", self._cmd(p, rot)), ("down", dict(z=0.0)), ("close", dict(grip=self.closed))])
        if ok and "rope" not in self.env.held:  # as in rope_drag: closed across the rope at the glass, it is held
            self.env.held = [*self.env.held, "rope"]
        return ok

    def _notch_rot(self, slot) -> float:
        """The gripper across the notch: the rope held across the tips runs along it."""
        return cf.rot_for(_rect_angle(slot.footprint_xy)[0])

    def _onto_slot_spot(self, end: int):
        """`rope_onto_slot`'s grasp spot (`_rope_spot`, nearest the slot first), or the reasons there is none: one
        from which the rope, carried over the slot and turned along the notch, ends clear of the frame."""
        slot = self.env.states["slot"]
        c, r1 = np.asarray(slot.xy, float), self._notch_rot(slot)
        return self._rope_spot(end, near=c, accept=lambda p, rot: self._rope_off_frame(p, c - p, r1 - rot))

    def rope_onto_slot(self, end: int = 0) -> bool:
        """Grasp the rope at any part, the spot nearest the slot first (Kei, 2026-12-02: not just the ends; was
        within 40 mm of the slot only, which left prim_37 one turned grasp), raise it, turn it to lie along the notch (the slot's width), carry it over the slot, lower it to just above the slot's top (as the
        filter has it: a cube in the notch raises it) and let go: it falls into the notch, or onto what is in it (Kei,
        2026-12-01; prim_34: carried without the turn, it lay along the slot's length and rested on both walls).
        `rope_off_slot` takes it off.

        ponytail: the rest of the rope trails over the glass during the carry; the filter does not see it pull."""
        slot = self._on_glass("slot")
        spot = self._onto_slot_spot(end) if slot is not None and self._on_glass("rope") is not None else []
        if isinstance(spot, list):
            why = "; ".join(f"{r} ({spot.count(r)}x)" for r in dict.fromkeys(spot))
            print(f"rope onto slot: no grasp spot on the rope ({why}), not tried", flush=True)
            return False
        p, rot, k, grip = spot
        r1 = self._notch_rot(slot)
        top = cf._obstacles(self.env.states)[1].get("slot", slot.height_mm)
        z = min(1.0, z_for_tip(top + cf.CLEAR_MM + cf.HELD_BELOW_MM + 1.0))
        return self._rope_grasp("rope onto slot", p, rot, k, grip) \
            and self._run("rope onto slot", [("raise", dict(z=1.0)), ("turn", dict(rot=r1)), ("over the slot", self._cmd(slot.xy, r1)),
                                             ("down", dict(z=z))]) \
            and self._let_go("rope onto slot") and self.goto("rope onto slot: up", z=1.0)

    def rope_off_slot(self, end: int = 0) -> bool:
        """Grasp the rope where it is nearest the slot, raise it, carry it ROPE_OFF_MM (or two thirds of that) in
        one of 12 directions, put it down and let go (Kei, 2026-12-01: raise and drag). Of the carries the filter
        lets down that bring the rope no nearer the slot (5 mm spared), the one ending farthest from it: sideways
        also drags the part over the slot across its top (prim_35: by the frame corner nothing straight away was
        left)."""
        slot = self._on_glass("slot")
        if slot is None or self._on_glass("rope") is None:
            return False
        spot = self._rope_spot(end, near=slot.xy)
        if isinstance(spot, list):
            print("rope off slot: no grasp spot on the rope, not tried", flush=True)
            return False
        p, rot, k, grip = spot
        c = np.asarray(slot.xy, float)
        (ax, bx), (ay, by) = self.u._x_range, self.u._y_range
        best = None
        for r in (ROPE_OFF_MM, ROPE_OFF_MM * 2 / 3):
            for t in np.arange(12) * np.pi / 6:
                q = p + r * cf.MM * np.array([np.cos(t), np.sin(t)])
                gain = np.linalg.norm(q - c) - np.linalg.norm(p - c)
                top = [*self._cmd(q, rot).values(), 1.0, rot, self.closed]
                if gain > -5 * cf.MM and (best is None or gain > best[0]) and ax <= top[0] <= bx and ay <= top[1] <= by \
                        and self._rope_off_frame(p, q - p) and cf.check(top, [*top[:2], 0.0, rot, self.closed], self.env.states, ["rope"]).allowed:
                    best = (gain, q)
        if best is None:
            print(f"rope off slot: nowhere to put it down that is not nearer the slot, the rope at most {ROPE_ON_FRAME_MM:.0f} mm onto the frame; not tried", flush=True)
            return False
        q = best[1]
        return self._rope_grasp("rope off slot", p, rot, k, grip) \
            and self._run("rope off slot", [("raise", dict(z=1.0)), ("away from the slot", self._cmd(q, rot)), ("put down", dict(z=0.0))]) \
            and self._let_go("rope off slot") and self.goto("rope off slot: up", z=1.0)


def step_wait(u, delta) -> float:
    """Seconds to wait after sending `delta` before the picture: the arm's travel, plus 0.5 s for a gripper change.
    Play's timing; a planner stepping the env itself must use it too, or its pictures show the arm mid-move."""
    return (0.5 + 4 * float(np.hypot(*delta[:2])) + 2 * abs(float(delta[2])) + abs(float(delta[3]))
            + (0.5 if abs(delta[4]) > 1e-4 else 0)) * wait_scale(u)


def wait_scale(u) -> float:
    """0 on the mock robot (tests), 1 on the real one."""
    return 0.0 if type(u.robot).__name__ == "GripperRobotMock" else 1.0
