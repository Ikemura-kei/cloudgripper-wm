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
- a primitive given up while holding an object puts it back or at a free spot; failing that a cube is dropped from
  the top height, the slot kept held for a person;
- taking a cube or the rope out of the slot, and the rope into the slot, are not written yet.
"""
from __future__ import annotations

import copy
import functools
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
ROPE_THICK_MM = 8.0        # the rope's height as it lies (Kei, 2026-12-10: about 4/5 of a cube; the cubes are 10 mm,
                           # Cube_10_10_10.stl; 12 here was a misreading of the cube as 15 mm and kept every cube push low)
OVER_ROPE_TIP_MM = 10.5    # ... and when the rope lies anywhere on the tips' way: objects taller than the tips, the slot
                           # (16 mm), never a cube (10 mm: the tips pass over it, _push_plan). The tips may touch the rope (soft). 9 (rope + 1) still caught the
                           # rope (Kei, 2026-12-11, arrange_robot_7: 1-2 mm higher; the height table reads the tips high,
                           # play_1). play_1: the slot lay in the rope's bend; arrange_robot_6: two cube pushes ran into the
                           # rope beside the push line, the start alone was checked
OVER_ROPE_MIN_MM = ROPE_THICK_MM + 2.0  # the objects pushed over the rope at least this tall (and taller than OVER_ROPE_TIP_MM)
APPROACH_MM = 10.0         # a push starts this far behind the object
SLOT_DROP_MM = 3.0         # a cube is let go with the tips this far above the slot's top (its bottom 2.4 mm above;
                           # the filter wants CLEAR_MM between a held object's bottom and what is under it)
EDGE_SHIFT_MM = 2.0        # grasping a cube that lies against the frame: the tips go this far towards the glass
GRIP_LEVELS = (0.1, 0.45, 0.6, 0.825, 1.0)  # the only gripper commands (Kei, 2026-12-03): closed, rope grasp,
                           # rope fallback and pan handle, open, wide clamp; the training data stores the level index
WIDE_OPEN = 1.0            # widest gripper command: 29.7 mm between tip centres, 24.7 mm between the tips (2026-11-27);
                           # for the pan's 20 mm round part, and the slot across its width first (2026-12-16; before SLOT_WALL_OPEN);
                           # the cell's range stays at 0.825 for everything else
PAN_HANDLE_MM = (15.5, 13.0, 11.0, 17.0)  # centre of the pan's round part to where the handle is held, tried in this order; Pan.stl: handle from 10 to 21 mm out
PAN_OFFSET_MM = (1.5, 3.0)  # round-part clamp off its centre (Kei, 2026-11-30, assets/pan_grasp.png): the chord
                   # between the tips is shorter than the 20 mm diameter, so the wide-open tips fit where a centred clamp
                   # does not (prim_31: pan 6.5 mm from the frame, no centred spot even with the pan alone). The tips meet
                   # the rim at asin(offset / 10 mm), 9 and 17 deg off square: small, so that friction holds the squeeze.
                   # ponytail: friction not measured; if the pan squirts out of the clamp, keep 1.5 only
PAN_HANDLE_OPEN = (0.6,)  # ... with the usual opening first, then this (21.8 mm between tip centres; 0.55 dropped for GRIP_LEVELS; the 8 mm
                   # handle needs about 18). The pan 8.5 mm from the frame (play_1 episodes 9-10): at the usual opening
                   # the frame-side tip came down on the frame. At 7 mm (episode 11) nothing fits: a person
PAN_ROUND_CLAMP = False  # the pan clamped by its round part (`slide`, `turn`): off. 2026-12-16 eval (bank_a blue_onto_pan
# kNN ep 18, setup): with the rope against the pan every centred clamp was refused, a chord clamp 3 mm off the centre
# passed with a tip 1.5 mm (LOWER_MM) from where the handle joins, and that tip came down on the pan (Kei saw it; the
# descent does not judge the grasped object: its outline swells under the gripper). 2.3 mm a side on the round part is
# less than the tips' placing error; the handle leaves 7 mm a side. True: as before (prim_26)
ROOM_PUSH_MM = 25.0  # making room: how far an object in the way is pushed (also half that) or the rope dragged
ARRANGE_ACTIONS = 30  # arrange: actions, each followed by a look, before what is left is reported (20 until 2026-12-10: a stiff
# rope turned 60 deg takes ~5 drags)
ARRANGE_EXACT = True  # arrange: a carry right onto an object's place, when the filter allows it now, before the search (arrange_plan.exact_move)
ARRANGE_SEARCH = True  # arrange: each move chosen by rollouts in the mock (arrange_search), not the rule alone
ARRANGE_TOL_MM = 15.0  # arrange: an object this near its place (centre) counts as placed (the rope: 3x)
ARRANGE_GAP_SLACK_MM = 5.0  # arrange: a rigid object more than this nearer a rigid neighbour than in the layout ...
ARRANGE_CROWD_TOL_MM = 5.0  # ... counts as placed only this near its place (`arrange_plan.tol_mm`; 2026-12-13, demos_3
# roomy: the pan 12-15 mm off toward the slot, 1.6-3.1 mm from it instead of the layout's 16.7, each inside
# ARRANGE_TOL_MM: the slot's clamp had no room, 3 rearrange demos missed in a row)
ARRANGE_MOVE_MM = 60.0  # arrange: the longest single move toward the place; the closed loop does the rest
ARRANGE_ORDER = ("pan", "slot", "rope", "cube_blue", "cube_white")  # big first: a cube placed early is not pushed by them
ARRANGE_TURN_DEG = 15.0  # arrange: the slot and the pan also turned to within this of their place's angle (Kei, 2026-12-08:
# angles for these two only; the cubes' do not matter)
ARRANGE_ROPE_MM = 15.0  # arrange: the rope's touch-ups and turns aim within this of its place (`rope_off_mm`); placed is `rope_placed`
ROPE_IOU_GROW_MM = 5.0  # rope_fit: both outlines grown this much before the IoU (8 mm wide: a 5 mm shift halves the plain IoU)
ROPE_PLACE_MM = 25.0    # rope_placed: within this of the pose where it overlaps its place best (Kei: roughly placed) ...
ROPE_PLACE_DEG = 25.0   # ... and turned within this (10/8 arranged 51 of all67 against 58, 2026-12-10; arrange_robot_3's
# rope, "a bit off" (Kei), was 2 mm / 5 deg from its best pose within the frame: its bend differs, not its pose)
# 15 mm / 15 deg / 30 mm until the 2026-12-16 eval (Kei: loosen the rope): on the robot the rope lands differently than in
# the mock, 50 of the day's 143 arrange moves were on the rope, and each rope carry put the pan out of place again
# (bank_a blue_onto_pan kNN ep 18: 7 moves on a nearly arranged scene). Mock bench, 12 bank_a scenes to roomy: 11
# arranged in 129 moves (33 on the rope), against 10 in 162 (42)
ROPE_FIT_WALL_MM = 1.5  # rope_fit: poses reach at most this beyond the glass's edge (mock_scene.ROPE_WALL_MM: the frame
# stops it; diag_1 episode 91's best overlap lay 9 mm past it, never reached)
ROPE_PLACE_MAX_MM = 40.0  # rope_placed: never placed farther than this (`rope_off_mm`; also spares the fit's cost)
ROPE_DEG_MM = 1.0  # rope_off_mm: a degree of turn counts as this many mm
ROPE_ELONG = 1.5  # rope_off_mm: the turn is judged only when both outlines are this elongated (long over short spread)
TURN_STEP = 0.08  # turn: rotation command per step while clamped (~15 deg), the tips' midpoint held where it is
TURN_CLEAR_MM = 3.0  # turn: the turned outline stays this far from every other object's (and EDGE_MM from the frame)
TURN_SKEW_DEG = 12.0  # turn: a clamp from the other end of the gripper's range may be this far off square (the range's gap is 9 deg;
# on the pan's handle the tips' far corners come 1 mm nearer it, of 7 mm a side)
# Clamped turns load the rotation servo (robot20's broke on 2026-12-14 in bank_a rearrange pan turns, one turned back
# while clamped after a blocked let-go; Kei, 2026-12-15: the robot must not break again, the collision filter stays as
# it is). The servo's current reading cannot tell (flat in stalls), so the cameras do:
TURN_FOLLOW_MIN_DEG = 15.0  # turn: only turns of the object this large are judged for following
TURN_FOLLOW_SHARE = 0.5  # turn: the object turned less than this share of the planned turn did not follow
TURN_MISSES = 2  # turn: this many in a row that did not follow are a surprise (rotation fault?): arrange stops, self-check
ARRANGE_TURNS = 6  # arrange: clamped turns at most per arrange (Kei's go 2026-12-15; bank_a ep 2 planned 4 in a row)
TURN_OVER = {"slot": (1.08, 5.7), "pan": (0.99, 5.4)}  # turn: the clamped object turns a * the gripper's turn + b deg
# its way (robot20, 2026-12-11: 27 slot and 15 pan turns of demos_1 and the arrange trials; median error 3.1 / 1.2 deg,
# 9.7 / 5.3 taken as turning with the tips; scratchpad turn_outcomes2.py)


def turn_result(name: str, t: float) -> float:
    """The clamped object's turn (rad) for a gripper turn of `t` rad (`TURN_OVER`)."""
    a, b = TURN_OVER.get(name, (1.0, 0.0))
    return a * t + np.radians(b) * np.sign(t)


def turn_command(name: str, deg: float) -> float:
    """The gripper turn (deg) that turns the clamped object by `deg` (`turn_result` inverted; a turn smaller than the
    overshoot asks half of it)."""
    a, b = TURN_OVER.get(name, (1.0, 0.0))
    return float(np.sign(deg) * max(abs(deg) - b, abs(deg) / 2) / a)
RESET_ACTIONS = 8  # reset: actions, each followed by a scene check, before the problems are left to a person
RESET_PUSH_MM = 30.0  # reset: the longer of the two push lengths tried (prim_31: a 30 mm push almost along the frame, 10 deg
                      # off it, was the one move that fit the pan 6.5 mm from the frame; it ends 12 mm from it)
UNBLOCK_MARGIN_MM = 1.0  # making room: a moved object counts as out of the tips' way this far beyond the filter's margin
                         # (tracked outlines are about 1 mm large); the filter has the last word when the move is tried
ROOM_FRAC = 0.12  # a grasp's (clamp's, turn's, slide's) descent is planned with every other rigid object's outline this
                  # much larger about its centre (Kei, 2026-12-14: 10-15%): 2026-12-14 04:2x an open tip planned against the
                  # blue cube caught it and the slide dragged it onto the frame; 10:45 a slot turn's tip landed on the
                  # slot's edge and flipped it (execution is a few mm off: pushes 1-5 mm, end grasps up to 14 mm)
UNBLOCK_TRIES = 10  # making room: candidate moves asked of the filter, best predicted first
CLAMP_ROOM_ROUNDS = 2  # a clamp (slide, turn) makes room this many times, one object each (Kei, 2026-12-22: the bank_a
                       # setup's pan clamp was blocked by both cubes; one round moved one, the other still blocked it)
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
SLOT_WALL_OPEN = 0.9        # slot across its width, after WIDE_OPEN (2026-12-16; Kei, 2026-12-14: mid-open, not the widest):
                           # 28.7 mm between tip centres, ~1.9 mm clear of the ~20 mm tracked outline; a clamp opening
                           # only, not in GRIP_LEVELS (play and coverage draw from those)
SLOT_END_OPEN = 0.6        # the end grasp (Kei, 2026-12-11): tips along the slot's length centred on a wall, one in the
# notch (Slot.stl: 3.1 mm from the far wall, 5.4 from the gripped one), one 5.4 mm past the end; 21.8 mm between tip centres
SLOT_END_TIP_MM = 7.5      # ... the tips stop this high: the notch's floor is 5 mm up (cf.SLOT_FLOOR_MM + CLEAR_MM + 0.5)
SWINGS = 2                 # cube out of slot by swinging: turns to and fro
LIFT_RISE_PX = 40           # grasp: a lifted object rises at least this much in the top view (the slot rose ~100 px)
DROP_PX = 50                # before lowering: a held object this far from where the carry should have put it was dropped
DROP_X_PX = 100            # ... sideways: a gripper turned on the carry moves the held object sideways in the view (demos_1,
                           # 2026-12-11: white_into_slot held over the slot read 51 px off sideways, 23 down: "dropped" twice)
FREE_MM = 22.0             # reset: a cube is put down at least this far from every other object's outline
FREE_MIN_MM = 18.0         # ... or this far when no place is that free
WIGGLE_MM = 12.0           # `_follows`: the step aside that tells a held object (it comes along) from one left on the glass
PARK = CELL_PARK["robot20"]  # scene check: the arm looks from here at the top height, as the reset's first look
EDGE_MM = 10.0             # scene check: closest a rigid object may lie to the frame (the rope: some part of it farther).
                           # ponytail: first guess (a tip is 5 mm, plus the filter's margins); tune in supervised runs
PLAY_WEIGHTS = dict(pick_place=2, cube_into_slot=2, cube_out_of_slot=2, push=1, rope_drag=1, slide=2,  # play: kinds (Kei, 2026-11-27)
                    cube_onto_pan=2, cube_off_pan=2, rope_onto_slot=1, rope_off_slot=1)  # and their undoing (Kei, 2026-12-01)
CUBE_MM = 10.0  # a cube's side
PAN_DROP_MM = 3.0  # a cube is let go with the tips this far above the pan's top (as SLOT_DROP_MM)
PAN_PUSH_TIP_MM = 10.0  # pushing a cube off the pan: tips this far up, 3 mm above the 7 mm pan, below the cube's top (17)
OFF_CUBE_TIP_MM = 13.0  # ... off the other cube (recall's replay set the blue cube on the white one, bank_a 2026-12-22): 3 mm
                        # above the 10 mm cube under it, below the top one's (20)
OFF_PAN_MM = 3.0  # ... until the cube's near face is this far past the pan's outline
OFF_PAN_GAP_MM = 2.0  # ... and lands this far from every other object (was 5: bank_a rearrange, 2026-12-15, the white cube
# on a crowded pan by the frame had no push; towards the centre it lands 3.3 mm from the blue cube. A guess anyway: the cube slides)
ROPE_REACH_MM = 40.0  # play offers rope_off_slot while the rope comes this close to the slot (outline to outline; the glass is 112 mm across)
ROPE_LAND_MM = 2.0  # rope carry (`rope_carry`): the rope put down at least this far from every other object
ROPE_SHARE = 0.8  # a dragged or carried rope's grasp point moves this share of the gripper's travel (robot20, 2026-12-10:
# median 0.78 over 235 drags, 0.76 over 238 lifted carries; scripts/debug/rope_model_check.py); rope_carry checks the
# landing with it (2026-12-10: checked with the full travel, a 64 mm carry turned 90 deg landed ~30 mm off in the mock,
# over the frame, and the frame folded the rope into a U)
ROPE_CARRY_SHARE = 0.9  # ... but a lifted carry that keeps the rope in the grasp moves it this share (2026-12-10,
# scripts/debug/calib_rope.py over 258 recorded carries: 0.92 median where it followed over half; in a quarter the rope
# hardly moved, slipped: the closed loop sees that, the plan assumes the grasp holds)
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
SLOT_SHOVE_MM = 2.0  # a push never takes the slot this near another rigid object, nor another object this near the
# slot (Kei, 2026-12-15: the slot tipped over many times; roomy arrange ep 20: pushed 31 mm into the pan and the blue cube,
# it climbed onto them and fell on its side). The filter allows pushing a chain of free objects; the 16 mm slot on its
# 15 mm base is the one that tips
SLOT_SHOVE_LOW_MM = 10.0  # ... an object lower than this (the 7 mm pan) pushes the slot at its base and may (it slides)
PUSH_CLEAR_MM = 5.0  # a push comes down at least this far from every object but the one it pushes. The filter's own
                     # margin (LOWER_MM, 1.5 mm, small so that open tips go down around a cube) let the closed tips onto
                     # the white cube's corner behind the pan (play_1, 2026-11-27). First guess


def _outline_pts(footprint_xy) -> np.ndarray:
    """An outline polygon (robot x, y) sampled about every 1 mm along its edges."""
    p = np.atleast_2d(np.asarray(footprint_xy, float))
    if len(p) < 2:
        return p
    # np.linspace per edge, all edges at once (2026-12-11: 300k linspace calls were 7% of an arrange search)
    b = np.roll(p, -1, 0)
    n = np.maximum(2, (np.sqrt(((b - p) ** 2).sum(1)) / cf.MM).astype(int))
    k = np.repeat(np.arange(len(p)), n)
    i = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    out = i[:, None] * ((b - p) / (n - 1)[:, None])[k] + p[k]
    last = np.cumsum(n) - 1
    out[last] = b  # linspace's last point is the edge's end exactly
    return out


def chamfer_mm(a, b) -> float:
    """Symmetric mean chamfer distance (mm) between two outlines (footprint polygons, robot x, y)."""
    a, b = _outline_pts(a), _outline_pts(b)
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    return float((d.min(1).mean() + d.min(0).mean()) / 2 / cf.MM)


def rope_axis(fp):
    """(centre, long axis angle in deg mod 180, elongation: long over short spread) of a rope outline."""
    q = _outline_pts(fp)
    c = q.mean(0)
    w, v = np.linalg.eigh((q - c).T @ (q - c))
    return c, float(np.degrees(np.arctan2(v[1, 1], v[0, 1])) % 180), float(np.sqrt(w[1] / max(w[0], 1e-12)))


def rope_off_mm(now_xy, target_xy) -> float:
    """How far the rope is from its place: its centre's distance (mm) or the turn between its long axes (deg, mod
    180: its two ends look alike; ROPE_DEG_MM per degree), the larger; the turn only when both are elongated
    (ROPE_ELONG). Its shape is not judged (Kei, 2026-12-10: the rope is stiff, arrange cannot reshape it). The
    best-fit turn (`turn_error_deg`) read 165 deg for ropes 8 mm from their place by chamfer, their shapes differing."""
    (c0, a0, e0), (c1, a1, e1) = rope_axis(now_xy), rope_axis(target_xy)
    turn = abs((a0 - a1 + 90) % 180 - 90) if min(e0, e1) >= ROPE_ELONG else 0.0
    return max(float(np.linalg.norm(c0 - c1)) / cf.MM, turn * ROPE_DEG_MM)


def _rope_iou(a, b) -> float:
    """IoU of two shapely polygons."""
    return a.intersection(b).area / max(a.union(b).area, 1e-18)


_FIT: dict = {}


def rope_fit(now_xy, target_xy) -> tuple:
    """Where the rope overlaps its place best, moved and turned as one piece (Kei, 2026-12-10: judge it by overlap;
    it is stiff, the target's shape cannot be asked for): the IoU of the two outlines, each grown ROPE_IOU_GROW_MM,
    over turns within 12 deg of its long axis on the target's (the nearer way round: its ends look alike) and shifts
    within 20 mm of the centres met, coarse then fine; never past the frame (ROPE_FIT_WALL_MM, or as far as its place is). (best IoU, how far its centre is from there (mm), how far it is turned from there
    (deg, signed: the turn to give it, as `rope_axis` angles), the centre it would have there). Cached by the shape (outline centred, laid along its axis; 1 mm) and the way round."""
    from shapely import affinity
    from shapely.geometry import Polygon
    c0, a0, _ = rope_axis(now_xy)
    c1, a1, _ = rope_axis(target_xy)
    base = (a1 - a0 + 90) % 180 - 90  # the turn putting its axis on the target's
    t = np.radians(-a0)
    canon = (np.asarray(now_xy, float) - c0) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    key = (np.round(canon / cf.MM).astype(np.int16).tobytes(), round((a0 + base) % 360), np.asarray(target_xy, float).tobytes())
    if key not in _FIT:
        g = ROPE_IOU_GROW_MM * cf.MM
        T = Polygon(target_xy).buffer(g)
        A = affinity.translate(Polygon(now_xy).buffer(g), *(c1 - c0))
        tb = np.asarray(target_xy, float)
        x0, y0, x1, y1 = cf.GLASS
        wall = max(ROPE_FIT_WALL_MM * cf.MM, x0 - tb[:, 0].min(), tb[:, 0].max() - x1, y0 - tb[:, 1].min(), tb[:, 1].max() - y1) + g
        def search(turns, shifts, at):
            best = (-1.0, None)
            for dt in turns:
                R = affinity.rotate(A, base + at[0] + dt, origin=tuple(c1))
                bx0, by0, bx1, by1 = R.bounds
                for dx in shifts:
                    for dy in shifts:
                        ex, ey = (at[1] + dx) * cf.MM, (at[2] + dy) * cf.MM
                        if max(x0 - bx0 - ex, bx1 + ex - x1, y0 - by0 - ey, by1 + ey - y1) > wall:
                            continue  # past the frame: the rope cannot lie there
                        v = _rope_iou(affinity.translate(R, ex, ey), T)
                        if v > best[0]:
                            best = (v, (at[0] + dt, at[1] + dx, at[2] + dy))
            return best
        _, at = search(range(-12, 13, 4), np.arange(-20, 21, 5), (0, 0, 0))
        if len(_FIT) > 5000:  # cleared before the new entry (bank_a, 2026-12-14: cleared after it, the lookup below crashed a session)
            _FIT.clear()
        _FIT[key] = search((-2, 0, 2), np.arange(-2.5, 2.6, 1.25), at) if at is not None else (0.0, (0, 0, 0))
    v, (dt, dx, dy) = _FIT[key]
    goal = c1 + np.array([dx, dy]) * cf.MM
    return v, float(np.linalg.norm(goal - c0)) / cf.MM, float(base + dt), goal


def rope_err_mm(now_xy, target_xy) -> float:
    """How far the rope is from its place, in mm: within ROPE_PLACE_MAX_MM (`rope_off_mm`) the larger of its centre's
    distance from the best-overlap pose and its turn from it (ROPE_DEG_MM per degree, `rope_fit`), else `rope_off_mm`.
    arrange_robot_3 (2026-12-10): the rope 8 mm off by centre and long axis was 13 deg off its best overlap; scored by
    the axis, no turn toward it looked like progress."""
    off = rope_off_mm(now_xy, target_xy)
    if off > ROPE_PLACE_MAX_MM:
        return off
    _, mm, deg, _ = rope_fit(now_xy, target_xy)
    return max(mm, abs(deg) * ROPE_DEG_MM)


def rope_placed(now_xy, target_xy) -> bool:
    """Is the rope at its place? Within ROPE_PLACE_MM and ROPE_PLACE_DEG of where it overlaps its place best
    (`rope_fit`), and within ROPE_PLACE_MAX_MM (`rope_off_mm`). Kei chose a relative IoU (2026-12-10); a share of the
    best IoU was no fixed tolerance: 10 mm off kept 42% of it for a rope shaped like the target, 77% for arrange_robot_2's
    (bent otherwise, best IoU 0.43), so the share's pose is judged in mm and degrees instead."""
    if rope_off_mm(now_xy, target_xy) > ROPE_PLACE_MAX_MM:
        return False
    _, mm, deg, _ = rope_fit(now_xy, target_xy)
    return mm <= ROPE_PLACE_MM and abs(deg) <= ROPE_PLACE_DEG


def turn_error_deg(now_xy, target_xy) -> float:
    """The turn (deg, -180 to 180, counter-clockwise in robot x, y) that best brings outline `now_xy` onto
    `target_xy` once their centres meet (chamfer distance; a shape that looks the same turned, the slot by 180 deg,
    gives the smaller turn)."""
    now, tgt = np.asarray(now_xy, float), np.asarray(target_xy, float)
    return _turn_error_deg(now.tobytes(), tgt.tobytes(), len(now), len(tgt))


@functools.lru_cache(maxsize=4096)
def _turn_error_deg(now_b: bytes, tgt_b: bytes, n: int, m: int) -> float:
    """turn_error_deg on outlines given as bytes (cached: the arrange search scores the same outlines many times;
    all turns at once, 8 at a time: 2026-12-10, 930 calls took 2.9 s of a 3.4 s move generation)."""
    a = _outline_pts(np.frombuffer(now_b).reshape(n, 2))
    b = _outline_pts(np.frombuffer(tgt_b).reshape(m, 2))
    a, b = a - a.mean(0), b - b.mean(0)

    def costs(ts):  # chamfer (mm) of a turned by each t onto b
        out = []
        for k in range(0, len(ts), 8):
            c, s = np.cos(ts[k:k + 8])[:, None], np.sin(ts[k:k + 8])[:, None]
            r = np.stack([a[:, 0] * c - a[:, 1] * s, a[:, 0] * s + a[:, 1] * c], -1)
            d = np.linalg.norm(r[:, :, None] - b[None, None], axis=3)
            out.append((d.min(2).mean(1) + d.min(1).mean(1)) / 2 / cf.MM)
        return np.concatenate(out)
    ts = np.radians(np.arange(-180, 180, 5.0))
    cs = costs(ts)
    t0 = min(ts[cs <= cs.min() + 0.3], key=abs)  # ties (a symmetric shape): the smallest turn
    fine = t0 + np.radians(np.arange(-5, 5.5, 0.5))
    t1 = fine[int(np.argmin(costs(fine)))]
    return float((np.degrees(t1) + 180) % 360 - 180)


def _clear_of(p, outlines, mm: float) -> bool:
    """Is point p (robot x, y) farther than mm from every outline (robot x, y polygons), edges included?"""
    q = tuple(float(v) for v in np.asarray(p, float) / cf.MM)
    return all(cv2.pointPolygonTest(np.float32(np.asarray(o, float) / cf.MM), q, True) < -mm for o in outlines)


def _gap_mm(a, b) -> float:
    """Shortest distance (mm) between two outlines (robot x, y polygons), negative when a corner of one is inside the
    other. ponytail: two outlines that cross without a corner inside either read as apart; the filter's raster
    check catches overlaps, this only measures clearance."""
    a, b = (np.float32(np.asarray(o, float) / cf.MM) for o in (a, b))
    test = cv2.pointPolygonTest  # the points as Python floats once (per-point numpy rows were 10% of an arrange search)
    return float(min(-max(test(b, p, True) for p in map(tuple, a.tolist())),
                     -max(test(a, p, True) for p in map(tuple, b.tolist()))))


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


def _roomier(states: dict, c) -> dict:
    """The states with each rigid object's outline ROOM_FRAC larger about its centre, for planning a grasp's descent
    at midpoint c; not the object grasped (its outline holds c, else the nearest): the open tips leave the pan's round
    part 2.3 mm (WIDE_OPEN), so grown it never fits (mock bench room12, 2026-12-14: two pan turns failed)."""
    c = np.asarray(c, float)
    rigid = {n: np.asarray(s.footprint_xy, float) for n, s in states.items() if n != "rope" and getattr(s, "footprint_xy", None) is not None}
    inside = [n for n, f in rigid.items() if cv2.pointPolygonTest(f.astype(np.float32), (float(c[0]), float(c[1])), False) >= 0]
    target = min(inside, key=lambda n: cv2.contourArea(rigid[n].astype(np.float32))) if inside else min(rigid, key=lambda n: np.linalg.norm(rigid[n].mean(0) - c), default=None)
    out = dict(states)
    for n, s in states.items():
        f = getattr(s, "footprint_xy", None)
        if n != "rope" and n != target and f is not None and ROOM_FRAC:
            f = np.asarray(f, float)
            c = f.mean(0)
            out[n] = copy.copy(s)
            out[n].footprint_xy = c + (f - c) * (1 + ROOM_FRAC)
    return out


def _grown(footprint_xy, mm: float) -> np.ndarray:
    """The outline grown by `mm` all round (on the filter's grid)."""
    c = max(cv2.findContours(cf._grow(cf._raster([footprint_xy]), mm), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)[:, 0]
    return c[:, ::-1] / cf._PX + cf._LO  # grid (column y, row x) back to robot (x, y)


def _rope_path(footprint_xy, end: int = 0, others=()) -> list:
    """See _rope_path_of (cached: the arrange search asks for the same outlines many times; its walks were 29% of a
    search, 2026-12-10)."""
    key = lambda o: (np.ascontiguousarray(o, float).tobytes(), len(o))
    return list(_rope_path_of(key(footprint_xy), end, tuple(key(o) for o in others)))


@functools.lru_cache(maxsize=512)
def _rope_path_of(fp_key, end: int, others_key) -> tuple:
    """[(mm along the rope from end `end`, point (robot x, y), rope direction there (rad))], every ROPE_STEP_MM from
    ROPE_END_MM in from that end to ROPE_END_MM from the other (ROPE_HIDDEN_END_MM for an end within 3 mm of one of
    the outlines `others`: not the rope's tip, the rope goes on out of sight there; the rope over them is cut out, the
    largest piece kept). Measured along the rope, through
    its outline filled at 0.5 mm (bends and U shapes included): the ends are the two points farthest apart that way;
    each point is the most central one at that distance, its direction the main axis of the central cells within 6 mm
    along the rope."""
    from collections import deque
    footprint_xy = np.frombuffer(fp_key[0]).reshape(fp_key[1], 2)
    others = [np.frombuffer(b).reshape(n, 2) for b, n in others_key]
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
    return tuple(out)


def z_for_tip(mm: float) -> float:
    """The height command that puts the tips `mm` above the glass (inverse of collision_filter.tip_mm)."""
    z, t = zip(*cf.Z_TO_TIP_MM)
    return float(np.interp(mm, t, z))


def _rot2(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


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


SLOT_TIPPED_FILL = 0.80  # the slot's base mask fills less of its smallest rectangle than this: tipped over (Kei,
# 2026-12-15: upright, its solid base is a rectangle from below; on its side, the U of its notch). Bank episodes
# 2026-12-14/15: upright 0.83 to 0.98 (196 episodes, first and last look), tipped 0.72 to 0.75 (bank_a rearrange ep 14-16, roomy reach ep 20)


def slot_tipped(s) -> bool:
    """Is the slot (tracker state `s`) tipped over, from its base-camera mask (`SLOT_TIPPED_FILL`)? False when unseen."""
    m = getattr(s, "mask_base", None)
    if m is None or not m.any():
        return False
    c = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    w, h = cv2.minAreaRect(c)[1]
    return float(m.sum()) / max(w * h, 1.0) < SLOT_TIPPED_FILL


TIPPED = "slot: tipped over (from below its outline is not a solid rectangle): a person, nothing moved"


class Primitives:
    def __init__(self, env, on_step: Callable[[str, bool], None] | None = None) -> None:
        """`env`: a FilteredCloudGripperWrapper after reset. `on_step(label, blocked)`: called after every move."""
        self.arrange_polish = False  # the next arrange polishes even a scene in range at its first look
        self.env, self.u, self.on_step = env, env.unwrapped, on_step
        self.open, self.closed = self.u._gripper_range[1], self.u._gripper_range[0]
        self.surprise: str | None = None  # set when the cameras contradict the plan (not lifted, dropped, closed on
                                          # nothing): the collection runs a self-check next; the caller clears it
        self.turn_misses = 0  # turns in a row the object did not follow (TURN_MISSES)
        self.turns_left: int | None = None  # clamped turns left in this arrange (ARRANGE_TURNS); None: no cap
        self._turn_pending = None  # (name, outline before, planned deg) of the last clamped turn, for `_turn_followed`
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
        if not np.isclose(target[4], (*GRIP_LEVELS, SLOT_WALL_OPEN), atol=1e-4).any():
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
        refused there, at the first free spot the filter lets it down at (`_free_spots`); only then is a cube dropped
        from the top height. prim_28: a cube given up over the pan was dropped onto it from the top height. The slot is
        never dropped (2026-12-16 eval: the rope dragged under it on an end-grasp carry blocked both lowerings, and
        dropped from the top it landed on its side): it stays held at the top, `surprise` set, for a person."""
        if self.env.held and self.u._target_pos[2] < 0.5:
            self._let_go(f"{name}: given up")
        self.goto(f"{name}: given up, raising", z=1.0)
        back = getattr(self, "_lifted", None)
        if self.env.held and back is not None and self._still_held(f"{name}: given up") and self.env.held:
            x, y = back[1]
            if self.goto(f"{name}: given up, back where it was taken", x=float(x), y=float(y)) and \
                    self.goto(f"{name}: given up, down", z=getattr(self, "_grasp_z", 0.0)) and self._let_go(f"{name}: given up"):
                self.goto(f"{name}: given up, up", z=1.0)
                return
            self.goto(f"{name}: given up, raising", z=1.0)
            rot, held = float(self.u._target_pos[3]), self.env.held[0]
            others = [np.asarray(o.footprint_xy) for n, o in self.env.states.items() if n != held and getattr(o, "footprint_xy", None) is not None]
            spot = next((p for p in self._free_spots(others) if self._lets_down(p, rot)), None)
            if spot is not None and self.env.held:
                if self.goto(f"{name}: given up, to a free spot", **self._cmd(spot, rot)) and \
                        self.goto(f"{name}: given up, down", z=getattr(self, "_grasp_z", 0.0)) and self._let_go(f"{name}: given up"):
                    self.goto(f"{name}: given up, up", z=1.0)
                    return
                self.goto(f"{name}: given up, raising", z=1.0)
        if self.env.held and "slot" in self.env.held:
            self.surprise = "slot: held at the top, no place to put it down (never dropped): a person"
            print(f"{name}: {self.surprise}", flush=True)
        elif self.env.held:
            self.goto(f"{name}: given up, dropping {', '.join(self.env.held)}", grip=self.open)

    def _follows(self, name: str, label: str) -> bool | None:
        """Is `name` in the closed gripper? Asked of the base view when the top view saw no rise: the gripper goes
        WIGGLE_MM aside at the top height (the first of four directions the filter lets it, the one nearest the glass's
        centre first) and the object's base-view centre is compared before and after. It moved along by half the arm's
        move or more: True (recorded carries of cube_blue: 0.85 of the arm's move, never under 0.5); under a fifth:
        False (it lies on the glass; up here the closed tips pass over everything); else, or no track: None."""
        xy = lambda: None if (s := self.env.states.get(name)) is None or getattr(s, "xy", None) is None else np.array(s.xy, float)
        o0, a0 = xy(), np.array(self.u._target_pos[:2], float)
        if o0 is None or float(self.u._target_pos[2]) < 1.0:
            return None
        steps = [WIGGLE_MM * cf.MM * np.array(d, float) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        for d in sorted(steps, key=lambda d: np.hypot(*(a0 + d - np.array(CENTRE)))):
            self.goto(f"{label}: no rise seen, a step aside", x=float(a0[0] + d[0]), y=float(a0[1] + d[1]))
            da = np.array(self.u._target_pos[:2], float) - a0
            if np.hypot(*da) >= 0.66 * WIGGLE_MM * cf.MM:
                break
        else:
            return None
        o1 = xy()
        if o1 is None:
            return None
        along = float(np.dot(o1 - o0, da) / np.dot(da, da))
        print(f"{label}: the arm went {np.hypot(*da) / cf.MM:.0f} mm aside, {name} {along:.2f} of that in the base view", flush=True)
        return True if along >= 0.5 else False if along <= 0.2 else None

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

    def _let_go(self, name: str, grip: float | None = None) -> bool:
        """Open the gripper here; if the filter blocks that (a tip would push a neighbour against the frame), go up
        a step at a time and open as soon as it is allowed: the object drops from there (Kei, 2026-11-25). The first
        step is to just above the rope (tips at OVER_ROPE_TIP_MM; Kei, 2026-12-11, slot_carry_1: blocked by the rope
        against the frame at the glass and at z 0.25, tips 7 mm on cell 20, the slot was let go from 13.5 mm)."""
        grip = grip if grip is not None else ROPE_OPEN if self.env.held == ["rope"] else self._open_to()  # play_3: opened fully, the rope's tips hit the frame (4x)
        while not self.goto(f"{name}: let go", grip=grip):
            z, over = float(self.u._target_pos[2]), z_for_tip(OVER_ROPE_TIP_MM)
            if z >= 1.0 or not self.goto(f"{name}: no room to open, up a step", z=over if z < over - 1e-6 else min(1.0, z + 0.25)):
                return False
        self._grasp_open = None
        return True

    def _open_to(self) -> float:
        """How far to open to let go: no wider than the grasp came down with (that room was checked; bank_a rearrange
        ep 14, 2026-12-15: the slot's end grasp at 0.6, one tip in the 13.5 mm notch, was let go at 0.825; the notch
        tip swung ~10 mm out into the far wall and tipped the slot over)."""
        return min(self.open, getattr(self, "_grasp_open", None) or self.open)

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
    def _push_plan(self, name: str, direction, dist_mm: float, say: bool = True, onto_rope: bool = False, offset_mm: float = 0.0,
                   rope_free: bool = False):
        """(rot, tips start, tips end, tip height mm) for a push of `name`, or None when it cannot be done. offset_mm:
        the push line this far beside the centre (across the direction, to its left). rope_free: None when the tips
        would meet the rope (no push over or through it)."""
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
        on_rope = not onto_rope and getattr(rope, "footprint_xy", None) is not None and self._tips_meet_rope(c, d, fp, start, end, rope.footprint_xy)
        if on_rope and rope_free:
            return None
        if on_rope and s.height_mm >= OVER_ROPE_MIN_MM and solid:
            if s.height_mm <= OVER_ROPE_TIP_MM:  # a cube (10 mm): the tips pass over it (demos_1 2026-12-11 three times,
                # the bank_a setup's room-making 2026-12-22 twice; at 9 mm they caught the rope, arrange_robot_7)
                if say:
                    print(f"push {name}: the rope is on the tips' way and it is too low to catch from over the rope: nothing done", flush=True)
                return None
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

    def _tips_meet_rope(self, c, d, fp, start, end, rope_fp) -> bool:
        """Does the rope lie where the closed tips go on a push from start to end along d (PUSH_CLEAR_MM around them)?
        Not the rope ahead of the object within its width: the object pushes that, the tips never reach it
        (arrange_robot_6: two cube pushes ran into the rope beside the push line; the start alone was checked)."""
        nrm = np.array([-d[1], d[0]])
        loop = np.vstack([rope_fp, rope_fp[:1]])
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]
        t = np.arange(0, arc[-1], cf.MM)
        r = np.c_[np.interp(t, arc, loop[:, 0]), np.interp(t, arc, loop[:, 1])] - c  # every 1 mm
        along, lat = r @ d, r @ nrm
        o_lat, back = (fp - c) @ nrm, float(-((fp - c) @ d).min())
        m = PUSH_CLEAR_MM * cf.MM
        raw = (cf.sep_mm(self.closed) / 2 + cf.FINGER_MM[0]) * cf.MM
        half = raw + cf.CLEAR_MM * cf.MM  # beside the line: only what they touch
        reach = (np.asarray(start) - c) @ d - cf.FINGER_MM[1] / 2 * cf.MM - m, (np.asarray(end) - c) @ d + cf.FINGER_MM[1] / 2 * cf.MM + m
        met = (np.abs(lat) <= half) & (along >= reach[0]) & (along <= reach[1])
        lo, hi = (-np.inf if o_lat.min() <= -raw else o_lat.min()), (np.inf if o_lat.max() >= raw else o_lat.max())  # an
        # object wider than the tips on a side shields that whole side (prim_44: the rope hugging the slot's front corner)
        shielded = (along >= -back) & (lat >= lo) & (lat <= hi)
        return bool((met & ~shielded).any())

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
        over_rope = tip == OVER_ROPE_TIP_MM  # the tips 1 mm over the rope: within the filter's touch margin, no obstacle
        soft = onto_rope or over_rope
        why = ""
        for n, s in self.env.states.items():  # first: it is cheap, the filter's checks are not (~16 ms each)
            if not why and n != name and not (soft and n == "rope") and getattr(s, "footprint_xy", None) is not None and s.height_mm > tip - cf.CLEAR_MM:
                g = min(_gap_mm(f, s.footprint_xy) for f in cf.finger_polys(down))
                why = f"the tips would come down {g:.1f} mm from {n} (needs {PUSH_CLEAR_MM:.0f})" if g < PUSH_CLEAR_MM else ""
        why = why or self._shoves_slot(name, plan)
        ig = ("rope",) if over_rope else ()
        for a, b, sf in ((over, down, ("rope",) if soft else ()), (down, [*self._cmd(end, rot).values(), z, rot, self.closed], ())):
            v = cf.check(a, b, self.env.states, soft=sf, ignore=ig) if not why else None
            why = why or ("" if v.allowed else v.reason)
        if why and say:
            print(f"push {name}: {why}, not tried", flush=True)
        return why

    def _shoves_slot(self, name: str, plan) -> str:
        """Why the push `plan` of `name` would shove the slot into another rigid object, or an object as tall as a cube
        into the slot (SLOT_SHOVE_MM, SLOT_SHOVE_LOW_MM), or "" (`_shoves_along`; the push's tip starts behind the outline)."""
        s = self.env.states.get(name)
        rot, start, end, _ = plan
        if s is None or getattr(s, "footprint_xy", None) is None:
            return ""
        d = (np.asarray(end, float) - np.asarray(start, float))
        d /= np.linalg.norm(d)
        fp = np.asarray(s.footprint_xy, float)
        moved = float((np.asarray(end, float) - np.asarray(s.xy, float)) @ d + ((np.asarray(s.xy, float) - fp) @ d).max()) / cf.MM + cf.FINGER_MM[1] / 2
        return self._shoves_along(name, d, moved)

    def _shoves_along(self, name: str, d, moved_mm: float, states: dict | None = None) -> str:
        """Why moving `name` moved_mm along unit d (a push, or a clamped `slide`) would shove the slot into another
        rigid object, or an object as tall as a cube into the slot, or "". The outline is moved in 1 mm steps; only a gap
        that closes counts (moving away from or along a neighbour it touches is fine). 2026-12-15 23:51: a slot slide
        rode the slot onto the pan's edge, inclined (eval_trial_2 roomy reach knn). ponytail: a chain is not followed."""
        states = self.env.states if states is None else states
        s = states.get(name)
        if s is None or getattr(s, "footprint_xy", None) is None:
            return ""
        if name != "slot" and getattr(s, "height_mm", 0.0) < SLOT_SHOVE_LOW_MM:
            return ""  # the pan meets the slot's base: it slides
        d, fp = np.asarray(d, float), np.asarray(s.footprint_xy, float)
        others = {n: o.footprint_xy for n, o in states.items() if n not in (name, "rope") and (name == "slot" or n == "slot")
                  and getattr(o, "status", "on_glass") == "on_glass" and getattr(o, "footprint_xy", None) is not None}
        for n, o in others.items():
            g0 = _gap_mm(fp, o)
            g = min(_gap_mm(fp + d * k * cf.MM, o) for k in np.arange(1.0, max(moved_mm, 0.0) + 1.0))
            if g < min(SLOT_SHOVE_MM, g0 - 0.5):  # closing: sliding along a neighbour it touches is not
                return f"it would shove {'slot into ' + n if name == 'slot' else name + ' into the slot'} ({g:.1f} mm; the slot tips over)"
        return ""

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
        s = self.env.states[name]
        print(f"push {name}: centre ({s.xy[0]:.3f}, {s.xy[1]:.3f}), tips from ({start[0]:.3f}, {start[1]:.3f}) to ({end[0]:.3f}, {end[1]:.3f})", flush=True)
        if not self._run(label, [("up", dict(z=1.0)), ("close", dict(grip=self.closed)), ("turn", dict(rot=rot)), ("behind it", self._cmd(start, rot))]):
            return False
        over_rope = tip == OVER_ROPE_TIP_MM
        self.env.soft = ("rope",) if onto_rope else ()  # the filter lets the tips down onto it
        self.env.ignore = ("rope",) if over_rope else ()  # ... or over it, 1 mm clear, down and along (see _push_why)
        try:
            ok = self._run(label, [("down", dict(z=z_for_tip(tip)))])
            self.env.soft = ()
            ok = ok and self._run(label, [("push", self._cmd(end, rot))])
        finally:
            self.env.soft, self.env.ignore = (), ()
        return ok and self._run(label, [("up", dict(z=1.0))])

    def _fingers(self, c, th: float, grip: float) -> list:
        """The tips' outlines at the bottom, midpoint c, gripper axis th (rad), opened to grip."""
        rot = cf.rot_for(th)
        return cf.finger_polys([*self._cmd(c, rot).values(), 0.0, rot, grip])

    def _lower(self, c, th: float, grip: float):
        """The filter's verdict on going straight down (`_down_z`) at midpoint c, axis th, opened to grip, with every
        other rigid object's outline ROOM_FRAC larger (planning only; the descent itself is judged on the outlines seen)."""
        rot = cf.rot_for(th)
        over = [*self._cmd(c, rot).values(), 1.0, rot, grip]
        return cf.check(over, [*over[:2], self._down_z(c, th, grip), rot, grip], _roomier(self.env.states, c))

    def _down_z(self, c, th: float, grip: float) -> float:
        """How far a grasp at midpoint c, axis th, opened to grip goes down: to the glass, or with a tip in the slot's
        empty notch to SLOT_END_TIP_MM (its floor is 5 mm up)."""
        f = cf.notch_frame(self.env.states)
        if f is not None:
            o, u, w = f
            tips = c + np.array([np.cos(th), np.sin(th)]) * cf.sep_mm(grip) / 2 * cf.MM * np.array([[1], [-1]])
            if any(abs((q - o) @ u) < cf.SLOT_NOTCH_MM / 2 * cf.MM and abs((q - o) @ w) < 7.5 * cf.MM for q in tips):
                return z_for_tip(SLOT_END_TIP_MM)
        return 0.0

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
                for t in np.arange(0, 2 * np.pi, np.pi / 4):  # or lifted, grasped near the blocked ways, in 8 directions (2026-12-10,
                    # arrange_robot_1's scene on the mock: the pan in the rope's bend by the frame; away from the pan was
                    # into the frame, so the slot was pushed instead and the pan stayed boxed in)
                    for mm in (ROOM_PUSH_MM, ROOM_PUSH_MM / 2):
                        v = np.array([np.cos(t), np.sin(t)]) * mm * cf.MM
                        moves.append((f"{name}: making room, carrying the rope {mm:.1f} mm at {np.degrees(t):.0f} deg", ROPE_CARRY_SHARE * v,
                                      lambda v=v, at=at: self.rope_carry(tuple(v), near=at), lambda v=v, at=at: self.rope_carry(tuple(v), near=at, dry=True)))
            else:
                moves = []
                for t in np.arange(0, 2 * np.pi, np.pi / 6):
                    for mm in (ROOM_PUSH_MM, ROOM_PUSH_MM / 2):  # (2x for cubes, 2026-12-22: tests/data play1_ep11's
                        # reset then took a 50 mm push and left the pan 9 mm from the frame; two rounds made the room)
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

    def _reset_step(self, name: str, goal=None) -> bool:
        """One reset action for `name`, named by the scene check; True when one was done (it may have failed: it is
        then not planned again in this reset). The rope is dragged in from either end. A rigid object: of the moves
        of it the filter allows now (slid, clamped where it lies, from the first clamp spot that fits, towards the
        centre or up to 60 deg off; a carried cube taken to a free spot; pushed the distance it needs or
        RESET_PUSH_MM in 24 directions), the one predicted to bring it nearest EDGE_MM + 5 mm from the frame (any
        farther counts the same), then the shortest (a carry counts as 100 mm). None allowed: `_unblock` moves what is
        in the way of most of them.

        goal (x, y; `arrange`): the same moves toward goal, the one predicted to end nearest it (a cube carried there
        when that place is free), at most ARRANGE_MOVE_MM at a time; the rope dragged toward it by its centre."""
        s = self._on_glass(name, say=False)
        if s is None:
            return False
        fp, edge = np.asarray(s.footprint_xy), self._edge_mm(name, s)
        aim = CENTRE if goal is None else goal
        inward = np.subtract(aim, s.xy) / max(np.linalg.norm(np.subtract(aim, s.xy)), 1e-9)
        mm = max(10.0, EDGE_MM + 10 - edge)
        if goal is not None:
            off = np.linalg.norm(np.subtract(goal, s.xy)) / cf.MM
            mm = float(np.clip(off, 10.0, ARRANGE_MOVE_MM))
        if name == "rope":
            if isinstance(self._rope_spot(0), list):  # no grasp anywhere: pressed and dragged in (play_4 episode 18)
                label = "reset: pressing the rope and dragging it in"
                return not self._skip(label) and self._did(label, self.rope_press_drag)
            for length in (mm, mm / 2) if goal is not None else (mm,):  # arrange: half, when the whole would end on the frame
                for end in (0, 1):
                    label = f"reset: dragging the rope {length:.0f} mm in from end {end}"
                    if not self._skip(label):
                        return self._did(label, lambda: self.rope_drag(end, tuple(inward * length * cf.MM)))
            return False
        after = lambda v: min(self._edge_mm(name, SimpleNamespace(footprint_xy=fp + v)), EDGE_MM + 5)  # past it: all as good
        if goal is not None:  # nearer the goal, never nearer the frame than EDGE_MM
            after = lambda v: -np.linalg.norm(np.subtract(goal, np.asarray(s.xy, float) + v)) / cf.MM \
                if self._edge_mm(name, SimpleNamespace(footprint_xy=fp + v)) >= EDGE_MM else -1e9
            edge = -off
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
            if goal is not None and name in PLAY_CARRY:  # carried to the goal itself, when nothing else is within FREE_MIN_MM
                others = [np.asarray(o.footprint_xy) for n, o in self.env.states.items() if n != name and getattr(o, "footprint_xy", None) is not None]
                spot = np.asarray(goal, float) if _clear_of(goal, others, FREE_MIN_MM) else None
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

    def _free_spot(self, name: str, avoid=()) -> np.ndarray | None:
        """The place nearest CENTRE, EDGE_MM + 10 mm from the frame, that is at least FREE_MM from every other object's
        outline (edges included; prim_28: corners only put a cube on the pan's edge), else FREE_MIN_MM (prim_46: four
        objects on the glass left no place 22 mm from all; the open tips reach 16 mm from the cube's centre, and the
        place itself is asked of the filter), or None: no free place."""
        others = [np.asarray(s.footprint_xy) for n, s in self.env.states.items() if n != name and getattr(s, "footprint_xy", None) is not None]
        others += list(avoid)  # arrange: the other objects' places too
        return next(self._free_spots(others), None)

    def _free_spots(self, others):
        """`_free_spot`'s candidates in order: rings about CENTRE, FREE_MM clear of `others` (outlines), then FREE_MIN_MM."""
        x0, y0, x1, y1 = cf.GLASS
        m = (EDGE_MM + 10) * cf.MM
        ring = [np.array(CENTRE) + r * np.array([np.cos(t), np.sin(t)]) for r in (0, 0.07, 0.14, 0.21, 0.28, 0.35) for t in np.arange(0, 2 * np.pi, np.pi / 8)]
        ring = [p for p in ring if x0 + m < p[0] < x1 - m and y0 + m < p[1] < y1 - m]
        return (p for mm in (FREE_MM, FREE_MIN_MM) for p in ring if _clear_of(p, others, mm))

    def reset_objects(self) -> list[str]:
        """Make the scene fit for play (Kei, 2026-11-27: with as little moving as possible; 2026-11-30: automatic for
        most scenes, not solved case by case): one action at a time for the first object the scene check names that
        has one (`_reset_step`: a move of it, or of what blocks every move of it), then the scene is checked again; at
        most RESET_ACTIONS actions. Returns the problems left (none: fit). An object not on the glass cannot be brought
        back here: it stays a problem, for a person. The pan is never carried (by its handle it tilts), only slid or
        pushed. `scripts/debug/reset_replay.py` runs this on saved scenes offline."""
        problems = self.scene_check()
        if TIPPED in problems:
            return problems
        self._done = []
        try:
            for _ in range(RESET_ACTIONS):
                if not any(self._reset_step(p.split(":")[0]) for p in problems):  # the first object with an action
                    break
                problems = self.scene_check()
                if TIPPED in problems:
                    break
        finally:
            self._done = None
        return problems

    def arrange(self, target: dict) -> list[str]:
        """Bring the scene to a layout (Kei, 2026-12-07: the eval's initial scenes): target {name: tracker state fields}
        (`load_states` of a saved scene), each object's place its centre `xy`. A closed loop: look (from PARK), one
        move, look again; at most ARRANGE_ACTIONS. A cube in the slot's notch or on the pan whose place is on the glass
        comes out first (cube_out_of_slot, cube_off_pan); then `arrange_plan`: the rope roughly first, then the rigid
        objects placed where their place is free and the move touches nothing, else spread apart, then small rope touch-ups (Kei, 2026-12-08,
        after tasks_test: the one-object-at-a-time order knocked placed objects off again). Placed: within
        ARRANGE_TOL_MM, the slot and the pan within ARRANGE_TURN_DEG of their angle, the rope within ARRANGE_ROPE_MM
        (`rope_off_mm`). A scene that is in range at the first look (every rigid object within ARRANGE_TOL_MM and its turn, the
        rope placed, nothing stacked) is left as it is: no crowding rule, no polish (Kei, 2026-12-14: the cubes 7 and 8 mm
        off, too near each other for the crowding rule, cost two cases' arranges and then a skip). Returns what is left (none: arranged); a cube stacked otherwise (on the other cube) has no
        primitive and stays, for a person. A move that failed is not planned again, nor one done 3 times."""
        from cloudgripper_wm import arrange_plan as ap
        self._arrange_target, self._arrange_detours, self._arrange_near = target, {}, []
        self._arrange_best = (np.inf, 0)  # (best score met, moves since): arrange_search.NO_GAIN_MOVES
        self._arrange_polished = set()
        self._done, self._arrange_seen, self._arrange_met, self._arrange_stalls, self._arrange_plan = [], {}, set(), 0, None  # per arrange (the met set
        # carried over, a robot session's next arrange would count scenes by the target as revisits)
        tried = lambda label: arrange_tried(self._done, label)
        self.turns_left = ARRANGE_TURNS
        try:
            for i in range(ARRANGE_ACTIONS + 1):  # the last round only looks
                if self._turn_pending is not None:
                    self._turn_followed(*self._turn_pending)
                    self._turn_pending = None
                if self.turn_misses >= TURN_MISSES:  # the rotation may be faulty: nothing more until the self-check
                    return [f"stopped: {self.surprise}"]
                if self.env.held:  # a give-up that kept the slot (never dropped): nothing more, a person
                    return [f"stopped: {self.surprise or 'holding ' + ', '.join(self.env.held)}"]
                problems = self._arrange_look(first=i == 0)
                if any(p.startswith("could not park") for p in problems) or TIPPED in problems:
                    return problems
                left, acted = [], i == ARRANGE_ACTIONS
                todo = [n for n in ARRANGE_ORDER if n in self.env.states and target.get(n, {}).get("status") == "on_glass"]
                for n in todo:  # stacked cubes come out first: what they stand on is moved later
                    s = self.env.states[n]
                    if s.status != "stacked":
                        continue
                    way = ("cube_out_of_slot" if s.on == "slot" and getattr(s, "in_notch", False) else
                           "cube_off_pan" if s.on == "pan" or (s.on or "").startswith("cube") else None)
                    if way is None:  # on the slot outside the notch: no primitive, before anything moves
                        return [f"{n}: stacked on {s.on}, not in the notch: no primitive takes it off (a person)"]
                    left.append(f"{n}: stacked on {s.on}")
                    label = f"arrange: {way} {n}"
                    fails = [k for k, (l, ok) in enumerate(self._done) if l == label and not ok]
                    if not acted and (not fails or (len(fails) < 2 and fails[-1] < len(self._done) - 1)):  # again once room was made
                        # out of the notch: lifted out straight to its place when that fits (one move; the push leaves
                        # it against the slot's end, where no grasp fits: white_into_slot on the mock, 2026-12-08), the
                        # push on the retry
                        to = np.asarray(target[n]["xy"], float)
                        S2 = dict(self.env.states)  # the cube as a square on the glass at its place (a stacked cube's outline may be none)
                        S2[n] = SimpleNamespace(**{**vars(s), "status": "on_glass", "on": None, "xy": to,
                                                   "footprint_xy": to + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * CUBE_MM / 2 * cf.MM})
                        fit = way == "cube_out_of_slot" and not fails and ap._fits_at(self, n, S2)
                        acted = self._did(label, (lambda: self.cube_out_of_slot(n, "grasp", to=to)) if fit else (lambda: getattr(self, way)(n)))
                    elif not acted and way == "cube_off_pan" and not ARRANGE_SEARCH and (m := ap.room_for_stack(self, n, tried)) is not None:
                        # (with the search on, it makes the room: the rule slid the slot 0 and 180 deg three times each and
                        # used up half the actions, diag_1 episode 55, 2026-12-10)
                        print(f"arrange: {n} stacked, doing: {m.label}", flush=True)
                        acted = self._did(m.label, m.run)
                rope_off, in_range = None, not left  # in range: as placed, without the crowding rule (first look only)
                for n in todo:
                    s, t = self.env.states[n], target[n]
                    if s.status == "stacked":
                        in_range = False
                        continue
                    if n == "rope":
                        rope_off = rope_off_mm(s.footprint_xy, t["footprint_xy"]) if s.status == "on_glass" else np.inf
                        if s.status != "on_glass" or not rope_placed(s.footprint_xy, t["footprint_xy"]):
                            left.append(f"rope: {rope_off:.0f} mm from its place (centre or turn), not overlapping it enough")
                            rope_off = max(rope_off, ARRANGE_ROPE_MM + 1e-6)  # touch-ups go on (`_arrange_pick`)
                            in_range = False
                        else:
                            rope_off = 0.0  # placed
                        continue
                    off = np.linalg.norm(np.subtract(t["xy"], s.xy)) / cf.MM if s.status == "on_glass" else np.inf
                    tol = ap.tol_mm(self.env.states, n, target)
                    turned = abs(ap._off(self.env.states, n, target)[1]) if n in ("slot", "pan") and off <= ARRANGE_TOL_MM else 0.0
                    in_range = in_range and off <= ARRANGE_TOL_MM and turned <= ARRANGE_TURN_DEG
                    if off > tol:
                        left.append(f"{n}: {off:.0f} mm from its place" + (" (too near a neighbour)" if tol < ARRANGE_TOL_MM else ""))
                    elif n in ("slot", "pan") and abs(deg := ap._off(self.env.states, n, target)[1]) > ARRANGE_TURN_DEG:  # the slot's mod 180
                        left.append(f"{n}: turned {deg:.0f} deg from its place")
                print("arrange: sees " + ", ".join(  # what the planner goes by (2026-12-16 eval: blue-cube pushes that stopped at
                    # the cube, planned for a cube 6 mm behind where its outline was drawn; no state had been saved)
                    f"{n} ({s.xy[0]:.3f}, {s.xy[1]:.3f}) {np.linalg.norm(np.subtract(target[n]['xy'], s.xy)) / cf.MM:.1f} mm"
                    for n in todo if n != "rope" and (s := self.env.states[n]).status == "on_glass"), flush=True)
                if i == 0 and in_range and not acted and not self.arrange_polish:  # arrange_polish: set by the
                    # collection after a missed task (bank_a rearrange on the mock, 2026-12-14: an arrange stopped at its
                    # step cap before the polish, the white cube 14 mm off by the pan; in range, the next arranges left
                    # it there, and the task's grasp found no room three times)
                    print("arrange: in range at the first look, nothing to do", flush=True)
                    return []
                if not left and not acted and ARRANGE_SEARCH and i < ARRANGE_ACTIONS:  # arranged: put a placed but
                    # still visibly off object right onto its place (arrange_search.polish), then look again
                    from cloudgripper_wm import arrange_search
                    m = arrange_search.polish(self, target, tried)
                    if m is not None:
                        print(f"arrange: polishing, doing: {m.label}", flush=True)
                        self._did(m.label, m.run)
                        continue
                if not left or acted:
                    if not left or i == ARRANGE_ACTIONS:
                        return left
                    continue
                if ARRANGE_EXACT and (m := ap.exact_move(self, target, tried)) is not None:  # an object carried right onto
                    # its place when that fits now, without a search (Kei, 2026-12-14: a cube moved aside and back)
                    print(f"arrange: {len(left)} left, exact move: {m.label}", flush=True)
                    self._arrange_plan = None  # the search's plan is for the scene before
                    self._did(m.label, m.run)
                    continue
                m = self._arrange_pick(target, tried, rope_off)
                if ARRANGE_SEARCH:  # the rule's pick against other first moves, each played on in the mock (arrange_search)
                    from cloudgripper_wm import arrange_search
                    m = arrange_search.choose(self, target, tried, m)
                if m is None and ARRANGE_SEARCH:  # nothing nearer, a cube on the pan no push takes off: the rule's room
                    # move, after which the push is tried again (bank_a rearrange on the mock, 2026-12-14: the white
                    # cube left on the pan in 1 of 3 arranges back, the search's score blind to the push it makes room for)
                    m = next((r for n in todo if self.env.states[n].status == "stacked" and self.env.states[n].on == "pan"
                              and (r := ap.room_for_stack(self, n, tried)) is not None), None)
                if m is None:
                    return left
                print(f"arrange: {len(left)} left, doing: {m.label}", flush=True)
                self._did(m.label, m.run)
            return left
        finally:
            self._done, self._arrange_target, self.turns_left = None, None, None

    def _arrange_look(self, first: bool) -> list[str]:
        """The arrange's look before each move: from where the arm is, raised; the park and scene check only first and
        when an object is not plainly on the glass (stacked, in the notch, lost: the top view and the re-prompt
        decide those, and the arm above can hide them). Kei, 2026-12-10: the park after every move was 136 of
        arrange_robot_1's 592 steps; there the look from the raised arm matched the parked one every time (statuses the
        same, centres within 2 to 4 mm, the rope within 10)."""
        if not first and self.goto("arrange: up", z=1.0):
            states = self.env.look_again()
            # A slot read as tipped under the raised arm is judged from the park below (`scene_check`), not here:
            # 2026-12-16 eval, roomy white_into_slot ep 1: after a slide, the arm still above it, the upright slot's
            # outline had a dent beside a tip; the setup ended "tipped over: a person" and the next look, parked,
            # found the layout arranged. The 0.83 to 0.98 of upright slots (SLOT_TIPPED_FILL) were parked looks
            tipped = "slot" in states and states["slot"].status == "on_glass" and slot_tipped(states["slot"])
            if not tipped and all(s.status == "on_glass" for s in states.values()):
                return []
        return self.scene_check()

    def _arrange_pick(self, target: dict, tried, rope_off):
        """The rule's next arrange move (arrange_plan), or None: the rope roughly first, then the rigid objects placed
        cleanly or spread, then rope touch-ups."""
        from cloudgripper_wm import arrange_plan as ap
        m = None
        if rope_off is not None and rope_off > ap.ROPE_ROUGH_MM:  # 1: the rope roughly, first
            m = ap.rope_step(self, target, tried, ARRANGE_MOVE_MM)
        m = m or ap.step(self, target, tried)  # 2, 3: the rigid objects, placed cleanly or spread
        if m is None and rope_off is not None and rope_off > ARRANGE_ROPE_MM:  # 3: rope touch-ups
            m = ap.rope_step(self, target, tried, ap.ROPE_TOUCH_MM, room=False)
        return m

    def _rope_shape_move(self, target_fp, cap_mm: float = ARRANGE_MOVE_MM):
        """(label, run) of one arrange move for the rope's shape, or None: its ends matched to the target's (the
        pairing with the smaller sum), the end farther from its match dragged toward it, at most cap_mm; the other end
        when that drag was tried already."""
        now = [_rope_path(self.env.states["rope"].footprint_xy, k) for k in (0, 1)]
        tgt = [_rope_path(target_fp, k) for k in (0, 1)]
        if not all(now) or not all(tgt):
            return None
        e, t = [p[0][1] for p in now], [p[0][1] for p in tgt]
        if np.linalg.norm(e[0] - t[1]) + np.linalg.norm(e[1] - t[0]) < np.linalg.norm(e[0] - t[0]) + np.linalg.norm(e[1] - t[1]):
            t = t[::-1]
        for k in sorted((0, 1), key=lambda k: -np.linalg.norm(t[k] - e[k])):
            v = t[k] - e[k]
            mm = np.linalg.norm(v) / cf.MM
            if mm < 5:
                continue
            v = v * min(1.0, cap_mm / mm)
            label = f"arrange: dragging the rope's end {k} {min(mm, cap_mm):.0f} mm toward its place"
            if not self._skip(label):
                return label, lambda k=k, v=v: self.rope_drag(k, tuple(v))
        return None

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
            elif name == "slot" and s.status == "on_glass" and slot_tipped(s):
                problems.append(TIPPED)  # no primitive rights it; a grasp planned on the upright slot may land on its side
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
            spots += [] if lift or not PAN_ROUND_CLAMP else [(disc, a + t, WIDE_OPEN) for t in np.pi * np.array(fan)]
            spots += [] if lift or not PAN_ROUND_CLAMP else [(disc + h * cf.MM * np.array([-np.sin(t), np.cos(t)]), t, WIDE_OPEN)
                                      for h in (k * sg for k in PAN_OFFSET_MM for sg in (1, -1)) for t in a + np.arange(0, np.pi, np.pi / 18)]
        elif name == "slot":  # across its 15 mm width, on one of its walls (the middle is only the 5 mm base under the
            # notch); then by the end: the tips along its length on a wall, one in the notch (Kei, 2026-12-11: only the
            # end needs room, not both long sides). Across, mid-open (SLOT_WALL_OPEN) before the end grasp: the tracked outline is ~20 mm
            # wide (63 eval scenes, 2026-12-14; Slot.stl 15), so at 0.825 the tips are 1.3 mm clear and refused, and the end
            # grasp's notch tip (3.1 mm from the far wall) landed on the wall (DP trial, 2026-12-14)
            a = _rect_angle(s.footprint_xy)[0]
            ks = [along_mm] if along_mm is not None else [SLOT_WALL_MM, -SLOT_WALL_MM]
            # Never at the usual 0.825 (Kei, 2026-12-16 eval, roomy blue_onto_pan ep 1: ~3.75 mm a side of the real 15 mm
            # slot; a tip came down on its wall on the way down and flipped it onto its side): wide open first (~4.9 mm a
            # side), then 0.9; over 256 saved eval scenes the end grasp is then picked in 30 (27 before)
            spots = [(c + k * cf.MM * np.array([np.cos(a), np.sin(a)]), th, g) for th, g in ((a + np.pi / 2, WIDE_OPEN), (a + np.pi / 2, SLOT_WALL_OPEN), (a, SLOT_END_OPEN)) for k in ks]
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

    def grasp(self, name: str, make_room: int = 1, along_mm: float | None = None, lift: bool = True, prefer=None, spot=None) -> bool:
        """Open, go down around `name`, close, lift. A cube is taken with the tips along one of its sides, the pan
        by its handle (8 mm wide). `lift=False`: stop once it is clamped, at the bottom (`slide`); the pan may then
        also be clamped by its round part (20 mm) with the gripper opened to WIDE_OPEN (24.7 mm between the tips; 22.5
        at the usual open is too little) when no handle spot fits, as with the handle at the frame (Kei, 2026-11-27;
        prim_26). It does not lift that way (prim_27: rose 5 px), so a lifting grasp never takes it."""
        self._lifted = None
        s = self._on_glass(name)
        if s is None:
            return False
        spots = [spot] if spot is not None else self._grasp_spots(name, s, lift, along_mm)  # spot: (c, th, grip), as planned
        if prefer is not None:  # a stable sort: `turn` puts the spots with gripper range left for its turn first
            spots = sorted(spots, key=lambda sp: prefer(sp[1]))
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
                return self.grasp(name, make_room=make_room - 1, lift=lift, prefer=prefer, spot=spot)
            print(f"grasp {name}: no room for the tips ({ways[-1][1] if ways else 'no spot for it'}), not tried", flush=True)
            return False
        self._grasp_open = grip  # let go no wider (`_open_to`)
        self._grasp_z = self._down_z(c, th, grip)  # put down at this height again (`place`): the end grasp holds the slot high
        rng0 = self.u._gripper_range
        self.u._gripper_range = (rng0[0], max(rng0[1], grip))  # the round-part grasp only: the env clips to the range
        c0 = self._top_c(name) if lift else None
        try:
            # the spot was checked above, on the outline seen before the gripper is over it; under the gripper that
            # outline swells, so the object is soft for the descent (pushes and jams still judged). slot_end_1,
            # 2026-12-11: the end grasp's 27 -> 34.6 mm long, refused with the outer tip 5.4 mm past the real end;
            # demos_3 roomy rearrange ep 59, 61 (2026-12-13): a wall grasp planned 2.3-2.5 mm clear, 1.8-2.2 mm under
            # the gripper, refused (LOWER_MM 1.5); ep 45 the same for cube_blue
            ok = self._run(f"grasp {name}", [("up", dict(z=1.0)), ("open", dict(grip=grip)), ("turn", dict(rot=rot)), ("over it", self._cmd(c, rot))])
            soft0 = self.env.soft
            self.env.soft = (*soft0, name)
            try:
                ok = ok and self._run(f"grasp {name}", [("down", dict(z=self._grasp_z))])
            finally:
                self.env.soft = soft0
            ok = ok and self._run(f"grasp {name}", [("close", dict(grip=self.closed))]) and self._reclose(f"grasp {name}")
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
        if c0 is not None and (before is None or np.hypot(*(before - c0)) > LIFT_RISE_PX):
            # slot_carry_1 (2026-12-11): under the closed gripper the tracker lost the slot (its top mask jumped 190 px
            # to a fragment a third its size), the rise read -4 px, and the lifted slot was let go from the top height
            print(f"grasp {name}: top-view mask jumped at the close ({before}, was {c0.round()}), measuring from before the grasp", flush=True)
            before = c0
        if ok and not self.goto(f"grasp {name}: lift", z=1.0):
            self._give_up(f"grasp {name}")
            return False
        # did it come up? In the top view a lifted object rises (about 100 px for the slot, prim_21). prim_21: the slot
        # slipped out on the lift, "holding slot" stayed, and the arm was later lowered onto it.
        after = self._top_c(name)
        if ok and before is not None and after is not None:
            print(f"grasp {name}: rose {before[1] - after[1]:.0f} px in the top view (needs {LIFT_RISE_PX})", flush=True)
        if ok and before is not None and after is not None and before[1] - after[1] < LIFT_RISE_PX:
            follows = self._follows(name, f"grasp {name}")
            if name == "slot" and follows is not False:
                # eval p3 bank_a g1 (2026-12-19): caught near one end, the slot hung from the tips (rose 28 px against
                # 77 to 145 clean), moved with the arm and was taken as held; carried hanging, it was set down on its
                # end and the next carry laid it on its side. Not carried, and not let go up here (it would fall): kept
                # at the top as `_give_up` keeps it, for a person (arrange and the eval driver stop on a held slot).
                self._lifted = None
                self.surprise = f"grasp slot: rose {before[1] - after[1]:.0f} px, hanging from the tips: held at the top, a person"
                print(self.surprise, flush=True)
                return False
            if follows:
                # 2026-12-16 eval, bank_a: cube_blue's top-view track sat on the slot before it (0-2 px three times);
                # the lifted cube was let go from the top height and twice bounced onto the frame
                print(f"grasp {name}: the top view saw no rise ({before[1] - after[1]:.0f} px), but from below it moves with the gripper: held", flush=True)
                self._lifted = None  # the top view is no judge of this one: `_still_held` passes
                return True
            print(f"grasp {name}: it did not come up (top view: {before[1] - after[1]:.0f} px), letting go", flush=True)
            self.surprise = f"grasp {name}: did not come up"
            self.goto(f"grasp {name}: not lifted, opening", grip=self.open)  # opening also clears "holding"
            return False
        # (top-view centre, commanded x, y, rotation, the object's centre on the glass) when lifted, for `_still_held`
        self._lifted = (after, np.array(self.u._target_pos[:2], float), float(self.u._target_pos[3]), np.asarray(s.xy, float)) if ok else None
        return ok

    def slide(self, name: str, direction, dist_mm: float) -> bool:
        """Clamp `name` where it lies (the grasp's spots, and its wide opening for the pan's round part), slide it
        dist_mm along `direction` on the glass, let go and go up (Kei, 2026-11-27). The pan's round part does not
        lift (prim_27: it rose 5 px), but it can be slid away from the frame, after which a grasp or a push has room;
        a loose clamp still moves it, the tip behind it pushing."""
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        why = self._shoves_along(name, d, dist_mm)
        if why:
            print(f"slide {name}: {why}, not tried", flush=True)
            return False
        if not self.grasp(name, make_room=CLAMP_ROOM_ROUNDS, lift=False):
            return False
        x0, y0 = (float(v) for v in self.u._target_pos[:2])
        x, y = np.array([x0, y0]) + d * dist_mm * cf.MM
        return self._run(f"slide {name}", [("slide", dict(x=float(x), y=float(y)))]) and \
            self._release_clamp(f"slide {name}", [dict(x=x0, y=y0)])

    def _release_clamp(self, name: str, back: list[dict]) -> bool:
        """Let go of an object clamped on the glass (`slide`, `turn`) and go up. If the filter blocks the opening here,
        the object is carried back along `back` to where it was clamped (the open tips came down there) and let go
        there; the move then counts as failed. Never raised while clamped first: 2026-12-12 (demos_3 roomy rearrange
        ep 30) a slide's let-go was blocked by the pan at the frame, `_let_go` stepped up with the slot clamped, every
        step was blocked, and the slot was dropped from the top height onto its side. Blocked there too: `_give_up`."""
        if self.goto(f"{name}: let go", grip=self._open_to()):
            return self.goto(f"{name}: up", z=1.0)
        print(f"{name}: no room to let go here, back to where it was clamped", flush=True)
        if all(self.goto(f"{name}: back", **kw) for kw in back) and self.goto(f"{name}: let go there", grip=self._open_to()):
            self.goto(f"{name}: up", z=1.0)
            return False
        self._give_up(name)
        return False

    def turn(self, name: str, deg: float) -> bool:
        """Clamp `name` where it lies (as `slide`), turn it by `deg` (counter-clockwise in robot x, y) about its own
        centre in steps of TURN_STEP (the tips carry it round on an arc), let go and go up (Kei, 2026-12-08: the eval's layouts set the slot's and the
        pan's angle). The gripper's range limits the turn: the rest is left to the next one (`arrange` looks again).
        Not tried when the turned outline would come within TURN_CLEAR_MM of another rigid object or EDGE_MM of the frame.

        The object overshoots the tips' turn (`TURN_OVER`, measured): the gripper is turned less (`turn_command`).
        ponytail: one fit per object; a loose clamp or one off its centre still differs: arrange's closed loop places it again."""
        if self.turns_left is not None and self.turns_left <= 0:
            print(f"turn {name}: no clamped turn left in this arrange (ARRANGE_TURNS {ARRANGE_TURNS})", flush=True)
            return False
        s = self._on_glass(name)
        # the clamp with the most of the gripper's range left in the turn's direction first (tips are symmetric: an
        # axis is taken mod 180 deg, so a fresh clamp after a turn that ran out of range starts again from the other
        # end; layout roomy, 2026-12-08: 7 of 21 stuck arranges had the pan placed but turned 60 to 140 deg, the
        # handle clamp at the end of the range)
        top = float(cf.turned(1.0))
        room_for = lambda th, d: (top - float(cf.turned(cf.rot_for(th)))) if d > 0 else float(cf.turned(cf.rot_for(th))) - float(cf.turned(0.0))
        if name == "slot" and s is not None and abs(deg) > 1:  # the slot is the same turned 180 deg (Slot.stl, within 0.1 mm):
            # the way round the gripper's range allows more of (play_4 episode 495, 2026-12-10: -70 deg had no range
            # left from either clamp, 110 had)
            ths = [th for c, th, g in self._grasp_spots(name, s, lift=False) if self._lower(c, th, g).allowed]
            share = lambda d: max((min(room_for(th, d), abs(np.radians(d))) / abs(np.radians(d)) for th in ths), default=0.0)
            deg = max((deg, deg - 180.0 * np.sign(deg)), key=share)
        # The range ends short of a half turn (robot20: 171 deg, ROT_LAG_DEG), so a clamp whose axis is at its end in the
        # turn's direction has no fresh clamp "from the other end": that end is the gap's width away. Then the clamp is
        # made from the other end all the same, up to TURN_SKEW_DEG off square: closing squares the object up to the
        # tips, in the turn's direction, and the turn goes on from there (2026-12-16 eval, roomy white_into_slot: the
        # pan on its place 80 deg off, handle clamp at 156 deg; one turn of 15 deg, then "no turn left" in every
        # arrange, three setups lost and the placed objects moved about in detours)
        skew, alt = 0.0, None
        if s is not None and name != "slot" and abs(deg) > 1:  # the slot has its other way round (above) and is not clamped askew
            spots, want = self._grasp_spots(name, s, lift=False), abs(np.radians(deg))
            have = max((min(room_for(th, deg), want) for c, th, g in spots if self._lower(c, th, g).allowed), default=0.0)
            end = float(cf.turned(0.0)) if deg > 0 else top  # where the range starts for this turn
            off = lambda th: abs((th - end + np.pi / 2) % np.pi - np.pi / 2)  # that clamp's angle off square
            for c, th, g in spots if have < want - np.radians(1) else []:
                if np.radians(1) <= off(th) <= min(np.radians(TURN_SKEW_DEG), want) and self._lower(c, end, g).allowed:
                    skew, alt = float(np.sign(deg) * off(th)), (c, end, g)
                    print(f"turn {name}: clamped from the other end of the gripper's range, {np.degrees(off(th)):.0f} deg off square", flush=True)
                    deg -= float(np.degrees(skew))  # the squaring-up is part of the turn
                    break
        deg = turn_command(name, deg)  # the object overshoots the gripper's turn (TURN_OVER)
        room = lambda th: room_for(th, deg)
        if s is None or not self.grasp(name, make_room=CLAMP_ROOM_ROUNDS, lift=False, prefer=lambda th: -min(room(th), abs(np.radians(deg))), spot=alt):
            return False
        pose = np.asarray(self.u._target_pos, float)
        th0 = float(cf.turned(pose[3]))
        th = np.array([[np.cos(th0), -np.sin(th0)], [np.sin(th0), np.cos(th0)]])
        c = pose[:2] + np.asarray(cf.TOOL_OFFSET) + th @ np.asarray(cf.TOOL_OFFSET_TURNING)
        r = np.linspace(0.0, 1.0, 1001)
        rot1 = float(np.interp(th0 + np.radians(deg), cf.turned(r), r))  # clipped to the range
        t = float(cf.turned(rot1)) - th0
        R = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        o = np.asarray(s.footprint_xy, float).mean(0)  # about its own centre: the tips carry it round on an arc
        moved = (np.asarray(s.footprint_xy, float) - o) @ R(turn_result(name, t) + skew).T + o
        why = "the frame" if self._edge_mm(name, SimpleNamespace(footprint_xy=moved)) < EDGE_MM else \
            next((n for n, o in self.env.states.items() if n not in (name, "rope") and getattr(o, "footprint_xy", None) is not None
                  and _gap_mm(moved, np.asarray(o.footprint_xy)) < TURN_CLEAR_MM), None)  # the rope is soft: pushed aside
        n = max(1, int(np.ceil(abs(rot1 - pose[3]) / TURN_STEP)))
        steps = [(f"turn {k + 1}/{n}", dict(**self._cmd(o + R(float(cf.turned(rk)) - th0) @ (c - o), rk), rot=float(rk)))
                 for k, rk in enumerate(np.linspace(pose[3], rot1, n + 1)[1:])]
        if not why and abs(np.degrees(t)) >= 1:  # room to let go where the turn ends, on the scene as it should leave it:
            # otherwise the clamp is turned back (the servo's load twice; 2026-12-14 the break came after one such)
            end = np.array([steps[-1][1].get(k, v) for k, v in zip(("x", "y", "z", "rot", "grip"), self.u._target_pos)], float)
            S2 = dict(self.env.states)
            S2[name] = copy.copy(S2[name])
            S2[name].footprint_xy, S2[name].xy = moved, moved.mean(0)
            if not cf.check(end, [*end[:4], self.open], S2, held=tuple(self.env.held) or (name,)).allowed:
                why = "no room to let go at the end"
        if why or abs(np.degrees(t)) < 1:
            reason = why if why and why.startswith("no room") else f"too near {why}" if why else "no turn left in the gripper range"
            print(f"turn {name}: {reason} after {np.degrees(t):.0f} deg, not turned", flush=True)
            self._run(f"turn {name}", [("let go", dict(grip=self._open_to())), ("up", dict(z=1.0))])
            return False
        if self.turns_left is not None:
            self.turns_left -= 1
        back = [kw for _, kw in steps[-2::-1]] + [dict(x=float(pose[0]), y=float(pose[1]), rot=float(pose[3]))]
        before = np.asarray(s.footprint_xy, float)
        ok = self._run(f"turn {name} {np.degrees(t):.0f} deg", steps) and self._release_clamp(f"turn {name}", back)
        if ok:  # judged at the arrange's next look (the mock scene follows a turn only once it has returned)
            self._turn_pending = (name, before, float(np.degrees(turn_result(name, t))))
        return ok

    def _turn_followed(self, name: str, before, want_deg: float) -> None:
        """After a clamped turn: did the object turn with the gripper? TURN_MISSES in a row that did not (less than
        TURN_FOLLOW_SHARE of the planned turn) are a surprise: the rotation may have stopped following its command
        (2026-12-14: robot20's servo, the pan stayed put through five turns and the run went on for 20 minutes)."""
        s = self._on_glass(name)
        if s is None or abs(want_deg) < TURN_FOLLOW_MIN_DEG:
            return
        got = turn_error_deg(before, s.footprint_xy)  # the turn that brings the outline before onto the one now
        if name == "slot":
            got = (got + 90) % 180 - 90  # the same turned 180 deg
            want_deg = (want_deg + 90) % 180 - 90  # so is the plan (2026-12-16 eval: -150 planned, 40 seen = followed)
        if abs(got) >= TURN_FOLLOW_SHARE * abs(want_deg) and np.sign(got) == np.sign(want_deg):
            self.turn_misses = 0
            return
        self.turn_misses += 1
        print(f"turn {name}: turned {got:.0f} deg of {want_deg:.0f} planned ({self.turn_misses} in a row did not follow)", flush=True)
        if self.turn_misses >= TURN_MISSES:
            self.surprise = f"turn {name}: the object did not follow {self.turn_misses} turns in a row (rotation fault?)"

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
        c0, xy0, *turn = self._lifted
        c1 = self._top_c(held[0])
        if c0 is None or c1 is None:
            return True
        if turn:  # it turns with the tips about where they hold it (slot_end_2, 2026-12-11: the slot held by its end, turned
            # 60 deg on the carry, was 131 px from a guess that only shifted it, and taken for dropped while it hung right)
            (rot0, obj0), pose = turn, np.asarray(self.u._target_pos, float)
            th0, th1 = float(cf.turned(rot0)), float(cf.turned(pose[3]))
            tips = lambda xy, th: np.asarray(xy, float) + np.asarray(cf.TOOL_OFFSET) + _rot2(th) @ np.asarray(cf.TOOL_OFFSET_TURNING)
            t0, t1 = tips(xy0, th0), tips(pose[:2], th1)
            expect = c0 + tr.top_px(t1 + _rot2(th1 - th0) @ (obj0 - t0)) - tr.top_px(obj0)
        else:
            expect = c0 + tr.top_px(self.u._target_pos[:2]) - tr.top_px(xy0)
        print(f"{label}: {held[0]} is {np.round(c1 - expect)} px from where the carry should have put it (allowed {DROP_PX})", flush=True)
        if abs(c1[1] - expect[1]) <= DROP_PX and abs(c1[0] - expect[0]) <= DROP_X_PX:
            return True
        print(f"{label}: {held[0]} is not where it should be in the gripper (top view, {c1 - expect} px off): dropped", flush=True)
        self.env.held = []
        self.surprise = f"{label}: {held[0]} dropped"
        return False

    def _lets_down(self, xy, rot: float, z: float | None = None) -> bool:
        """Does the filter let what is held be lowered from here to the glass (the tips at height command z, default as
        it was grasped) at tips position `xy`, rotation command `rot`, and the gripper open there?"""
        z = getattr(self, "_grasp_z", 0.0) if z is None else z
        shut, held = [*self._cmd(xy, rot).values(), z, rot, self.closed], dict(held=self.env.held)
        return cf.check([*shut[:2], float(self.u._target_pos[2]), *shut[3:]], shut, self.env.states, **held).allowed \
            and cf.check(shut, [*shut[:4], self.open], self.env.states, **held).allowed

    def place(self, xy, tip_mm: float | None = None, rot: float | None = None) -> bool:
        """Carry what is held to tips position `xy` (gripper at `rot`, default as it is), lower (to the glass, or to
        tip_mm), let go, raise. xy None (no free place): given up, what is held goes back where it was taken."""
        if xy is None:
            print("place: no free place", flush=True)
            self._give_up("place")
            return False
        turned_by_caller, rot = rot is not None, float(self.u._target_pos[3]) if rot is None else rot
        if tip_mm is None and not turned_by_caller and self.env.held and self.env.held[0] in PLAY_CARRY:  # a cube turned 90 deg on the carry when
            # only that way it can be lowered and the gripper opened at the bottom (demos_1 episode 14, 2026-12-11: no
            # room to open by the rope, let go a step up, the cube landed 1 mm from the frame and was later pushed onto it)
            opens = lambda r: self._lets_down(xy, r)
            if not opens(rot):  # 90 deg either way, through the command's (not linear) angle map
                th, r = float(cf.turned(rot)), np.linspace(0.0, 1.0, 1001)
                rot = next((float(np.interp(th + a, cf.turned(r), r)) for a in (np.pi / 2, -np.pi / 2)
                            if float(cf.turned(0.0)) <= th + a <= float(cf.turned(1.0)) and opens(float(np.interp(th + a, cf.turned(r), r)))), rot)
        if not self._run("place", [("carry", {**self._cmd(xy, rot), "rot": rot})]):
            return False
        if not self._still_held("place"):
            return False
        if not self._run("place", [("down", dict(z=getattr(self, "_grasp_z", 0.0) if tip_mm is None else z_for_tip(tip_mm)))]):
            return False
        if not self._let_go("place"):
            self._give_up("place")
            return False
        return self.goto("place: up", z=1.0)

    def carry_to(self, name: str, xy, deg: float = 0.0, spot=None) -> bool:
        """Lift `name` and put it down with its centre at `xy`, turned `deg` (counter-clockwise in robot x, y) on the
        way: the gripper turns by deg at the top and the tips are aimed by where they hold it (Kei, 2026-12-11: the
        slot can be carried too; slot_carry_1 lifted it from one wall and set it down within 2 to 5 px). Lifted, the
        object turns with the tips (no TURN_OVER: that is a clamp sliding on the glass). The slot may go either way
        round; what the gripper's range does not allow is left to arrange's next look. spot: the grasp spot (`grasp`)."""
        s = self._on_glass(name)
        if s is None or not self.grasp(name, spot=spot):
            return False
        pose = np.asarray(self.u._target_pos, float)
        th0 = float(cf.turned(pose[3]))
        tips = pose[:2] + np.asarray(cf.TOOL_OFFSET) + _rot2(th0) @ np.asarray(cf.TOOL_OFFSET_TURNING)
        tips, rot = self._carry_aim(name, s, tips, pose[3], xy, deg)
        return self.place(tips, rot=rot)

    def _carry_aim(self, name: str, s, tips, rot0: float, xy, deg: float):
        """carry_to's (tips position, rotation command): `s` held with the tips at `tips`, gripper at rot0."""
        th0, lo, hi = float(cf.turned(rot0)), float(cf.turned(0.0)), float(cf.turned(1.0))
        ways = [deg, deg - 180.0 * np.sign(deg)] if name == "slot" and deg else [deg]
        a = next((np.radians(d) for d in ways if lo <= th0 + np.radians(d) <= hi), np.radians(deg))
        r = np.linspace(0.0, 1.0, 1001)
        rot = float(np.interp(th0 + a, cf.turned(r), r))  # clipped to the range
        a = float(cf.turned(rot)) - th0
        return np.asarray(xy, float) + _rot2(a) @ (np.asarray(tips, float) - np.asarray(s.xy, float)), rot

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
                plan = self._push_plan("slot", d, mm, say=False, onto_rope=onto_rope, offset_mm=off, rope_free=not onto_rope)  # over
                # the rope it shoves what lies ahead too far to predict here (prim_44)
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

    def cube_out_of_slot(self, cube: str, way: str = "push", tries: int = NOTCH_PUSH_TRIES, move_slot: bool = False, to=None) -> bool:
        """Get a cube out of the slot's notch (Slot.stl: 13.5 mm wide, open at both ends along the slot's width,
        floor 5 mm up, walls 16 mm; a seated cube's top is 1 mm below them). Four ways, to be compared (Kei, 2026-11-26):
          push   one open tip, its 5 mm side across the notch (4.25 mm to spare each side), goes along the notch
                 at NOTCH_PUSH_Z and pushes the cube out of either open end; the other tip runs beside the slot's end.
                 Pushed NOTCH_PUSH_TRIES times while it stays in the notch, then the grasp way (also when a push again
                 does not fit)
          drop   grasp the slot, carry it to a free spot, let it fall from the top: the cube bounces out
          swing  grasp the slot at one end, turn the gripper to and fro at the top height: the cube slides out
          grasp  open tips beside the notch's open ends, closed into the notch on the cube (+-1.5 mm across it), put
                 down at `to` (robot x, y) when given, else at a free spot; still in the notch afterwards: the push
                 (unless the grasp came after the pushes, tries=0)"""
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
                return self.cube_out_of_slot(cube, "grasp", tries=0) if tries < NOTCH_PUSH_TRIES else False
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
            ok = ok and self.place(self._free_spot(cube) if to is None else np.asarray(to, float))
        else:
            raise ValueError(f"way must be push, drop, swing or grasp, not {way!r}")
        # did it come out? From the park, where the arm hides nothing (the tracker only knows after looking again;
        # from home, over the slot, the arm hid a seated cube on 2026-12-01)
        # a lift-out that failed is looked at too: it may have left the cube in the notch (demos_1 episodes 21-23,
        # 2026-12-11: the tips came up without it, place found it 200 px off, three arranges in a row)
        if not ((ok or way == "grasp") and self.goto(f"{cube} out of slot: to the park to look", x=PARK[0], y=PARK[1])):
            return False
        st = self.env.look_again()[cube]
        out = st.status in ("on_glass", "off_glass")  # off_glass: seen from above only, not on the slot (prim_47: the
        if not out:                                   # white cube put down over the gantry rail, missed from below)
            print(f"{cube} out of slot ({way}): still {st.status}{' on ' + st.on if st.on else ''} afterwards", flush=True)
            if way == "push" and getattr(st, "in_notch", False):  # moved but not out: push again, then lift it out (Kei,
                # 2026-12-02: pushes work sometimes; prim_41-43 the cube slid, jammed and took the slot along)
                return self.cube_out_of_slot(cube, way, tries - 1, move_slot) if tries > 1 else self.cube_out_of_slot(cube, "grasp", tries=0)
            if way == "grasp" and tries and getattr(st, "in_notch", False):  # lifted but still in: push it out (not
                return self.cube_out_of_slot(cube, "push", move_slot=move_slot)  # after the pushes: tries=0 then)
        return out

    def cube_onto_pan(self, cube: str) -> bool:
        """Grasp the cube and let it go PAN_DROP_MM above the middle of the pan's round part (Kei, 2026-12-01); it
        is then "stacked on pan" and `cube_off_pan` takes it off. A blocked move puts it back where it was taken."""
        pan = self._on_glass("pan")
        if pan is None or not self.grasp(cube):
            return False
        return self.place(_pan_handle(pan.footprint_xy)[0], tip_mm=pan.height_mm + PAN_DROP_MM)

    def _off_pan_plan(self, cube: str, direction=None):
        """(rot, tips start, tips end, cube's landing point) of a push of `cube` off the pan, or off the other cube
        (2026-12-22), or why not. `direction` None: the first of eight, starting towards CENTRE, that the filter allows
        and that lands on free glass."""
        cs = self.env.states.get(cube)
        on = getattr(cs, "on", None) if cs is not None and cs.status == "stacked" else None
        base = self._on_glass(on, say=False) if on == "pan" or (on or "").startswith("cube") else None
        if base is None:
            return "it is not seen on the pan or on the other cube"
        fp = np.asarray(base.footprint_xy, float)
        c = np.asarray(cs.inferred_xy if getattr(cs, "inferred_xy", None) is not None else _pan_handle(fp)[0] if on == "pan" else base.xy, float)
        half_tip, half_cube = cf.FINGER_MM[1] / 2, CUBE_MM / 2
        others = [np.asarray(o.footprint_xy) for n, o in self.env.states.items() if n not in (on, cube) and getattr(o, "footprint_xy", None) is not None]
        x0, y0, x1, y1 = cf.GLASS
        m = (EDGE_MM + half_cube) * cf.MM
        t0 = np.arctan2(CENTRE[1] - c[1], CENTRE[0] - c[0])
        dirs = [np.asarray(direction, float) / np.linalg.norm(direction)] if direction is not None else \
            [np.array([np.cos(t0 + k * np.pi / 4), np.sin(t0 + k * np.pi / 4)]) for k in (0, 1, -1, 2, -2, 3, -3, 4)]
        z, reason = z_for_tip(PAN_PUSH_TIP_MM if on == "pan" else OFF_CUBE_TIP_MM), "no direction"
        for d in dirs:
            back, front = float(((c - fp) @ d).max()), float(((fp - c) @ d).max())  # what it is on, behind and ahead of it
            rot = cf.rot_for(np.arctan2(d[1], d[0]) + np.pi / 2)
            # down beside the pan, outside the filter's margin round a pan with a cube on it; the cube ends past the pan
            start = c - d * (back + (cf.STACK_GROW_MM + half_tip + cf.LOWER_MM + 1) * cf.MM)
            land = c + d * (front + (OFF_PAN_MM + half_cube) * cf.MM)
            end = land - d * (half_cube + half_tip) * cf.MM
            if not (x0 + m <= land[0] <= x1 - m and y0 + m <= land[1] <= y1 - m and _clear_of(land, others, half_cube + OFF_PAN_GAP_MM)):
                reason = "it would land at the frame or on another object"
                continue
            over = [*self._cmd(start, rot).values(), 1.0, rot, self.closed]
            down, last = [*over[:2], z, rot, self.closed], [*self._cmd(end, rot).values(), z, rot, self.closed]
            (ax, bx), (ay, by) = self.u._x_range, self.u._y_range
            if not all(ax <= q[0] <= bx and ay <= q[1] <= by for q in (over, last)):
                reason = "outside the arm's range"
                continue
            v = cf.check(over, down, self.env.states, [cube], soft=("rope",))  # the cube moves with the tips: as held (cube_off_pan);
            # the tips may come down onto the soft rope beside the pan, as for the notch push (Kei, prim_45; bank_a blue_onto_pan,
            # 2026-12-14: the rope by the pan blocked 4 of 8 directions, one only by the tips' way down)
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
        plan = self._off_pan_plan(cube, direction)  # off the other cube too (2026-12-22): the tips OFF_CUBE_TIP_MM up
        if isinstance(plan, str):
            print(f"{cube} off pan: {plan}, not tried", flush=True)
            return False
        rot, start, end, _ = plan
        if not self._run(f"{cube} off pan", [("up", dict(z=1.0)), ("close", dict(grip=self.closed)), ("turn", dict(rot=rot)),
                                             ("beside the pan", self._cmd(start, rot))]):
            return False
        self.env.ignore, self.env.soft = (cube,), ("rope",)  # pushed on purpose: no obstacle (not held: that fills the
        try:  # space between the tips); the way down may end on the soft rope (`_off_pan_plan`), the push treats it as always
            on = self.env.states[cube].on
            ok = self.goto(f"{cube} off pan: down", z=z_for_tip(PAN_PUSH_TIP_MM if on == "pan" else OFF_CUBE_TIP_MM))
            self.env.soft = ()
            ok = ok and self.goto(f"{cube} off pan: push", **self._cmd(end, rot))
        finally:
            self.env.ignore, self.env.soft = (), ()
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

    def rope_drag(self, end: int, delta_xy, twist: float = 0.0, away_from=None, near=None, shorten: bool = False) -> bool:
        """Grasp the rope near end 0 or 1 (tips across the rope), turn the gripper by `twist` (rotation command, 1 =
        180 deg; the other way if that leaves the range; Kei, 2026-11-27), then drag it by delta_xy at the glass with
        the twist held (Kei, 2026-12-02: twisted alone, the rope springs back), let go. `away_from` (x, y): clearing room there, the spot
        nearest it is taken and the rope dragged |delta_xy| straight away from it (Kei: clear the space near the pan). The grasp point is the first that `_rope_spot` finds (anywhere along the rope); none:
        nothing is done. `shorten`: a drag that would leave the rope too far onto the frame is cut to the longest that
        does not (down to half; the seen task rope_end_to_spot, demos_1 2026-12-11: its full drag was refused 3 times)."""
        if self._on_glass("rope") is None:
            return False
        spot = self._rope_spot(end, near=away_from if away_from is not None else near)  # near: the grasp nearest that point (arrange: the middle)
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
            f = next((f for f in np.arange(0.95, 0.49, -0.05) if shorten and self._rope_off_frame(p, np.asarray(delta_xy, float) * f, r1 - rot)), None)
            if f is None:
                print(f"rope drag: the rope would end over {ROPE_ON_FRAME_MM:.0f} mm onto the frame, not tried", flush=True)
                return False
            print(f"rope drag: shortened to {f:.2f} of the way (the rope would end over {ROPE_ON_FRAME_MM:.0f} mm onto the frame)", flush=True)
            delta_xy = tuple(np.asarray(delta_xy, float) * f)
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
        tgt = (getattr(self, "_arrange_target", None) or {}).get("rope")  # an arrange may take it as near as its place
        # (2026-12-10: tests/data/arrange/target_spread's rope lies 13 mm in at most, and no move could reach it)
        ok = far(tgt["footprint_xy"]) - ROPE_JITTER_MM if tgt is not None and tgt.get("status") == "on_glass" else np.inf
        return far(moved) >= min(ROPE_KEEP_MM, far(self.env.states["rope"].footprint_xy), ok)

    def rope_press_drag(self, mm: float = ROPE_PRESS_MM, toward=None) -> bool:
        """For a rope no grasp fits anywhere along (play_4 episode 18, 2026-12-03: along the frame, 1 to 14 mm from it):
        the closed tips, turned to lie along the rope, come down onto it (at the lowest height the tips are 6 mm up and
        press the 8 mm rope 2 mm into the glass; `soft`) and drag it `mm` towards CENTRE, then rise. Tried at the
        spots along the rope farthest from the frame first, the first whose way down and drag the filter allows.

        `toward`: a point (x, y) to drag towards instead of CENTRE (the arrange: the rope's place).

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
            to = CENTRE if toward is None else toward
            d = np.subtract(to, c) / max(np.linalg.norm(np.subtract(to, c)), 1e-9)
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


    def rope_carry(self, delta_xy, near=None, turn_deg: float = 0.0, about=None, dry: bool = False) -> bool:
        """Grasp the rope (the spot nearest `near` first), raise it, turn the gripper by turn_deg (counter-clockwise),
        carry it by delta_xy, put it down and let go (Kei, 2026-12-10: lifted, it passes over what lies under it;
        recorded on robot20, other objects moved over 5 mm in 5% of 238 lifted carries against 48% of 235 drags; of 21
        with the gripper turned over 20 deg, the rope turned the same way by about as much in most, 3 not at all).
        Only where the rope, moved as one piece (it is stiff), lands ROPE_LAND_MM clear of every other object (or no
        nearer than now: a rope against an object, the tangled scene of 2026-12-10, had no carry at all) and at
        most ROPE_ON_FRAME_MM onto the frame (`_rope_off_frame`), and the filter lets the tips down there. `about`: the
        rope is to end turned about this point and moved by delta_xy, from whichever spot it is grasped at (the spot's
        own delta adds the turn's swing: arrange_search's carries to a clear spot)."""
        if self._on_glass("rope") is None:
            return False
        v = np.asarray(delta_xy, float)
        (ax, bx), (ay, by) = self.u._x_range, self.u._y_range
        rope_now = np.asarray(self.env.states["rope"].footprint_xy, float)
        others = [(o, min(ROPE_LAND_MM, _gap_mm(rope_now, o))) for o in (np.asarray(o.footprint_xy, float) for n, o in self.env.states.items()
                  if n != "rope" and o.status == "on_glass" and getattr(o, "footprint_xy", None) is not None)]

        r1 = lambda rot: cf.rot_for(float(cf.turned(rot)) + np.radians(turn_deg)) if turn_deg else rot
        dturn = lambda rot: (float(cf.turned(r1(rot))) - float(cf.turned(rot))) / np.pi  # the turn done, 1 = 180 deg

        def dv(p, rot):  # the spot's own delta
            if about is None:
                return v
            a = dturn(rot) * np.pi
            q = np.asarray(p, float) - np.asarray(about, float)
            return v + np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ q - q

        def fits(p, rot):
            top = [*self._cmd(p + dv(p, rot), r1(rot)).values(), 1.0, r1(rot), self.closed]
            moved = self._rope_moved(p, ROPE_CARRY_SHARE * dv(p, rot), dturn(rot))
            return ax <= top[0] <= bx and ay <= top[1] <= by and self._rope_off_frame(p, ROPE_CARRY_SHARE * dv(p, rot), dturn(rot)) \
                and all(_gap_mm(moved, o) >= least for o, least in others) \
                and cf.check(top, [*top[:2], 0.0, r1(rot), self.closed], self.env.states, ["rope"]).allowed
        spot = self._rope_spot(0, near=near, accept=fits)
        if dry:  # only whether a spot fits (`_unblock` asks before choosing)
            return not isinstance(spot, list)
        if isinstance(spot, list):
            print(f"rope carry: no grasp spot from which the rope lands clear ({len(spot)} spots), not tried", flush=True)
            return False
        p, rot, k, grip = spot
        turn = [("turn", dict(rot=r1(rot)))] if turn_deg else []
        return self._rope_grasp("rope carry", p, rot, k, grip) \
            and self._run("rope carry", [("raise", dict(z=1.0)), *turn, ("over the spot", self._cmd(p + dv(p, rot), r1(rot))), ("put down", dict(z=0.0))]) \
            and self._let_go("rope carry") and self.goto("rope carry: up", z=1.0)

CLAMP_VERBS = ("sliding", "carrying", "turning")  # arrange moves that start with a clamp or grasp of the object they name


_MOVE_NUMBERS = re.compile(r"(.*) (\d+) mm at (-?\d+) deg (\(\w+\))")


def _same_move(a: str, b: str) -> bool:
    """The same arrange move for the "done 3 times" rule: the same label, or the same push or slide of the same object
    within 2 mm and 5 deg (2026-12-16 eval, roomy white_into_slot: eleven pushes of the blue cube, 5 to 6 mm at -111 to
    -114 deg, none of which moved it; each label was new)."""
    ma, mb = _MOVE_NUMBERS.fullmatch(a), _MOVE_NUMBERS.fullmatch(b)
    return a == b or bool(ma and mb and ma[1] == mb[1] and ma[4] == mb[4] and abs(int(ma[2]) - int(mb[2])) <= 2
                          and abs((int(ma[3]) - int(mb[3]) + 180) % 360 - 180) <= 5)


def arrange_tried(done, label: str) -> bool:
    """Not planned again in this arrange: a move that failed, one done 3 times (`_same_move`), or one that starts with the same
    clamp of the same object as a move that failed since the last move that worked (2026-12-10, arrange_robot_1 on the
    robot: three pan slides, each a new label, each blocked at the same grasp, "lowering onto slot"; the scene had not
    changed, the mock had predicted all three to work). `done`: [(label, worked)]."""
    if (label, False) in done or sum(_same_move(l, label) for l, _ in done) >= 3:
        return True
    head = label.removeprefix("arrange: ").split()[:2]
    if len(head) < 2 or head[0] not in CLAMP_VERBS or head[1] not in ("pan", "slot", "cube_blue", "cube_white"):  # the
        # rope: each carry or turn has its own grasp spots
        return False
    since = done[max((k + 1 for k, (_, ok) in enumerate(done) if ok), default=0):]
    return any(not ok and l.removeprefix("arrange: ").split()[:2] == head for l, ok in since)


assert arrange_tried([("arrange: sliding pan 33 mm", False)], "arrange: sliding pan 25 mm at 135 deg")
assert not arrange_tried([("arrange: sliding pan 33 mm", False), ("arrange: pushing slot 9 mm", True)], "arrange: sliding pan 25 mm")
assert not arrange_tried([("arrange: pushing slot 9 mm", False)], "arrange: pushing slot 12 mm")
assert arrange_tried([(f"arrange: pushing cube_blue {mm} mm at {deg} deg (place)", True) for mm, deg in ((6, -112), (6, -111), (5, -113))],
                     "arrange: pushing cube_blue 6 mm at -114 deg (place)")
assert not arrange_tried([("arrange: pushing cube_blue 60 mm at 90 deg (place)", True)] * 2 + [("arrange: pushing cube_blue 30 mm at 90 deg (place)", True)],
                         "arrange: pushing cube_blue 60 mm at 90 deg (place)")


def step_wait(u, delta) -> float:
    """Seconds to wait after sending `delta` before the picture: the arm's travel, plus 0.5 s for a gripper change.
    Play's timing; a planner stepping the env itself must use it too, or its pictures show the arm mid-move."""
    return (0.5 + 4 * float(np.hypot(*delta[:2])) + 2 * abs(float(delta[2])) + abs(float(delta[3]))
            + (0.5 if abs(delta[4]) > 1e-4 else 0)) * wait_scale(u)


def wait_scale(u) -> float:
    """0 on the mock robot (tests), 1 on the real one."""
    return 0.0 if type(u.robot).__name__ == "GripperRobotMock" else 1.0
