"""Play primitives on the mock robot with a made-up scene (cell 20): the sequences run, and a blocked move gives up."""
import collections
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm.envs.cloudgripper_env import CloudGripperEnv
from cloudgripper_wm.envs.constants import PLAY_MAX_DELTA
from cloudgripper_wm.envs.filtered_wrapper import FilteredCloudGripperWrapper
from cloudgripper_wm.envs.robot_pool import RobotPool
from cloudgripper_wm.primitives import (CUBE_MM, NOTCH_PUSH_TRIES, OFF_CUBE_TIP_MM, OVER_ROPE_TIP_MM, PAN_DROP_MM, PAN_PUSH_TIP_MM, PARK, PLAY_CARRY, PLAY_WEIGHTS,
                                       PUSH_CLEAR_MM, PUSH_TIP_MM,
                                       WIDE_OPEN, CENTRE, Primitives, _gap_mm, _pan_handle, _rope_path, _twisted, z_for_tip)


def _obj(x, y, w_mm, h_mm, l_mm=None):
    a, b = w_mm / 2 * cf.MM, (l_mm or w_mm) / 2 * cf.MM
    return SimpleNamespace(status="on_glass", on=None, xy=(x, y), height_mm=h_mm, inferred_xy=None,
                           footprint_xy=np.array([[x - a, y - b], [x + a, y - b], [x + a, y + b], [x - a, y + b]]))


@pytest.fixture
def prim():
    keep = {k: getattr(cf, k) for k in list(cf.CELL20) + ["_FRAME"]}
    scene = {}
    tracker = SimpleNamespace(start=lambda b, t: scene, step=lambda b, t: scene, refresh=lambda b, t: scene)
    RobotPool.configure(["robot20"])
    env = FilteredCloudGripperWrapper(CloudGripperEnv(use_mock=True, dwell_time=0, reset_dwell_time=0, max_delta=PLAY_MAX_DELTA), tracker=tracker)
    env.reset()
    log, sent, step = [], [], env.step
    env.step = lambda a: (sent.append(np.array(a)), step(a))[1]  # every action that reaches the env
    p = Primitives(env, on_step=lambda label, blocked: log.append((label, blocked)))
    p.scene, p.log, p.sent = scene, log, sent
    yield p
    assert sent and (np.abs(sent) <= np.array(PLAY_MAX_DELTA) + 1e-6).all()  # only delta actions within the step limits
    env.close()
    for k, val in keep.items():
        setattr(cf, k, val)


def _follow(prim, push_off: bool = True):
    """The mock scene moves with the primitives as the reset predicts (scripts/debug/reset_replay.py's `follow`)."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("reset_replay", Path(__file__).parents[1] / "scripts/debug/reset_replay.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    rr.follow(prim, prim.scene, push_off)
    return rr


def test_heights():
    assert abs(cf.tip_mm(z_for_tip(8.6)) - 8.6) < 1e-6 and z_for_tip(0.6) == 0.0


def test_push_and_give_up(prim):
    prim.scene.update(pan=_obj(0.3, 0.5, 20, 7))
    assert prim.push("pan", (1, 0), 30)
    u = prim.env.unwrapped
    assert u._target_pos[2] == 1.0 and any("push pan: push" in l and not b for l, b in prim.log)
    # the tips ended 30 mm past where they met the pan's back edge
    tips_x = u._target_pos[0] + cf.TOOL_OFFSET[0] + (np.array([[0, -1], [1, 0]]) @ cf.TOOL_OFFSET_TURNING)[0]
    assert abs(tips_x - (0.3 - 10 * cf.MM - cf.FINGER_MM[1] / 2 * cf.MM + 30 * cf.MM)) < 1e-3
    # something where the gripper has to come down behind the pan: not tried, nothing moves (play_1)
    prim.scene.update(slot=_obj(0.3 - 25 * cf.MM, 0.5, 20, 16))
    n = len(prim.log)
    assert not prim.push("pan", (1, 0), 30) and len(prim.log) == n
    # a cube beside where the tips come down: allowed by the filter (more than LOWER_MM away), but within PUSH_CLEAR_MM
    # (play_1: the tips came down on the white cube's corner); a little farther it fits
    plan = prim._push_plan("pan", (1, 0), 30)
    down = [*prim._cmd(plan[1], plan[0]).values(), z_for_tip(plan[3]), plan[0], prim.closed]
    for side_mm, fits in ((15.0, False), (19.0, True)):
        prim.scene.clear(); prim.scene.update(pan=_obj(0.3, 0.5, 20, 7), cube_blue=_obj(plan[1][0], 0.5 + side_mm * cf.MM, 10, 10))
        gap = min(_gap_mm(f, prim.scene["cube_blue"].footprint_xy) for f in cf.finger_polys(down))
        assert (cf.LOWER_MM < gap < PUSH_CLEAR_MM) != fits and prim._push_fits("pan", plan) == fits, gap
    # the slot shows up once the push is under way: the filter stops the lowering, it is given up and the arm raised
    del prim.scene["cube_blue"]
    prim.env._tracker.step = lambda b, t: (prim.scene.update(slot=_obj(0.3 - 25 * cf.MM, 0.5, 20, 16)), prim.scene)[1]
    prim.log.clear()
    assert not prim.push("pan", (1, 0), 30)
    assert prim.log[-2] == ("push pan: down", True) and "given up" in prim.log[-1][0] and u._target_pos[2] == 1.0


def test_push_over_the_rope(prim):
    """The rope right behind the slot (play_1; Kei: pushing the slot should be possible): the tips come down over the
    rope and meet the slot's solid end. Across the slot, where its notch is open at that height (a cube in it), they
    come down low behind the rope and push it into the slot."""
    prim.scene.update(slot=_obj(0.45, 0.45, 25.5, 16, 15), rope=_rope((0.45 - 25 * cf.MM, 0.3), np.pi / 2, length_mm=60))
    plan = prim._push_plan("slot", (1, 0), 15)
    assert plan[3] == OVER_ROPE_TIP_MM and prim._push_fits("slot", plan)
    assert prim.push("slot", (1, 0), 15) and ("push slot: push", False) in prim.log
    # behind a long side: through the rope (Kei, 2026-11-27): the tips come down low behind its far edge and push it
    # into the slot
    prim.scene["rope"] = _rope((0.3, 0.45 - 21 * cf.MM), 0.0, length_mm=60)
    plan = prim._push_plan("slot", (0, 1), 15)
    assert plan[3] == PUSH_TIP_MM and prim._push_fits("slot", plan)
    down = [*prim._cmd(plan[1], plan[0]).values(), z_for_tip(plan[3]), plan[0], prim.closed]
    assert max(f[:, 1].max() for f in cf.finger_polys(down)) < 0.45 - (25 + PUSH_CLEAR_MM) * cf.MM  # behind the rope
    # a cube (10 mm) with the rope behind it: never pushed over the rope, the tips pass over it (2026-12-22, twice)
    prim.scene.clear(); prim.scene.update(cube_blue=_obj(0.45, 0.45, 10, 10), rope=_rope((0.45 - 18 * cf.MM, 0.3), np.pi / 2, length_mm=60))
    n = len(prim.log)
    assert prim._push_plan("cube_blue", (1, 0), 15) is None and not prim.push("cube_blue", (1, 0), 15) and len(prim.log) == n


def test_play_varies_steps_and_merges_top_moves(prim):
    """Play (rng set; Kei, 2026-11-27): step sizes vary from move to move and step to step, within the env's limits
    (the fixture checks every action sent), each move still ends on its target; at the top height moves on different
    axes are sometimes one, never one that changes the height."""
    prim.rng, u = np.random.default_rng(0), prim.env.unwrapped
    counts = []
    for _ in range(6):
        n = len(prim.log)
        assert prim.goto("test: across", x=0.3, rot=0.2) and prim.goto("test: back", x=0.7, rot=0.6)
        counts.append(len(prim.log) - n)
        assert np.allclose(u._target_pos[[0, 3]], (0.7, 0.6), atol=1e-6)
    assert len(set(counts)) > 2, counts
    prim.scene.update(pan=_obj(0.3, 0.5, 20, 7))
    labels = []
    for _ in range(6):
        prim.log.clear()
        assert prim.push("pan", (1, 0), 30) and abs(u._target_pos[2] - 1.0) < 1e-6
        labels += [l for l, _ in prim.log]
    assert any(" + " in l for l in labels) and any(l == "push pan: close" for l in labels)
    # the gripper is binary (Kei): an open or close is one step, also inside a merged move
    prim.sent.clear()
    assert prim.goto("test: open", grip=prim.open) and prim.goto("test: close while moving", x=0.3, grip=prim.closed)
    grips = [a[4] for a in prim.sent if abs(a[4]) > 1e-6]
    assert len(grips) == 2 and all(abs(abs(g) - (prim.open - prim.closed)) < 1e-6 for g in grips), grips
    assert not any(" + " in l and ("up" in l or "down" in l) for l in labels), [l for l in labels if " + " in l]


def test_objects_against_the_frame(prim):
    x0, _, x1, _ = cf.GLASS
    # high-x frame: the slot is pushed back from over the frame; the pan is too low to be caught from there
    prim.scene.update(slot=_obj(x1 - 8 * cf.MM, 0.5, 15, 16, 25.5))
    assert prim.push("slot", (-1, 0), 30)
    prim.scene.clear(); prim.scene.update(pan=_obj(x1 - 11 * cf.MM, 0.5, 20, 7))
    assert not prim.push("pan", (-1, 0), 30)
    # low-x frame: the arm cannot get behind (its range ends at the glass edge), the push is given up
    prim.scene.clear(); prim.scene.update(slot=_obj(x0 + 8 * cf.MM, 0.5, 15, 16, 25.5))
    assert not prim.push("slot", (1, 0), 30)
    # 17 mm of glass behind the pan (robot20, 2026-11-26): a shorter run-up fits, the push is done
    prim.scene.clear(); prim.scene.update(pan=_obj(x0 + 27 * cf.MM, 0.5, 20, 7))
    assert prim.push("pan", (1, 0), 30)
    # a cube against either frame is clamped (tips along the frame, a little towards the glass) and slid in: the
    # smallest move that clears the frame (a carry or a longer push would too)
    _follow(prim)
    for x in (x0 + 5 * cf.MM, x1 - 5 * cf.MM):
        prim.scene.clear(); prim.scene.update(cube_blue=_obj(x, 0.5, 10, 10))
        prim.log.clear()
        assert "cube_blue" not in [p.split(":")[0] for p in prim.reset_objects()], prim.log[-3:]  # only the absent ones
        assert ("slide cube_blue: slide", False) in prim.log and not any(l.startswith(("push", "place")) for l, _ in prim.log)
        assert abs(prim.env.unwrapped._target_pos[3] - 0.5) < 1e-6  # tips along y, the frame's direction there


def test_grasp_place_slot_reset_rope(prim):
    prim.scene.update(cube_blue=_obj(0.3, 0.3, 10, 10), slot=_obj(0.6, 0.6, 15, 16, 25.5))
    assert prim.pick_place("cube_blue", (0.5, 0.3)) and prim.env.held == []
    # no room to open at the glass this way (the rope lies against the frame where a tip would open): the cube is
    # turned 90 deg on the carry and let go at the bottom (demos_1 episode 14, 2026-12-11)
    y0 = cf.GLASS[1]
    rope = _obj(0.3, y0 + 6 * cf.MM, 60, 8, 8)
    prim.scene.update(rope=rope)
    assert prim.grasp("cube_blue") and prim.goto("turn", rot=0.5) and prim.place((0.3, y0 + 24 * cf.MM)) and prim.env.held == []
    labels = [l for l, _ in prim.log]
    assert "place: no room to open, up a step" not in labels and abs(prim.env.unwrapped._target_pos[3] - 0.5) > 0.4
    del prim.scene["rope"]
    # something beside the cube where one tip would come down: the tips take the cube's other side direction ...
    prim.scene.update(pan=_obj(0.3 + 14 * cf.MM, 0.3, 8, 7))
    assert prim.grasp("cube_blue") and abs(prim.env.unwrapped._target_pos[3] - 0.5) < 1e-6
    prim.place((0.3, 0.3))
    # ... and with no room either way the grasp is not tried at all
    prim.scene.update(cube_white=_obj(0.3, 0.3 + 14 * cf.MM, 8, 10))
    n = len(prim.log)
    assert not prim.grasp("cube_blue", make_room=False) and len(prim.log) == n
    # by default room is made first: one push the filter allows, then the grasp is tried once more (the mock
    # scene does not move, so that second try finds no room either)
    assert not prim.grasp("cube_blue")
    pushes = [l for l, b in prim.log[n:] if l.endswith(": push") and not b]
    assert pushes and len(set(pushes)) == 1 and not any("grasp" in l for l, _ in prim.log[n:])
    del prim.scene["pan"], prim.scene["cube_white"]
    assert prim.cube_into_slot("cube_blue") and prim.env.held == []
    let_go = [l for l, _ in prim.log].index("cube_blue into slot: let go")
    assert "down" in prim.log[let_go - 1][0] and not prim.log[let_go - 1][1]
    prim.scene.clear()
    prim.scene.update(cube_white=_obj(0.75, 0.75, 10, 10), pan=_obj(0.45, 0.5, 20, 7))  # only the cube is far from the centre
    prim.log.clear()
    prim.reset_objects()  # in a corner: no clamp fits, it is pushed out diagonally; the pan in the middle stays
    assert not any("grasp cube_white" in l for l, _ in prim.log) and ("push cube_white: up", False) in prim.log
    assert not any(l.startswith(("push pan", "slide pan", "grasp pan")) for l, _ in prim.log)
    rope = _obj(0.5, 0.2, 60, 8, 8); rope.footprint_xy = np.array([[x, 0.2 + s * 4 * cf.MM] for s in (-1, 1) for x in np.linspace(0.3, 0.7, 30)[::s]])
    prim.scene.clear(); prim.scene.update(rope=rope)
    assert prim.rope_drag(0, (0.0, 0.1)) and prim.env.held == []


def _pan(x, y, ang=0.0):
    """Pan.stl's outline: a 20 mm disc with an 8 mm wide handle reaching 21 mm out along `ang`; xy = centre of area."""
    t = np.linspace(0.45, 2 * np.pi - 0.45, 30)
    p = np.vstack([10 * np.c_[np.cos(t), np.sin(t)], [[21, -4], [21, 4]]])
    area = SimpleNamespace(c=np.array([3.4, 0.0]))  # centre of area, 3.4 mm towards the handle
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return SimpleNamespace(status="on_glass", on=None, xy=(x, y), height_mm=7, inferred_xy=None,
                           footprint_xy=np.array([x, y]) + (p - area.c) @ R.T * cf.MM)


def test_pan_is_carried_by_its_handle(prim):
    x0 = cf.GLASS[0]
    # round part against the low-x frame, handle towards the glass: no push can get behind it, the handle is grasped
    prim.scene.update(pan=_pan(x0 + 14 * cf.MM, 0.5))
    assert not prim.push("pan", (1, 0), 30)
    assert prim.grasp("pan") and prim.env.held == ["pan"]
    u = prim.env.unwrapped
    assert abs(u._target_pos[3] - 0.5) < 1e-6  # tips either side of a handle that points along x
    tips_x = u._target_pos[0] + cf.TOOL_OFFSET[0] + (np.array([[0, -1], [1, 0]]) @ cf.TOOL_OFFSET_TURNING)[0]
    assert abs(tips_x - (x0 + (14 - 3.4 + 15.5) * cf.MM)) < 1.5e-3  # 15.5 mm out from the round part's centre
    assert prim.place((0.45, 0.5)) and prim.env.held == []
    # handle towards the high-x frame and ending at it: held nearer the round part, where the tips clear the frame
    x1 = cf.GLASS[2]
    prim.scene.update(pan=_pan(x1 - (21 - 3.4) * cf.MM, 0.5))
    assert prim.grasp("pan") and prim.env.held == ["pan"]
    tips_x = u._target_pos[0] + cf.TOOL_OFFSET[0] + (np.array([[0, -1], [1, 0]]) @ cf.TOOL_OFFSET_TURNING)[0]
    assert tips_x < x1 - 7 * cf.MM and prim.place((0.45, 0.5))
    # the reset slides a pan at the frame in, clamped by its handle (never carried: it tilts)
    prim.scene.clear(); prim.scene.update(pan=_pan(x0 + 14 * cf.MM, 0.5))
    prim.log.clear()
    prim.reset_objects()
    assert ("slide pan: slide", False) in prim.log and not any(l.startswith("place") for l, _ in prim.log)


def test_pan_by_its_round_part(prim, monkeypatch):
    """Handle over the high-x frame (prim_26): no handle spot fits. A lifting grasp gives up without moving (the round
    part does not lift, prim_27). With PAN_ROUND_CLAMP a clamp takes the round part with the gripper opened to
    WIDE_OPEN, and the cell's range is back to the usual open afterwards; without it (the default since the 2026-12-16
    eval: a tip came down on the pan) the clamp gives up without moving too."""
    import cloudgripper_wm.primitives as P
    x1, u = cf.GLASS[2], prim.env.unwrapped
    prim.scene.update(pan=_pan(x1 - (15 - 3.4) * cf.MM, 0.5))  # round part's centre 15 mm from the frame
    prim.goto("test: start", x=0.4)
    before = u._target_pos.copy()
    assert not prim.grasp("pan", make_room=False) and np.allclose(u._target_pos, before)
    assert not P.PAN_ROUND_CLAMP and all(g != WIDE_OPEN for _, _, g in prim._grasp_spots("pan", prim.env.states["pan"], lift=False))
    assert not prim.grasp("pan", lift=False, make_room=False) and np.allclose(u._target_pos, before)
    monkeypatch.setattr(P, "PAN_ROUND_CLAMP", True)
    grips, step = [], prim.env.step
    prim.env.step = lambda a: (grips.append(float(u._target_pos[4] + a[4])), step(a))[1]
    assert prim.grasp("pan", lift=False) and prim.env.held == ["pan"] and u._target_pos[2] == 0.0
    tips = np.concatenate(cf.finger_polys(u._target_pos)).mean(0)
    assert abs(max(grips) - WIDE_OPEN) < 1e-6 and np.linalg.norm(tips - (x1 - 15 * cf.MM, 0.5)) < 1.5e-3
    assert tuple(u._gripper_range) == (prim.closed, prim.open) and prim.open < WIDE_OPEN


def _rope(p0, ang, length_mm=100, w_mm=8):
    """A straight rope from p0 along ang: its outline as the tracker gives it (few points on the straight sides)."""
    d, n = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
    p0, h = np.asarray(p0, float), w_mm / 2 * cf.MM
    p1 = p0 + d * length_mm * cf.MM
    fp = np.array([p0 - n * h, p1 - n * h, p1 + d * h, p1 + n * h, p0 + n * h, p0 - d * h])
    return SimpleNamespace(status="on_glass", on=None, xy=tuple((p0 + p1) / 2), height_mm=8, inferred_xy=None, footprint_xy=fp)


def test_rope_drag_near_the_frame(prim):
    y0 = cf.GLASS[1]
    # the end 4 mm from the low-y frame, the rope going off at 45 deg: near the end a tip would come down on the
    # frame (robot20, 2026-11-26), farther in the tips fit
    prim.scene.update(rope=_rope((0.3, y0 + 8 * cf.MM), np.pi / 4))
    end = int(np.argmin([_rope_path(prim.scene["rope"].footprint_xy, e)[0][1][1] for e in (0, 1)]))
    assert prim.rope_drag(end, (0.0, 0.05)) and prim.env.held == []
    # along the frame all the way: no spot fits, nothing moves
    prim.scene.update(rope=_rope((0.3, y0 + 9 * cf.MM), 0.0)); n = len(prim.log)
    assert not prim.rope_drag(0, (0.0, 0.05)) and len(prim.log) == n
    # the slot on the glass side of a short rope, the frame on the other (play_1): no spot fits; towards the centre
    # the push would come down on the rope, along the rope it fits and frees it (Kei, 2026-11-27)
    rope, slot = _rope((0.3, y0 + 22 * cf.MM), 0.0, length_mm=50), _obj(0.3 + 25 * cf.MM, y0 + 41.5 * cf.MM, 25.5, 16, 15)
    prim.scene.update(rope=rope, slot=slot)
    assert isinstance(prim._rope_spot(0), list)
    n, d = prim._rope_room(prim._rope_spot(0), 0)
    assert n == "slot" and abs(d[0]) > 0.5, d  # along the rope, not towards the centre (+y)
    pushed = lambda b, t: (any(l == "push slot: push" for l, _ in prim.log) and prim.scene.update(slot=_obj(0.6, 0.6, 25.5, 16, 15)), prim.scene)[1]
    prim.env._tracker.step = pushed
    prim.log.clear()
    assert prim.rope_drag(0, (0.0, 0.03))
    labels = [l for l, _ in prim.log]
    assert labels.index("push slot: push") < next(i for i, l in enumerate(labels) if "over the rope" in l)


def test_rope_held_after_closing_across_it(prim):
    """play_1 episode 7: the filter's clamp test missed the rope (its mask breaks up under the fingers); the drag said
    "nothing between the tips" and the closed gripper rose with the rope in it. Closed across the rope at the glass it
    is held: the drag runs and lets go."""
    prim.scene.update(rope=_rope((0.3, 0.45), 0.0, length_mm=60))
    import cloudgripper_wm.collision_filter as filt
    clamped = filt._clamped
    filt._clamped = lambda *a: []  # the clamp test misses
    try:
        assert prim.rope_drag(0, (0.0, 0.03)) and prim.env.held == []
    finally:
        filt._clamped = clamped
    labels = [l for l, _ in prim.log]
    assert "rope drag: drag" in labels and labels.index("rope drag: drag") < labels.index("rope drag: let go")


def test_rope_dragged_away_from_a_point(prim):
    """Clearing room (Kei, 2026-11-27: clear the space near the pan): the rope is taken at the spot nearest the point and
    dragged away from it."""
    prim.scene.update(rope=_rope((0.3, 0.45), 0.0, length_mm=80))
    point = (0.3 + 60 * cf.MM, 0.45 - 20 * cf.MM)  # below the rope, near its far end
    spot = prim._rope_spot(0, near=point)
    assert abs(spot[0][0] - point[0]) < 5 * cf.MM, spot  # the spot nearest the point (spots every 8 mm)
    assert prim.rope_drag(0, (20 * cf.MM, 0.0), away_from=point)
    i = max(i for i, (l, _) in enumerate(prim.log) if l == "rope drag: close")
    ys = [a[1] for a in prim.sent[-len(prim.log) + i + 1:]]
    assert sum(ys) > 0  # dragged up, away from the point below


def test_rope_twist(prim):
    """Kei, 2026-11-27: clamp the rope and turn the gripper (the other way when the turn would leave the range); the
    first grasp spot is ROPE_END_MM in from the end (thinner at the tip). 2026-12-02: the twist is held while a drag
    follows (twisted alone, the rope springs back)."""
    prim.scene.update(rope=_rope((0.3, 0.45), 0.0, length_mm=60))
    prim.log.clear()
    assert prim.rope_drag(0, (0.0, 0.03), twist=0.3) and prim.env.held == []
    labels = [l for l, _ in prim.log]
    assert labels.index("rope drag: twist") < labels.index("rope drag: drag") and any("20 mm from the end" in l for l in labels), labels
    assert [p for p in prim.sent if p[3] != 0]  # the twist's steps turn while the tips are down
    kinds = [prim.random_primitive(np.random.default_rng(s)) for s in range(30)]
    drags = [a for k, a in (c for c in kinds if c) if k == "rope_drag"]
    assert drags and all(np.any(a[1]) for a in drags)  # every play drag drags
    prim.scene.clear(); prim.scene.update(rope=_rope((0.3, 0.45), 0.0, length_mm=60))  # alone: every pick a rope drag
    twists = [prim.random_primitive(np.random.default_rng(s))[1][2] > 0 for s in range(40)]
    assert 0.3 < np.mean(twists) < 0.7, np.mean(twists)  # half twist first (play_2: drawn with the frame check, 1 in 5)


def test_slot_is_carried_across_its_width(prim):
    x0 = cf.GLASS[0]
    # an end against the low-x frame: nothing reaches behind it, but the tips fit either side of its 15 mm width
    prim.scene.update(slot=_obj(x0 + 14 * cf.MM, 0.5, 25.5, 16, 15))
    assert not prim.push("slot", (1, 0), 30)
    prim.log.clear()
    _follow(prim)
    prim.reset_objects()  # no push gets behind it here: clamped across its width and slid
    assert ("slide slot: slide", False) in prim.log
    u = prim.env.unwrapped
    assert abs(u._target_pos[3] - 0.5) < 1e-6 and prim.env.held == []  # tips were separated along y, its width


def test_hanging_slot_is_kept_for_a_person(prim):
    """Eval p3 bank_a g1 (2026-12-19): the slot rose 28 px, moved with the arm (the cube rule took it as held), was
    carried hanging and tipped. A slot that does not rise is held at the top for a person, not carried, not dropped."""
    u = prim.env.unwrapped
    slot = _obj(0.5, 0.5, 25.5, 16, 15)
    prim.scene.update(slot=slot)
    a = np.zeros((720, 1280), bool)
    a[400:440, 600:660] = True
    slot.mask_top = a  # the top view never sees it rise
    last = [np.array(u._target_pos[:2], float)]

    def carried(b, t):  # from below it moves with the arm
        d, last[0] = np.array(u._target_pos[:2], float) - last[0], np.array(u._target_pos[:2], float)
        if prim.env.held:
            slot.footprint_xy, slot.xy = slot.footprint_xy + d, np.asarray(slot.xy, float) + d
        return prim.scene
    prim.env._tracker.step = carried
    assert not prim.grasp("slot") and prim.env.held == ["slot"] and "hanging" in prim.surprise
    assert u._target_pos[2] == 1.0 and not any("opening" in l or "let go" in l for l, _ in prim.log)
    assert prim.arrange({"slot": dict(status="on_glass", xy=(0.4, 0.5))})[0].startswith("stopped: grasp slot")


def test_slot_pushed_where_the_notch_push_fits(prim):
    """No notch push where the slot is (prim_44: pan and rope at both notch ends): the slot, cube and all, is pushed
    to where one fits, the directions towards the glass centre first (Kei, 2026-12-02)."""
    cube = SimpleNamespace(status="stacked", on="slot", height_mm=10, footprint_xy=None, inferred_xy=(0.4, 0.5), in_notch=True)
    prim.scene.update(slot=_obj(0.4, 0.5, 15, 16, 25.5), cube_blue=cube)
    real, pushed = prim._notch_push, []
    prim._notch_push = lambda c, ways=None: real(c, ways) if prim.env.states["slot"].xy[0] > 0.41 else "no room (test)"
    push = prim.push
    prim.push = lambda n, d, mm, **kw: (pushed.append((n, np.asarray(d), mm)), push(n, d, mm, **kw))[1]
    assert prim._slot_room("cube_blue") and pushed[0][0] == "slot" and pushed[0][1][0] > 0
    assert np.dot(pushed[0][1], np.subtract(CENTRE, (0.4, 0.5))) > 0  # towards the glass centre
    assert prim.scene["slot"].xy[0] == 0.4  # the prediction did not move the scene
    prim._notch_push = lambda c, ways=None: "no room (test)"
    pushed.clear()
    assert not prim._slot_room("cube_blue") and not pushed


@pytest.mark.parametrize("way", ["push", "drop", "swing", "grasp"])
def test_cube_out_of_slot(prim, way):
    slot = _obj(0.4, 0.5, 15, 16, 25.5)  # long along y: the notch runs along x
    cube = SimpleNamespace(status="stacked", on="slot", height_mm=10, footprint_xy=None, inferred_xy=(0.4, 0.5), in_notch=True)
    prim.scene.update(slot=slot, cube_blue=cube)
    # the mock scene does not move: as long as the tracker still reports it in the slot, it is not done (a push is
    # tried NOTCH_PUSH_TRIES times)
    plans, plan = [], prim._notch_push
    prim._notch_push = lambda c, ways=None: (plans.append(c), plan(c, ways))[1]
    # prim_49: lifted out, the slot was taken as held, and place's drop check used an earlier grasp's lift
    checks, still = [], prim._still_held
    prim._still_held = lambda label: (checks.append((list(prim.env.held), prim._lifted)), still(label))[1]
    prim._lifted = ("from an earlier grasp", None)
    assert not prim.cube_out_of_slot("cube_blue", way) and prim.log[-1][0] == "cube_blue out of slot: to the park to look"
    # still in after the pushes: lifted out; still in after a lift-out: pushed (demos_1 episodes 21-23, 2026-12-11)
    assert len(plans) == (NOTCH_PUSH_TRIES if way in ("push", "grasp") else 0)
    assert any("(grasp)" in l for l, _ in prim.log) == (way in ("push", "grasp"))
    if way in ("push", "grasp"):
        assert checks and checks[0][0] == ["cube_blue"] and checks[0][1][0] != "from an earlier grasp"
    prim._notch_push = plan
    assert not any(b for _, b in prim.log), [l for l, b in prim.log if b]  # nothing blocked
    # looking again from home finds it on the glass: done
    prim.env._tracker.refresh = lambda b, t: (prim.scene.update(cube_blue=_obj(0.45, 0.5, 10, 10)), prim.scene)[1]
    prim.scene["cube_blue"] = cube
    assert prim.cube_out_of_slot("cube_blue", way) and prim.env.held == []
    prim.scene["cube_blue"] = cube
    # beside the slot rather than in its notch: the slot grows by a cube, nothing is tried
    cube.in_notch = False; n = len(prim.log)
    assert not prim.cube_out_of_slot("cube_blue", way) and len(prim.log) == n


def test_failed_lift_out_pushes(prim):
    """demos_1 episodes 21-23 (robot, 2026-12-11): the lift-out came up without the cube, place found it 200 px off
    (dropped) and gave up; the arrange then had no move for a cube in the notch. A failed lift-out is looked at, and a
    cube still in the notch is pushed."""
    prim.scene.update(slot=_obj(0.4, 0.5, 15, 16, 25.5), cube_blue=SimpleNamespace(
        status="stacked", on="slot", height_mm=10, footprint_xy=None, inferred_xy=(0.4, 0.5), in_notch=True))
    plans, plan = [], prim._notch_push
    prim._notch_push = lambda c, ways=None: (plans.append(c), plan(c, ways))[1]
    prim.place = lambda *a, **k: False
    assert not prim.cube_out_of_slot("cube_blue", "grasp") and len(plans) == NOTCH_PUSH_TRIES


def test_cube_pushed_out_after_moving_the_slot(prim, monkeypatch):
    import cloudgripper_wm.primitives as P
    x0 = cf.GLASS[0]
    notch = lambda x: dict(slot=_obj(x, 0.5, 15, 16, 25.5),  # long along y: the notch runs along x, towards the frame
                           cube_blue=SimpleNamespace(status="stacked", on="slot", height_mm=10, footprint_xy=None, inferred_xy=(x, 0.5), in_notch=True))
    prim.scene.update(notch(x0 + 20 * cf.MM))
    assert isinstance(prim._notch_push("cube_blue"), str)  # at the push height the tip would come down onto the frame ...
    monkeypatch.setattr(P, "NOTCH_PUSH_ZS", (P.NOTCH_PUSH_Z, 0.33))  # ... a height over it is tried when there is one
    plan = prim._notch_push("cube_blue")
    assert not isinstance(plan, str) and plan[3] == 0.33
    monkeypatch.setattr(P, "NOTCH_PUSH_ZS", (P.NOTCH_PUSH_Z,))
    looks = iter([notch(0.4), dict(cube_blue=_obj(0.45, 0.5, 10, 10))])  # after the carry; after the push
    prim.env._tracker.refresh = lambda b, t: (prim.scene.update(next(looks)), prim.scene)[1]
    n, slot_room = len(prim.log), prim._slot_room
    prim._slot_room = lambda c: False  # no push of the slot fits: by default nothing is done, move_slot=True carries it
    assert not prim.cube_out_of_slot("cube_blue", "push") and len(prim.log) == n
    assert prim.cube_out_of_slot("cube_blue", "push", move_slot=True)
    labels = [l for l, _ in prim.log]
    assert labels.index("grasp slot: close") < labels.index("cube_blue out of slot (push): push")
    # a push of the slot that fits: it is pushed away from the frame, not carried (Kei, 2026-12-02)
    prim._slot_room = slot_room
    prim.scene.update(notch(x0 + 20 * cf.MM))
    prim.log.clear()
    looks = iter([notch(0.4), dict(cube_blue=_obj(0.45, 0.5, 10, 10))])
    assert prim.cube_out_of_slot("cube_blue", "push")
    labels = [l for l, _ in prim.log]
    assert "grasp slot: close" not in labels and labels.index("push slot: push") < labels.index("cube_blue out of slot (push): push")


def test_grasp_checks_the_lift_and_place_checks_for_a_drop(prim):
    """prim_21 (2026-11-26): the slot slipped out on the lift, "holding slot" stayed, and the arm was lowered onto it."""
    u = prim.env.unwrapped
    cube = _obj(0.5, 0.5, 10, 10)
    prim.scene.update(cube_blue=cube)

    def mask(y):
        a = np.zeros((720, 1280), bool)
        a[y:y + 40, 600:640] = True
        return a
    cube.mask_top = mask(400)
    # the top view never sees it rise: not lifted, the gripper opens and nothing is held
    assert not prim.grasp("cube_blue") and prim.env.held == [] and prim.log[-1][0] == "grasp cube_blue: not lifted, opening"
    assert any("no rise seen, a step aside" in l for l, _ in prim.log)  # asked of the base view first: it stayed put
    # 2026-12-16 eval: the top-view track sat on the slot and saw no rise, the lifted cube was let go from the top
    # height and bounced onto the frame. From below it moves with the gripper: held, and the place puts it down
    last = [np.array(u._target_pos[:2], float)]

    def carried(b, t):  # the mock cube moves with the arm while it is held
        d, last[0] = np.array(u._target_pos[:2], float) - last[0], np.array(u._target_pos[:2], float)
        if prim.env.held:
            cube.footprint_xy, cube.xy = cube.footprint_xy + d, np.asarray(cube.xy, float) + d
        return prim.scene
    prim.env._tracker.step = carried
    prim.surprise = None
    prim.log.clear()
    assert prim.grasp("cube_blue") and prim.env.held == ["cube_blue"] and prim._lifted is None and prim.surprise is None
    assert not any("opening" in l for l, _ in prim.log)
    assert prim.place((0.6, 0.5)) and prim.env.held == [] and np.hypot(*(cube.xy - np.array((0.6, 0.5)))) < 3 * cf.MM
    assert "place: let go" in [l for l, _ in prim.log]
    prim.env._tracker.step = lambda b, t: prim.scene
    cube.footprint_xy, cube.xy = cube.footprint_xy + (np.array((0.5, 0.5)) - cube.xy), (0.5, 0.5)
    # it rises with the lift: held
    prim.env._tracker.step = lambda b, t: (setattr(cube, "mask_top", mask(300 if prim.env.held and u._target_pos[2] > 0.9 else 400)), prim.scene)[1]
    assert prim.grasp("cube_blue") and prim.env.held == ["cube_blue"]
    labels = [l for l, _ in prim.log]
    assert labels.index("grasp cube_blue: close") < labels.index("grasp cube_blue: close again")
    # carried 0.1 in x, which should move it 100 px in this made-up top view; it stays where it was: dropped
    prim.env._tracker.top_px = lambda xy: np.array([0.0, xy[0] * 1000])
    n = len(prim.log)
    assert not prim.place((0.6, 0.5)) and prim.env.held == []
    assert not any(l.startswith("place: down") for l, _ in prim.log[n:])



def test_scene_check(prim):
    """Fit: every object on the glass or stacked on one, none at the frame. The arm looks from PARK."""
    prim.scene.update(cube_blue=_obj(0.4, 0.4, 15, 15), cube_white=_obj(0.5, 0.6, 15, 15), slot=_obj(0.6, 0.4, 15, 16, 25.5),
                      pan=_obj(0.35, 0.6, 20, 7), rope=_obj(0.45, 0.3, 60, 8, 8))
    assert prim.goto("away from the park", x=0.5, y=0.5)  # reset leaves the arm at the park
    assert prim.scene_check() == [] and np.allclose(prim.u._target_pos[:3], (*PARK, 1.0))
    prim.scene["cube_blue"] = SimpleNamespace(status="stacked", on="slot", in_notch=True, height_mm=15, inferred_xy=None)
    assert prim.scene_check() == []
    prim.scene["cube_white"] = _obj(0.05, 0.5, 15, 15)  # against the low-x frame
    prim.scene["pan"] = SimpleNamespace(status="unaccounted", on=None, height_mm=7, inferred_xy=None)
    prim.scene["cube_blue"].in_notch = False  # read as on the slot, not in the notch (play_1 episode 13: it was seated)
    assert [p.split(":")[0] for p in prim.scene_check()] == ["cube_white", "pan"]
    prim.scene.update(cube_blue=_obj(0.4, 0.4, 15, 15), cube_white=_obj(0.5, 0.6, 15, 15), pan=_obj(0.35, 0.6, 20, 7))
    prim.scene["rope"] = _obj(0.4, 0.06, 60, 8, 8)  # along the low-y frame, one end well inside
    prim.scene["rope"].footprint_xy[1] = (0.4, 0.3)
    assert prim.scene_check() == []
    prim.scene["rope"] = _obj(0.4, 0.06, 60, 8, 8)  # all of it along the frame
    assert [p.split(":")[0] for p in prim.scene_check()] == ["rope"]


def test_park_blocked_by_a_misread_looks_again(prim):
    """play_4 episodes 97, 129: a cube on the glass read as stacked on the slot (26 mm) blocks the park at the top
    height; looking again from where the arm is finds it, and the park goes through."""
    prim.scene.update(cube_blue=_obj(0.4, 0.4, 15, 15), cube_white=_obj(0.5, 0.6, 15, 15), slot=_obj(0.5, 0.68, 15, 16, 25.5),
                      pan=_obj(0.35, 0.6, 20, 7), rope=_obj(0.45, 0.3, 60, 8, 8))
    found = prim.scene["cube_white"]
    misread = SimpleNamespace(status="stacked", on="slot", in_notch=False, notch_share=0.0, height_mm=10, inferred_xy=None)
    assert prim.goto("away from the park", x=0.5, y=0.4)
    prim.scene["cube_white"] = misread
    looks = []
    prim.env._tracker.refresh = lambda b, t: (looks.append(1), prim.scene.update(cube_white=found), prim.scene)[2]
    assert prim.scene_check() == [] and len(looks) == 2  # the look after the blocked park, then the usual one
    prim.goto("away from the park", x=0.5, y=0.4)
    prim.scene["cube_white"] = misread
    prim.env._tracker.refresh = lambda b, t: prim.scene  # still misread: a stop, as before
    assert prim.scene_check() == ["could not park: the filter blocked the move"]


def test_random_primitive(prim):
    """The object first, by PLAY_OBJECTS among those with a candidate, then its kind by PLAY_WEIGHTS; targets keep clear of the
    frame."""
    rng = np.random.default_rng(0)
    prim.scene.update(cube_blue=_obj(0.4, 0.4, 15, 15), cube_white=_obj(0.5, 0.6, 15, 15), slot=_obj(0.6, 0.4, 15, 16, 25.5),
                      pan=_obj(0.3, 0.6, 20, 7), rope=_obj(0.45, 0.25, 60, 8, 8))
    assert prim.goto("test: a step", x=0.4)  # the fixture wants at least one step sent
    picks = [prim.random_primitive(rng) for _ in range(150)]
    kinds = {k: sum(p[0] == k for p in picks) for k in PLAY_WEIGHTS}
    # for a cube, pick-and-place or into the slot (2) before a push (1)
    objs = collections.Counter("rope" if k.startswith("rope") else a[0] for k, a in picks)
    # by PLAY_OBJECTS (Kei, 2026-12-02): the cubes 4 of 6.5 (62 %), the slot 0.5 (8 %)
    assert set(objs) == {"cube_blue", "cube_white", "slot", "pan", "rope"} and objs["cube_blue"] + objs["cube_white"] > 0.45 * len(picks) \
        and objs["slot"] < 0.15 * len(picks), objs
    cube = collections.Counter(k for k, a in picks if a[0] in ("cube_blue", "cube_white"))
    assert kinds["cube_out_of_slot"] == 0 and cube["cube_into_slot"] + cube["pick_place"] > 2 * cube["push"] and kinds["pick_place"] > 0
    x0, y0, x1, y1 = cf.GLASS
    for k, a in picks:
        if k == "pick_place":
            assert a[0] in PLAY_CARRY and x0 + 0.1 < a[1][0] < x1 - 0.1 and y0 + 0.1 < a[1][1] < y1 - 0.1
        if k == "push":  # only pushes the filter allows, with room where the tips come down (play_1: two were stopped)
            assert prim._push_fits(a[0], prim._push_plan(a[0], a[1], a[2], say=False))
    assert kinds["push"] > 0
    # the rope along the frame where no spot fits the open tips and nothing can be pushed aside: never drawn (play_1)
    prim.scene["rope"] = _rope((0.3, cf.GLASS[1] + 9 * cf.MM), 0.0)
    assert isinstance(prim._rope_spot(0), list) and not any(k == "rope_drag" for k, _ in (prim.random_primitive(rng) for _ in range(20)))
    prim.scene["rope"] = _obj(0.45, 0.25, 60, 8, 8)
    prim.scene["cube_blue"] = SimpleNamespace(status="stacked", on="slot", in_notch=True, height_mm=15, inferred_xy=None)
    picks = [prim.random_primitive(rng) for _ in range(60)]
    outs = collections.Counter(a[1] for k, a in picks if k == "cube_out_of_slot")
    assert outs["grasp"] > outs["push"] > 0 and not any(k == "cube_into_slot" for k, _ in picks)  # lifted out mostly (Kei, 2026-12-03)
    nofit, prim._notch_push_fits = prim._notch_push_fits, lambda n: False  # boxed in for the push: still lifted out
    assert ("cube_out_of_slot", ("cube_blue", "grasp")) in [prim.random_primitive(rng) for _ in range(20)]
    prim._notch_push_fits = nofit
    # held back (PLAY_HOLD, Kei 2026-12-03): no undo for `hold` draws, then it may come again
    prim.hold = 2
    assert [k for k, _ in (prim.random_primitive(rng) for _ in range(2))].count("cube_out_of_slot") == 0 and prim.hold == 0
    assert "cube_out_of_slot" in [k for k, _ in (prim.random_primitive(rng) for _ in range(20))]
    prim.scene["pan"] = _obj(0.08, 0.6, 20, 7)  # by the frame: never pushed further towards it
    assert not any(k == "push" and a[0] == "pan" and a[1][0] < 0 for k, a in (prim.random_primitive(rng) for _ in range(60)))
    # nor by a push of what touches it (play_1 episode 8: a slot push took the pan along to the frame)
    prim.scene["slot"] = _obj(0.08 + 19 * cf.MM, 0.6, 15, 16, 25.5)
    assert not any(k == "push" and a[0] == "slot" and a[1][0] < -0.3 for k, a in (prim.random_primitive(rng) for _ in range(60)))


def test_slide_let_go_blocked_goes_back(prim, monkeypatch):
    """2026-12-12 (demos_3 roomy rearrange ep 30): the let-go after a slide was blocked, the arm went up with the slot
    clamped and dropped it onto its side. Now the object is carried back to where it was clamped and let go there,
    and the arm never rises while it is clamped."""
    monkeypatch.setattr("cloudgripper_wm.primitives.PAN_ROUND_CLAMP", True)  # the round-part clamp, off by default since 2026-12-16
    x1, u = cf.GLASS[2], prim.env.unwrapped
    prim.scene.update(pan=_pan(x1 - (15 - 3.4) * cf.MM, 0.5))
    prim.goto("test: start", x=0.4)
    goto, poses = prim.goto, []
    def blocked_once(label, **kw):  # the first let-go after the slide is refused, as by the filter; then all recorded
        if label == "slide pan: let go" and not poses:
            poses.append(u._target_pos.copy())
            return False
        ok = goto(label, **kw)
        if poses:
            poses.append((label, u._target_pos.copy()))
        return ok
    prim.goto = blocked_once
    assert not prim.slide("pan", (-1, 0), 20)
    labels = [l for l, _ in poses[1:]]
    assert labels == ["slide pan: back", "slide pan: let go there", "slide pan: up"]
    back, there, up = (p for _, p in poses[1:])
    clamp = poses[0][:2] - np.array([-20 * cf.MM, 0])  # where the slide started
    assert np.allclose(back[:2], clamp) and back[2] == there[2] < 0.5 and np.isclose(there[4], prim.open)
    assert up[2] == 1.0 and prim.env.held == []


def test_slide_and_the_pan_at_the_frame(prim, monkeypatch):
    """slide: clamp at the bottom, move along the glass, let go, up. The reset slides a pan it can neither carry nor
    push (prim_27: the round part did not lift) out from the frame first."""
    monkeypatch.setattr("cloudgripper_wm.primitives.PAN_ROUND_CLAMP", True)  # the round-part clamp, off by default since 2026-12-16
    x1, u = cf.GLASS[2], prim.env.unwrapped
    prim.scene.update(pan=_pan(x1 - (15 - 3.4) * cf.MM, 0.5))
    prim.goto("test: start", x=0.4)
    assert prim.slide("pan", (-1, 0), 20)
    labels = [l for l, _ in prim.log]
    i = labels.index("slide pan: slide")
    assert "grasp pan: close again" in labels[:i] and not any("grasp pan: lift" in l for l in labels)
    assert u._target_pos[2] == 1.0 and prim.env.held == [] and np.isclose(u._target_pos[4], prim.open)
    prim.log.clear()
    pick = prim.pick_place
    prim.pick_place = lambda n, xy: False if n == "pan" else pick(n, xy)  # as on the robot: the round part does not lift
    prim.reset_objects()
    assert any(l.startswith("slide pan") for l, _ in prim.log)
    t = np.linspace(0, 2 * np.pi, 40)
    assert _pan_handle(0.4 + 10 * cf.MM * np.c_[np.cos(t), np.sin(t)])[1] is None  # no handle seen: no direction, no NaN


def test_free_spot_keeps_clear_of_outlines(prim):
    """prim_28: a spot 22 mm from the pan's corners was next to its long edge, and the white cube went onto the pan."""
    prim.goto("test: a step", x=0.4)
    long = _obj(0.44, 0.45, 60, 7, 6)  # a long thin outline across the centre: corners far, edge close
    prim.scene.update(pan=long)
    p = prim._free_spot("cube_white")
    edge = -cv2.pointPolygonTest(np.float32(long.footprint_xy / cf.MM), tuple(map(float, p / cf.MM)), True)
    assert edge > 22
    prim.scene.update(pan=_obj(0.44, 0.45, 110, 7, 110))  # covers the glass: no free place, and nothing is carried
    assert prim._free_spot("cube_white") is None and not prim.pick_place("cube_blue", None)


def test_given_up_while_holding_puts_it_back(prim):
    """prim_28: lowering the white cube onto the pan was blocked, and the give-up dropped it from the top height onto
    the pan. Now it goes back where it was taken and is let go there."""
    prim.scene.update(cube_white=_obj(0.35, 0.4, 15, 15), pan=_obj(0.6, 0.6, 30, 7, 30))
    assert prim.grasp("cube_white") and prim.env.held == ["cube_white"]
    taken = prim.env.unwrapped._target_pos[:2].copy()
    prim.log.clear()
    assert not prim.place((0.6, 0.6))  # over the pan: carried there, the lowering is blocked
    labels = [l for l, _ in prim.log]
    assert "place: given up, back where it was taken" in labels and not any("dropping" in l for l in labels)
    i = labels.index("place: given up, back where it was taken")
    assert np.allclose(prim.env.unwrapped._target_pos[:2], taken) and prim.env.held == [] and "let go" in " ".join(labels[i:])


def test_free_the_pan(prim):
    """The pan 8.5 mm from the frame, its handle along it, the slot by the handle and the blue cube against the round
    part (play_1 episode 10; Kei: clear the space near the pan first). The usual opening puts a tip on the frame and
    the narrower ones have the slot in the way; with two neighbours against it no single push leaves room all round
    (the old rule). What is in the way of most spots is moved first (`_unblock`), then the pan is clamped and slid in.
    Alone, the pan is taken by its handle with a narrower opening. Play offers the pan a slide; by the frame only one
    away from it."""
    y0, u = cf.GLASS[1], prim.env.unwrapped
    disc = np.array([0.33, y0 + 18.5 * cf.MM])
    prim.scene.update(pan=_pan(*(disc + (3.4 * cf.MM, 0)), ang=-0.19),
                      slot=_obj(disc[0] + 15 * cf.MM, disc[1] + 23 * cf.MM, 15, 16, 25.5),
                      cube_blue=_obj(disc[0] - 2 * cf.MM, disc[1] + 19 * cf.MM, 15, 15))
    _follow(prim)
    # the slot 2 mm beside the blue cube: the one push that made room took the cube 7 mm into the slot, which tips it
    # over (2026-12-15): refused, nothing moves; 10 mm farther the cube is carried aside first
    assert not prim.slide("pan", (0, 1), 12) and not prim.log
    prim.scene["slot"] = _obj(disc[0] + 25 * cf.MM, disc[1] + 23 * cf.MM, 15, 16, 25.5)
    assert prim.slide("pan", (0, 1), 12)
    labels = [l for l, _ in prim.log]
    moved = [i for i, l in enumerate(labels) if (l.endswith(": push") and not l.startswith("push pan")) or l.startswith("grasp cube_blue")]
    assert moved and moved[0] < labels.index("grasp pan: close") < labels.index("slide pan: slide"), labels
    prim.scene.clear(); prim.scene.update(pan=_pan(*(disc + (3.4 * cf.MM, 0)), ang=-0.19))  # alone, by the frame again
    first = next(sp for sp in prim._grasp_spots("pan", prim.scene["pan"], lift=False) if prim._lower(*sp).allowed)
    assert prim.closed < first[2] < prim.open  # the handle, opened less than usual
    # play: the pan gets slides, and by the frame only away from it
    rng = np.random.default_rng(0)
    picks = [pk for _ in range(40) if (pk := prim.random_primitive(rng))]  # None: no draw kept it in this time
    slides = [a for k, a in picks if k == "slide"]
    assert slides and all(a[0] == "pan" and a[1][1] * a[2] > 6 for a in slides)


def test_reset_replay(monkeypatch):
    """The reset on scenes saved on the robot (tests/data/reset_scenes, scripts/debug/reset_replay.py): every one is
    made fit, each with moves the filter allows as the scene is then (Kei, 2026-11-30: the reset must work by itself). play_1 episodes 9-11 and prim_31: the pan 6.5 to 10 mm from the frame, the slot and
    the blue cube against it; prim_28: the pan at the frame."""
    monkeypatch.setattr("cloudgripper_wm.primitives.PAN_ROUND_CLAMP", True)  # the round-part clamp, off by default since 2026-12-16
    import importlib.util
    from pathlib import Path
    here = Path(__file__).parent
    spec = importlib.util.spec_from_file_location("reset_replay", here.parent / "scripts/debug/reset_replay.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    for path in sorted((here / "data/reset_scenes").glob("*.npz")):
        before, after, moves = rr.replay(path, say=False)
        assert before, path.name  # each was unfit
        assert after == [] and moves, (path.name, after, moves)


def test_arrange_replay():
    """`arrange` toward a spread layout (tests/data/arrange, 2026-12-07; target: reach_03_expert's goal): today's scene, the
    blue cube on the white one in the notch, is left for a person before anything moves; with the blue cube on the
    glass instead, the white cube comes out of the notch (lifted to its place when it fits, 2026-12-08) and every rigid object reaches its place (the mock's rope,
    one rigid piece, cannot follow it along the frame)."""
    import importlib.util
    from pathlib import Path
    here = Path(__file__).parent / "data/arrange"
    spec = importlib.util.spec_from_file_location("reset_replay", here.parents[1].parent / "scripts/debug/reset_replay.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    _, after, moves = rr.replay(here / "cube_on_cube.npz", say=False, target=here / "target_spread.npz")
    assert moves == [] and len(after) == 1 and "cube_blue" in after[0] and "a person" in after[0], (after, moves)
    _, after, moves = rr.replay(here / "white_in_notch.npz", say=False, target=here / "target_spread.npz")
    assert all(a.startswith("rope") for a in after) and any(m.startswith("cube_white out of slot") for m in moves), (after, moves)


def _poses(prim):
    """[(label, commanded pose)] of every step from here on."""
    out, on = [], prim.on_step
    prim.on_step = lambda label, blocked: (on(label, blocked), out.append((label, prim.u._target_pos.copy())))
    return out


def test_cube_onto_and_off_the_pan(prim):
    """Kei, 2026-12-01: a cube is let go PAN_DROP_MM above the pan's round part; pushed off again onto free glass by
    the closed tips sweeping across the pan between its top (7 mm) and the cube's (17 mm)."""
    pan = _pan(0.45, 0.5)
    disc = _pan_handle(pan.footprint_xy)[0]
    prim.scene.update(pan=pan, cube_blue=_obj(0.3, 0.35, 10, 10))
    poses = _poses(prim)
    assert prim.cube_onto_pan("cube_blue") and prim.env.held == []
    down = [q for l, q in poses if l == "place: down"][-1]
    assert np.isclose(cf.tip_mm(down[2]), 7 + PAN_DROP_MM) and np.allclose(down[:2], list(prim._cmd(disc, down[3]).values()), atol=1e-4)
    # on the pan now (the tracker: stacked, placed from the top view); pushed off, then seen on the glass
    prim.scene["cube_blue"] = SimpleNamespace(status="stacked", on="pan", height_mm=10, footprint_xy=None, inferred_xy=tuple(disc), in_notch=False)
    rot, start, end, land = prim._off_pan_plan("cube_blue")
    on = prim.on_step
    prim.on_step = lambda label, b: (on(label, b), label == "cube_blue off pan: up" and prim.scene.update(cube_blue=_obj(*land, 10, 10)))
    poses.clear()
    assert prim.cube_off_pan("cube_blue")
    push = [q for l, q in poses if l == "cube_blue off pan: push"]
    assert push and np.isclose(cf.tip_mm(push[-1][2]), PAN_PUSH_TIP_MM) and not any(b for l, b in prim.log if "off pan" in l)
    assert np.linalg.norm(land - disc) > (10 + CUBE_MM / 2) * cf.MM  # beyond the round part's edge
    # during the sweep the cube is held (moves with the tips), not part of a 17 mm pan; afterwards nothing is held
    assert ("cube_blue off pan: push", False) in prim.log and prim.env.held == []
    # nowhere to push it (the pan in a corner, the cube's way out over the frame everywhere): not tried, nothing moves
    x0, y0 = cf.GLASS[:2]
    prim.scene.update(pan=_pan(x0 + 12 * cf.MM, y0 + 12 * cf.MM))
    n = len(prim.log)
    assert not prim.cube_off_pan("cube_blue", direction=(-1, 0)) and len(prim.log) == n



def test_cube_off_the_other_cube(prim):
    """2026-12-22 (bank_a rearrange, recall): the blue cube was left on the white one; arrange stopped for a person.
    cube_off_pan takes it off as off the pan: the closed tips come down beside the white cube, outside its margin, and
    sweep across it OFF_CUBE_TIP_MM up (above the 10 mm cube under it, below the top one's 20)."""
    white = _obj(0.45, 0.5, 10, 10)
    prim.scene.update(cube_white=white, cube_blue=SimpleNamespace(status="stacked", on="cube_white", height_mm=10, footprint_xy=None,
                                                                 inferred_xy=tuple(white.xy), in_notch=False))
    rot, start, end, land = prim._off_pan_plan("cube_blue")
    assert np.linalg.norm(land - np.asarray(white.xy)) > CUBE_MM * cf.MM  # lands clear of the white cube
    poses, on = _poses(prim), prim.on_step
    prim.on_step = lambda label, b: (on(label, b), label == "cube_blue off pan: up" and prim.scene.update(cube_blue=_obj(*land, 10, 10)))
    assert prim.cube_off_pan("cube_blue")
    push = [q for l, q in poses if l == "cube_blue off pan: push"]
    assert push and np.isclose(cf.tip_mm(push[-1][2]), OFF_CUBE_TIP_MM) and not any(b for l, b in prim.log if "off pan" in l)
    assert prim.env.held == []

def test_rope_onto_and_off_the_slot(prim):
    """Kei, 2026-12-01: the rope is taken where it is nearest the slot, raised, carried over the slot and let go; off
    again: raised and carried ROPE_OFF_MM away from the slot, put down."""
    slot = _obj(0.55, 0.55, 15, 16, 25.5)  # the glass is 112 mm across
    prim.scene.update(slot=slot, rope=_rope((0.12, 0.36), 0.0, length_mm=60))
    poses = _poses(prim)
    assert prim.rope_onto_slot(0) and prim.env.held == []
    over = [q for l, q in poses if l == "rope onto slot: over the slot"][-1]
    assert over[2] == 1.0 and np.allclose(over[:2], list(prim._cmd(slot.xy, over[3]).values()), atol=1e-4)
    # turned so that the rope (across the tips) runs along the notch, the slot's width (prim_34: along its length it
    # rested on both walls); let go just above the slot's 16 mm
    from cloudgripper_wm.primitives import _rect_angle
    assert np.isclose(over[3] * np.pi, _rect_angle(slot.footprint_xy)[0] % np.pi)
    down = [q for l, q in poses if l == "rope onto slot: down"][-1]
    assert 16 + cf.CLEAR_MM < cf.tip_mm(down[2]) < 21
    # too far from the slot: not tried
    prim.scene["rope"] = _rope((0.1, 0.1), 0.0, length_mm=40)
    n = len(prim.log)
    assert not prim.rope_onto_slot(0) and len(prim.log) == n
    # lying across the slot: seen from below it ends at the slot's outline
    prim.scene["rope"] = _rope((0.12, 0.55), 0.0, length_mm=(0.55 - 0.12) / cf.MM - 7.5 - 3)  # its end 1 mm into the slot's outline
    poses.clear()
    assert prim.rope_off_slot(0) and prim.env.held == []
    labels = [l for l, _ in poses]
    i, j = labels.index("rope off slot: close"), labels.index("rope off slot: put down")
    assert "rope off slot: raise" in labels[i:j]
    put = poses[j][1]
    tips = lambda q: np.asarray(q[:2]) - (np.asarray(list(prim._cmd((0, 0), q[3]).values())))
    assert np.linalg.norm(tips(put) - np.asarray(slot.xy)) > np.linalg.norm(tips(poses[i][1]) - np.asarray(slot.xy)) + 20 * cf.MM


def test_play_draws_the_new_primitives(prim):
    """cube_onto_pan while nothing is on the pan, cube_off_pan once a cube is; rope_onto_slot while the rope lies near
    the slot without touching it, rope_off_slot whenever it is near, but rarely unless the top view puts it over the
    slot (Kei, 2026-12-02). A cube on the pan or the rope over the slot: taken off first, most of the time; not again
    in an episode where that failed."""
    rng = np.random.default_rng(1)
    prim.scene.update(cube_blue=_obj(0.3, 0.42, 10, 10), slot=_obj(0.6, 0.35, 15, 16, 25.5), pan=_pan(0.45, 0.62),
                      rope=_rope((0.15, 0.2), 0.0, length_mm=70))
    assert prim.goto("test: a step", x=0.4)  # the fixture wants at least one step sent
    kinds = collections.Counter(p[0] for p in (prim.random_primitive(rng) for _ in range(240)))  # 80 tied 7 to 7
    assert kinds["cube_onto_pan"] and kinds["rope_onto_slot"] and not kinds["cube_off_pan"], kinds
    assert kinds["rope_off_slot"] < kinds["rope_onto_slot"], kinds  # near the slot, not over it: PLAY_UNSURE
    disc = _pan_handle(prim.scene["pan"].footprint_xy)[0]
    prim.scene["cube_blue"] = SimpleNamespace(status="stacked", on="pan", height_mm=10, footprint_xy=None, inferred_xy=tuple(disc), in_notch=False)
    prim.scene["rope"] = _rope((0.15, 0.35), 0.0, length_mm=(0.6 - 0.15) / cf.MM - 7.5 - 3)
    prim.scene["rope"].over = "slot"
    kinds = collections.Counter(p[0] for p in (prim.random_primitive(rng) for _ in range(80)))
    assert kinds["cube_off_pan"] and kinds["rope_off_slot"] and not kinds["cube_onto_pan"] and not kinds["rope_onto_slot"], kinds
    assert kinds["cube_off_pan"] + kinds["rope_off_slot"] > 0.6 * 80, kinds  # PLAY_RESTORE, and the rest of the time too
    prim.failed = {("cube_off_pan", "cube_blue"), ("rope_off_slot", "rope")}
    kinds = collections.Counter(p[0] for p in (prim.random_primitive(rng) for _ in range(80)))
    assert not kinds["cube_off_pan"] and not kinds["rope_off_slot"], kinds  # not again in this episode
    prim.failed = {("cube_onto_pan", "cube_blue")} | {(k, o) for k, o in prim.failed}  # any primitive, not only undos
    prim.scene["cube_blue"] = _obj(0.3, 0.42, 10, 10)
    kinds = collections.Counter(p[0] for p in (prim.random_primitive(rng) for _ in range(80)))
    assert not kinds["cube_onto_pan"], kinds
    # a cube seated in the notch: the rope is not put over it (prim_39: it hid the cube from both views)
    prim.failed = set()
    prim.scene["cube_blue"] = SimpleNamespace(status="stacked", on="slot", height_mm=10, footprint_xy=None, inferred_xy=(0.6, 0.35), in_notch=True)
    prim.scene["rope"] = _rope((0.15, 0.2), 0.0, length_mm=70)
    kinds = collections.Counter(p[0] for p in (prim.random_primitive(rng) for _ in range(240)))  # rope_off_slot is rare here
    assert kinds["rope_off_slot"] and not kinds["rope_onto_slot"], kinds


def test_cube_off_the_pan_in_a_cluster(prim):
    """prim_33 (2026-12-01, robot): the white cube on the pan, the slot and the rope against it. With the pan taken
    as 17 mm and grown by a cube every sweep was refused (one predicted to push the pan into the frame); with the
    cube as pushed along, one fits."""
    rr = _follow(prim)
    prim.scene.clear(); prim.scene.update(rr.load_scene(Path(__file__).parent / "data/scenes/prim33_cube_on_pan.npz"))
    plan = prim._off_pan_plan("cube_white")
    assert not isinstance(plan, str), plan
    assert prim.cube_off_pan("cube_white") and ("cube_white off pan: push", False) in prim.log  # done (follow puts it beside the pan)


def test_rope_grasped_where_it_goes_out_of_sight(prim):
    """prim_34 (robot, 2026-12-01): the rope lay over the slot; from below only 42 mm of it showed, from the frame
    corner to the pan. With 20 mm kept from both ends no spot fitted; the end at the pan is where the rope goes on
    out of sight (ROPE_HIDDEN_END_MM), and a spot fits there. Spots run along the whole rope (Kei: any free point)."""
    rr = _follow(prim)
    prim.scene.clear(); prim.scene.update(rr.load_scene(Path(__file__).parent / "data/scenes/prim34_rope_over_slot.npz"))
    assert prim.goto("test: a step", x=0.4)  # the fixture wants at least one step sent
    spot = prim._rope_spot(0)
    assert not isinstance(spot, list), sorted(set(spot))
    # prim_35: from that spot by the frame corner nothing straight away from the slot is left; a sideways carry is
    assert prim.rope_off_slot(0) and ("rope off slot: put down", False) in prim.log
    # a bent rope (an L, legs 42 mm): spots on both legs, each on the rope
    fp = np.array([[0.3, 0.3], [0.6, 0.3], [0.6, 0.6], [0.6 - 8 * cf.MM, 0.6], [0.6 - 8 * cf.MM, 0.3 + 8 * cf.MM], [0.3, 0.3 + 8 * cf.MM]])
    path = _rope_path(fp)
    assert len(path) >= 4 and all(cv2.pointPolygonTest(np.float32(fp / cf.MM), tuple(float(v) for v in q / cf.MM), True) > 2.5 for _, q, _ in path)
    assert {round(abs(np.cos(a))) for _, _, a in path} == {0, 1}  # along x on one leg, along y on the other


def test_rope_spot_keeps_room_for_the_outline_jitter(prim):
    """prim_36 (robot, 2026-12-01): the rope ran along the pan and the slot. The one spot near the slot fitted only
    turned 15 deg, by less than a millimetre; on the way down the rope's outline had moved and the filter stopped it
    ("lowering onto rope"), twice. With the rope grown by ROPE_JITTER_MM only the spot by the frame, 51 mm from the
    slot, is left. prim_37: again a turned grasp near the slot (30 deg) was stopped, while straight ones fitted 30 to
    49 mm from it; a straight grasp anywhere now comes before a turned one, and rope_onto_slot takes any part of the
    rope (Kei, 2026-12-02)."""
    rr = _follow(prim)
    prim.scene.clear(); prim.scene.update(rr.load_scene(Path(__file__).parent / "data/scenes/prim36_rope_by_pan.npz"))
    assert prim.goto("test: a step", x=0.4)
    spot = prim._rope_spot(0, near=prim.scene["slot"].xy)
    assert not isinstance(spot, list) and spot[2] == 68  # mm from the end; 36 (25 mm from the slot) is the one that failed
    prim.scene.clear(); prim.scene.update(rr.load_scene(Path(__file__).parent / "data/scenes/prim37_rope_beside_slot.npz"))
    spot = prim._rope_spot(0, near=prim.scene["slot"].xy)
    assert spot[2] == 44 and spot[3] == 0.45  # straight, 30 mm from the slot; 84 (turned 30 deg) is the one that failed
    assert prim.rope_onto_slot(0) and ("rope onto slot: over the slot", False) in prim.log


def test_cube_pushed_out_of_the_notch_after_making_room(prim):
    """prim_37 (robot, 2026-12-02): the blue cube sat in the notch, the white cube and the pan by the slot's end. When
    the tips of the notch push come down on a neighbour it is moved first, as for a grasp, and never against the slot
    (with the slot it would be pushed along)."""
    rr = _follow(prim)
    sc = rr.load_scene(Path(__file__).parent / "data/scenes/prim37_rope_beside_slot.npz")
    del sc["rope"]  # rope_off_slot took it away from the slot afterwards: then the push fits as it is
    prim.scene.clear(); prim.scene.update(sc)
    p0, p2, rot, z = prim._notch_push("cube_blue")
    tip = cf.check(p0, [*p0[:2], z, rot, prim.open], prim.scene).fingers[0].mean(0)
    prim.scene["cube_white"] = _obj(*tip, 10, 10)  # now on one tip's way down
    assert isinstance(prim._notch_push("cube_blue"), str)
    prim.cube_out_of_slot("cube_blue", "push")  # the mock cube stays in the notch: only the moves are checked
    labels = [l for l, _ in prim.log]
    assert labels.index("push cube_white: push") < labels.index("cube_blue out of slot (push): push")
    assert _gap_mm(prim.scene["cube_white"].footprint_xy, prim.scene["slot"].footprint_xy) > cf.CONTACT_MM + 1


def test_notch_push_holds_the_cube(prim):
    """prim_38 (robot, 2026-12-02): with the arm low beside the slot the top view read the cube out of the notch, the
    filter counted the slot 10 mm larger, and the last step down was refused. From behind the cube on, the filter takes
    it as held (as cube_off_pan), and lets it go afterwards."""
    rr = _follow(prim)
    sc = rr.load_scene(Path(__file__).parent / "data/scenes/prim37_rope_beside_slot.npz")
    del sc["rope"]
    prim.scene.clear(); prim.scene.update(sc)
    assert not isinstance(prim._notch_push("cube_blue"), str)
    flip = lambda b, t: (any("behind it" in l for l, _ in prim.log) and setattr(prim.scene["cube_blue"], "in_notch", False), prim.scene)[1]
    prim.env._tracker.step = flip
    prim.cube_out_of_slot("cube_blue", "push")
    assert ("cube_blue out of slot (push): push", False) in prim.log and prim.env.held == []


def test_rope_over_the_slot_taken_off(prim):
    """prim_39 (robot, 2026-12-02): from below, the rope's mask ran across the slot it lay on, and the slot's width
    passed for the rope's middle: the only grasp spots were on the slot. The rope over other objects is cut out; with
    the cube in the notch under it (the tracker's rule), rope_off_slot grasps it beside the slot and carries it off."""
    rr = _follow(prim)
    sc = rr.load_scene(Path(__file__).parent / "data/scenes/prim39_rope_over_cube.npz")
    sc["cube_blue"] = SimpleNamespace(status="stacked", on="slot", height_mm=10, footprint_xy=None, inferred_xy=tuple(sc["slot"].xy),
                                      in_notch=True, notch_share=1.0, xy=None)
    prim.scene.clear(); prim.scene.update(sc)
    slot = cv2.convexHull(np.float32(sc["slot"].footprint_xy / cf.MM))
    others = [o.footprint_xy for n, o in sc.items() if n != "rope" and o.footprint_xy is not None]
    path = _rope_path(sc["rope"].footprint_xy, 0, others)
    assert len(path) >= 5 and all(cv2.pointPolygonTest(slot, tuple(float(v) for v in q / cf.MM), False) < 0 for _, q, _ in path)
    assert prim.rope_off_slot(0) and ("rope off slot: put down", False) in prim.log


def test_rope_moves_end_not_far_onto_the_frame(prim):
    """prim_40 (robot, 2026-12-02): the rope grasped 68 mm from an end and carried 30 mm towards the corner where that
    end lay; the end landed well onto the frame. Kei: on the frame is fine, just not that far. Moved as one piece, the
    rope may end at most ROPE_ON_FRAME_MM onto the frame (that carry: 24 mm), or no farther than it is now."""
    rr = _follow(prim)
    sc = rr.load_scene(Path(__file__).parent / "data/scenes/prim40_rope_at_corner.npz")
    prim.scene.clear(); prim.scene.update(sc)
    assert prim.goto("test: a step", x=0.4)
    p = prim._rope_spot(0, near=sc["slot"].xy)[0]
    assert not prim._rope_off_frame(p, (0.173 - 0.281, 0.616 - 0.430))  # the carry on the robot
    to_centre = np.subtract(CENTRE, p) / np.linalg.norm(np.subtract(CENTRE, p))
    assert prim._rope_off_frame(p, 20 * cf.MM * to_centre)
    rng, drags = np.random.default_rng(0), []
    for _ in range(40):
        kind, args = prim.random_primitive(rng)
        if kind == "rope_drag":
            end, drag, twist = args
            sp = prim._rope_spot(end)
            assert prim._rope_off_frame(sp[0], drag, _twisted(sp[1], twist) - sp[1])
            drags.append(args)
    assert drags  # still drawn


def test_boxed_slot_cube_pushed_over_the_pan(prim, monkeypatch):
    """prim_44 (2026-12-02): the white cube in the notch, the pan against the slot, the rope along its other side: no
    notch push at NOTCH_PUSH_Z at either end, no clamp of the slot. Kei: from the other side, a bit above the pan's
    height the tip still meets the cube: the push comes down higher, over the pan."""
    import cloudgripper_wm.primitives as P
    rr = _follow(prim)
    prim.scene.clear(); prim.scene.update(rr.load_scene(Path(__file__).parent / "data/scenes/prim44_slot_boxed.npz"))
    monkeypatch.setattr(P, "NOTCH_PUSH_ZS", (P.NOTCH_PUSH_Z, 0.33))  # a height over the pan, when there is one
    plan = prim._notch_push("cube_white")
    assert not isinstance(plan, str) and plan[3] == 0.33
    # at the push height alone (Kei: push the slot first, the tips may come down onto the rope rather than a hand
    # moving things): the slot goes into free glass, its push line beside its centre (the pan); then the push fits
    monkeypatch.setattr(P, "NOTCH_PUSH_ZS", (P.NOTCH_PUSH_Z,))
    assert isinstance(prim._notch_push("cube_white"), str)
    xy = np.array(prim.scene["slot"].xy)
    assert prim._slot_room("cube_white") and np.linalg.norm(prim.scene["slot"].xy - xy) > 10 * cf.MM
    assert not isinstance(prim._notch_push("cube_white"), str)


def test_notch_push_after_clearing_a_corner_cluster(prim):
    """prim_45's end (2026-12-02): slot, pan, blue cube and rope touch near a corner; every notch push would take the
    slot and the rest against the frame. Kei: clear the neighbours first. The blue cube goes, the slot is pushed into
    room (the tips onto the rope), then the cube is pushed."""
    rr = _follow(prim)
    prim.scene.clear(); prim.scene.update(rr.load_scene(Path(__file__).parent / "data/scenes/prim45_corner_cluster.npz"))
    assert isinstance(prim._notch_push("cube_white"), str)
    prim.cube_out_of_slot("cube_white", "push")
    labels = [l for l, _ in prim.log]
    assert any(l.startswith("push cube_blue") for l in labels) and "cube_white out of slot (push): push" in labels


def test_notch_push_again_and_lift_out_after_prim46(prim):
    """prim_46 (2026-12-02): after one push the cube was still in; the second push, from the pan's side, was refused on
    the way down ("lowering cube_white onto pan": the cube passed as held). Now nothing is refused for that: the cube is
    pushed again, then lifted out (the tips may come down onto the rope) and put down where there is room."""
    rr = _follow(prim, push_off=False)  # the pushes leave it in, as on the robot
    prim.scene.clear(); prim.scene.update(rr.load_scene(Path(__file__).parent / "data/scenes/prim46_after_one_push.npz"))
    prim.cube_out_of_slot("cube_white", "push")
    labels = [l for l, b in prim.log]
    assert not [l for l, b in prim.log if b], [l for l, b in prim.log if b]
    assert labels.count("cube_white out of slot (push): down") >= 2 and "cube_white out of slot (grasp): lift" in labels and "place: let go" in labels


def test_lift_out_after_moving_the_pan_prim50(prim):
    """prim_50 (2026-12-03): two notch pushes turned the slot and shoved it against the pan with the cube still in;
    the lift-out's tip over the pan was blocked on the way down. The pan has no room (the slot, the blue cube and the
    rope round it): the slot is pushed away from it, then the cube lifted out."""
    rr = _follow(prim)
    prim.scene.clear(); prim.scene.update(rr.load_scene(Path(__file__).parent / "data/scenes/prim50_slot_at_pan.npz"))
    assert prim.cube_out_of_slot("cube_white", "grasp")  # follow() puts the placed cube on the glass
    labels = [l for l, b in prim.log]
    assert not [l for l, b in prim.log if b], [l for l, b in prim.log if b]
    moved = [l for l in labels[:labels.index("cube_white out of slot (grasp): down")] if l.startswith("push ")]
    assert moved and "cube_white out of slot (grasp): lift" in labels and "place: let go" in labels


def test_gripper_levels_only(prim):
    """Kei, 2026-12-03: no gripper command outside GRIP_LEVELS; each level change is one step."""
    from cloudgripper_wm.primitives import GRIP_LEVELS
    with pytest.raises(ValueError):
        prim.goto("bad", grip=0.15)
    u = prim.u
    for g in (1.0, 0.1, 0.45, 0.825, 0.6):
        n = len(prim.log)
        prim.u._gripper_range = (0.1, 1.0)
        assert prim.goto("level", grip=g) and len(prim.log) - n <= 1
        assert np.isclose(u._target_pos[4], GRIP_LEVELS, atol=1e-4).any()


def test_gripper_beyond_a_restored_range(prim):
    """play_4 episode 67 (2026-12-03): a blocked pan grasp left the gripper at 1.0 above robot20's 0.825; the next move
    kept 1.0 as its target, the env clipped it back each step and the park was sent for ever."""
    prim.u._gripper_range = (0.1, 1.0)
    assert prim.goto("open wide", grip=1.0)
    prim.u._gripper_range = (0.1, 0.825)
    n = len(prim.sent)
    prim.on_step = lambda label, blocked: (_ for _ in ()).throw(AssertionError("no end")) if len(prim.sent) - n > 50 else None
    assert prim.goto("park", x=0.4) and np.isclose(prim.u._target_pos[4], 0.825)


def test_rope_move_keeps_a_grasp_spot(prim):
    """play_4 episode 18 (2026-12-03): rope_off_slot left the rope along the frame with no grasp spot anywhere on it,
    and nothing moved it again. A rope move that leaves all of it within ROPE_KEEP_MM of the frame, nearer than now, is
    refused; the scene check names a stuck rope and the reset presses and drags it in."""
    import importlib.util
    from pathlib import Path
    here = Path(__file__).parent
    spec = importlib.util.spec_from_file_location("reset_replay", here.parent / "scripts/debug/reset_replay.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    prim.scene.update(rr.load_scene(here / "data/reset_scenes/play4_ep23_rope_frame.npz"))
    assert prim.goto("test: a step", x=0.4)  # the fixture wants at least one step sent
    assert isinstance(prim._rope_spot(0), list)  # as it lay
    p = np.asarray(prim.scene["rope"].footprint_xy).mean(0)
    inward = np.subtract((0.44, 0.45), p) / np.linalg.norm(np.subtract((0.44, 0.45), p))
    assert not prim._rope_off_frame(p, -inward * 3 * cf.MM)  # closer to the frame, still no spot: refused
    assert prim._rope_off_frame(p, inward * 25 * cf.MM)  # 25 mm in: a spot again


def test_turn_error_and_chamfer():
    """Kei, 2026-12-08: arrange matches the slot's and the pan's angle by their outlines; the slot looks the same
    turned by 180 deg, the pan (handle) does not."""
    from cloudgripper_wm.primitives import chamfer_mm, turn_error_deg
    rot = lambda p, deg: (p - p.mean(0)) @ np.array([[np.cos(np.radians(deg)), np.sin(np.radians(deg))],
                                                     [-np.sin(np.radians(deg)), np.cos(np.radians(deg))]]) + p.mean(0)
    slot = np.array(_obj(0.5, 0.5, 40, 15).footprint_xy, float)
    assert chamfer_mm(slot, slot) == 0 and 3 < chamfer_mm(slot, slot + [10 * cf.MM, 0]) <= 10
    assert abs(turn_error_deg(slot, rot(slot, 40)) - 40) < 1.5
    assert abs(turn_error_deg(slot, rot(slot, 170)) + 10) < 1.5  # the same outline 10 deg the other way
    pan = np.array(_pan(0.5, 0.5).footprint_xy, float)
    assert abs(turn_error_deg(pan, rot(pan, 120)) - 120) < 1.5


def test_arrange_turns_the_slot():
    """arrange turns the slot onto its place's angle (mock: the clamped slot turns with the tips), then stops."""
    import importlib.util
    from pathlib import Path
    from cloudgripper_wm.perception.scene_tracker import load_states
    here = Path(__file__).parent / "data/arrange"
    spec = importlib.util.spec_from_file_location("reset_replay", here.parents[1].parent / "scripts/debug/reset_replay.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    goal = load_states(here / "target_spread.npz")
    start = rr.load_scene(here / "target_spread.npz")  # the same scene, the slot 15 mm farther in: only its angle differs
    shift = np.array([-15 * cf.MM, 0.0])
    start["slot"].footprint_xy, start["slot"].xy = start["slot"].footprint_xy + shift, start["slot"].xy + shift
    fp = np.asarray(start["slot"].footprint_xy, float)
    c, t = fp.mean(0), np.radians(50)
    goal["slot"]["footprint_xy"] = ((fp - c) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + c).tolist()
    goal["slot"]["xy"] = list(start["slot"].xy)
    _, after, moves = rr.replay(start, say=False, target=goal)
    assert any(m.startswith("turn slot") for m in moves), moves
    assert not any(a.startswith("slot") for a in after), (after, moves)


def test_arrange_leaves_a_scene_in_range():
    """Every object within ARRANGE_TOL_MM at the first look: no move, even with the cubes nearer each other than in the
    layout (the crowding rule) and off by more than the polish would accept (Kei, 2026-12-14)."""
    import importlib.util
    from pathlib import Path
    from cloudgripper_wm.perception.scene_tracker import load_states
    here = Path(__file__).parent / "data/arrange"
    spec = importlib.util.spec_from_file_location("reset_replay", here.parents[1].parent / "scripts/debug/reset_replay.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    goal = load_states(here / "target_spread.npz")
    start = rr.load_scene(here / "target_spread.npz")
    a, b = np.asarray(start["cube_white"].xy, float), np.asarray(start["cube_blue"].xy, float)
    toward = (b - a) / np.linalg.norm(b - a) * 8 * cf.MM  # each cube 8 mm towards the other
    for n, d in (("cube_white", toward), ("cube_blue", -toward)):
        start[n].footprint_xy, start[n].xy = np.asarray(start[n].footprint_xy) + d, np.asarray(start[n].xy) + d
    _, after, moves = rr.replay(start, say=False, target=goal)
    assert after == [] and not [m for m in moves if m.startswith(("push", "slide", "grasp", "turn", "carry"))], (after, moves)


def test_arrange_carries_the_slot():
    """arrange carries the slot to its place, turned on the way (Kei, 2026-12-11): 40 mm off and 50 deg turned, one
    carry by the wall that can open at the place (the other's tip comes down by the frame); the mock moves the held
    slot rigidly with the tips."""
    import importlib.util
    from pathlib import Path
    here = Path(__file__).parent / "data/arrange"
    spec = importlib.util.spec_from_file_location("reset_replay", here.parents[1].parent / "scripts/debug/reset_replay.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    from cloudgripper_wm.perception.scene_tracker import load_states
    goal = load_states(here / "target_spread.npz")
    start = rr.load_scene(here / "target_spread.npz")
    for o in start.values():
        o.mask_top = o.top_ref_mask = None  # as arrange_video: the mock does not move masks (the lift check)
    s = start["slot"]
    c, t = np.asarray(s.footprint_xy, float).mean(0), np.radians(-50)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    v = np.array([-1, -0.2]) / np.hypot(1, 0.2) * 40 * cf.MM
    s.footprint_xy, s.xy = (np.asarray(s.footprint_xy) - c) @ R.T + c + v, (np.asarray(s.xy) - c) @ R.T + c + v
    _, after, moves = rr.replay(start, say=False, target=goal)
    assert moves == ["grasp slot", "place"] and not after, (moves, after)


def test_arrange_grasps_the_slot_by_its_end():
    """arrange_robot_9 (2026-12-11), the last scene: the slot between the pan and the rope, both grasps across its width
    blocked, so the trial ended with it 49 mm off. Grasped by an end wall (one tip in the notch) it is carried to its
    place, turned on the way. With ROOM_FRAC (2026-12-14) the pan beside it is grown in the plan, so the arrange first
    slides the pan aside (grasp pan, slide pan, grasp slot, place, ...)."""
    import importlib.util
    from pathlib import Path
    from cloudgripper_wm.perception.scene_tracker import load_states
    here = Path(__file__).parent / "data/arrange"
    spec = importlib.util.spec_from_file_location("reset_replay", here.parents[1].parent / "scripts/debug/reset_replay.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    start = rr.load_scene(here / "slot_by_pan.npz")
    for o in start.values():
        o.mask_top = o.top_ref_mask = None  # as arrange_video: the mock does not move masks (the lift check)
    goal = load_states(here.parents[2] / "cloudgripper_wm/task_layouts/robot20_bank_a/start_layout.npz")
    _, after, moves = rr.replay(start, say=False, target=goal)
    i = moves.index("grasp slot")
    assert moves[i + 1] == "place" and not any(a.startswith("slot") for a in after), (moves, after)


def test_grasp_descent_takes_the_object_as_planned(prim):
    """The spot is checked on the outline seen before the gripper is over it; under the gripper the outline swells
    (demos_3 roomy rearrange ep 59, 61: 2.3 mm clear when planned, 1.8 mm on the way down): the descent goes on."""
    prim.scene.update(cube_blue=_obj(0.3, 0.3, 10, 10))
    log = prim.on_step

    def swell(label, blocked):
        log(label, blocked)
        if label == "grasp cube_blue: over it":
            prim.scene["cube_blue"] = _obj(0.3, 0.3, 19, 10)  # 4.5 mm more each side: under the open tips
    prim.on_step = swell
    assert prim.grasp("cube_blue") and prim.env.soft == ()
    assert not any(b for l, b in prim.log if l == "grasp cube_blue: down")


def test_roomier_grows_neighbours_not_target():
    """Grasp planning grows every other rigid outline by ROOM_FRAC about its centre (Kei, 2026-12-14); the object
    under the tips' midpoint (the smallest holding it), the rope and the input stay as they are."""
    import types
    from cloudgripper_wm import primitives as P
    sq = lambda c, h: np.array(c) + h * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    S = lambda f: types.SimpleNamespace(footprint_xy=f)
    st = {"cube_white": S(sq((0.5, 0.5), 0.03)), "cube_blue": S(sq((0.6, 0.5), 0.03)), "slot": S(sq((0.5, 0.5), 0.08)), "rope": S(sq((0.2, 0.2), 0.05))}
    o = P._roomier(st, (0.5, 0.5))
    assert np.allclose(o["cube_white"].footprint_xy, st["cube_white"].footprint_xy)
    assert np.allclose(np.ptp(o["cube_blue"].footprint_xy, 0), 0.06 * (1 + P.ROOM_FRAC))
    assert np.allclose(o["slot"].footprint_xy.mean(0), (0.5, 0.5)) and o["rope"] is st["rope"]
    assert st["cube_blue"].footprint_xy[0, 0] == 0.57


def test_turn_followed_counts_misses():
    """A clamped turn the object did not follow counts; TURN_MISSES in a row are a surprise; a followed one resets."""
    from types import SimpleNamespace
    from cloudgripper_wm import primitives as P
    sq = np.array([[0, 0], [0.02, 0], [0.02, 0.01], [0, 0.01]], float)
    rot = lambda fp, d: (fp - fp.mean(0)) @ np.array([[np.cos(np.radians(d)), -np.sin(np.radians(d))], [np.sin(np.radians(d)), np.cos(np.radians(d))]]).T + fp.mean(0)
    now = {"fp": sq}
    fake = SimpleNamespace(turn_misses=0, surprise=None, _on_glass=lambda n: SimpleNamespace(footprint_xy=now["fp"]))
    now["fp"] = rot(sq, 40)
    P.Primitives._turn_followed(fake, "pan", sq, 40.0)
    assert fake.turn_misses == 0 and fake.surprise is None
    now["fp"] = sq  # did not turn
    P.Primitives._turn_followed(fake, "pan", sq, 40.0)
    assert fake.turn_misses == 1 and fake.surprise is None
    P.Primitives._turn_followed(fake, "pan", sq, -40.0)
    assert fake.turn_misses == 2 and "did not follow" in fake.surprise
    fake.turn_misses, fake.surprise = 0, None  # the slot is the same turned 180 deg: -150 planned, +40 seen followed
    now["fp"] = rot(sq, 40)
    P.Primitives._turn_followed(fake, "slot", sq, -150.0)
    assert fake.turn_misses == 0 and fake.surprise is None


def test_push_never_shoves_the_slot(prim):
    """Kei, 2026-12-15: the slot tipped over many times (roomy arrange ep 20: pushed into the pan and the blue cube).
    A push that would take the slot into another object, or another object into the slot, is not tried; away is fine."""
    prim.scene.update(slot=_obj(0.35, 0.45, 25.5, 16, 15), pan=_obj(0.35 + 30 * cf.MM, 0.45, 20, 7))  # 7 mm apart
    assert "shove slot into pan" in prim._push_why("slot", prim._push_plan("slot", (1, 0), 25))
    assert prim._push_fits("slot", prim._push_plan("slot", (1, 0), 3))  # stops 4 mm short of it
    assert prim._push_fits("slot", prim._push_plan("slot", (0, -1), 25))  # sideways, along the pan
    assert prim._push_fits("pan", prim._push_plan("pan", (-1, 0), 25))  # the low pan meets its base: it slides
    prim.scene["cube_blue"] = _obj(0.35, 0.45 + 30 * cf.MM, 15, 15)
    assert "cube_blue into the slot" in prim._push_why("cube_blue", prim._push_plan("cube_blue", (0, -1), 25))
    del prim.scene["cube_blue"]
    n = len(prim.log)
    assert not prim.push("slot", (1, 0), 25) and len(prim.log) == n  # nothing moves
    assert prim.push("slot", (0, -1), 25)
    # a clamped slide the same (2026-12-15 23:51: a slot slide rode the slot onto the pan's edge)
    prim.scene.update(slot=_obj(0.35, 0.45, 25.5, 16, 15), pan=_obj(0.35 + 30 * cf.MM, 0.45, 20, 7))
    assert "shove slot into pan" in prim._shoves_along("slot", np.array([1.0, 0.0]), 25)
    assert not prim._shoves_along("slot", np.array([0.0, -1.0]), 25) and not prim._shoves_along("slot", np.array([-1.0, 0.0]), 25)
    n = len(prim.log)
    assert not prim.slide("slot", (1, 0), 25) and len(prim.log) == n  # nothing moves


def test_tipped_slot_stops_everything(prim):
    """Kei, 2026-12-15: upright, the slot's base is a solid rectangle from below; on its side it shows the U of its
    notch. A tipped slot is a problem for a person: the reset and the arrange make no move."""
    from cloudgripper_wm.primitives import TIPPED, slot_tipped
    assert prim.goto("test: a step", x=0.4)  # the fixture wants at least one step sent
    up, u = np.zeros((480, 640), bool), np.zeros((480, 640), bool)
    up[200:260, 300:400] = True
    u[200:260, 300:400] = True
    u[200:240, 328:373] = False  # the notch, open on one side (fill 0.70; robot 0.72 to 0.75)
    assert not slot_tipped(SimpleNamespace(mask_base=up)) and slot_tipped(SimpleNamespace(mask_base=u))
    assert not slot_tipped(SimpleNamespace(mask_base=None))
    prim.scene.update(slot=_obj(0.45, 0.45, 25.5, 16, 15), pan=_obj(0.3, 0.6, 20, 7))
    prim.scene["slot"].mask_base = u
    assert TIPPED in prim.scene_check()
    n = len(prim.log)
    assert TIPPED in prim.reset_objects() and not [l for l, _ in prim.log[n:] if not l.startswith("scene check")]
    # read as tipped under the raised arm only (the arrange's look after a move): judged again from the park
    assert TIPPED in prim._arrange_look(False)
    look, seen = prim.env.look_again, []
    def once():  # dented at the first look, solid from the park
        prim.scene["slot"].mask_base = up if seen else u
        seen.append(1)
        return look()
    prim.env.look_again = once
    assert TIPPED not in prim._arrange_look(False) and len(seen) >= 2


def test_slot_width_grasp_never_at_the_usual_opening():
    """2026-12-16 eval: at 0.825 a tip came down on the slot's wall and flipped it. Across its width the slot is taken
    wide open first, then at 0.9; then by its end."""
    from types import SimpleNamespace
    from cloudgripper_wm import primitives as P
    fake = SimpleNamespace(open=0.825)
    grips = [g for _, _, g in P.Primitives._grasp_spots(fake, "slot", _obj(0.5, 0.5, 25.5, 16, 15))]
    assert 0.825 not in grips and grips[0] == P.WIDE_OPEN
    assert grips.index(P.SLOT_WALL_OPEN) > grips.index(P.WIDE_OPEN) and grips[-1] == P.SLOT_END_OPEN


def test_slot_given_up_goes_to_a_free_spot_and_is_never_dropped(prim):
    """2026-12-16 eval: the rope dragged under the slot blocked its lowering at the place and where it was taken, and
    the give-up dropped it from the top height onto its side. Now it is put down at a free spot; with none, it stays
    held at the top and `surprise` asks for a person."""
    for free in (True, False):
        prim.env.held.clear()
        prim.surprise = None
        prim.scene.clear()
        prim.scene.update(slot=_obj(0.35, 0.4, 25.5, 16, 15), pan=_obj(0.6, 0.6, 30, 7, 30))
        assert prim.grasp("slot") and prim.env.held == ["slot"]
        prim.scene["cube_blue"] = _obj(0.35, 0.4, 12, 10)  # where it was taken: blocked there too
        if not free:
            prim._free_spots = lambda others: iter(())
        prim.log.clear()
        assert not prim.place((0.6, 0.6))  # over the pan: the lowering is blocked
        labels = [l for l, _ in prim.log]
        assert not any("dropping" in l for l in labels), labels
        if free:
            assert "place: given up, to a free spot" in labels and prim.env.held == [] and prim.surprise is None
        else:
            assert prim.env.held == ["slot"] and "a person" in prim.surprise
            assert prim.env.unwrapped._target_pos[2] == 1.0
            del prim._free_spots
    prim.env.held.clear()  # the fixture's teardown


def test_pan_turns_on_from_the_end_of_the_gripper_range():
    """A pan whose handle clamp sits where the gripper's range ends (robot20: 171 deg, 9 short of a half turn) is
    turned on by a clamp from the range's other end, up to TURN_SKEW_DEG off square (2026-12-16 eval, roomy
    white_into_slot: pan on its place 80 deg off, clamp axis 156 deg; one 15 deg turn, then "no turn left" for good)."""
    import importlib.util
    from cloudgripper_wm import primitives as P
    here = Path(__file__).parent / "data/arrange"
    spec = importlib.util.spec_from_file_location("reset_replay", here.parents[1].parent / "scripts/debug/reset_replay.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    scene = rr.load_scene(here / "target_spread.npz")
    R = lambda d: np.array([[np.cos(np.radians(d)), -np.sin(np.radians(d))], [np.sin(np.radians(d)), np.cos(np.radians(d))]])
    top = 180 + float(np.interp(1.0, *zip(*cf.CELL20["ROT_LAG_DEG"])))
    assert top < 175, top  # the short range this is about
    for sign in (1, -1):  # turned on past the top of the range, and back past its bottom
        fp = np.asarray(scene["pan"].footprint_xy, float)
        o = fp.mean(0)
        _, u = P._pan_handle(fp)
        axis = (np.degrees(np.arctan2(u[1], u[0])) + 90) % 180  # the handle clamp's gripper axis
        scene["pan"].footprint_xy = before = (fp - o) @ R((top if sign > 0 else 0.0) - axis).T + o  # the clamp at the range's end
        tracker = SimpleNamespace(start=lambda b, t: scene, step=lambda b, t: scene, refresh=lambda b, t: scene)
        keep = {k: getattr(cf, k) for k in list(cf.CELL20) + ["_FRAME"]}
        RobotPool.configure(["robot20"])
        env = FilteredCloudGripperWrapper(CloudGripperEnv(use_mock=True, dwell_time=0, reset_dwell_time=0, max_delta=PLAY_MAX_DELTA), tracker=tracker)
        try:
            env.reset()
            p = P.Primitives(env)
            rr.follow(p, scene)
            for _ in range(3):  # as arrange: what is left of the turn again (the handle's angle is read to a few deg,
                # so the first may be the last few deg of the range, clamped square)
                got = P.turn_error_deg(before, scene["pan"].footprint_xy)
                if sign * got < 30:
                    p.turn("pan", sign * 45.0 - got)
                    p.goto("look", z=1.0)
            assert 30 < sign * got < 60, got
        finally:
            env.close()
            for k, v in keep.items():
                setattr(cf, k, v)
