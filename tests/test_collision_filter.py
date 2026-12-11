"""Collision filter rules on made-up scenes (cell 23 geometry). No GPU, no robot."""
from types import SimpleNamespace

import numpy as np

from cloudgripper_wm import collision_filter as cf

MM = cf.MM


def _obj(cx, cy, w_mm, h_mm, status="on_glass", on=None):
    a, b = w_mm / 2 * MM, w_mm / 2 * MM
    return SimpleNamespace(status=status, on=on, height_mm=h_mm,
                           footprint_xy=np.array([[cx - a, cy - b], [cx + a, cy - b], [cx + a, cy + b], [cx - a, cy + b]]))


def _pose(fx, fy, z=0.45):
    """Commanded pose that puts the fingers' midpoint at fx, fy."""
    return [fx - cf.TOOL_OFFSET[0], fy - cf.TOOL_OFFSET[1], z, 0.0, 1.0]


def test_rules():
    step = 0.025
    slot = dict(slot=_obj(0.5, 0.5, 20, 16))
    # nothing near: free
    assert cf.check(_pose(0.3, 0.3), _pose(0.3 + step, 0.3), slot).reason == "free"
    # into a free 16 mm object mid-glass: a push, allowed
    v = cf.check(_pose(0.5, 0.36), _pose(0.5, 0.36 + step), slot)
    assert v.allowed and v.pushed == ["slot"]
    # over a 10 mm cube at tip height 14 mm (z 0.45): no contact
    fx = 0.5 + cf.FINGER_SEP_MM / 2 * MM  # puts one finger in line with the cube (centred, the open fingers straddle it)
    assert cf.check(_pose(fx, 0.40), _pose(fx, 0.40 + step), dict(cube_blue=_obj(0.5, 0.5, 10, 10))).reason == "free"
    # ... but a cube stacked on the pan makes the pan 17 mm tall
    stack = dict(pan=_obj(0.5, 0.5, 20, 7), cube_blue=SimpleNamespace(status="stacked", on="pan", height_mm=10, footprint_xy=None))
    assert cf.check(_pose(0.5, 0.36), _pose(0.5, 0.36 + step), stack).pushed == ["pan"]

    # the same push with the slot against the frame (y1 = 0.873): blocked; away from the frame: allowed
    wall = dict(slot=_obj(0.5, 0.79, 20, 16))
    assert not cf.check(_pose(0.5, 0.65), _pose(0.5, 0.65 + step), wall).allowed
    v = cf.check(_pose(0.36, 0.79), _pose(0.36 + step, 0.79), wall)  # along the frame
    assert v.allowed and v.pushed == ["slot"], v.reason
    # a chain: the pushed slot touches a cube that is against the frame
    chain = dict(slot=_obj(0.5, 0.63, 20, 16), cube_white=_obj(0.5, 0.80, 10, 10))
    chain["slot"].footprint_xy[:, 1] += np.array([0, 0, 0.09, 0.09])  # stretch it to reach the cube
    v = cf.check(_pose(0.5, 0.49), _pose(0.5, 0.49 + step), chain)
    assert not v.allowed and "cube_white" in v.reason, v.reason

    # at z 0.25 (10.5 mm) the tips no longer clear a cube: travelling into it is a push
    assert cf.check(_pose(fx, 0.40, z=0.25), _pose(fx, 0.40 + step, z=0.25), dict(cube_blue=_obj(0.5, 0.5, 10, 10))).pushed == ["cube_blue"]
    # an unaccounted object blocks everything but going straight up (play_1 episode 4: the arm stayed down at the slot)
    lost = dict(cube_blue=SimpleNamespace(status="unaccounted", on=None, height_mm=10, footprint_xy=None))
    assert not cf.check(_pose(0.3, 0.3), _pose(0.3 + step, 0.3), lost).allowed
    assert not cf.check(_pose(0.3, 0.3, z=0.5), _pose(0.3, 0.3, z=0.2), lost).allowed
    assert cf.check(_pose(0.3, 0.3, z=0.2), _pose(0.3, 0.3, z=0.5), lost).allowed
    assert not cf.check(_pose(0.3, 0.3, z=0.2), _pose(0.3 + step, 0.3, z=0.5), lost).allowed
    # lost with a last known place (play_4, 2026-12-03): an obstacle there, LOST_TOP_MM tall, nothing else blocked
    for last in (np.array([[0.48, 0.48], [0.52, 0.48], [0.52, 0.52], [0.48, 0.52]]), np.array([[0.5, 0.5]])):
        lost = dict(cube_blue=SimpleNamespace(status="unaccounted", on=None, height_mm=10, footprint_xy=None, lost_xy=last))
        assert cf.check(_pose(0.3, 0.3), _pose(0.3 + step, 0.3), lost).allowed  # far away
        assert cf.check(_pose(0.3, 0.3, z=0.5), _pose(0.3, 0.3, z=0.2), lost).allowed
        assert not cf.check(_pose(0.5, 0.5, z=1.0), _pose(0.5, 0.5, z=0.3), lost).allowed  # down onto where it was
        assert cf.check(_pose(0.4, 0.5, z=1.0), _pose(0.6, 0.5, z=1.0), lost).allowed  # over it at the top height


def test_cube_on_the_slot():
    """How tall the slot is with a cube on it: in the notch 18.5 mm; not in it but at least half inside the slot's
    outline (tilted out of the channel's open end, 2026-12-01) 19.2 mm and grown; less, lying on it: 26 mm, grown."""
    for share, in_notch, top, grown in ((0.9, True, cf.NOTCH_STACK_TOP_MM, False), (0.72, False, cf.CHANNEL_STACK_TOP_MM, True),
                                        (0.3, False, 26.0, True)):
        sc = dict(slot=_obj(0.5, 0.5, 20, 16), cube_blue=SimpleNamespace(status="stacked", on="slot", height_mm=10, footprint_xy=None,
                                                                          in_notch=in_notch, notch_share=share))
        masks, tops = cf._obstacles(sc)
        assert np.isclose(tops["slot"], top) and (masks["slot"].sum() > cf._raster([sc["slot"].footprint_xy]).sum()) == grown


def test_heights():
    assert [cf.tip_mm(z) for z in (0.0, 0.5, 1.0)] == [6.0, 15.0, 22.0] and abs(cf.tip_mm(0.45) - 14.1) < 1e-9


def test_lowering():
    cube = dict(cube_blue=_obj(0.5, 0.5, 10, 10))
    fx = 0.5 + cf.FINGER_SEP_MM / 2 * MM  # fingers' midpoint that puts one finger over the cube
    assert not cf.check(_pose(fx, 0.5), _pose(fx, 0.5, z=0.0), cube).allowed
    # the open fingers go down around a cube: centred, at any angle
    assert cf.check(_pose(0.5, 0.5), _pose(0.5, 0.5, z=0.0), cube).allowed
    turned = dict(cube_blue=_obj(0.5, 0.5, 10, 10))
    c, r = np.array([0.5, 0.5]), np.sqrt(0.5) * np.array([[1, -1], [1, 1]])
    turned["cube_blue"].footprint_xy = (turned["cube_blue"].footprint_xy - c) @ r.T + c  # 45 deg
    assert cf.check(_pose(0.5, 0.5), _pose(0.5, 0.5, z=0.0), turned).allowed
    # ... 2 mm off centre along the gripper axis still fits, 3.5 mm does not
    assert cf.check(_pose(0.5 + 2 * MM, 0.5), _pose(0.5 + 2 * MM, 0.5, z=0.0), cube).allowed
    assert not cf.check(_pose(0.5 + 3.5 * MM, 0.5), _pose(0.5 + 3.5 * MM, 0.5, z=0.0), cube).allowed
    # ... and once down, moving sideways pushes the cube, which is allowed
    v = cf.check(_pose(0.5, 0.5, z=0.0), _pose(0.5 + 0.025, 0.5, z=0.0), cube)
    assert v.allowed and v.pushed == ["cube_blue"]
    assert cf.check(_pose(0.3, 0.3, z=0.0), _pose(0.3, 0.3), cube).allowed  # going up
    # lowering beside everything is free, and so is lowering a little while still clear of the cube below
    assert cf.check(_pose(0.3, 0.3), _pose(0.3, 0.3, z=0.0), cube).allowed
    assert cf.check(_pose(fx, 0.5, z=1.0), _pose(fx, 0.5, z=0.6), cube).allowed  # 16.4 mm over a 10 mm cube


def test_cell20_gripper_and_stray_cube():
    """Cell 20: the gripper command sets the tip spacing; opening is checked, closing is a grasp."""
    keep = {k: getattr(cf, k) for k in list(cf.CELL20) + ["_FRAME"]}
    cf.use_cell("robot20")
    try:
        x0, y0, x1, y1 = cf.GLASS
        at = lambda fx, fy, g, z=0.0: [fx - cf.TOOL_OFFSET[0] - cf.TOOL_OFFSET_TURNING[0], fy - cf.TOOL_OFFSET[1] - cf.TOOL_OFFSET_TURNING[1], z, 0.0, g]
        cube = lambda cx, cy: dict(cube_blue=_obj(cx, cy, 10, 10))
        # mid-glass: opening and closing in the air and beside a cube are free; closing around it is a grasp
        assert cf.check(at(0.5, 0.5, 0.1), at(0.5, 0.5, 0.825), cube(0.2, 0.2)).reason == "free"
        v = cf.check(at(0.5, 0.5, 0.825), at(0.5, 0.5, 0.1), cube(0.5, 0.5))
        assert v.allowed and v.pushed == ["cube_blue"]
        # opening with a cube just outside one tip pushes it: allowed mid-glass ...
        out = 0.5 + (cf.sep_mm(0.1) / 2 + cf.FINGER_MM[0] / 2 + 6) * MM
        v = cf.check(at(0.5, 0.5, 0.1), at(0.5, 0.5, 0.825), cube(out, 0.5))
        assert v.allowed and v.pushed == ["cube_blue"], v.reason
        # ... blocked when the frame is right behind the cube, and when the tip itself would open into the frame
        fx = x1 - 22 * MM
        v = cf.check(at(fx, 0.5, 0.1), at(fx, 0.5, 0.825), cube(x1 - 6 * MM, 0.5))
        assert not v.allowed and "opening" in v.reason, v.reason
        fx = x1 - 9 * MM
        assert "opening against the frame" in cf.check(at(fx, 0.5, 0.1), at(fx, 0.5, 0.825), {}).reason
        assert cf.check(at(fx, 0.5, 0.1, z=1.0), at(fx, 0.5, 0.825, z=1.0), {}).allowed  # above the frame: free
        # a normal grasp, start to end: down around the cube, close, up, down again holding it, sideways, let go
        c, g, held, got = cube(0.5, 0.5), (0.825, 0.1), [], []
        for p0, p1 in [(at(0.5, 0.5, g[0], 1.0), at(0.5, 0.5, g[0], 0.0)), (at(0.5, 0.5, g[0]), at(0.5, 0.5, g[1])),
                       (at(0.5, 0.5, g[1]), at(0.5, 0.5, g[1], 0.6)), (at(0.5, 0.5, g[1], 0.6), at(0.5, 0.5, g[1])),
                       (at(0.5, 0.5, g[1]), at(0.525, 0.5, g[1])), (at(0.5, 0.5, g[1]), at(0.5, 0.5, g[0]))]:
            v = cf.check(p0, p1, c, held)
            got.append((v.allowed, v.held))
            held = v.held
        assert got == [(True, [])] + [(True, ["cube_blue"])] * 4 + [(True, [])], got
        # ... and letting go of it is allowed right beside the frame, where opening onto a free cube is not
        fx = x1 - 22 * MM
        assert cf.check(at(fx, 0.5, 0.1), at(fx, 0.5, 0.825), cube(fx, 0.5), ["cube_blue"]).allowed
        # closed tips hovering over a cube overlap it like a grasp, but nothing was closed on it: no lowering,
        # also not after travelling there at a height the filter counts as contact
        hover = cf.check(at(0.47, 0.5, 0.1, 0.4), at(0.5, 0.5, 0.1, 0.4), c)
        assert hover.held == [] and not cf.check(at(0.5, 0.5, 0.1, 0.4), at(0.5, 0.5, 0.1, 0.2), c, hover.held).allowed
        # closed tips over a cube that is NOT between them (under one tip only): no lowering
        off = 0.5 + (cf.sep_mm(0.1) / 2 + 7) * MM
        assert not cf.check(at(0.5, 0.5, 0.1, 1.0), at(0.5, 0.5, 0.1), cube(off, 0.5)).allowed
        # a cube off the glass (seen only from above) is an obstacle where the top view puts it
        stray = dict(cube_white=SimpleNamespace(status="off_glass", on=None, height_mm=10, footprint_xy=None, inferred_xy=(0.5, 0.5)))
        assert not cf.check(at(0.5, 0.5, 0.1, z=1.0), at(0.5, 0.5, 0.1, z=0.3), stray).allowed
        assert cf.check(at(0.2, 0.2, 0.1, z=1.0), at(0.2, 0.2, 0.1, z=0.3), stray).allowed
        # a cube "stacked on the pan" may lean beside it: no lowering within a cube of the pan
        lean = dict(pan=_obj(0.5, 0.5, 20, 7), cube_blue=SimpleNamespace(status="stacked", on="pan", height_mm=10, footprint_xy=None))
        beside = 0.5 + (10 + 8) * MM
        assert not cf.check(at(0.5, beside, 0.1, z=1.0), at(0.5, beside, 0.1, z=0.0), lean).allowed
        # a cube carried over the slot near the frame: the tracker sees it "stacked on slot" (prim_12, 2026-11-26).
        # Held, it is no obstacle and does not grow the slot: carrying it there and letting go are allowed
        carried = dict(slot=_obj(x0 + 12 * MM, 0.5, 15, 16), cube_blue=SimpleNamespace(status="stacked", on="slot", height_mm=10, footprint_xy=None))
        over, there = at(0.3, 0.5, 0.1, z=1.0), at(x0 + 12 * MM, 0.5, 0.1, z=1.0)
        assert not cf.check(over, there, carried).allowed  # as it was: the slot taken as 26 mm tall and a cube wider
        v = cf.check(over, there, carried, ["cube_blue"])
        assert v.allowed and v.held == ["cube_blue"], v.reason
        assert cf.check(there, at(x0 + 12 * MM, 0.5, 0.825, z=1.0), carried, ["cube_blue"]).allowed
        # a held cube sits HELD_BELOW_MM lower than the tips (Kei, 2026-11-26: a carried cube pressed onto the slot's
        # edge): tips 2.3 mm above another cube are fine empty-handed, not with a cube between them
        other = dict(cube_white=_obj(0.5, 0.5, 10, 10), cube_blue=SimpleNamespace(status="stacked", on="cube_white", height_mm=10, footprint_xy=None))
        z = 0.5 * (12.3 - 0.6) / 12.9  # tips 12.3 mm up
        assert cf.check(at(0.5, 0.5, 0.1, z=1.0), at(0.5, 0.5, 0.1, z=z), dict(cube_white=other["cube_white"])).allowed
        v = cf.check(at(0.5, 0.5, 0.1, z=1.0), at(0.5, 0.5, 0.1, z=z), other, ["cube_blue"])
        assert not v.allowed and "lowering cube_blue onto cube_white" in v.reason, v.reason
        assert cf.check(at(0.5, 0.5, 0.1, z=1.0), at(0.5, 0.5, 0.1, z=0.5), other, ["cube_blue"]).allowed  # 2.9 mm above
        # hidden from both cameras by the gripper while held: not "unaccounted"
        assert cf.check(over, there, dict(cube_blue=SimpleNamespace(status="unaccounted", on=None, height_mm=10, footprint_xy=None)), ["cube_blue"]).allowed
    finally:
        for k, val in keep.items():
            setattr(cf, k, val)


def test_cell20_rotation_lag():
    """Cell 20 turns about 9 deg short past 90 deg (play_2, 2026-12-02): rot_for commands past it, the tips are drawn
    where the gripper really points."""
    keep = {k: getattr(cf, k) for k in list(cf.CELL20) + ["_FRAME"]}
    cf.use_cell("robot20")
    try:
        for deg in (0, 45, 89, 95, 162, 171):
            assert np.isclose(np.rad2deg(cf.turned(cf.rot_for(np.deg2rad(deg)))), deg, atol=0.2), deg
        assert cf.rot_for(np.deg2rad(162)) > 0.94  # play_2 episode 4 commanded 0.9 for a slot at 162 deg
        a, b = (q.mean(0) for q in cf.finger_polys([0.5, 0.5, 0.0, 0.9, 0.825]))
        assert np.isclose(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])) % 180, 153, atol=0.5)
    finally:
        for k, val in keep.items():
            setattr(cf, k, val)


def test_soft_objects_do_not_stop_lowering():
    """The rope (8 mm, soft): the tips may come down onto it when the caller says so (Kei, 2026-12-02); pushing it
    sideways is checked as always."""
    rope = dict(rope=_obj(0.5 + cf.sep_mm(1.0) / 2 * MM, 0.5, 8, 8))  # under one tip
    over, down = _pose(0.5, 0.5, z=1.0), _pose(0.5, 0.5, z=0.1)
    assert "lowering onto rope" in cf.check(over, down, rope).reason
    assert cf.check(over, down, rope, soft=("rope",)).allowed


def test_ignored_object_is_not_held_between_the_tips():
    """prim_46 (2026-12-02): a cube pushed out of the notch was passed as held, so the filter put it between the open
    tips and refused lowering them beside the pan ("lowering cube_white onto pan"). `ignore` drops it as an obstacle
    only."""
    states = dict(pan=_obj(0.5, 0.5, 10, 7), cube_white=SimpleNamespace(status="stacked", on="slot", height_mm=10, footprint_xy=None))
    over, down = _pose(0.5, 0.5, z=1.0), _pose(0.5, 0.5, z=0.1)  # the pan between the open tips, under neither
    assert "lowering cube_white onto pan" in cf.check(over, down, states, held=["cube_white"]).reason
    v = cf.check(over, down, states, ignore=("cube_white",))
    assert v.allowed and v.held == []


def test_tip_into_the_slots_notch():
    """An empty notch (Slot.stl: 13.5 mm between the end walls, floor 5 mm up) takes a tip down to just above its
    floor (Kei, 2026-12-11: the slot grasped by an end wall, one tip in the notch); not onto the floor, not onto a
    wall, and not with a cube in the notch."""
    a, b = 25.5 / 2 * MM, 15 / 2 * MM
    slot = SimpleNamespace(status="on_glass", on=None, height_mm=16.0, xy=np.array([0.5, 0.5]),
                           footprint_xy=np.array([[0.5 - a, 0.5 - b], [0.5 + a, 0.5 - b], [0.5 + a, 0.5 + b], [0.5 - a, 0.5 + b]]))
    zs = np.linspace(0, 1, 1001)
    z = next(float(q) for q in zs if cf.tip_mm(q) >= 7.5)  # tips 7.5 mm up
    fx = 0.5 + cf.FINGER_SEP_MM / 2 * MM  # one finger on the notch's centre, the other past the slot's end
    assert cf.check(_pose(fx, 0.5, z=1.0), _pose(fx, 0.5, z=z), dict(slot=slot)).allowed
    assert "slot" in cf.check(_pose(fx, 0.5, z=z), _pose(fx, 0.5, z=0.0), dict(slot=slot)).reason  # the floor
    wall = 0.5 + 9.75 * MM + cf.FINGER_SEP_MM / 2 * MM  # the finger on the far wall
    assert not cf.check(_pose(wall, 0.5, z=1.0), _pose(wall, 0.5, z=z), dict(slot=slot)).allowed
    cube = SimpleNamespace(status="stacked", on="slot", in_notch=True, height_mm=10.0, footprint_xy=None)
    assert not cf.check(_pose(fx, 0.5, z=1.0), _pose(fx, 0.5, z=z), dict(slot=slot, cube_white=cube)).allowed
