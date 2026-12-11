"""Naming logic of the perception module, on shape and colour numbers measured on cell 23 (2026-11-23). No GPU."""
import importlib.util

import numpy as np
import sys
from pathlib import Path

import pytest

# load the file directly: importing the package would pull in torch
_spec = importlib.util.spec_from_file_location(
    "scene_tracker", Path(__file__).resolve().parents[1] / "cloudgripper_wm/perception/scene_tracker.py")
st = importlib.util.module_from_spec(_spec)
sys.modules["scene_tracker"] = st
try:
    _spec.loader.exec_module(st)
except ImportError:  # torch or cv2 missing
    st = None
pytestmark = pytest.mark.skipif(st is None, reason="perception dependencies not installed")


def _cand(short, long, solidity, hsv, pieces=1):
    return dict(short=short, long=long, solidity=solidity, hsv=hsv, pieces=pieces)


def test_assign_inventory():
    cands = [
        _cand(52, 88, 0.96, (2, 168, 110)),     # slot
        _cand(69, 99, 0.90, (84, 87, 47)),      # pan
        _cand(37, 37, 0.97, (110, 110, 57)),    # blue cube
        _cand(34, 38, 0.98, (80, 14, 94)),      # white cube
        _cand(37, 37, 0.97, (75, 11, 50)),      # grey robot block of cube size: must be rejected
        _cand(105, 216, 0.34, (128, 39, 104)),  # rope: fits no rigid template
        _cand(34, 36, 0.96, (110, 110, 57), pieces=2),  # broken mask
    ]
    everything = {"cube_blue", "cube_white", "slot", "pan"}
    assert st.assign_inventory(cands, everything) == {"slot": 0, "pan": 1, "cube_blue": 2, "cube_white": 3}
    # only what is asked for is assigned, and an object that is not there stays unassigned
    assert st.assign_inventory(cands, {"cube_white"}) == {"cube_white": 3}
    assert st.assign_inventory(cands[:2], everything) == {"slot": 0, "pan": 1}
    # of two candidates for one name, the closer fit wins
    assert st.assign_inventory([_cand(40, 41, 0.96, (110, 110, 57)), cands[2]], everything) == {"cube_blue": 1}
    # a slot on its side fits no template (cell 23, 2026-11-24): the one red leftover of about its size is the slot
    side = _cand(65, 87, 0.91, (2, 177, 125))
    assert st.assign_inventory([cands[1], side, cands[2], cands[3]], everything) == {"pan": 0, "slot": 1, "cube_blue": 2, "cube_white": 3}
    assert st.assign_inventory([side, side], everything) == {}                               # two such leftovers: no guess
    assert st.assign_inventory([_cand(20, 30, 0.9, (2, 177, 125))], everything) == {}        # red but far too small


def test_top_cube_name():
    assert st._top_cube_name((109, 240, 142)) == "cube_blue"
    assert st._top_cube_name((44, 31, 216)) == "cube_white"
    assert st._top_cube_name((1, 201, 236)) is None    # the slot's red
    assert st._top_cube_name((114, 218, 100)) is None  # the blue frame in shade
    assert st._top_cube_name((110, 237, 110), in_container=True) == "cube_blue"  # tilted in the slot, in shade


def test_rope_one_piece():
    m = np.zeros((100, 100), bool)
    m[10:20, 10:80] = True   # the rope, 700 px
    m[60:64, 60:64] = True   # a patch on the rail
    one = st.one_piece(m, 1000)
    assert one.sum() == 700 and not one[60:64, 60:64].any()
    assert not st.one_piece(m, 500).any()                          # larger than a rope can be: not the rope
    assert not st.one_piece(np.zeros((5, 5), bool), 10).any()


def test_cube_hidden_from_below_keeps_its_place():
    """prim_22 (2026-11-26): the open tips over the white cube hid it from below; it became "off_glass" (a 30 mm,
    16 mm tall obstacle) and the grasp was refused. Unmoved in the top view, it stays where it was."""
    from types import SimpleNamespace
    tr = st.SceneTracker.__new__(st.SceneTracker)
    tr.base, tr.top = SimpleNamespace(masks={}), SimpleNamespace(masks={})
    tr._top_sat, tr._top_hsv, tr.H = None, np.zeros((720, 1280, 3), np.uint8), np.eye(3)
    tr._px_to_xy = lambda pts: np.asarray(pts, float).reshape(-1, 2) / 1000
    tr.states = {n: st.ObjectState(n, "unaccounted") for n in st.INVENTORY}

    def sq(shape, y, x, k):
        m = np.zeros(shape, bool)
        m[y:y + k, x:x + k] = True
        return m

    def see(base_y, top_y):
        tr.base.masks["cube_white"] = sq((480, 640), 200, 300, 32) if base_y else np.zeros((480, 640), bool)
        tr.top.masks["cube_white"] = sq((720, 1280), top_y, 600, 40)
        return tr._update()["cube_white"]
    s0 = see(True, 400)
    assert s0.status == "on_glass"
    s1 = see(False, 404)  # hidden from below, top view about the same: kept, same footprint
    assert s1.status == "on_glass" and np.allclose(s1.footprint_xy, s0.footprint_xy)
    # the fingers cover most of its top (play_1 episode 3): the visible part moved 14 px but lies where it was: kept
    tr.top.masks["cube_white"] = sq((720, 1280), 400, 600, 40) & (np.arange(1280) < 612)[None, :]
    assert tr._update()["cube_white"].status == "on_glass"
    assert see(False, 410).status == "on_glass"
    assert see(False, 416).status != "on_glass"  # crept 16 px from where it was last seen from below: no longer trusted
    assert see(False, 300).status != "on_glass"  # lifted


def test_cube_in_the_notch_hidden_from_above_stays():
    """play_1 episode 2 (2026-11-27): the arm over the slot hid the blue cube in its notch from the top camera, the only
    one that sees it there; it became "unaccounted" and the filter stopped the push. While the slot is seen from below
    it stays in the notch and moves with the slot; without the slot, nothing is assumed."""
    from types import SimpleNamespace
    tr = st.SceneTracker.__new__(st.SceneTracker)
    tr.base, tr.top = SimpleNamespace(masks={}), SimpleNamespace(masks={})
    tr._top_sat, tr._top_hsv, tr.H = None, np.zeros((720, 1280, 3), np.uint8), np.eye(3)
    tr._px_to_xy = lambda pts: np.asarray(pts, float).reshape(-1, 2) / 1000
    tr.states = {n: st.ObjectState(n, "unaccounted") for n in st.INVENTORY}

    def sq(shape, y, x, h, w=None):
        m = np.zeros(shape, bool)
        m[y:y + h, x:x + (w or h)] = True
        return m
    tr.base.masks["slot"] = sq((480, 640), 200, 300, 56, 86)
    tr.top.masks.update(slot=sq((720, 1280), 360, 560, 80, 110), cube_blue=sq((720, 1280), 380, 590, 40))
    s0 = tr._update()["cube_blue"]
    assert s0.status == "stacked" and s0.on == "slot" and s0.in_notch
    tr.base.masks["slot"] = sq((480, 640), 200, 300, 56, 86)
    tr.top.masks["cube_blue"] = np.zeros((720, 1280), bool)  # the arm over the slot
    s1 = tr._update()["cube_blue"]
    assert s1.status == "stacked" and s1.in_notch and s1.inferred_xy == s0.inferred_xy
    # pictures that see little of it elsewhere (the arm over the slot hides most of it and the walls): kept, however
    # many (play_1 episode 15: the park over the slot read it as lying on the slot and the filter held the arm there)
    tr.top.masks["cube_blue"] = sq((720, 1280), 600, 900, 30)  # 900 px: under NOTCH_SEEN_FRAC of a whole cube
    for _ in range(3):
        s = tr._update()["cube_blue"]
        assert s.status == "stacked" and s.in_notch and not s.doubt
    # one clear picture puts it elsewhere (the arm near the slot): kept, in doubt; a second one in a row is believed
    tr.top.masks["cube_blue"] = sq((720, 1280), 600, 900, 60)
    s2 = tr._update()["cube_blue"]
    assert s2.status == "stacked" and s2.in_notch and s2.doubt
    assert not tr._update()["cube_blue"].in_notch
    # back in the notch, then hidden while the slot is pushed (play_1 episode 4): it moves with the slot
    tr.top.masks["cube_blue"] = sq((720, 1280), 380, 590, 40)
    assert tr._update()["cube_blue"].in_notch
    tr.top.masks["cube_blue"] = np.zeros((720, 1280), bool)
    tr.base.masks["slot"] = sq((480, 640), 260, 300, 56, 86)
    s3 = tr._update()["cube_blue"]
    assert s3.status == "stacked" and s3.in_notch and s3.inferred_xy[1] > s0.inferred_xy[1] + 0.05  # 60 px on
    tr.base.masks["slot"] = np.zeros((480, 640), bool)  # the slot not seen either: nothing is assumed
    assert tr._update()["cube_blue"].status == "unaccounted"


def test_seated_cube_ignores_a_base_view_lookalike():
    """play_4 episode 13 (2026-12-03): the white cube sat in the notch; its base-view mask jumped onto the blue cube
    held in the gripper and it became "on_glass" there. While the top view still has it inside the slot, it stays in
    the notch and its base mask is dropped; once the top view has it out of the slot, the base view counts again."""
    from types import SimpleNamespace
    tr = st.SceneTracker.__new__(st.SceneTracker)
    tr.base, tr.top = SimpleNamespace(masks={}), SimpleNamespace(masks={})
    tr._top_sat, tr._top_hsv, tr.H = None, np.zeros((720, 1280, 3), np.uint8), np.eye(3)
    tr._px_to_xy = lambda pts: np.asarray(pts, float).reshape(-1, 2) / 1000
    tr.states = {n: st.ObjectState(n, "unaccounted") for n in st.INVENTORY}

    def sq(shape, y, x, h, w=None):
        m = np.zeros(shape, bool)
        m[y:y + h, x:x + (w or h)] = True
        return m
    tr.base.masks["slot"] = sq((480, 640), 200, 300, 56, 86)
    tr.top.masks.update(slot=sq((720, 1280), 360, 560, 80, 110), cube_white=sq((720, 1280), 380, 590, 40))
    assert tr._update()["cube_white"].in_notch
    tr.base.masks["cube_white"] = sq((480, 640), 100, 100, 32)  # a cube-like square elsewhere from below
    s = tr._update()["cube_white"]
    assert s.status == "stacked" and s.in_notch and "cube_white" not in tr.base.masks
    tr.top.masks["cube_white"] = sq((720, 1280), 600, 900, 40)  # out of the slot in the top view (twice: doubt)
    tr._update()
    tr.base.masks["cube_white"] = sq((480, 640), 100, 100, 32)
    assert tr._update()["cube_white"].status == "on_glass"


def test_cube_on_the_pan_hidden_from_above_stays():
    """play_4 episode 45 (2026-12-03): the white cube on the pan; lifting the blue cube out of the slot in front of it,
    the arm hid it from above (the pan hides it from below) and it became "unaccounted", which blocked every move.
    While the pan is seen from below it stays on the pan and moves with it."""
    from types import SimpleNamespace
    tr = st.SceneTracker.__new__(st.SceneTracker)
    tr.base, tr.top = SimpleNamespace(masks={}), SimpleNamespace(masks={})
    tr._top_sat, tr._top_hsv, tr.H = None, np.zeros((720, 1280, 3), np.uint8), np.eye(3)
    tr._px_to_xy = lambda pts: np.asarray(pts, float).reshape(-1, 2) / 1000
    tr.states = {n: st.ObjectState(n, "unaccounted") for n in st.INVENTORY}

    def sq(shape, y, x, h, w=None):
        m = np.zeros(shape, bool)
        m[y:y + h, x:x + (w or h)] = True
        return m
    tr.base.masks["pan"] = sq((480, 640), 200, 300, 70)
    tr.top.masks.update(pan=sq((720, 1280), 400, 560, 60, 110), cube_white=sq((720, 1280), 370, 590, 40))
    s0 = tr._update()["cube_white"]
    assert s0.status == "stacked" and s0.on == "pan"
    tr.top.masks.pop("cube_white")  # the arm over it
    s1 = tr._update()["cube_white"]
    assert s1.status == "stacked" and s1.on == "pan" and np.allclose(s1.inferred_xy, s0.inferred_xy)
    tr.base.masks["pan"] = sq((480, 640), 230, 300, 70)  # the pan moved 30 px: the cube with it
    s2 = tr._update()["cube_white"]
    assert s2.status == "stacked" and np.isclose(s2.inferred_px[1], s0.inferred_px[1] + 30)
    tr.base.masks["pan"] = np.zeros((480, 640), bool)  # the pan not seen either: nothing is assumed
    assert tr._update()["cube_white"].status == "unaccounted"


def test_handoff_updates_only_after_a_prompt():
    """play_1 episode 6: _handoff ended every step with a second status update of the same pictures, which believed a
    notch cube the first update had doubted; the slot grew by a cube and a push was refused."""
    tr = st.SceneTracker.__new__(st.SceneTracker)
    tr.states = {n: st.ObjectState(n, "on_glass") for n in st.INVENTORY}
    calls = []
    tr._update = lambda: calls.append(1)
    tr._handoff(None)
    assert calls == []


def test_cube_in_the_notch_far_wall_found_at_any_distance(monkeypatch):
    """play_1 episode 13 (2026-11-30): seen near the camera, the slot's top-view mask was the near wall alone and the
    far wall ~90 px away, beyond NOTCH_RED_REACH_PX: the seated cube scored 0.60 and the collection stopped. The far
    wall's red is searched within NOTCH_REACH_CUBES of the cube's sides too."""
    from types import SimpleNamespace
    tr = st.SceneTracker.__new__(st.SceneTracker)
    tr.base, tr.top = SimpleNamespace(masks={}), SimpleNamespace(masks={})
    tr._top_sat, tr._top_hsv, tr.H = None, np.zeros((720, 1280, 3), np.uint8), np.eye(3)
    tr._px_to_xy = lambda pts: np.asarray(pts, float).reshape(-1, 2) / 1000
    tr.states = {n: st.ObjectState(n, "unaccounted") for n in st.INVENTORY}
    m = lambda shape, y, x, h, w: np.pad(np.ones((h, w), bool), ((y, shape[0] - y - h), (x, shape[1] - x - w)))
    tr.base.masks["slot"] = m((480, 640), 200, 300, 56, 86)
    tr.top.masks.update(slot=m((720, 1280), 360, 680, 80, 30), cube_blue=m((720, 1280), 366, 609, 68, 68))  # near wall only
    tr._top_hsv[360:440, 560:595] = (2, 220, 200)  # the far wall: slot red, 85 px from the near wall's mask
    s = tr._update()["cube_blue"]
    assert s.status == "stacked" and s.on == "slot" and s.in_notch
    monkeypatch.setattr(st, "NOTCH_REACH_CUBES", 0.0)  # the old fixed 60 px
    tr.states = {n: st.ObjectState(n, "unaccounted") for n in st.INVENTORY}
    assert not tr._update()["cube_blue"].in_notch


def test_cube_under_the_rope_over_the_slot():
    """prim_39 (robot, 2026-12-02): the rope put onto the slot lay along the notch over the blue cube; from a fresh
    start neither view saw the cube, it was "unaccounted" and the filter blocked every move. Seen nowhere while the
    rope lies over the slot, a cube is in the notch (only there is it low enough to hide under the rope); without the
    rope over the slot nothing is assumed."""
    from pathlib import Path
    from types import SimpleNamespace
    z = np.load(Path(__file__).parent / "data/scenes/prim39_rope_over_cube.npz", allow_pickle=True)
    tr = st.SceneTracker.__new__(st.SceneTracker)
    tr.base, tr.top = SimpleNamespace(masks={}), SimpleNamespace(masks={})
    tr._top_sat, tr._top_hsv, tr.H = None, np.zeros((720, 1280, 3), np.uint8), np.eye(3)
    tr._px_to_xy = lambda pts: np.asarray(pts, float).reshape(-1, 2) / 1000
    tr.states = {n: st.ObjectState(n, "unaccounted") for n in st.INVENTORY}
    for k in z.files:
        if ".mask_" in k:
            n, view = k.split(".mask_")
            shape = (480, 640) if view == "base" else (720, 1280)
            (tr.base if view == "base" else tr.top).masks[n] = np.unpackbits(z[k])[: shape[0] * shape[1]].reshape(shape).astype(bool)
    s = tr._update()["cube_blue"]
    assert s.status == "stacked" and s.on == "slot" and s.in_notch
    tr.states = {n: st.ObjectState(n, "unaccounted") for n in st.INVENTORY}
    tr.top.masks["rope"] = np.zeros((720, 1280), bool)
    assert tr._update()["cube_blue"].status == "unaccounted"


def test_cube_in_the_notch_beside_the_pan():
    """play_2 episode 3 (robot, 2026-12-02): the white cube sat in the slot's notch, the pan right in front of the slot
    in the top view; the cube's outline touched more of the pan than of the slot's walls, it read as on the pan, and
    cube_off_pan was drawn. Inside the slot's outline, a cube is in the notch."""
    from pathlib import Path
    from types import SimpleNamespace
    import cv2
    d = st.load_states(Path(__file__).parent / "data/scenes/play2_ep03_state.npz")
    tr = st.SceneTracker.__new__(st.SceneTracker)
    tr.base, tr.top = SimpleNamespace(masks={}), SimpleNamespace(masks={})
    top = cv2.imread(str(Path(__file__).parent / "data/scenes/play2_ep03_top.jpg"))
    tr._top_sat, tr._top_hsv, tr.H = None, cv2.cvtColor(top, cv2.COLOR_BGR2HSV), np.eye(3)
    tr._px_to_xy = lambda pts: np.asarray(pts, float).reshape(-1, 2) / 1000
    tr.states = {n: st.ObjectState(n, "unaccounted") for n in st.INVENTORY}
    for n, s in d.items():
        for view, stream in (("base", tr.base), ("top", tr.top)):
            if s.get(f"mask_{view}") is not None:
                stream.masks[n] = s[f"mask_{view}"]
    s = tr._update()["cube_white"]
    assert s.status == "stacked" and s.on == "slot" and s.in_notch


def test_top_track_that_left_its_object_is_found():
    """play_4 episodes 85-90 (2026-12-04): the slot's top-view mask sat on the parked gripper's red cable, 250 px above
    the slot; the white cube in the notch touched nothing from above and read as "off_glass". A top mask far from where
    the base view puts the object is re-prompted there."""
    from types import SimpleNamespace
    tr = st.SceneTracker.__new__(st.SceneTracker)
    tr.H = np.eye(3)
    m = lambda shape, y, x, h: np.pad(np.ones((h, h), bool), ((y, shape[0] - y - h), (x, shape[1] - x - h)))
    tr.base = SimpleNamespace(masks=dict(slot=m((480, 640), 300, 300, 60)))
    tr.top = SimpleNamespace(masks=dict(slot=m((720, 1280), 290, 300, 60)))
    assert tr._top_box_if_drifted("slot") is None
    tr.top.masks["slot"] = m((720, 1280), 40, 300, 60)
    box = tr._top_box_if_drifted("slot")
    assert box is not None and box[0] < 300 < box[2] and box[1] < 330 < box[3]


def test_handoff_finds_a_cube_read_as_on_the_slot():
    """play_4 episodes 96 and 128 (2026-12-04): the white cube on the glass beside the slot, lost from below, touched
    the slot from above and read as "stacked" on it (26 mm) until the next park, and blocked the park. A stacked cube
    outside the notch is prompted from below too, and a 34 x 42 px mask (a side seen off the image centre) is kept."""
    import contextlib
    from types import SimpleNamespace
    tr = st.SceneTracker.__new__(st.SceneTracker)
    tr.H, tr._tried, tr._ctx = np.eye(3), {}, contextlib.nullcontext
    tr.x0, tr.y0, tr.x1, tr.y1 = 100, 50, 600, 450
    prompts, removed, updates = [], [], []
    mask = np.zeros((480, 640), bool); mask[200:242, 300:334] = True
    tr.base = SimpleNamespace(n=10, add=lambda n, points: prompts.append((n, points[0])), track=lambda: {"cube_white": mask},
                              remove=removed.append)
    tr._update = lambda: updates.append(1)
    top = np.zeros((720, 1280), bool); top[210:230, 305:325] = True
    tr.states = {n: st.ObjectState(n, "on_glass") for n in st.INVENTORY}
    tr.states["cube_white"] = st.ObjectState("cube_white", "stacked", on="slot", mask_top=top)
    grey = np.full((480, 640, 3), 140, np.uint8)  # the white cube from below: grey, unsaturated
    tr._handoff(grey)
    assert [n for n, _ in prompts] == ["cube_white"] and removed == [] and updates == [1]
    tr.states["cube_white"].in_notch, tr._tried = True, {}  # in the notch the slot hides it: not prompted
    tr._handoff(grey)
    assert len(prompts) == 1


def test_cube_on_an_object_lost_from_above():
    """diag_1 episode 50 (2026-12-08): the pan under the blue cube was gone from the top view; nothing lay under the
    cube from above, it read "off_glass" and the collection stopped. An object lost from above that lies under it from
    below is what it sits on; with nothing there it stays off the glass."""
    from types import SimpleNamespace
    tr = st.SceneTracker.__new__(st.SceneTracker)
    tr.base, tr.top = SimpleNamespace(masks={}), SimpleNamespace(masks={})
    tr._top_sat, tr._top_hsv, tr.H = None, np.zeros((720, 1280, 3), np.uint8), np.eye(3)
    tr._px_to_xy = lambda pts: np.asarray(pts, float).reshape(-1, 2) / 1000
    tr.states = {n: st.ObjectState(n, "unaccounted") for n in st.INVENTORY}

    def sq(shape, y, x, h):
        m = np.zeros(shape, bool)
        m[y:y + h, x:x + h] = True
        return m
    tr.base.masks["pan"] = sq((480, 640), 200, 300, 70)  # seen from below only
    tr.top.masks["cube_blue"] = sq((720, 1280), 250, 310, 40)  # over it
    s = tr._update()["cube_blue"]
    assert s.status == "stacked" and s.on == "pan"
    tr.top.masks["cube_blue"] = sq((720, 1280), 400, 500, 40)  # far from it
    assert tr._update()["cube_blue"].status == "off_glass"
