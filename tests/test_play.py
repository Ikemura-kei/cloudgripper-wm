"""Play collection (cloudgripper_wm/play.py) on the mock robot: episodes and their files, the conversion to Lance, a
surprise that brings a self-check, the stops."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm.envs.cloudgripper_env import CloudGripperEnv
from cloudgripper_wm.envs.constants import PLAY_MAX_DELTA
from cloudgripper_wm.envs.filtered_wrapper import FilteredCloudGripperWrapper
from cloudgripper_wm.envs.robot_pool import RobotPool
from cloudgripper_wm.play import Recorder, collect
from cloudgripper_wm.primitives import PARK, Primitives


def _obj(x, y, w_mm, h_mm, l_mm=None):
    a, b = w_mm / 2 * cf.MM, (l_mm or w_mm) / 2 * cf.MM
    return SimpleNamespace(status="on_glass", on=None, xy=(x, y), height_mm=h_mm, inferred_xy=None, mask_base=None, mask_top=None,
                           footprint_xy=np.array([[x - a, y - b], [x + a, y - b], [x + a, y + b], [x - a, y + b]]))


@pytest.fixture
def setup(tmp_path):
    keep = {k: getattr(cf, k) for k in list(cf.CELL20) + ["_FRAME"]}
    scene = dict(cube_blue=_obj(0.4, 0.4, 15, 15), cube_white=_obj(0.5, 0.6, 15, 15), slot=_obj(0.6, 0.4, 15, 16, 25.5),
                 pan=_obj(0.3, 0.6, 20, 7), rope=_obj(0.45, 0.25, 60, 8, 8))
    tracker = SimpleNamespace(start=lambda b, t: scene, step=lambda b, t: scene, refresh=lambda b, t: scene)
    RobotPool.configure(["robot20"])
    env = FilteredCloudGripperWrapper(CloudGripperEnv(use_mock=True, dwell_time=0, reset_dwell_time=0, max_delta=PLAY_MAX_DELTA), tracker=tracker)
    env.reset()
    rec = Recorder(env, tmp_path)
    prim = Primitives(env, on_step=rec.step)
    yield prim, rec, scene, tmp_path
    env.close()
    for k, val in keep.items():
        setattr(cf, k, val)


def test_collect(setup):
    prim, rec, scene, out = setup
    calls = []
    def check(p, ref=None, out=None, record=False):  # self_check's signature: a folder passed as `ref` would be a bug
        assert ref is None and out is not None
        Path(out).mkdir(parents=True)
        calls.append(Path(out).name)
        return "pass", ["ok"]
    assert collect(prim, rec, out, 2, np.random.default_rng(1), check=check) == "done" and calls == ["000_a"]
    eps = sorted((out / "episodes").glob("ep_*"))
    assert [e.name for e in eps] == ["ep_00000", "ep_00001"]
    frames = 0
    for ep in eps:
        z = np.load(ep / "steps.npz")
        n = len(z["action"])
        assert 0 < n and z["state"].shape == (n + 1, 5) and z["action"].shape == (n, 5)
        assert len(list((ep / "frames").glob("*_top.jpg"))) == n + 1 == len(list((ep / "states").glob("*.npz"))) == len(list((ep / "frames").glob("*_base_rect.jpg")))
        diag = [json.loads(l) for l in (ep / "diag.jsonl").read_text().splitlines()]
        assert sum(not d["blocked"] for d in diag) == n and all(d["verdict"] and len(d["executed"]) == 5 for d in diag)
        frames += n + 1
    events = [json.loads(l)["event"] for l in (out / "session.jsonl").read_text().splitlines()]
    assert events.count("episode") == 2 and events.count("episode_end") == 2 and "stop" not in events


    # a surprise brings a self-check before the next episode
    push = prim.push
    prim.random_primitive = lambda rng: ("push", ("cube_blue", (1.0, 0.0), 10.0))
    prim.push = lambda *a: (setattr(prim, "surprise", "test"), push(*a))[1]
    calls.clear()
    assert collect(prim, rec, out, 2, np.random.default_rng(2), check=check) == "done" and calls == ["001_a", "002_a"]
    # a self-check that fails twice stops, arm up and gripper open
    assert collect(prim, rec, out, 1, np.random.default_rng(3), check=lambda p, ref=None, out=None: ("fail", ["bad"])).startswith("self-check failed twice")
    assert prim.u._target_pos[2] == 1.0 and np.isclose(prim.u._target_pos[4], prim.open)
    # an object the reset cannot bring away from the frame (the mock scene does not move): logged, play goes on
    scene["cube_white"] = _obj(cf.GLASS[0] + 5 * cf.MM, 0.6, 15, 15)
    assert collect(prim, rec, out, 1, np.random.default_rng(5), check=check) == "done"
    assert json.loads((out / "session.jsonl").read_text().splitlines()[-1])["event"] == "episode_end"
    # a scene the reset cannot fix stops before the episode
    scene["pan"] = SimpleNamespace(status="unaccounted", on=None, height_mm=7, inferred_xy=None, footprint_xy=None)
    n = len(list((out / "episodes").glob("ep_*")))
    assert collect(prim, rec, out, 1, np.random.default_rng(4), check=check).startswith("scene not fit after a reset")
    assert len(list((out / "episodes").glob("ep_*"))) == n
    # a step the filter blocked is in diag.jsonl only (Kei: zero action, unchanged scene)
    rec.start(99)
    assert not prim.goto("test: blocked (the pan is unaccounted for)", z=0.9)
    assert rec.end() == 0 and len(list((out / "episodes/ep_00099/frames").glob("*_top.jpg"))) == 1
    assert [json.loads(l)["blocked"] for l in (out / "episodes/ep_00099/diag.jsonl").read_text().splitlines()] == [True]


def test_play_to_lance(tmp_path):
    """Frames and steps.npz to a Lance dataset; an episode without steps.npz (interrupted) is skipped."""
    pytest.importorskip("lancedb")  # stable-worldmodel's data extra: in the script's own uv environment, not the parent venv
    import cv2
    for e, n in ((0, 3), (1, 2), (2, 0)):
        d = tmp_path / "episodes" / f"ep_{e:05d}" / "frames"
        d.mkdir(parents=True)
        for i in range(n + 1):
            cv2.imwrite(str(d / f"{i:04d}_top.jpg"), np.full((72, 128, 3), 40 * i, np.uint8))
            cv2.imwrite(str(d / f"{i:04d}_base_rect.jpg"), np.full((48, 64, 3), 40 * i, np.uint8))
        if e < 2:
            np.savez(d.parent / "steps.npz", state=np.zeros((n + 1, 5), np.float32), action=np.ones((n, 5), np.float32))
    spec = importlib.util.spec_from_file_location("p2l", Path(__file__).parents[1] / "scripts/data/play_to_lance.py")
    p2l = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p2l)
    p2l.convert(str(tmp_path / "train.lance"), [tmp_path])
    import lance
    t = lance.dataset(str(tmp_path / "train.lance")).to_table()
    assert t.num_rows == 4 + 3 and {"pixels", "pixels_base", "state", "action"} <= set(t.column_names)


def test_collect_uses_the_real_self_check_signature(setup, monkeypatch):
    """The default check is self_check.self_check: called with the output folder by name, against the reference in git."""
    prim, rec, scene, out = setup
    import cloudgripper_wm.self_check as sc
    seen = {}
    monkeypatch.setattr(sc, "self_check", lambda p, ref=None, out=None, record=False: (seen.update(ref=ref, out=out), ("fail", ["x"]))[1])
    collect(prim, rec, out, 1, np.random.default_rng(0))
    assert seen["ref"] is None and str(seen["out"]).endswith("self_checks/000_b")


def test_unfit_scene_is_saved(setup):
    """A scene the check finds unfit is saved before the reset, and again after one that leaves problems: cases for
    scripts/debug/reset_replay.py (Kei, 2026-11-30: the reset must work by itself)."""
    prim, rec, scene, out = setup
    scene["pan"] = SimpleNamespace(status="unaccounted", on=None, height_mm=7, inferred_xy=None, footprint_xy=None)
    collect(prim, rec, out, 1, np.random.default_rng(4), check=lambda p, ref=None, out=None: ("pass", ["ok"]))
    assert sorted(p.name for p in (out / "reset_scenes").glob("*.npz")) == ["ep_00000_after.npz", "ep_00000_before.npz"]


def test_cover_and_shape_episodes(setup):
    """Kei, 2026-12-04: coverage / shape episodes, recorded like play; cover goes to the least-visited cells."""
    from cloudgripper_wm import cover as cv
    prim, rec, scene, out = setup
    check = lambda p, ref=None, out=None: (Path(out).mkdir(parents=True), ("pass", ["ok"]))[1]
    for kind in ("cover", "shape"):
        assert collect(prim, rec, out, 2, np.random.default_rng(7), check=check, kind=kind) == "done"
    eps = sorted((out / "episodes").glob("ep_*"))
    assert len(eps) == 4
    events = [json.loads(l) for l in (out / "session.jsonl").read_text().splitlines()]
    segs = [e for e in events if e["event"] in ("cover", "shape")]
    assert [e["event"] for e in segs] == ["cover", "cover", "shape", "shape"] and all(e["steps"] > 0 for e in segs)
    for ep in eps:
        z = np.load(ep / "steps.npz")
        assert z["state"].shape == (len(z["action"]) + 1, 5) and len(z["action"]) >= cv.SEGMENT_STEPS - 1
        assert np.all(np.abs(z["action"][:, :2]) <= 0.1 + 1e-6)  # play's step limit
    # the coverage episodes reach more cells than the play-like start alone would: low z and both x halves
    st = np.concatenate([np.load(e / "steps.npz")["state"] for e in eps[:2]])
    assert st[:, 2].min() < 0.5 and st[:, 0].min() < 0.4 and st[:, 0].max() > 0.6
    # least visited first: an empty grid but one cell targets the others
    occ = cv.Occupancy((0.05, 0.95), (0.05, 0.95))
    occ.counts[:] = 5
    occ.counts[0, 5, 3] = 0
    assert occ.cell(occ.target(np.random.default_rng(0))) == (0, 5, 3)
    for kind in cv.SHAPES:  # shapes stay in the workspace, points close enough for one step each
        pts = cv.shape_points(kind, np.random.default_rng(1), (0.05, 0.95), (0.05, 0.95))
        assert pts[:, :2].min() >= 0.05 - 1e-9 and pts[:, :2].max() <= 0.95 + 1e-9 and 0 <= pts[:, 2].min()
        if kind != "box":
            assert np.abs(np.diff(pts[:, :2], axis=0)).max() <= 0.1


def test_diag_episodes(setup):
    """Kei, 2026-12-07: diagonal passes; 1-2 primitives in every third episode only; each step's largest axis uniform
    over the env's full limit (not play's smaller steps); paths stay in the arm's range, ends near opposite corners."""
    from cloudgripper_wm import cover as cv
    prim, rec, scene, out = setup
    check = lambda p, ref=None, out=None: (Path(out).mkdir(parents=True, exist_ok=True), ("pass", ["ok"]))[1]
    assert collect(prim, rec, out, 3, np.random.default_rng(3), check=check, kind="diag") == "done"
    events = [json.loads(l) for l in (out / "session.jsonl").read_text().splitlines()]
    assert [e["primitives"] for e in events if e["event"] == "episode"][:2] == [0, 0]
    assert 1 <= [e["primitives"] for e in events if e["event"] == "episode"][2] <= 2
    assert all(e["passes"] >= 1 for e in events if e["event"] == "diag")
    acts = np.concatenate([np.load(e / "steps.npz")["action"] for e in sorted((out / "episodes").glob("ep_*"))[:2]])
    share = (np.abs(acts[:, :3]) / np.asarray(prim.u.max_delta)[:3]).max(1)
    share = share[share > 1e-6]
    assert share.max() <= 1 + 1e-5 and share.max() > 0.9 and np.median(share) > 0.35  # spread over the full range
    lo, hi = prim.u._x_range, prim.u._y_range
    for seed in range(20):
        path = cv.diag_path(np.random.default_rng(seed), lo, hi)
        assert path[:, 0].min() >= lo[0] - 1e-9 and path[:, 0].max() <= lo[1] + 1e-9
        assert np.abs(path[-1, :2] - path[0, :2]).min() >= (hi[1] - hi[0]) - 2 * cv.DIAG_INSET - 1e-9  # opposite corners


@pytest.mark.parametrize("layout,name", [("robot20", "blue_next_to_rope"), ("robot20", "push_slot"),
                                         ("robot20_roomy", "reach"), ("robot20_roomy", "rearrange")])
def test_task_demos(tmp_path, layout, name):
    """Kei, 2026-12-08: seen-task demos from the shared start layout (cloudgripper_wm/task_layouts/robot20): each demo
    an arrange episode and then the task episode, both recorded; the goal checked afterwards (the mock scene follows
    the carry and the push as reset_replay predicts them)."""
    from cloudgripper_wm import seen_tasks
    here = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("reset_replay", here / "scripts/debug/reset_replay.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    keep = {k: getattr(cf, k) for k in list(cf.CELL20) + ["_FRAME"]}
    task = seen_tasks.load(here / f"cloudgripper_wm/task_layouts/{layout}/tasks.json", name)
    scene = rr.load_scene(here / f"cloudgripper_wm/task_layouts/{layout}/start_layout.npz")  # already in place
    for o in scene.values():  # no top-view masks: the mock's pictures never change, the lift check would fail
        o.mask_top = o.top_ref_mask = None
    tracker = SimpleNamespace(start=lambda b, t: scene, step=lambda b, t: scene, refresh=lambda b, t: scene)
    RobotPool.configure(["robot20"])
    env = FilteredCloudGripperWrapper(CloudGripperEnv(use_mock=True, dwell_time=0, reset_dwell_time=0, max_delta=PLAY_MAX_DELTA), tracker=tracker)
    try:
        env.reset()
        rec = Recorder(env, tmp_path)
        prim = Primitives(env, on_step=rec.step)
        rr.follow(prim, scene)
        check = lambda p, ref=None, out=None: (Path(out).mkdir(parents=True, exist_ok=True), ("pass", ["ok"]))[1]
        assert collect(prim, rec, tmp_path, 1, np.random.default_rng(0), check=check, kind="task", task=task) == "done"
        events = [json.loads(l) for l in (tmp_path / "session.jsonl").read_text().splitlines()]
        ends = [e for e in events if e["event"] == "episode_end"]
        assert [e["kind"] for e in ends] == ["arrange", "task"] and ends[0]["left"] == []
        assert ends[1]["reached"] and ends[1]["steps"] > 0
        assert sorted(p.name for p in (tmp_path / "episodes").glob("ep_*")) == ["ep_00000", "ep_00001"]
        rows = [json.loads(l) for l in (tmp_path / "episodes/ep_00001/diag.jsonl").read_text().splitlines()]
        assert np.allclose(np.subtract(rows[0]["commanded"][:2], rows[0]["executed"][:2]), PARK, atol=1e-6)  # starts parked
        last = rows[-1]["label"]
        assert last == "reach" if name == "reach" else last.startswith("scene check")  # demos end parked, reach at its goal
    finally:
        env.close()
        for k, val in keep.items():
            setattr(cf, k, val)


def test_task_self_check_blocked_by_scene(tmp_path):
    """demos_3, 2026-12-13: a start self-check blocked by the scene (a cube on the pan under its poses) is run again
    after the arrange; a real failure still stops the run."""
    from cloudgripper_wm import seen_tasks
    here = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("reset_replay", here / "scripts/debug/reset_replay.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    keep = {k: getattr(cf, k) for k in list(cf.CELL20) + ["_FRAME"]}
    task = seen_tasks.load(here / "cloudgripper_wm/task_layouts/robot20_roomy/tasks.json", "reach")
    scene = rr.load_scene(here / "cloudgripper_wm/task_layouts/robot20_roomy/start_layout.npz")
    for o in scene.values():
        o.mask_top = o.top_ref_mask = None
    tracker = SimpleNamespace(start=lambda b, t: scene, step=lambda b, t: scene, refresh=lambda b, t: scene)
    RobotPool.configure(["robot20"])
    env = FilteredCloudGripperWrapper(CloudGripperEnv(use_mock=True, dwell_time=0, reset_dwell_time=0, max_delta=PLAY_MAX_DELTA), tracker=tracker)
    try:
        env.reset()
        for k, (answers, want) in enumerate([(["blocked", "blocked", "pass"], "done"), (["blocked", "blocked", "fail", "fail"], "self-check failed twice")]):
            out = tmp_path / str(k)
            rec = Recorder(env, out)
            prim = Primitives(env, on_step=rec.step)
            rr.follow(prim, scene)
            seen = []
            def check(p, ref=None, out=None, answers=answers):
                Path(out).mkdir(parents=True, exist_ok=True)
                seen.append(len(list((Path(out).parents[1] / "episodes").glob("ep_*"))))  # episodes recorded so far
                return answers[len(seen) - 1], ["x"]
            assert collect(prim, rec, out, 1, np.random.default_rng(0), check=check, kind="task", task=task).startswith(want)
            assert seen[:2] == [0, 0] and seen[2] == 1  # the third check after the arrange episode
    finally:
        env.close()
        for k, val in keep.items():
            setattr(cf, k, val)


def test_rearrange_order():
    """Kei, 2026-12-12: a rearrange spec's "order" fixes the primitives' order (random orders missed on the robot)."""
    from cloudgripper_wm import seen_tasks
    calls = []
    prim = SimpleNamespace(rng=np.random.default_rng(0),
                           cube_onto_pan=lambda n: calls.append(0) or True,
                           pick_place=lambda n, xy: calls.append(1) or True,
                           slide=lambda n, d, mm: calls.append(2) or True)
    a = {"blue_spot": [0.6, 0.4], "slot_slide": {"direction": [1, 0], "mm": 20}, "order": [2, 0, 1]}
    assert seen_tasks._run(prim, "rearrange", a, {}, {}) and calls == [2, 0, 1]
