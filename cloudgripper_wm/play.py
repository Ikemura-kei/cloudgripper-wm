"""Unattended play-data collection on one cell (Kei, 2026-11-27). MOVES THE ROBOT.

    prim = Primitives(env, on_step=...)            # env: a FilteredCloudGripperWrapper after reset
    rec = Recorder(env, out)                       # prim's on_step must call rec.step
    reason = collect(prim, rec, out, episodes=20, rng=np.random.default_rng(0))

An episode is 3 to 6 primitives drawn by `Primitives.random_primitive` (fewer when the scene allows none); no new
primitive starts once MAX_STEPS steps are recorded (one under way finishes). Before each episode the scene check
runs; when it fails, `reset_objects` (it fixes the named objects, checking after each); if an object is still missing or
off the glass the collection stops for a person, one still near the frame is logged and play goes on. The
self-check runs at the start, every CHECK_EVERY episodes and after a surprise (`Primitives.surprise`); a failed one
runs once more, and a second failure stops the collection. A stop raises the arm, opens the gripper and returns the
reason. Only the primitives' steps are recorded; parking, checks and resets between episodes are not.

The session folder `out`:
    session.jsonl            one line per event: episode start and end, each primitive and its result, scene checks,
                             resets, self-checks, the stop
    episodes/ep_NNNNN/       frames/NNNN_top.jpg, NNNN_base.jpg   the camera frames (top at TOP_SAVE since play_4; base: fisheye), before
                                                                   each step and after the last
                             frames/NNNN_base_rect.jpg  the base frame rectified, as the tracker sees it (Kei, 2026-11-27)
                             steps.npz      state (commanded pose per frame), action (executed delta per step);
                                            written when the episode ends: a folder without it is incomplete
                             diag.jsonl     per step: label (primitive and phase), requested and executed action,
                                            the collision filter's verdict, held, commanded and reported pose. A step
                                            the filter blocked is here only (blocked: true, step = the frame it was
                                            tried from), not in frames/ or steps.npz: its action is zero and the scene
                                            unchanged (Kei, 2026-11-27)
                             states/NNNN.npz  the tracker's states with masks per frame (`save_states`)
    self_checks/NNN_a/       each self-check's folder (`self_check`)
    reset_scenes/ep_NNNNN_before.npz, _after.npz  the tracker's states when the scene check found the scene unfit, and
                             after a reset that left problems: cases for scripts/debug/reset_replay.py (Kei, 2026-11-30)
Training data is made from frames and steps.npz only (`scripts/data/play_to_lance.py`); the rest is diagnostics
(Kei, 2026-11-27: kept, apart from the training data).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

EPISODE_PRIMITIVES = (3, 6)  # Kei, 2026-11-27
MAX_STEPS = 300              # Kei: episodes of 100 to 300 steps
CHECK_EVERY = 15             # self-check every this many episodes (Kei)
TOP_SAVE = (640, 360)        # top frames saved at half size (Kei, 2026-12-03: disk; 1280x720 was 150 KB of 310 KB a frame)


def _json(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


class Recorder:
    """Records the steps of the primitives into an episode folder, between `start` and `end`; `step` does nothing
    outside them (parking, checks and resets are not recorded)."""

    def __init__(self, env, out) -> None:
        self.env, self.out, self.dir = env, Path(out), None

    def start(self, ep: int) -> None:
        self.dir = self.out / "episodes" / f"ep_{ep:05d}"
        (self.dir / "frames").mkdir(parents=True)
        (self.dir / "states").mkdir()
        self.state, self.action, self.n = [], [], 0
        self.diag = open(self.dir / "diag.jsonl", "w")
        self._frame()

    def _frame(self) -> None:
        from cloudgripper_wm.perception.scene_tracker import save_states  # here: that module loads torch
        u = self.env.unwrapped
        cv2.imwrite(str(self.dir / "frames" / f"{len(self.state):04d}_top.jpg"), cv2.resize(u._last_top_img, TOP_SAVE, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(self.dir / "frames" / f"{len(self.state):04d}_base.jpg"), u._last_base_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(self.dir / "frames" / f"{len(self.state):04d}_base_rect.jpg"), self.env._proc.undistort_fish_eye(u._last_base_img),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        save_states(self.dir / "states" / f"{len(self.state):04d}.npz", self.env.states)
        self.state.append(u._target_pos.copy())

    def step(self, label: str, blocked: bool) -> None:
        if self.dir is None:
            return
        e, u = self.env, self.env.unwrapped
        reported, _ = (u.robot.get_state_ws if u.use_ws else u.robot.get_state)()
        self.diag.write(json.dumps(dict(step=self.n, t=time.time(), label=label, requested=e.last_requested, executed=e.last_action,
                                        verdict=e.last_verdict, blocked=blocked, held=list(e.held), commanded=u._target_pos,
                                        reported=reported), default=_json) + "\n")
        if blocked:  # zero action, unchanged scene: diagnostics only (Kei, 2026-11-27)
            return
        self.action.append(e.last_action.copy())
        self.n += 1
        self._frame()

    def end(self) -> int:
        """Close the episode; returns its number of steps."""
        np.savez(self.dir / "steps.npz", state=np.array(self.state, np.float32), action=np.array(self.action, np.float32).reshape(-1, 5))
        self.diag.close()
        self.dir = None
        return self.n


def collect(prim, rec: Recorder, out, episodes: int, rng, check=None, check_every: int = CHECK_EVERY, kind: str = "play",
            cover_from=(), task=None) -> str:
    """Run `episodes` play episodes into `out` (continuing the episode numbers already there). `check(prim, out=DIR)`
    is the self-check (default `self_check.self_check`, against the robot's reference in git; DIR keeps its
    pictures and log); it returns (status, lines). Returns "done" or the reason it stopped.
    kind "cover" / "shape" (Kei, 2026-12-04; cloudgripper_wm/cover.py): 1 to 3 primitives, then the empty arm through
    the least-visited cells (counted over the sessions `cover_from`, `out` included) / along shapes, up to
    cover.SEGMENT_STEPS steps an episode.
    kind "task" (Kei, 2026-12-08; `seen_tasks.load`): `episodes` demos of `task`, each two episodes: the scene arranged
    to the task's start layout (kind "arrange", training data too), then the task from start to finish (kind "task";
    whether its goal was reached is logged)."""
    from cloudgripper_wm import cover as cv
    occ = None
    if kind == "cover":
        occ = cv.Occupancy(prim.u._x_range, prim.u._y_range)
        n_seen = occ.add_sessions({Path(d).resolve() for d in (*cover_from, out)})
    if check is None:
        from cloudgripper_wm.self_check import self_check as check
    out = Path(out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)

    def log(event: str, **kw) -> None:
        with open(out / "session.jsonl", "a") as f:
            f.write(json.dumps(dict(t=time.time(), event=event, **kw), default=_json) + "\n")
        print(f"[play] {event} {kw}", flush=True)

    not_run = [""]  # why the self-check was not run (a tipped slot): the stop says so ("self-check" in it stops run_bank)

    def stop(reason: str) -> str:
        reason = not_run[0] or reason
        prim.goto("stop: up", z=1.0)
        prim.goto("stop: open", grip=prim.open)
        log("stop", reason=reason)
        return reason

    def self_checked(tag: str, blocked_ok: bool = False) -> bool | None:
        """True: passed; False: failed twice, or not run on a tipped slot (`not_run`); None (only with blocked_ok):
        blocked by the scene twice, no robot fault."""
        n = len(list((out / "self_checks").glob("*_a"))) if (out / "self_checks").exists() else 0
        # parked, look again first (play_4 episode 60, 2026-12-03: the white cube, lost from below under a slot push,
        # stayed "stacked on the slot", 26 mm tall, and the filter blocked the self-check's first move twice)
        tipped = [p for p in prim.scene_check() if "tipped over" in p]
        if tipped:  # the check goes down to 0.7 at the centre: a slot on its end is 25 mm tall, the filter takes it as 16
            not_run[0] = f"self-check not run: {tipped[0]}"
            log("self_check", tag=tag, status="not run", report=tipped)
            return False
        for attempt in "ab":
            status, lines = check(prim, out=out / "self_checks" / f"{n:03d}_{attempt}")  # by name: the 2nd parameter is the reference
            log("self_check", tag=tag, attempt=attempt, status=status, report=lines)
            if status == "pass":
                prim.turn_misses = 0  # the rotation follows: turns may be judged afresh (Primitives.TURN_MISSES)
                return True
        return None if blocked_ok and status == "blocked" else False

    def save_scene(name: str) -> None:  # the tracker's states, for replaying the reset offline (reset_replay.py)
        from cloudgripper_wm.perception.scene_tracker import save_states  # here: that module loads torch
        (out / "reset_scenes").mkdir(exist_ok=True)
        save_states(out / "reset_scenes" / f"{name}.npz", prim.env.states)

    from cloudgripper_wm.primitives import PLAY_HOLD
    prim.rng = rng  # varied step sizes and merged moves (Primitives.goto, _run; Kei, 2026-11-27)
    first = len(list((out / "episodes").glob("ep_*")))
    log("session", episodes=episodes, first=first, kind=kind, **({"cover_from": [str(d) for d in cover_from], "poses_counted": n_seen} if occ else {}))
    due = "start"
    if kind == "task":
        return _collect_task(prim, rec, task, episodes, first, check_every, log, stop, self_checked, save_scene)
    for ep in range(first, first + episodes):
        if due:
            if not self_checked(due):
                return stop(f"self-check failed twice ({due})")
            due = None
        problems = prim.scene_check()
        if problems:
            log("scene_check", episode=ep, problems=problems)
            save_scene(f"ep_{ep:05d}_before")
            problems = prim.reset_objects()  # one action at a time, checking the scene after each
            log("reset", episode=ep, problems_left=problems)
            if problems:  # a scene the reset could not fix: a case for scripts/debug/reset_replay.py and the tests
                save_scene(f"ep_{ep:05d}_after")
            # only what needs a person stops it: an object missing or off the glass. One left near the frame is logged
            # and play goes on (Kei, 2026-11-27: play_1 stopped on the pan 9 mm from the frame, limit 10)
            hard = [p for p in problems if "mm from the frame" not in p and "no grasp spot" not in p]  # the rope stuck: play goes on
            if hard:
                return stop("scene not fit after a reset: " + "; ".join(hard))
        rec.start(ep)
        prim.failed = set()  # what failed is drawn first again only in the next episode (PLAY_RESTORE)
        lo, hi = EPISODE_PRIMITIVES if kind == "play" else cv.DIAG_PRIMITIVES if kind == "diag" else cv.COVER_PRIMITIVES
        k = int(rng.integers(lo, hi + 1))
        if kind == "diag" and (ep + 1) % cv.DIAG_PERTURB_EVERY:  # diag: primitives every third episode only (3, 6, ...)
            k = 0
        log("episode", episode=ep, primitives=k, kind=kind)
        done = 0
        while done < k and rec.n < MAX_STEPS:
            pick = prim.random_primitive(rng)
            if pick is None:
                log("primitive", episode=ep, none="the scene allows no primitive")
                break
            name, args = pick
            prim.surprise = None
            ok = getattr(prim, name)(*args)
            if ok and name in ("cube_into_slot", "cube_onto_pan", "rope_onto_slot"):  # stay a while (PLAY_HOLD)
                prim.hold = int(rng.choice(len(PLAY_HOLD), p=PLAY_HOLD))
            if not ok:
                prim.failed.add((name, "rope" if name.startswith("rope") else args[0]))
            log("primitive", episode=ep, name=name, args=args, ok=ok, steps=rec.n, surprise=prim.surprise)
            done += 1
            if prim.surprise:
                due = f"surprise: {prim.surprise}"
        if kind != "play" and not due:  # a surprise: the self-check first, no segment
            prim.goto(f"{kind}: up", z=1.0)
            n0 = rec.n
            got = cv.cover(prim, rec, rng, occ) if kind == "cover" else cv.shape(prim, rec, rng) if kind == "shape" else cv.diag(prim, rec, rng)
            log(kind, episode=ep, steps=rec.n - n0, **({"waypoints_reached": got} if kind == "cover" else {"shapes": got} if kind == "shape" else {"passes": got}))
        log("episode_end", episode=ep, steps=rec.end(), primitives=done)
        if not due and (ep - first + 1) % check_every == 0:
            due = f"every {check_every} episodes"
    return "done"


ARRANGE_TRIES = 3  # kind "task": arranges before a demo's start counts as unreachable (a person)


def _collect_task(prim, rec, task, demos: int, ep: int, check_every: int, log, stop, self_checked, save_scene) -> str:
    """kind "task" of `collect`: per demo an arrange episode, then the task episode. Stops for a person when the
    arrange leaves a rigid object out of place (the rope roughly placed is fine)."""
    import copy
    due, done, missed, after_arrange = "start", 0, 0, False
    while done < demos:
        if missed >= 3:  # a task that keeps failing needs a look, not more tries
            return stop(f"task {task['name']}: goal not reached 3 times in a row")
        if due and not after_arrange:
            r = self_checked(due, blocked_ok=True)
            if r is None:  # the scene in the way of the check's poses, not the robot: checked once the arrange has
                # put the layout back (demos_3, 2026-12-13: the last blue_onto_pan demo left the blue cube on the pan,
                # taller than the tips at the top height, and the next run's start check stopped it)
                after_arrange = True
            elif not r:
                return stop(f"self-check failed twice ({due})")
            else:
                due = None
        for _ in range(ARRANGE_TRIES):  # a fresh arrange when one stops short (demos_1, 2026-12-11: twice one object
            # from the layout, then the search's no-gain stop); each its own episode
            prim.failed = set()
            rec.start(ep)
            log("episode", episode=ep, kind="arrange", task=task["name"])
            left = prim.arrange(task["layout"])  # ends where its last move left the arm (it looks from the raised arm)
            prim.arrange_polish = False
            log("episode_end", episode=ep, steps=rec.end(), kind="arrange", left=left, surprise=prim.surprise)
            ep += 1
            if prim.surprise:  # e.g. turned objects that did not follow (Primitives.TURN_MISSES): the self-check before
                # anything else moves (2026-12-14: a broken rotation went on for 20 minutes of turns)
                due, prim.surprise = f"surprise: {prim.surprise}", None
                if not self_checked(due):
                    return stop(f"self-check failed twice ({due})")
                due = None
                continue  # a fresh arrange
            hard = [p for p in left if not p.startswith("rope")]
            if not hard:
                break
        if hard:
            save_scene(f"ep_{ep - 1:05d}_arrange_left")
            return stop("arrange left: " + "; ".join(hard))
        if after_arrange:
            if not self_checked(due):
                return stop(f"self-check failed twice ({due}, after the arrange)")
            due, after_arrange = None, False
        prim.scene_check()  # every demo starts parked (Kei, 2026-12-11; demos_3: reach started where the last one ended)
        start = {n: copy.copy(s) for n, s in prim.env.states.items()}
        if task["reached"](start, start):  # the goal already met at the start: no demo (demos_1 rope_end_to_spot
            # episodes 10 and 12, 2026-12-11: the roomy layout's rope end is 15 mm from the spot, inside ROPE_GOAL_MM 20)
            log("task_skipped", episode=ep, task=task["name"], why="goal met at the start")
            missed += 1
            continue
        rec.start(ep)
        log("episode", episode=ep, kind="task", task=task["name"])
        prim.surprise = None
        ok = task["run"](prim, start)
        if task["name"] != "reach":  # the park recorded: every demo ends parked, the goal frame unhidden (Kei, 2026-12-11)
            prim.scene_check()
        steps = rec.end()
        if task["name"] == "reach":  # reach's goal frame is the gripper at the target: the park after is not recorded
            prim.scene_check()
        reached = bool(task["reached"](start, prim.env.states))
        log("episode_end", episode=ep, steps=steps, kind="task", task=task["name"], ok=ok, reached=reached, surprise=prim.surprise)
        ep += 1
        done, missed = done + reached, 0 if reached else missed + 1
        prim.arrange_polish = not reached  # a missed task: the arrange back polishes (Primitives.arrange)
        if prim.surprise:
            due, prim.surprise = f"surprise: {prim.surprise}", None
        elif (done and done % check_every == 0) and reached:
            due = f"every {check_every} demos"
    return "done"

