"""Workspace-coverage and shape segments for play episodes (Kei, 2026-12-04). MOVES THE ROBOT.

LeWM planned well toward the park (602 training frames within 7 mm) and badly toward arm poses play seldom visits
((0.8, 0.5): 57 frames; x < 0.077: none); a straight-line expert run showed the model, not the search, was wrong there.
So the data gets episodes that, after 1 to 3 random primitives (a fresh layout, recorded as play), move the empty arm
through the workspace:
  cover   to the least-visited cells of an x-y-z grid (`Occupancy`, counted over earlier sessions and this one), one
          random point of such a cell after another, with a random turn and gripper level now and then
  shape   along a circle, a spiral (radius and height changing) or a box's edges (3D), random size, place and height
  diag    (Kei, 2026-12-07, the final addition: 101 episodes) corner to opposite corner, passes chained: each pass picks
          a diagonal, its two ends DIAG_INSET or less in from their corners of the arm's range, a height (the top half
          the time, else 0.35 to 1), straight or bent sideways (a quadratic curve, bulge up to DIAG_BULGE) with
          DIAG_JITTER noise; the arm first goes to the start, then along the path. Each step is one action whose
          largest axis (relative to the env's limit) is uniform in DIAG_STEP: actions span the full allowed range, not
          play's smaller steps. Before it, 1 or 2 play primitives every third episode only (DIAG_PERTURB_EVERY).
Every move goes through the collision filter like play's (`Primitives.goto`: play's varied step sizes); a blocked one
raises the arm to the top height and the segment goes on from there. The gripper changes only with the arm at
GRIP_Z or higher before and after the move (nothing between the tips to close on). Recorded like play: the same
episode folders, frames and steps.npz, so the exporter takes them as they are."""
from __future__ import annotations

from pathlib import Path

import numpy as np

GRID = (6, 6, 4)          # x, y, z cells over the cell's workspace (x, y: the env's range; z: 0 to 1)
SEGMENT_STEPS = 120       # an episode's steps, primitives included (play's are ~100)
COVER_PRIMITIVES = (1, 3)
SHAPES = ("circle", "spiral", "box")
SHAPE_SPACING = 0.06      # between a shape's points (a step is at most 0.1 in x and y)
GRIP_Z = 0.75
TURN_P, GRIP_P = 0.3, 0.3  # a waypoint's chance of a new rotation / gripper level
DIAG_INSET, DIAG_BULGE, DIAG_JITTER = 0.15, 0.2, 0.02
DIAG_TOP_P, DIAG_Z = 0.5, (0.35, 1.0)
DIAG_STEP = (0.02, 1.0)   # a step's largest axis, as a share of the env's per-axis limit: uniform
DIAG_PERTURB_EVERY, DIAG_PRIMITIVES = 3, (1, 2)
STUCK = 30                # targets in a row without a recorded step end the segment (everything blocked)


class Occupancy:
    """Visits per x-y-z cell of the arm's commanded pose."""

    def __init__(self, x_range, y_range) -> None:
        self.lo = np.array([x_range[0], y_range[0], 0.0])
        self.hi = np.array([x_range[1], y_range[1], 1.0])
        self.counts = np.zeros(GRID, int)

    def cell(self, pose) -> tuple:
        f = (np.asarray(pose)[:3] - self.lo) / (self.hi - self.lo)
        return tuple(np.clip((f * GRID).astype(int), 0, np.array(GRID) - 1))

    def add(self, poses) -> None:
        for p in poses:
            self.counts[self.cell(p)] += 1

    def target(self, rng) -> np.ndarray:
        """A random point of a random least-visited cell."""
        cells = np.argwhere(self.counts == self.counts.min())
        c = cells[rng.integers(len(cells))]
        return self.lo + (c + rng.uniform(0, 1, 3)) / GRID * (self.hi - self.lo)

    def add_sessions(self, dirs) -> int:
        """Count the poses of every finished episode (steps.npz) under the session folders `dirs`; returns how many."""
        n = 0
        for d in dirs:
            for f in sorted(Path(d).glob("episodes/ep_*/steps.npz")):
                s = np.load(f)["state"]
                self.add(s)
                n += len(s)
        return n


def _grip_ok(prim, z) -> bool:
    return prim.u._target_pos[2] >= GRIP_Z and z >= GRIP_Z


def _move(prim, rng, label, x, y, z, rot=None) -> bool:
    """One waypoint; blocked: up to the top height (also recorded) and False."""
    from cloudgripper_wm.primitives import GRIP_LEVELS
    grip = float(rng.choice(GRIP_LEVELS)) if _grip_ok(prim, z) and rng.random() < GRIP_P else None
    lo, hi = prim.u._x_range, prim.u._y_range
    if prim.goto(label, x=float(np.clip(x, *lo)), y=float(np.clip(y, *hi)), z=float(np.clip(z, 0, 1)), rot=rot, grip=grip):
        return True
    prim.goto(f"{label}: blocked, up", z=1.0)
    return False


def cover(prim, rec, rng, occ: Occupancy, steps: int = SEGMENT_STEPS) -> int:
    """Waypoints in least-visited cells until the episode has `steps` steps; returns the waypoints reached."""
    reached, idle = 0, 0
    while rec.n < steps and idle < STUCK:
        n0 = len(rec.state)
        x, y, z = occ.target(rng)
        rot = float(rng.uniform(0, 1)) if rng.random() < TURN_P else None
        reached += _move(prim, rng, "cover", x, y, z, rot)
        occ.add(rec.state[n0:])
        idle = idle + 1 if len(rec.state) == n0 else 0
        if idle:  # nothing moved: counted, so the next target is elsewhere
            occ.counts[occ.cell((x, y, z))] += 1
    return reached


def shape_points(kind: str, rng, x_range, y_range) -> np.ndarray:
    """(n, 3) points of a random `kind` inside the workspace."""
    lo, hi = np.array([x_range[0], y_range[0]]), np.array([x_range[1], y_range[1]])
    if kind == "box":
        size = rng.uniform(0.15, 0.4, 2)
        c = rng.uniform(lo + size / 2, hi - size / 2)
        z0, z1 = sorted(rng.uniform(0.3, 1.0, 2))
        (x0, y0), (x1, y1) = c - size / 2, c + size / 2
        # the 12 edges: bottom square, up, top square with the verticals between
        corners = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x1, y0, z1),
                   (x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1), (x0, y1, z0),
                   (x0, y1, z1), (x0, y0, z1)]
        return np.array(corners)
    r = rng.uniform(0.1, 0.35)
    c = rng.uniform(lo + r, hi - r)
    turns = rng.uniform(1, 2)
    n = int(np.ceil(2 * np.pi * r * turns / SHAPE_SPACING)) + 1
    th = rng.uniform(0, 2 * np.pi) + np.linspace(0, 2 * np.pi * turns, n) * rng.choice([-1, 1])
    if kind == "circle":
        rad, z = np.full(n, r), np.full(n, rng.uniform(0.3, 1.0))
    else:  # spiral: radius and height change together
        rad = np.linspace(r, rng.uniform(0.03, r / 2), n)[::rng.choice([-1, 1])]
        z = np.linspace(*rng.uniform(0.3, 1.0, 2), n)
    return np.c_[c[0] + rad * np.cos(th), c[1] + rad * np.sin(th), z]


def shape(prim, rec, rng, steps: int = SEGMENT_STEPS) -> list:
    """Shapes one after another until the episode has `steps` steps; returns their kinds."""
    kinds, idle = [], 0
    while rec.n < steps and idle < STUCK:
        n0 = rec.n
        kind = str(rng.choice(SHAPES))
        kinds.append(kind)
        rot = float(rng.uniform(0, 1))
        for i, (x, y, z) in enumerate(shape_points(kind, rng, prim.u._x_range, prim.u._y_range)):
            if rec.n >= steps:
                break
            if not _move(prim, rng, f"shape {kind}", x, y, z, rot if i == 0 else None):
                break  # blocked: the next shape starts from the top height
        idle = idle + 1 if rec.n == n0 else 0
    return kinds


def diag_path(rng, x_range, y_range) -> np.ndarray:
    """(n, 3) dense points of one pass: a random diagonal's ends near their corners, straight or bent, with jitter."""
    lo, hi = np.array([x_range[0], y_range[0]]), np.array([x_range[1], y_range[1]])
    a = np.array([rng.integers(2), rng.integers(2)])  # a corner, as 0/1 per axis; the pass ends at the opposite one
    ends = [np.where(c, hi - rng.uniform(0, DIAG_INSET, 2), lo + rng.uniform(0, DIAG_INSET, 2)) for c in (a, 1 - a)]
    p0, p1 = ends
    mid = (p0 + p1) / 2
    normal = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / max(np.linalg.norm(p1 - p0), 1e-9)
    ctrl = mid + normal * (rng.uniform(-DIAG_BULGE, DIAG_BULGE) if rng.random() < 0.5 else 0.0)  # half straight
    t = np.linspace(0, 1, 200)[:, None]
    xy = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t ** 2 * p1
    xy = np.clip(xy + rng.normal(0, DIAG_JITTER, xy.shape) * np.sin(np.pi * t), lo, hi)  # the ends stay put
    z = 1.0 if rng.random() < DIAG_TOP_P else rng.uniform(*DIAG_Z)
    return np.c_[xy, np.full(len(xy), z)]


def _march(prim, rng, label, path) -> bool:
    """Along `path` (n, 3), one action a step: the largest axis's share of the env's limit uniform in DIAG_STEP (the
    move to the next point that far along the path, as one step); a new turn (within one step's limit) and gripper
    level now and then. Blocked: up to the top height (recorded) and False."""
    from cloudgripper_wm.primitives import GRIP_LEVELS
    lim = np.asarray(prim.u.max_delta, float)[:3]
    rng_play, prim.rng = prim.rng, None  # no play step scaling: the step is the one drawn here
    try:
        i = 0  # progress: the path point nearest the arm, never going back
        for _ in range(10 * len(path)):  # bounded: every step moves at least DIAG_STEP[0] of the limit forward
            if i >= len(path) - 1:
                break
            share = rng.uniform(*DIAG_STEP)
            pos = np.asarray(prim.u._target_pos[:3], float)
            far = (np.abs(path[i + 1:] - pos) / lim).max(1)  # each later point's largest axis share from here
            j = i + 1 + int(np.argmax(far > share)) if (far > share).any() else len(path) - 1
            target = pos + (path[j] - pos) * min(1.0, share / max(far[j - i - 1], 1e-9))
            rot = float(np.clip(prim.u._target_pos[3] + rng.uniform(-1, 1) * prim.u.max_delta[3], 0, 1)) if rng.random() < TURN_P else None
            grip = float(rng.choice(GRIP_LEVELS)) if _grip_ok(prim, target[2]) and rng.random() < GRIP_P else None
            if not prim.goto(label, x=float(target[0]), y=float(target[1]), z=float(target[2]), rot=rot, grip=grip):
                prim.rng = rng_play
                prim.goto(f"{label}: blocked, up", z=1.0)
                return False
            i = max(i, i + int(np.argmin(np.abs(path[i:] - target).max(1))))
        return True
    finally:
        prim.rng = rng_play


def diag(prim, rec, rng, steps: int = SEGMENT_STEPS) -> int:
    """Diagonal passes one after another until the episode has `steps` steps; returns the passes completed."""
    done, idle = 0, 0
    while rec.n < steps and idle < STUCK:
        n0 = rec.n
        path = diag_path(rng, prim.u._x_range, prim.u._y_range)
        start = np.linspace(prim.u._target_pos[:3], path[0], 50)  # to the start, also one drawn step at a time
        ok = _march(prim, rng, "diag: to the start", start) and _march(prim, rng, "diag: pass", path)
        done += ok
        idle = idle + 1 if rec.n == n0 else 0
    return done
