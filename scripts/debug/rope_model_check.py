"""How well the mock predicts a rope drag (2026-12-09): every recorded rope drag in the given sessions (the commanded
pose at "rope drag: close" and at "... let go"), the tracker's rope before the close and AFTER_STEPS steps after the
let-go, and three predictions of the rope after: unmoved, the old model (outline points moved by exp(-distance / 50 mm)
of the drag) and the chain (`mock_scene.rope_drag`: the same falloff along the rope, link lengths kept, the outline
rebuilt around it, so repeated drags keep a rope's shape). Prints the median and 90th percentile chamfer distance (mm) of
each to the rope seen, and the share where the chain beats the old model. No robot or GPU.

    PYTHONPATH=third_party/cloudgripper-api:. python scripts/debug/rope_model_check.py ../../outputs/cloudgripper/robot20/play_4 ...

ponytail: the twist during a drag is ignored; a drag where the rope is hidden or lost after is skipped."""
import json
import sys
from pathlib import Path

import numpy as np

from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm.mock_scene import rope_drag, rope_line, rope_outline
from cloudgripper_wm.perception.scene_tracker import load_states
from cloudgripper_wm.primitives import chamfer_mm

AFTER_STEPS = 2  # the look this many steps after the let-go (the arm up and out of the way)


def _rot(q, c, th):
    c_, s_ = np.cos(th), np.sin(th)
    return (q - c) @ np.array([[c_, s_], [-s_, c_]]) + c


def stiff(line, outline, g, v):
    """The rope as one stiff body (Kei, 2026-12-10): the grasped point moves by v and the rope turns about it by the
    angle with the least sliding along the glass (sum of the links' travel; quasi-static, even friction)."""
    ths = np.radians(np.arange(-90, 91, 2))
    th = ths[np.argmin([np.linalg.norm(_rot(line, g, t) + v - line, axis=1).sum() for t in ths])]
    return _rot(outline, g, th) + v


def best_rigid(before, after):
    """The best any stiff model could do: the rigid move of `before` with the least chamfer to `after` (grid of turns
    about the centre, each moved by the centres' difference, then a few nearest-point fits)."""
    best = None
    for th in np.radians(np.arange(-180, 180, 5)):
        q = _rot(before, before.mean(0), th) + after.mean(0) - before.mean(0)
        for _ in range(5):
            nn = after[np.argmin(np.linalg.norm(q[:, None] - after[None], axis=2), axis=1)]
            u, _, vt = np.linalg.svd((q - q.mean(0)).T @ (nn - nn.mean(0)))
            r = u @ vt
            if np.linalg.det(r) < 0:
                break
            q = (q - q.mean(0)) @ r + nn.mean(0)
        c = chamfer_mm(q, after)
        best = c if best is None else min(best, c)
    return best


def rope_at(ep: Path, k: int):
    f = ep / "states" / f"{k:04d}.npz"
    if not f.exists():
        return None
    r = load_states(f).get("rope")
    return None if r is None or r.get("status") != "on_glass" or r.get("footprint_xy") is None else np.asarray(r["footprint_xy"], float)


def main():
    cf.use_cell("robot20")
    rows = []
    for sess in sys.argv[1:]:
        for ep in sorted(Path(sess, "episodes").glob("ep_*")):
            if not (ep / "diag.jsonl").exists():
                continue
            steps = [json.loads(l) for l in open(ep / "diag.jsonl")]
            close = None
            for i, st in enumerate(steps):
                if st["label"] == "rope drag: close" and not st["blocked"]:
                    close = i
                elif close is not None and st["label"] == "rope drag: let go" and not st["blocked"]:
                    a, b = np.array(steps[close]["commanded"][:2]), np.array(st["commanded"][:2])
                    before, after = rope_at(ep, steps[close]["step"]), rope_at(ep, st["step"] + 1 + AFTER_STEPS)
                    close = None
                    v = b - a
                    if before is None or after is None or np.linalg.norm(v) / cf.MM < 3:
                        continue
                    line = rope_line(before)
                    if line is None:
                        continue
                    area = 0.5 * abs(np.dot(before[:, 0], np.roll(before[:, 1], -1)) - np.dot(before[:, 1], np.roll(before[:, 0], -1)))
                    width = area / np.sum(np.linalg.norm(np.diff(line, axis=0), axis=1))
                    tip = a + np.asarray(cf.TOOL_OFFSET)
                    g_old = before[np.argmin(np.linalg.norm(before - tip, axis=1))]
                    old = before + np.exp(-np.linalg.norm(before - g_old, axis=1) / (50 * cf.MM))[:, None] * v
                    new = rope_outline(rope_drag(line, int(np.argmin(np.linalg.norm(line - tip, axis=1))), v), width)
                    gi = int(np.argmin(np.linalg.norm(line - tip, axis=1)))
                    rows.append((np.linalg.norm(v) / cf.MM, chamfer_mm(before, after), chamfer_mm(old, after), chamfer_mm(new, after),
                                 chamfer_mm(stiff(line, before, line[gi], v), after), best_rigid(before, after)))
    r = np.array(rows)
    print(f"{len(r)} drags, drag {np.median(r[:, 0]):.0f} mm median")
    for k, name in ((1, "unmoved"), (2, "old model"), (3, "chain"), (4, "stiff"), (5, "best rigid")):
        print(f"  {name:10s} chamfer to the rope seen: median {np.median(r[:, k]):.1f} mm, 90th pct {np.percentile(r[:, k], 90):.1f} mm")
    print(f"  chain better than the old model in {np.mean(r[:, 3] < r[:, 2]) * 100:.0f}% of drags")


if __name__ == "__main__":
    main()
