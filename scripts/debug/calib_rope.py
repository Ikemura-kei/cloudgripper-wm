"""What the rope did in recorded rope moves (tracks from calib_tracks.py), for calibrating the mock (Kei, 2026-12-10).

    calib_rope.py TRACKS_DIR [OUT.npz]

Per move (lifted carry: `rope off slot` / `rope onto slot` / `rope carry` close .. let go; drag: `rope drag` close ..
let go): the rope before (frame at the close) and settled after (frame after the following `up` steps), the gripper's
travel and turn, and the rigid move (rotation + shift, ICP on the outlines) that fits before onto after best: the
share of the gripper's travel the grasp point followed, the turn against the gripper's, and what is left after the
rigid fit (chamfer mm: how much it bent). No robot or GPU."""
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm.primitives import _outline_pts

cf.use_cell("robot20")
KINDS = {"rope off slot": "carry", "rope onto slot": "carry", "rope carry": "carry", "rope drag": "drag"}


def icp(a, b, t0=0.0, iters=30):
    """Rotation (rad) and shift fitting point set a onto b (b's nearest points), started turned by t0 about a's centre."""
    tree = cKDTree(b)
    ca = a.mean(0)
    R = np.array([[np.cos(t0), -np.sin(t0)], [np.sin(t0), np.cos(t0)]])
    t = b.mean(0) - ca @ R.T
    for _ in range(iters):
        q = a @ R.T + t
        _, i = tree.query(q)
        m = b[i]
        pa, pm = q.mean(0), m.mean(0)
        u, _, vt = np.linalg.svd((q - pa).T @ (m - pm))
        dR = (u @ vt).T
        if np.linalg.det(dR) < 0:
            continue
        R, t = dR @ R, dR @ (t - pa) + pm
    return R, t


def chamfer(a, b):
    return (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) / 2 / cf.MM


def rope(o):
    s = o.get("rope") if o else None
    return None if s is None or s[0] != "on_glass" or s[3] is None else np.asarray(s[3], float)


def moves(tr):
    lab, pose, obj = tr["label"], tr["pose"], tr["obj"]
    k = 0
    while k < len(lab):
        kind = next((v for p, v in KINDS.items() if lab[k].startswith(p + ":")), None)
        if kind and lab[k].endswith(": close"):
            prefix = lab[k].split(":")[0]
            j = k + 1
            while j < len(lab) and lab[j].startswith(prefix) and not lab[j].endswith("let go"):
                j += 1
            if j < len(lab) and lab[j] == prefix + ": let go":
                e = j + 1
                while e < len(lab) and lab[e] == prefix + ": up":
                    e += 1
                yield kind, k, j, e
                k = e
                continue
        k += 1


def main():
    rows = []
    for f in sorted(Path(sys.argv[1]).glob("*.pkl")):
        tr = pickle.load(open(f, "rb"))
        for kind, k, j, e in moves(tr):
            a, b = rope(tr["obj"][k]), rope(tr["obj"][e])
            if a is None or b is None:
                continue
            pa, pb = tr["pose"][k], tr["pose"][j]  # at the close, at the let go
            grip = np.vstack(cf.finger_polys(pa)).mean(0)
            v = pb[:2] - pa[:2]
            gturn = float(cf.turned(pb[3]) - cf.turned(pa[3]))
            A, B = _outline_pts(a), _outline_pts(b)
            best = None
            for t0 in (gturn, 0.0):  # started at the gripper's turn and at none, the better kept
                R, t = icp(A, B, t0)
                c = chamfer(A @ R.T + t, B)
                if best is None or c < best[0]:
                    best = (c, R, t)
            c, R, t = best
            g2 = R @ grip + t  # where the rigid fit takes the grasp point
            vv = float(np.dot(v, v))
            rows.append(dict(kind=kind, ep=f.stem, k=k, travel_mm=np.sqrt(vv) / cf.MM, share=float(np.dot(g2 - grip, v) / vv) if vv > 0 else np.nan,
                             side_mm=float(np.cross(v / np.sqrt(vv), g2 - grip)) / cf.MM if vv > 0 else np.nan,
                             gturn=np.degrees(gturn), rturn=np.degrees(np.arctan2(R[1, 0], R[0, 0])),
                             bend_mm=c, still_mm=chamfer(A, B)))
    keys = list(rows[0])
    out = {k: np.array([r[k] for r in rows]) for k in keys}
    if len(sys.argv) > 2:
        np.savez(sys.argv[2], **out)
    for kind in ("carry", "drag"):
        m = (out["kind"] == kind) & (out["travel_mm"] > 5)
        q = lambda x: f"{np.nanmedian(x[m]):6.2f} [{np.nanpercentile(x[m], 25):6.2f}, {np.nanpercentile(x[m], 75):6.2f}]"
        tm = m & (np.abs(out["gturn"]) > 20)
        print(f"{kind}: {m.sum()} moves over 5 mm | share {q(out['share'])} | sideways mm {q(out['side_mm'])} | bend mm {q(out['bend_mm'])} (unmoved {q(out['still_mm'])})")
        if tm.any():
            ratio = out["rturn"][tm] / out["gturn"][tm]
            print(f"   turned over 20 deg: {tm.sum()} | rope turn / gripper turn median {np.median(ratio):.2f} [{np.percentile(ratio, 25):.2f}, {np.percentile(ratio, 75):.2f}]")


if __name__ == "__main__":
    main()
