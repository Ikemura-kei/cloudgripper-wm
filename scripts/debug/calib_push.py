"""What pushed and slid objects did in recorded pushes and slides (tracks from calib_tracks.py), for calibrating the
mock (Kei, 2026-12-10: some rigid collisions look wrong).

    calib_push.py TRACKS_DIR [OUT.npz]

Per completed push (`push X: push` steps then `up`) or pan slide (`slide pan: slide` then `let go`): the object before
(frame at the first push/slide step) and settled after (after the `up` steps), fitted by a rigid move (ICP on the
outlines). Push: how far it went along the push against what the push asked (tips' front from its back face at the
start to where they end: the mock moves it exactly that), sideways, its turn against how far beside its centre the
tips met it; the other objects it moved (chains). Slide: against the gripper's travel. No robot or GPU."""
import pickle
import sys
from pathlib import Path

import numpy as np

from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm.primitives import _outline_pts, _rect_angle
sys.path.insert(0, str(Path(__file__).parent))
from calib_rope import chamfer, icp  # noqa: E402

cf.use_cell("robot20")


def on(o, n):
    s = o.get(n) if o else None
    return None if s is None or s[0] != "on_glass" or s[3] is None else np.asarray(s[3], float)


def events(tr):
    lab = tr["label"]
    k = 0
    while k < len(lab):
        for kind, step, after in (("push", ": push", ": up"), ("slide", ": slide", ": let go")):
            if lab[k].endswith(step) and (lab[k].startswith("push ") or lab[k].startswith("slide ")):
                prefix = lab[k][: -len(step)]
                j = k
                while j + 1 < len(lab) and lab[j + 1] == lab[k]:
                    j += 1
                e = j + 1
                if e < len(lab) and lab[e] == prefix + after:
                    while e < len(lab) and lab[e].startswith(prefix) and lab[e].endswith(("up", "let go")):
                        e += 1
                    yield kind, prefix.split(" ", 1)[1], k, j, e
                k = j + 1
                break
        else:
            k += 1


def main():
    rows = []
    for f in sorted(Path(sys.argv[1]).glob("*.pkl")):
        tr = pickle.load(open(f, "rb"))
        for kind, n, k, j, e in events(tr):
            a, b = on(tr["obj"][k], n), on(tr["obj"][e], n)
            if a is None or b is None or n == "rope":
                continue
            p0, p1 = tr["pose"][k], tr["pose"][j + 1]  # at the first step, after the last
            t0, t1 = (np.vstack(cf.finger_polys(p)).mean(0) for p in (p0, p1))
            v = t1 - t0
            if np.linalg.norm(v) / cf.MM < 3:
                continue
            d = v / np.linalg.norm(v)
            A, B = _outline_pts(a), _outline_pts(b)
            R, t = icp(A, B)
            c = A.mean(0)
            c2 = R @ c + t
            back = float(((c - A) @ d).max())
            asked = ((t1 - c) @ d + cf.FINGER_MM[1] / 2 * cf.MM + back) / cf.MM if kind == "push" else np.linalg.norm(v) / cf.MM
            moved = c2 - c
            others = []
            for m in tr["obj"][k] or {}:
                if m in (n, "rope"):
                    continue
                oa, ob = on(tr["obj"][k], m), on(tr["obj"][e], m)
                if oa is not None and ob is not None:
                    others.append(np.linalg.norm(ob.mean(0) - oa.mean(0)) / cf.MM)
            rows.append(dict(kind=kind, name=n, ep=f.stem, k=k, asked=asked, along=float(moved @ d) / cf.MM,
                             side=float(d[0] * moved[1] - d[1] * moved[0]) / cf.MM,
                             turn=np.degrees(np.arctan2(R[1, 0], R[0, 0])),
                             offset=float(d[0] * (c[1] - t0[1]) - d[1] * (c[0] - t0[0])) / cf.MM,  # centre left of the push line
                             fit_mm=chamfer(A @ R.T + t, B), others_max=max(others, default=0.0),
                             dir=float(np.degrees(np.arctan2(d[1], d[0]))),  # the push's direction and the object's long axis
                             axis=float(np.degrees(_rect_angle(a)[0])) if n == "slot" else np.nan))  # (deg), for the slot's turn
    out = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    if len(sys.argv) > 2:
        np.savez(sys.argv[2], **out)
    for kind in ("push", "slide"):
        for n in sorted(set(out["name"][out["kind"] == kind])):
            m = (out["kind"] == kind) & (out["name"] == n) & (out["asked"] > 3)
            if not m.any():
                continue
            r = out["along"][m] / out["asked"][m]
            q = lambda x: f"{np.median(x):5.2f} [{np.percentile(x, 25):5.2f}, {np.percentile(x, 75):5.2f}]"
            print(f"{kind} {n:10s} {m.sum():4d} | asked mm {q(out['asked'][m])} | moved/asked {q(r)} | sideways mm {q(out['side'][m])} | "
                  f"|turn| deg {q(np.abs(out['turn'][m]))} | others moved >3 mm {np.mean(out['others_max'][m] > 3) * 100:.0f}%")
    m = (out["kind"] == "push") & (out["asked"] > 10)
    if m.sum() > 10:
        cc = np.corrcoef(out["offset"][m], out["turn"][m])[0, 1]
        k = np.polyfit(out["offset"][m], out["turn"][m], 1)
        print(f"push turn vs offset (centre left of the push line, mm): corr {cc:.2f}, turn ~ {k[0]:.2f} deg/mm * offset + {k[1]:.1f}")


if __name__ == "__main__":
    main()
