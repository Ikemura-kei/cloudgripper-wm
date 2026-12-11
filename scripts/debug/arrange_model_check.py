"""How well the mock predicted the robot's arrange moves (2026-12-11, Kei: find where the mock is wrong before improving
the arrange). For every arrange decision in a demo run's driver log: the scene the robot saw before the move, the move
regenerated in the mock from that scene (`arrange_search._expand`, matched by its label) and played there, against the
scene the robot saw after it (the first frame of the next decision; the episode's last frame for the last). Per
object: centre error (mm) and, for the slot and pan, turn error (deg); the rope by `rope_off_mm`. "still" is the
error of predicting that nothing moves, for scale. Writes OUT/moves.jsonl and prints a table by move kind.

    PYTHONPATH=third_party/cloudgripper-api:. python scripts/debug/arrange_model_check.py OUT RUN_DIR LAYOUT.npz [--workers 8]

RUN_DIR holds driver.log and one session folder per task (outputs/cloudgripper/robot20/demos_1). A decision's steps
are found by counting "Step completed" lines (one per diag.jsonl row, blocked rows included). Moves the robot gave up
on ("given up" in a step label) are kept and marked. No robot or GPU.

ponytail: moves the search's generators do not offer from that scene with nothing tried (polish, a few rule moves)
are listed as unmatched, not predicted."""
import argparse
import collections
import contextlib
import io
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def decisions(run: Path):
    """[(task, episode, label, first row, next decision's first row or None)] from the driver log."""
    task = ep = None
    seg = collections.defaultdict(list)
    for line in open(run / "driver.log"):
        if m := re.match(r"== round \d+ task (\w+) start", line):
            task = m.group(1)
        elif m := re.match(r"\[play\] episode \{'episode': (\d+), 'kind': '(\w+)'", line):
            ep = (task, int(m.group(1))) if m.group(2) == "arrange" else None
        elif ep and "Step completed" in line:
            seg[ep].append(None)
        elif ep and (m := re.match(r"arrange: .*doing: (arrange: .*)$", line)):
            seg[ep].append(m.group(1))
    out = []
    for (task, e), items in seg.items():
        n, dec = 0, []
        for it in items:
            if it is None:
                n += 1
            else:
                dec.append((it, n))
        for i, (label, n0) in enumerate(dec):
            n1 = dec[i + 1][1] if i + 1 < len(dec) else None
            if n1 == n0:  # nothing done (given up before its first step)
                continue
            out.append((task, e, label, n0, n1))
    return out


def _errs(pred: dict, seen: dict, T: dict) -> dict:
    from cloudgripper_wm import primitives as P
    from cloudgripper_wm import arrange_plan as ap
    out = {}
    for n in T:
        a, b = pred.get(n), seen.get(n)
        if a is None or b is None or a.status != "on_glass" or b.status != "on_glass" or a.footprint_xy is None or b.footprint_xy is None:
            out[n] = None if (a is None or b is None) else ("status", a.status, b.status)
            continue
        if n == "rope":
            out[n] = dict(mm=float(P.rope_off_mm(np.asarray(a.footprint_xy, float), np.asarray(b.footprint_xy, float))))
            continue
        e = dict(mm=float(np.linalg.norm(np.subtract(a.xy, b.xy)) / P.cf.MM))
        if n in ("slot", "pan"):
            e["deg"] = float(P.turn_error_deg(a.footprint_xy, b.footprint_xy))
        out[n] = e
    return out


def one(job):
    before, after, label, layout = job
    from cloudgripper_wm import arrange_search as A
    from cloudgripper_wm import collision_filter as cf
    from cloudgripper_wm.mock_scene import load_scene
    from cloudgripper_wm.perception.scene_tracker import load_states
    cf.use_cell("robot20")
    T = load_states(layout)
    S, S1 = load_scene(before), load_scene(after)
    for s in (*S.values(), *S1.values()):
        s.mask_top = s.top_ref_mask = None
    with contextlib.redirect_stdout(io.StringIO()):
        kids = A._expand((S, T, [], A._gens(S, T), {}))
    hit = [k for k in kids if k[0] == label]
    res = dict(still=_errs(S, S1, T))
    if hit:
        res["mock"] = _errs(hit[0][1], S1, T)
    return res


def kind(label: str) -> str:
    m = re.match(r"arrange: (\w+) (?:the )?(\w+)", label)
    k = f"{m.group(1)} {m.group(2)}" if m else label[:30]
    return k + (" (lifted)" if "(lifted" in label and "carrying" not in k else "")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out"); a.add_argument("run"); a.add_argument("layout")
    a.add_argument("--workers", type=int, default=8)
    args = a.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs, meta = [], []
    for task, e, label, n0, n1 in decisions(run):
        ep = run / task / "episodes" / f"ep_{e:05d}"
        rows = [json.loads(l) for l in open(ep / "diag.jsonl")]
        last = len(list((ep / "states").glob("*.npz"))) - 1
        f0 = rows[n0]["step"] if n0 < len(rows) else last
        f1 = rows[n1]["step"] if n1 is not None and n1 < len(rows) else last
        if f1 <= f0:
            continue
        gave_up = any("given up" in r["label"] for r in rows[n0:n1 if n1 is not None else len(rows)])
        jobs.append((str(ep / "states" / f"{f0:04d}.npz"), str(ep / "states" / f"{f1:04d}.npz"), label, args.layout))
        meta.append(dict(task=task, episode=e, label=label, kind=kind(label), frames=(f0, f1), gave_up=gave_up, last=n1 is None))
    print(f"{len(jobs)} moves", flush=True)
    with ProcessPoolExecutor(args.workers) as ex, open(out / "moves.jsonl", "w") as f:
        for m, r in zip(meta, ex.map(one, jobs, chunksize=4)):
            m.update(r)
            f.write(json.dumps(m) + "\n")
    summarize(out / "moves.jsonl")


def summarize(path):
    rows = [json.loads(l) for l in open(path)]
    moved = lambda r: next((n for n in ("cube_blue", "cube_white", "slot", "pan", "rope") if n.split("_")[-1] in r["label"]), None)
    by = collections.defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    print(f"{'move kind':28s} {'n':>4s} {'unmatched':>9s} {'gave up':>7s} | moved object: mock mm (still mm), mock deg | others: mock mm (still)")
    for k, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        ok = [r for r in rs if "mock" in r and not r["gave_up"]]
        own, ownd, own0, oth, oth0 = [], [], [], [], []
        for r in ok:
            n = moved(r)
            for o, e in r["mock"].items():
                e0 = r["still"].get(o)
                if not isinstance(e, dict) or not isinstance(e0, dict):
                    continue
                if o == n:
                    own.append(e["mm"]); own0.append(e0["mm"])
                    if "deg" in e:
                        ownd.append(abs(e["deg"]))
                else:
                    oth.append(e["mm"]); oth0.append(e0["mm"])
        med = lambda v: f"{np.median(v):5.1f}" if v else "    -"
        p90 = lambda v: f"{np.percentile(v, 90):5.1f}" if v else "    -"
        print(f"{k:28s} {len(rs):4d} {sum('mock' not in r for r in rs):9d} {sum(r['gave_up'] for r in rs):7d} | "
              f"{med(own)} p90 {p90(own)} ({med(own0)}), {med(ownd)} deg | {med(oth)} p90 {p90(oth)} ({med(oth0)})")


if __name__ == "__main__":
    main()
