"""Offline arrange of many saved scenes toward one layout, 6 in parallel (2026-12-08): one JSON line per scene (scene,
seconds, objects off before and after, the moves done). No robot or GPU, about a minute a scene.

    PYTHONPATH=third_party/cloudgripper-api:. python scripts/debug/arrange_batch.py LAYOUT.npz OUT.jsonl SCENE.npz ..."""
import sys, json, time, io, contextlib
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).parent))
def one(args):
    path, T = args
    from reset_replay import replay
    t0 = time.time(); buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            before, after, moves = replay(path, say=False, target=T)
        err = None
    except Exception as e:
        before, after, moves, err = None, None, None, repr(e)
    plans = [l.split("doing: ", 1)[1] for l in buf.getvalue().splitlines() if "doing: " in l]
    return dict(scene=path, s=round(time.time() - t0), before=before, after=after, moves=plans, err=err)
if __name__ == "__main__":
    T, out, scenes = sys.argv[1], sys.argv[2], sys.argv[3:]
    with Pool(6) as pool, open(out, "w") as f:
        for r in pool.imap_unordered(one, [(s, T) for s in scenes]):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["scene"].split("robot20/")[-1], r["s"], "s", "ARRANGED" if r["after"] == [] else (r["err"] or r["after"]), flush=True)
