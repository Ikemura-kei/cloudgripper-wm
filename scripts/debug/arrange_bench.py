"""Offline arrange benchmark (2026-12-10): `arrange_video.py` on many saved scenes toward one layout, JOBS at a time,
each in its own process with its own search pool (ARRANGE_WORKERS each). Writes per scene OUT/NAME.mp4 and NAME.log,
OUT/results.jsonl (scene, arranged, what is left, searches, moves, seconds), and prints the success count.

    PYTHONPATH=third_party/cloudgripper-api:. python scripts/debug/arrange_bench.py OUT LAYOUT_DIR [--jobs 3] SCENE.npz ...

A scene may also be task:NAME (the layout's start, the seen task, then the arrange back). No robot or GPU."""
import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent


def name_of(scene: str) -> str:
    if scene.startswith("task:"):
        return "task_" + scene[5:]
    p = Path(scene)
    return "_".join(p.parts[-5:]).removesuffix(".npz").replace("episodes_", "").replace("states_", "")


def run(out: Path, layout: str, scene: str) -> dict:
    n = name_of(scene)
    arg = ["--task", scene[5:]] if scene.startswith("task:") else ["--scene", scene]
    t = time.time()
    with open(out / f"{n}.log", "w") as log:
        rc = subprocess.run([sys.executable, str(HERE / "arrange_video.py"), str(out / f"{n}.mp4"), layout, *arg], stdout=log, stderr=subprocess.STDOUT).returncode
    text = (out / f"{n}.log").read_text()
    m = re.search(r"^arrange left (\[.*\]), (\d+) searches", text, re.M)
    left = eval(m.group(1)) if m else None  # the list as printed
    return dict(scene=scene, name=n, rc=rc, arranged=left == [], left=left if m else "crashed",
                searches=int(m.group(2)) if m else None, moves=len(re.findall(r"^arrange: \d+ left, doing: ", text, re.M)),
                s=round(time.time() - t))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out"); a.add_argument("layout"); a.add_argument("scenes", nargs="+")
    a.add_argument("--jobs", type=int, default=3)
    args = a.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(args.jobs) as ex, open(out / "results.jsonl", "a") as f:
        for fut in as_completed([ex.submit(run, out, args.layout, s) for s in args.scenes]):
            r = fut.result()
            rows.append(r)
            f.write(json.dumps(r) + "\n"); f.flush()
            print(f"{r['name']}: {'ARRANGED' if r['arranged'] else r['left']} ({r['moves']} moves, {r['s']} s)", flush=True)
    print(f"arranged {sum(r['arranged'] for r in rows)} of {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
