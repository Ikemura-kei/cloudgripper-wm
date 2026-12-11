"""Review videos of recorded play / demo sessions, episode by episode, to decide what to keep.

    python scripts/data/review_episodes.py ROOT [ROOT ...] --out DIR [--fps 8]

ROOT is a session folder (has session.jsonl) or a folder of them (e.g. outputs/cloudgripper/robot20/demos_1). For each
episode: DIR/<session>/ep_NNNNN_<kind>_<result>.mp4 (top view | rectified base view, a header with the task, kind and
result, the step's primitive label underneath; blocked steps are not frames). Per session a contact sheet
(sheet.jpg: first and last top frame of every episode) and DIR/index.md (one row per episode, the video linked).
Needs only cv2, numpy and ffmpeg (no robot, no GPU).
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

H = 360  # frame height of each view in the video


def result(end: dict) -> str:
    if end.get("kind") == "task":
        return "reached" if end.get("reached") else ("surprise" if end.get("surprise") else "missed")
    return "arranged" if not end.get("left") else "left"


def text(img, s, y, scale=0.6):
    cv2.putText(img, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def episode_video(ep: Path, header: str, out: Path, fps: int) -> tuple[np.ndarray, np.ndarray]:
    labels = {}
    for line in (ep / "diag.jsonl").read_text().splitlines():
        r = json.loads(line)
        if not r["blocked"]:
            labels[r["step"] + 1] = r["label"]
    tops = sorted((ep / "frames").glob("*_top.jpg"))
    raw = out.with_suffix(".raw.mp4")
    vw = None
    for i, f in enumerate(tops):
        top = cv2.imread(str(f))
        top = cv2.resize(top, (round(top.shape[1] * H / top.shape[0]), H))
        b = f.with_name(f.name.replace("_top", "_base_rect"))
        base = cv2.imread(str(b)) if b.exists() else np.zeros((H, H, 3), np.uint8)
        base = cv2.resize(base, (round(base.shape[1] * H / base.shape[0]), H))
        frame = np.zeros((H + 60, top.shape[1] + base.shape[1], 3), np.uint8)
        frame[30:30 + H, :top.shape[1]], frame[30:30 + H, top.shape[1]:] = top, base
        text(frame, header, 21)
        text(frame, f"step {i}/{len(tops) - 1}  {labels.get(i, '')}", H + 51, 0.55)
        if vw is None:
            vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
        vw.write(frame)
    vw.release()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
    raw.unlink()
    return cv2.imread(str(tops[0])), cv2.imread(str(tops[-1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=8)
    a = ap.parse_args()
    sessions = [s.parent for r in a.roots for s in sorted(r.glob("**/session.jsonl"))]
    rows = ["| session | episode | kind | task | result | steps | notes | video |", "|---|---|---|---|---|---|---|---|"]
    for s in sessions:
        name = s.relative_to(a.roots[0].parent) if s.is_relative_to(a.roots[0].parent) else s.name
        events = list(map(json.loads, (s / "session.jsonl").read_text().splitlines()))
        tasks = {e["episode"]: e.get("task", "") for e in events if e["event"] == "episode"}
        ends = {e["episode"]: {"task": tasks.get(e["episode"], ""), **e} for e in events if e["event"] == "episode_end"}
        od = a.out / str(name)
        od.mkdir(parents=True, exist_ok=True)
        sheet = []
        for ep in sorted((s / "episodes").glob("ep_*")):
            n = int(ep.name[3:])
            end = ends.get(n, {"kind": "?", "steps": "?"})
            res = result(end) if n in ends else "unfinished"
            notes = "; ".join(end.get("left", [])) or ("" if end.get("surprise") is None else str(end["surprise"]))
            header = f"{name}  ep {n}  {end.get('kind')}  {end.get('task', '')}  ->  {res}  {notes}"[:150]
            video = od / f"ep_{n:05d}_{end.get('kind')}_{res}.mp4"
            try:
                first, last = episode_video(ep, header, video, a.fps)
            except Exception as e:  # an episode without frames (stopped at once)
                print(f"{ep}: no video ({e})")
                continue
            cell = np.concatenate([cv2.resize(first, (320, 180)), cv2.resize(last, (320, 180))], 1)
            cv2.rectangle(cell, (0, 0), (639, 22), (0, 0, 0), -1)
            text(cell, f"ep {n} {end.get('kind')} {res}", 16, 0.5)
            sheet.append(cell)
            rows.append(f"| {name} | {n} | {end.get('kind')} | {end.get('task', '')} | {res} | {end.get('steps')} | {notes} | [video]({video.relative_to(a.out)}) |")
            print(video, flush=True)
        if sheet:
            cols = 3
            sheet += [np.zeros_like(sheet[0])] * (-len(sheet) % cols)
            cv2.imwrite(str(od / "sheet.jpg"), np.concatenate([np.concatenate(sheet[i:i + cols], 1) for i in range(0, len(sheet), cols)], 0))
    (a.out / "index.md").write_text("\n".join(rows) + "\n")
    print(a.out / "index.md")


if __name__ == "__main__":
    main()
