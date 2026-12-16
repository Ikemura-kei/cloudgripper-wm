# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["sam2>=1.1.0", "torch", "torchvision", "numpy", "opencv-python", "huggingface_hub", "pyyaml",
#                 "scikit-learn", "requests", "websocket-client", "gymnasium", "shapely", "matplotlib"]
# ///
"""Play-data collection on one cell (cloudgripper_wm/play.py). MOVES THE ROBOT, unattended once started.

  export CLOUDGRIPPER_TOKEN=...
  uv run scripts/data/collect_play.py --out DIR --episodes N [--seed S] [--no-window]

DIR is the session folder; running again with the same DIR continues its episode numbers. Before each episode the
scene check (reset once if needed), the self-check at the start, every 15 episodes and after a surprise; a stop
raises the arm, opens the gripper and exits 1 with the reason (session.jsonl). Ctrl-C stops after the move under way;
the episode in progress then has no steps.npz and is skipped by the conversion.
Convert to training data with scripts/data/play_to_lance.py (parent venv: stable-worldmodel).

--notify ADDR (Kei, 2026-12-03) emails ADDR when the collection ends other than "done": a stop (reason from
session.jsonl), Ctrl-C, the terminal closed (SIGHUP), SIGTERM, or a crash (traceback). SMTP settings come from the
environment, never the repo: CG_SMTP_HOST, CG_SMTP_PORT (587: STARTTLS, 465: SSL, else plain), CG_SMTP_USER, CG_SMTP_PASSWORD,
CG_SMTP_FROM (default: the user). `--notify ADDR --notify-test` sends a test email and exits. A power cut, SIGKILL or
the machine sleeping cannot be reported."""
import argparse
import os
import faulthandler
import json
import signal
import smtplib
import socket
import sys
import traceback
from email.message import EmailMessage
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "third_party/cloudgripper-api"), str(ROOT)]
import numpy as np  # noqa: E402

from cloudgripper_wm.envs.cloudgripper_env import CloudGripperEnv  # noqa: E402
from cloudgripper_wm.envs.constants import PLAY_MAX_DELTA  # noqa: E402
from cloudgripper_wm.envs.filter_view import SessionView  # noqa: E402
from cloudgripper_wm.envs.filtered_wrapper import FilteredCloudGripperWrapper  # noqa: E402
from cloudgripper_wm.envs.robot_pool import RobotPool  # noqa: E402
from cloudgripper_wm.play import Recorder, collect  # noqa: E402
from cloudgripper_wm.primitives import Primitives  # noqa: E402

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--robot", default="robot20")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--seed", type=int, default=None, help="default: from the clock (logged)")
    p.add_argument("--kind", choices=("play", "cover", "shape", "diag", "task"), default="play",
                   help="cover / shape: workspace-coverage / shape episodes (cloudgripper_wm/cover.py)")
    p.add_argument("--cover-from", nargs="*", default=[], metavar="SESSION",
                   help="--kind cover: sessions whose arm poses count as visited (the --out session always does)")
    p.add_argument("--task", nargs=2, metavar=("TASK_FILE", "NAME"), help="kind task: the task file (seen_tasks) and the task's name")
    p.add_argument("--no-window", action="store_true", help="no live window (the video is still written)")
    p.add_argument("--notify", action="append", default=[], metavar="ADDR", help="email ADDR if the collection does not finish")
    p.add_argument("--notify-test", action="store_true", help="send a test email to --notify and exit")
    a = p.parse_args()


    def notify(subject: str, body: str) -> None:
        """Email --notify; a failure to send is printed, never raised (the collection's own exit matters more)."""
        if not a.notify:
            return
        try:
            e = os.environ
            host, port, user = e["CG_SMTP_HOST"], int(e.get("CG_SMTP_PORT", "587")), e.get("CG_SMTP_USER")
            m = EmailMessage()
            m["Subject"], m["From"], m["To"] = f"[cloudgripper {a.robot}] {subject}", e.get("CG_SMTP_FROM", user), ", ".join(a.notify)
            m.set_content(body)
            with (smtplib.SMTP_SSL(host, port, timeout=30) if port == 465 else smtplib.SMTP(host, port, timeout=30)) as s:
                if port == 587:
                    s.starttls()
                if user:
                    s.login(user, e["CG_SMTP_PASSWORD"])
                s.send_message(m)
            print(f"== notified {', '.join(a.notify)}", flush=True)
        except Exception as err:  # noqa: BLE001
            print(f"== could not send the notification: {type(err).__name__}: {err}", flush=True)


    if a.notify_test:
        notify("test", f"Test from collect_play.py on {socket.gethostname()}, session {Path(a.out).resolve()}.")
        sys.exit(0)


    def _signal(num, _frame):
        raise SystemExit(f"terminated by {signal.Signals(num).name}")


    signal.signal(signal.SIGTERM, _signal)
    signal.signal(signal.SIGHUP, _signal)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stacks = open(out / "stacks.txt", "a")  # kill -USR1 <pid>: every thread's stack here, the run goes on (a stall's place)
    faulthandler.register(signal.SIGUSR1, file=stacks, all_threads=True)
    seed = a.seed if a.seed is not None else int(np.random.SeedSequence().entropy % 2**31)
    RobotPool.configure([a.robot])
    env = FilteredCloudGripperWrapper(CloudGripperEnv(max_delta=PLAY_MAX_DELTA, dwell_time=0.5, reset_dwell_time=2.0),
                                      log_path=str(out / "blocked.jsonl"))
    view = SessionView(env, out / f"video_{seed}", window=not a.no_window)
    rec = Recorder(env, out)
    reason, detail = "interrupted", ""
    try:
        env.reset()
        prim = Primitives(env, on_step=lambda label, blocked: (view.show(label, blocked), rec.step(label, blocked)))
        print(f"seed {seed}", flush=True)
        task = None
        if a.kind == "task":
            from cloudgripper_wm import seen_tasks
            done_before = sum(1 for l in open(out / "session.jsonl") if (e := json.loads(l)).get("event") == "episode_end"
                              and e.get("kind") == "task" and e.get("reached")) if (out / "session.jsonl").exists() else 0
            task = seen_tasks.load(*a.task, first_pose=done_before)  # a continued session goes on with the next goal pose
        reason = collect(prim, rec, out, a.episodes, np.random.default_rng(seed), kind=a.kind, cover_from=a.cover_from, task=task)
    except KeyboardInterrupt:
        reason, detail = "interrupted (Ctrl-C)", traceback.format_exc()  # where it was: a stall shows its place
        raise
    except SystemExit as err:
        reason = str(err)
        raise
    except BaseException:
        reason, detail = "crashed", traceback.format_exc()
        raise
    finally:
        try:
            view.close(save_pose=True)
            env.close()
        finally:
            print(f"== collection: {reason}", flush=True)
            if reason != "done":
                log = out / "session.jsonl"
                tail = "".join(log.read_text().splitlines(True)[-15:]) if log.exists() else "(no session.jsonl)"
                done = len(list((out / "episodes").glob("ep_*/steps.npz"))) if (out / "episodes").exists() else 0
                notify(f"collection stopped: {reason[:80]}",
                       f"Reason: {reason}\n\nSession: {out.resolve()} on {socket.gethostname()}, seed {seed}\n"
                       f"Complete episodes in the session: {done}\n\n{detail}\nLast session.jsonl lines:\n{tail}")
    sys.exit(0 if reason == "done" else 1)


if __name__ == "__main__":  # the arrange search (kind task) spawns workers, which import this file again
    main()
