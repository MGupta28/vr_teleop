"""Run the saved trajectories (circle, pick_place, fast) headless through the same controller as live teleop and report
tracking error, latency, IK failures and joint-limit hits. Any other source (webcam, headset, replay) gets the same report from run_teleop.py.
  python scripts/run_benchmark.py [--latency-ms 50]   # delay the input by N ms to see how latency shows up"""
import argparse, json, sys, time
from copy import copy
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from teleop.metrics import Metrics
from teleop.session import Session
from teleop.sources.trajectory import Trajectory

BIN = np.array([0.32, 0.0])           # bin centre (world); cube must rest on its floor


def run(name, log_root, latency_ms=0.0, tail=1.0):
    s = Session()
    s.metrics = Metrics(s, log_root, name, session_id=name)
    s.reset_episode()
    src = Trajectory(s, ROOT / f"trajectories/{name}.npz")
    lag, hist, left = int(round(latency_ms / 1e3 / s.dt)), [], int(tail / s.dt)
    while left >= 0:
        hist.append(src.frame(s.data.time))
        f = copy(hist[max(0, len(hist) - 1 - lag)])
        if len(hist) - 1 - lag > 0:
            f.start = False
        s.tick(f, age=lag * s.dt)
        left -= src.done
    m = s.metrics.close()
    if name == "pick_place":
        c = s.data.body("cube1").xpos
        m["task_ok"] = bool(abs(c[0] - BIN[0]) < 0.09 and abs(c[1] - BIN[1]) < 0.07 and abs(c[2] - 0.826) < 0.005)
    return m


def row(name, m):
    arms = [a for a, t in m["tracking_error"].items() if t]
    if not arms:
        return [name, "none engaged", *["-"] * 9, str(m["watchdog_trips"]) + " wd trips", "-"]
    avg = lambda k: np.mean([m["tracking_error"][a][k] for a in arms])
    mx = lambda k: max(m["tracking_error"][a][k] for a in arms)
    lag = [m["latency"]["motion_lag_ms"][a] for a in arms if m["latency"]["motion_lag_ms"][a] is not None]
    ticks = sum(m["engaged_ticks"].values())
    return [name, "+".join(arms), f"{avg('pos_rms_mm'):.1f}", f"{mx('pos_max_mm'):.1f}", f"{avg('rot_rms_deg'):.1f}", f"{np.mean(lag):.0f}" if lag else "-",
            f"{m['latency']['input_age_ms']['p95']:.0f}", f"{m['latency']['controller_ms']['p95']:.2f}", str(sum(m["ik"]["failure_events"].values())),
            str(sum(m["joint_limit_hits"].values())), f"{100 * sum(m['speed_limited_ticks'].values()) / max(ticks, 1):.0f}%",
            f"{100 * sum(m['workspace_clamped_ticks'].values()) / max(ticks, 1):.0f}%", {True: "ok", False: "FAIL", None: "-"}[m.get("task_ok")]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--latency-ms", type=float, default=0.0)
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--only", nargs="*", default=["circle", "pick_place", "fast"])
    args = ap.parse_args()
    root = Path(args.log_dir) / f"benchmark-{time.strftime('%Y%m%d-%H%M%S')}"
    res = {n: run(n, root, args.latency_ms) for n in args.only}
    head = ["trajectory", "arms", "pos rms mm", "pos max mm", "rot rms deg", "lag ms", "in age p95 ms", "ctrl p95 ms", "IK fails", "limit hits", "speed-lim", "ws-clamp", "task"]
    rows = [head] + [row(n, m) for n, m in res.items()]
    w = [max(len(r[i]) for r in rows) for i in range(len(head))]
    print("\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(r)) for r in rows))
    (root / "benchmark.json").write_text(json.dumps(res, indent=2))
    print(f"\ninput latency {args.latency_ms:.0f} ms; logs: {root}")
