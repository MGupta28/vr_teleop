"""Gripper + full arm with pre-saved poses: replays trajectories/pick_place.npz (left arm: tray -> nest, then right arm: nest -> bin)
through the controller and reports. Regenerate the file with scripts/make_trajectories.py."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from teleop.session import Session
from teleop.sources.trajectory import Trajectory

PATH = ROOT / "trajectories/pick_place.npz"
NEST = np.array([0.0, 0.0, 0.824])            # cube centre at rest in the nest (world)
BIN = np.array([0.32, 0.0, 0.826])            # cube centre at rest on the bin floor (world)


def run():
    s = Session()
    src = Trajectory(s, PATH)
    d = s.data
    z0 = d.body("cube1").xpos[2]
    moves = np.nonzero(np.any(np.diff(src.pos["left"], axis=0) != 0, axis=1))[0]
    n_left = moves[-1] + 2                                   # first row after the left arm is back at ready
    r = {a: dict(lift=0.0, held=0.0, ik_fail=0, limit=0) for a in ("left", "right")}
    nest_err = None
    while not src.done:
        out = s.tick(src.frame(d.time))
        if s.ctrl.mode != "READY":
            continue
        if src.i == n_left:
            nest_err = np.linalg.norm(d.body("cube1").xpos[:2] - NEST[:2])
        cube = d.body("cube1").xpos
        for a in r:
            c = out.cmds[a]
            r[a]["ik_fail"] += not c.ik_ok
            r[a]["limit"] += bool(c.at_limit.any())
            if (a == "left") == (src.i < n_left):
                r[a]["lift"] = max(r[a]["lift"], cube[2] - z0)
                if cube[2] - z0 > 0.05 and np.linalg.norm(cube - s.ee_world(a)[:3, 3]) < 0.04:
                    r[a]["held"] += s.dt
    for _ in range(int(1.0 / s.dt)):
        s.tick(src.frame(d.time))
    cube = d.body("cube1").xpos - BIN
    in_bin = abs(cube[0]) < 0.09 and abs(cube[1]) < 0.07 and cube[2] < 0
    ok = all(v["lift"] > 0.05 and v["held"] >= 2.0 for v in r.values()) and nest_err < 0.02 and in_bin
    return dict(left_lift_m=r["left"]["lift"], left_held_s=r["left"]["held"], nest_err_m=nest_err,
                right_lift_m=r["right"]["lift"], right_held_s=r["right"]["held"], final_pos=cube + BIN, in_bin=in_bin,
                ik_fail_ticks=sum(v["ik_fail"] for v in r.values()), limit_ticks=sum(v["limit"] for v in r.values()), ok=ok)


if __name__ == "__main__":
    r = run()
    print({k: v if isinstance(v, (bool, np.bool_)) else np.round(v, 4).tolist() for k, v in r.items()})
    sys.exit(0 if r["ok"] else 1)
