"""Write the pre-saved world-frame hand trajectories to trajectories/ (dense, one row per control tick, see teleop/sources/trajectory.py).
  circle.npz      both arms, 8 cm radius horizontal circle in 5 s (1 s ramp in/out)
  pick_place.npz  left arm: tray cube -> nest, then right arm: nest -> bin (approach, grasp, lift, carry, place/drop, release, retreat)
  fast.npz        both arms, figure-eight, +-10 cm at 1 Hz for 5 s (stress: speed limit, servo lag)"""
import sys
from pathlib import Path
import numpy as np, mujoco

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from teleop.scene import ARMS
from teleop.session import Session
from teleop.sources.trajectory import densify, save

OUT = ROOT / "trajectories"
NEST = np.array([0.0, 0.0, 0.824])            # cube centre at rest in the nest (world)
BIN = np.array([0.32, 0.0, 0.90])             # release point above the bin floor (world); bin walls are 0.06 m


def ready_pose(s, arm):
    a = s.ctrl.arms[arm]
    p, R = a.ik.fk(s.cfg["ready_q"])
    return np.array(s.cfg["arms"][arm]["base_pos"]) + a.B @ p, a.B @ R


def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def from_displacement(s, fn, T):
    """fn(t) -> displacement in the arm base frame (x forward, y left, z up); applied around each arm's ready pose."""
    t = np.arange(int(round(T / s.dt)) + 1) * s.dt
    d = np.array([fn(x) for x in t])
    arms = {}
    for a in ARMS:
        p, R = ready_pose(s, a)
        arms[a] = (p + d @ s.ctrl.arms[a].B.T, quat(R), np.zeros(len(t)))
    return arms


def circle(s, r=0.08, period=5.0, ramp=1.0):
    def fn(t):
        if t < ramp:
            return np.array([r * smooth(t / ramp), 0, 0])
        if t < ramp + period:
            phi = 2 * np.pi * (t - ramp) / period
            return np.array([r * np.cos(phi), r * np.sin(phi), 0])
        return np.array([r * (1 - smooth((t - ramp - period) / ramp)), 0, 0])
    return from_displacement(s, fn, period + 2 * ramp)


def fast(s, amp=0.10, f=1.0, cycles=5, ramp=0.5):
    T = cycles / f
    def fn(t):
        env = smooth(t / ramp) * smooth((T + 2 * ramp - t) / ramp)
        u = t - ramp
        return env * np.array([0.5 * amp * np.sin(4 * np.pi * f * u), amp * np.sin(2 * np.pi * f * u), 0])
    return from_displacement(s, fn, T + 2 * ramp)


def pick_place(s):
    """Left: tray cube -> nest. Then right: nest -> dropped into the bin."""
    cube = s.data.body("cube1").xpos.copy()
    up = np.array([0, 0, 0.10])
    out = {}
    pl, R = ready_pose(s, "left")
    a = R[:, 2]                                            # approach axis (same for both arms: same base yaw)
    grasp, place = cube + 0.015 * a, NEST + 0.015 * a      # pads centre is 0.015 behind the ee point
    left = [(pl, 0, 0, 0.3), (grasp - 0.07 * a, 0, 1.5, 0.2), (grasp, 0, 1.2, 0.2), (grasp, 1, 0, 1.0),
            (grasp + up, 1, 1.2, 0.5), (place + up, 1, 2.0, 0.5), (place, 1, 1.2, 0.3), (place, 0, 0, 1.0), (place + up, 0, 1.0, 0.3),
            (pl, 0, 1.5, 0.2)]
    lp, lt = densify(left, s.dt)
    pr, Rr = ready_pose(s, "right")
    grasp2, drop = NEST + 0.015 * a, BIN + 0.015 * a
    right = [(pr, 0, 0, len(lp) * s.dt), (grasp2 - 0.07 * a, 0, 1.5, 0.2), (grasp2, 0, 1.2, 0.2), (grasp2, 1, 0, 1.0),
             (grasp2 + up, 1, 1.2, 0.5), (drop + up, 1, 2.0, 0.5), (drop + up, 0, 0, 1.0), (drop + up, 0, 0, 0.3), (pr, 0, 1.5, 0.5)]
    rp, rt = densify(right, s.dt)
    n = max(len(lp), len(rp))
    pad = lambda x, k: np.concatenate([x, np.repeat(x[-1:], k - len(x), axis=0)])
    return {"left": (pad(lp, n), quat(R), pad(lt, n)), "right": (pad(rp, n), quat(Rr), pad(rt, n))}


if __name__ == "__main__":
    s = Session()
    OUT.mkdir(exist_ok=True)
    for name, fn in (("circle", circle), ("pick_place", pick_place), ("fast", fast)):
        arms = fn(s)
        save(OUT / f"{name}.npz", s.dt, arms)
        n = len(next(iter(arms.values()))[0])
        print(f"wrote trajectories/{name}.npz: {n} rows, {n * s.dt:.1f} s, arms {list(arms)}")
