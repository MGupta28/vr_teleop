from dataclasses import dataclass
import numpy as np
from teleop.ik import ArmIK
from teleop.scene import ARMS


@dataclass
class ArmCmd:
    q: np.ndarray
    grip: float                 # finger travel [m]
    target_pos: np.ndarray      # arm base frame
    target_R: np.ndarray
    state: str                  # IDLE HOMING READY ENGAGED PAUSED
    ik_ok: bool = True
    at_limit: np.ndarray = None
    rate_limited: bool = False
    ws_clamped: bool = False


@dataclass
class Out:
    cmds: dict
    respawn: bool = False


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class _Arm:
    def __init__(self, cfg, name):
        self.ik = ArmIK(cfg)
        self.B = _rz(np.deg2rad(cfg["arms"][name]["yaw_deg"]))   # arm base -> world rotation
        self.reset()

    def reset(self):
        self.q = None
        self.grip = 0.0                    # fraction closed
        self.engaged = False
        self.clutch_prev = True            # a clutch held on entry must be released first
        self.C0 = self.E0 = self.q_from = None
        self.last = dict(ik_ok=True, at_limit=np.zeros(6, bool), rate_limited=False, ws_clamped=False)


class TeleopController:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dt = 1.0 / cfg["rates"]["control_hz"]
        m = cfg["mapping"]
        self.scale, self.rot_mode, self.watchdog = m["scale"], m["rotation"], m["watchdog_s"]
        self.open_m, self.grip_rate = m["gripper"]["open_m"], m["gripper"]["rate"]
        self.vmax = cfg["ik"]["max_joint_speed"]
        self.ready = np.array(cfg["ready_q"], float)
        w = cfg["workspace"]
        self.lo = np.array([w[a][0] for a in "xyz"])
        self.hi = np.array([w[a][1] for a in "xyz"])
        self.arms = {n: _Arm(cfg, n) for n in ARMS}
        self.reset()

    def reset(self):
        for a in self.arms.values():
            a.reset()
        self.mode, self.home_t, self.home_T = "IDLE", 0.0, 0.0

    def _home(self):
        self.mode, self.home_t = "HOMING", 0.0
        far = 0.0
        for a in self.arms.values():
            a.engaged, a.q_from = False, a.q.copy()
            far = max(far, np.abs(self.ready - a.q).max())
        self.home_T = max(self.cfg["mapping"]["homing_s"], 1.5 * far / self.vmax)

    def _target(self, a, hand):
        dp = a.B.T @ (hand.pose[:3, 3] - a.C0[0])
        pos = a.E0[0] + self.scale * dp
        dR = hand.pose[:3, :3] @ a.C0[1].T
        if self.rot_mode == "off":
            dR = np.eye(3)
        elif self.rot_mode == "yaw":
            dR = _rz(np.arctan2(dR[1, 0], dR[0, 0]))
        return pos, (a.B.T @ dR @ a.B) @ a.E0[1]

    def _run(self, a, hand, live):
        clutch = bool(live and hand.clutch)
        rising = clutch and not a.clutch_prev
        a.clutch_prev = clutch
        if a.engaged and not clutch:
            a.engaged = False
        if rising:
            a.engaged, a.C0, a.E0 = True, (hand.pose[:3, 3].copy(), hand.pose[:3, :3].copy()), a.ik.fk(a.q)
        pos, R = a.ik.fk(a.q)
        st = dict(ik_ok=True, at_limit=a.ik.at_limit(a.q), rate_limited=False, ws_clamped=False)
        if a.engaged:
            pos, R = self._target(a, hand)
            clipped = np.clip(pos, self.lo, self.hi)
            st["ws_clamped"], pos = bool((clipped != pos).any()), clipped
            q_sol, st["ik_ok"], st["at_limit"] = a.ik.solve(pos, R, a.q)
            step = np.clip(q_sol - a.q, -self.vmax * self.dt, self.vmax * self.dt)
            st["rate_limited"] = bool((step != q_sol - a.q).any())
            a.q = a.q + step
            d = np.clip(hand.trigger - a.grip, -self.grip_rate * self.dt, self.grip_rate * self.dt)
            a.grip = float(np.clip(a.grip + d, 0, 1))
        a.last = st
        return pos, R

    def step(self, frame, q_meas, age=0.0):
        for n, a in self.arms.items():
            if a.q is None:
                a.q = np.array(q_meas[n], float)
        respawn = bool(frame.reset)
        if frame.reset or (frame.start and self.mode == "IDLE"):
            self._home()
        elif frame.pause and self.mode in ("READY", "PAUSED"):
            self.mode = "PAUSED" if self.mode == "READY" else "READY"
            for a in self.arms.values():
                a.engaged = False
        if self.mode == "HOMING":
            self.home_t += self.dt
            u = min(self.home_t / self.home_T, 1.0)
            s = u * u * (3 - 2 * u)
            for a in self.arms.values():
                a.q = a.q_from + s * (self.ready - a.q_from)
                a.grip = max(a.grip - self.grip_rate * self.dt, 0.0)
            if u >= 1.0:
                self.mode = "READY"
        cmds = {}
        for n, a in self.arms.items():
            hand = frame.hands.get(n)
            live = hand is not None and hand.valid and age <= self.watchdog
            if self.mode == "READY":
                pos, R = self._run(a, hand, live)
            else:
                a.clutch_prev = bool(live and hand.clutch)
                pos, R = a.ik.fk(a.q)
                a.last = dict(ik_ok=True, at_limit=a.ik.at_limit(a.q), rate_limited=False, ws_clamped=False)
            state = "ENGAGED" if self.mode == "READY" and a.engaged else self.mode
            cmds[n] = ArmCmd(a.q.copy(), self.open_m * (1 - a.grip), pos, R, state, **a.last)
        return Out(cmds, respawn)
