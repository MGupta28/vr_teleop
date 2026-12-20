import numpy as np


class Safety:
    """Last line of defence between the controller and any RobotArm. Same code for sim and real.
    Limits velocity and acceleration, clips to joint limits, rejects commands outside the workspace box,
    and holds when the command is stale, the deadman is released or e-stop was hit."""

    def __init__(self, q0, limits, max_vel=2.0, max_acc=10.0, watchdog_s=0.2, box=None, ee_fn=None):
        """limits (6,2) rad; box {x,y,z: [min,max]} in the arm base frame with ee_fn(q) -> position there."""
        self.q, self.v, self.t = np.asarray(q0, float).copy(), np.zeros(6), None
        self.lim, self.vmax, self.amax, self.wd = np.asarray(limits, float), max_vel, max_acc, watchdog_s
        self.box = None if box is None else np.array([box[k] for k in "xyz"])
        self.ee_fn, self.estopped, self.reason = ee_fn, False, None

    def estop(self):
        self.estopped = True

    def step(self, q_cmd, now, stamp=None, deadman=True):
        """now, stamp: seconds on one clock; stamp is when q_cmd was produced. Returns the safe joint command."""
        dt, self.t = (0.0 if self.t is None else now - self.t), now
        stale = stamp is not None and now - stamp > self.wd
        self.reason = "estop" if self.estopped else "deadman" if not deadman else "stale" if stale else None
        if dt <= 0 or self.reason:
            self.v[:] = 0
            return self.q.copy()
        v_des = np.clip((np.asarray(q_cmd, float) - self.q) / dt, -self.vmax, self.vmax)
        v = self.v + np.clip(v_des - self.v, -self.amax * dt, self.amax * dt)
        q = np.clip(self.q + v * dt, self.lim[:, 0], self.lim[:, 1])
        if self.box is not None:
            p = self.ee_fn(q)
            if np.any(p < self.box[:, 0]) or np.any(p > self.box[:, 1]):
                self.reason, self.v[:] = "workspace", 0
                return self.q.copy()
        self.q, self.v = q, (q - self.q) / dt
        return q.copy()
