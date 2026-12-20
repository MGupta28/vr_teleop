import numpy as np, mujoco
from teleop.frame import Hand, TeleopFrame
from teleop.scene import ARMS


def densify(waypoints, dt):
    """waypoints: [(pos[3], trigger, move_s, dwell_s)]. Smoothstep move to pos (trigger of the previous waypoint), then dwell with this trigger.
    Returns pos (N,3), trigger (N,) sampled every dt."""
    pos, trig = [np.asarray(waypoints[0][0], float)], [waypoints[0][1]]
    for k in range(len(waypoints)):
        p, tr, move, dwell = waypoints[k]
        p, prev = np.asarray(p, float), pos[-1]
        for i in range(1, int(round(move / dt)) + 1):
            u = i / round(move / dt)
            pos.append(prev + (p - prev) * u * u * (3 - 2 * u))
            trig.append(waypoints[k - 1][1] if k else tr)
        for _ in range(int(round(dwell / dt))):
            pos.append(p)
            trig.append(tr)
    return np.array(pos), np.array(trig, float)


def save(path, dt, arms):
    """arms: {arm: (pos (N,3) world, quat (4,) wxyz fixed hand orientation, trigger (N,))}."""
    d = {"dt": dt}
    for a, (pos, quat, trig) in arms.items():
        d[f"{a}_pos"], d[f"{a}_quat"], d[f"{a}_trigger"] = pos, quat, trig
    np.savez(path, **d)


class Trajectory:
    """Replays a saved world-frame hand trajectory. Hands follow the arm (clutch off) until the controller is READY, then clutch engages."""

    def __init__(self, sess, path):
        z = np.load(path)
        assert abs(float(z["dt"]) - sess.dt) < 1e-9, "trajectory dt must equal the control period"
        self.sess, self.i, self.started = sess, 0, False
        self.arms = [a for a in ARMS if f"{a}_pos" in z]
        self.pos = {a: z[f"{a}_pos"] for a in self.arms}
        self.trig = {a: z[f"{a}_trigger"] for a in self.arms}
        self.R = {}
        for a in self.arms:
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, z[f"{a}_quat"])
            self.R[a] = R.reshape(3, 3)
        self.n = len(next(iter(self.pos.values())))

    @property
    def done(self):
        return self.i >= self.n

    def frame(self, t=0.0):
        ready = self.sess.ctrl.mode == "READY"
        hands = {}
        for a in ARMS:
            T = self.sess.ee_world(a)
            clutch, trig = False, 0.0
            if a in self.arms and ready and not self.done:
                T[:3, :3], T[:3, 3] = self.R[a], self.pos[a][self.i]
                clutch, trig = True, self.trig[a][self.i]
            hands[a] = Hand(T, trig, clutch)
        if ready and not self.done:
            self.i += 1
        f = TeleopFrame(t=t, hands=hands, start=not self.started)
        self.started = True
        return f
