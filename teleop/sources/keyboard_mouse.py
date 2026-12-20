import numpy as np, mujoco
from teleop.frame import Hand, TeleopFrame
from teleop.scene import ARMS

MOVE = {"w": (0, 1, 0), "s": (0, -1, 0), "a": (-1, 0, 0), "d": (1, 0, 0), "e": (0, 0, 1), "q": (0, 0, -1)}  # world axes
ROT = {"j": (2, 1), "l": (2, -1), "i": (0, 1), "k": (0, -1)}                                              # (world axis, sign)
HELP = ["WASD move  Q/E down/up  J/L yaw  I/K pitch", "1/2 select arm  C clutch  G gripper  H hand markers  P pause  R reset  Enter record/save  Bksp discard  Esc quit",
        "mouse: left-drag = move in view plane, right-drag = forward/back"]


def _rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    R = np.eye(3)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


class KeyboardMouse:
    """Virtual hands (also drawn as the green ghosts): keys and mouse move the active arm's hand."""

    def __init__(self, sess, cam="front", listen=True):
        self.sess, self.cam = sess, sess.model.camera(cam)
        self.px = sess.cfg["display"]["height"]
        self.speed, self.rot_speed = 0.15, 1.0
        self.hand = {a: sess.ee_world(a) for a in ARMS}
        self.clutch = dict.fromkeys(ARMS, False)
        self.trigger = dict.fromkeys(ARMS, 0.0)
        self.active, self.down, self.taps, self.drags, self.started, self.quit, self.show_ghost, self.events = "left", set(), [], [], False, False, False, []
        self.listener = None
        if listen:
            from pynput import keyboard
            self.listener = keyboard.Listener(on_press=lambda k: self.press(self._name(k)), on_release=lambda k: self.release(self._name(k)))
            self.listener.start()

    @staticmethod
    def _name(key):
        return (getattr(key, "char", None) or key.name).lower()

    def press(self, k):
        if k not in self.down:
            self.taps.append(k)
        self.down.add(k)

    def release(self, k):
        self.down.discard(k)

    def drag(self, dx, dy, depth=False):
        self.drags.append((dx, dy, depth))

    def take_events(self):
        ev, self.events = self.events, []
        return ev

    def restart(self):
        """After Session.reset_episode(): next frame carries the start event again."""
        self.started, self.taps, self.drags = False, [], []
        self.clutch, self.trigger = dict.fromkeys(ARMS, False), dict.fromkeys(ARMS, 0.0)

    def stop(self):
        self.listener and self.listener.stop()

    def _apply_drags(self, H):
        d = self.sess.data
        R = d.cam_xmat[self.cam.id].reshape(3, 3)
        right, up, fwd = R[:, 0], R[:, 1], -R[:, 2]
        z = (H[:3, 3] - d.cam_xpos[self.cam.id]) @ fwd
        m = 2 * z * np.tan(np.deg2rad(self.cam.fovy[0]) / 2) / self.px      # metres per pixel at the hand's depth
        fh = np.array([fwd[0], fwd[1], 0.0]) / np.linalg.norm(fwd[:2])
        for dx, dy, depth in self.drags:
            H[:3, 3] += m * (-dy * fh if depth else dx * right - dy * up)
        self.drags = []

    def frame(self, t=0.0):
        dt, ev = self.sess.dt, dict(start=not self.started)
        self.started = True
        for k in self.taps:
            if k in ("1", "2"):
                self.active = ARMS[int(k) - 1]
            elif k == "c":
                self.clutch[self.active] = not self.clutch[self.active]
            elif k == "g":
                self.trigger[self.active] = 1.0 - self.trigger[self.active]
            elif k == "h":
                self.show_ghost = not self.show_ghost
            elif k == "p":
                ev["pause"] = True
            elif k in ("enter", "backspace"):
                self.events.append("record" if k == "enter" else "discard")
            elif k == "esc":
                self.quit = True
            elif k == "r":
                ev["reset"] = True
                self.clutch, self.trigger = dict.fromkeys(ARMS, False), dict.fromkeys(ARMS, 0.0)
        self.taps = []
        if self.sess.ctrl.mode != "READY" or ev.get("reset"):
            self.hand = {a: self.sess.ee_world(a) for a in ARMS}
            self.drags = []
        H = self.hand[self.active]
        for k in self.down & MOVE.keys():
            H[:3, 3] += self.speed * dt * np.array(MOVE[k], float)
        for k in self.down & ROT.keys():
            axis, sign = ROT[k]
            H[:3, :3] = _rot(axis, sign * self.rot_speed * dt) @ H[:3, :3]
        self._apply_drags(H)
        d = self.sess.data
        for a in ARMS:
            i = self.sess.model.body(f"{a}_target").mocapid[0]
            d.mocap_pos[i] = self.hand[a][:3, 3]
            mujoco.mju_mat2Quat(d.mocap_quat[i], self.hand[a][:3, :3].ravel())
        return TeleopFrame(t=t, hands={a: Hand(self.hand[a].copy(), self.trigger[a], self.clutch[a]) for a in ARMS}, **ev)
