"""Pseudo VR source (UNTESTED on a headset). Shows how OpenXR/Vuer poses become a TeleopFrame.

Real use: replace `poll` with a function that reads the headset (e.g. a Vuer `HAND_MOVE` / controller event handler,
or pyopenxr `locate_space` + action states) and returns the dict described below. Nothing after TeleopFrame changes.
"""
import numpy as np, mujoco
from teleop.frame import Hand, TeleopFrame

# OpenXR frame: x right, y up, z back (towards the user). Operator frame: x right, y forward, z up.
C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


def xr_to_operator(pos, quat_wxyz):
    """pos (3,) metres, quat wxyz in the OpenXR frame -> 4x4 in the operator frame."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat_wxyz, float))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = C @ R.reshape(3, 3) @ C.T, C @ np.asarray(pos, float)
    return T


class VRStub:
    """poll() -> {"t": runtime seconds, "head": (pos, quat) | None,
                  "left"/"right": {"pos", "quat", "trigger": 0..1, "grip": bool, "tracked": bool}}.
    Controller grip button = clutch, analog trigger = gripper."""

    def __init__(self, poll):
        self.poll = poll

    def frame(self, t=0.0):
        s = self.poll()
        hands = {}
        for a in ("left", "right"):
            c = s.get(a)
            if c is not None:
                hands[a] = Hand(xr_to_operator(c["pos"], c["quat"]), float(c["trigger"]), bool(c["grip"]), bool(c["tracked"]))
        head = xr_to_operator(*s["head"]) if s.get("head") else None
        return TeleopFrame(t=s["t"], hands=hands, head=head)
