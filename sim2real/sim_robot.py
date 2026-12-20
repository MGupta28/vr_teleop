import numpy as np
from sim2real.robot_interface import RobotArm


class SimRobot(RobotArm):
    """A Session arm behind the RobotArm interface. Commands are written to the actuators; the caller steps physics."""

    def __init__(self, sess, arm):
        self.s, self.arm, self.stopped = sess, arm, False
        self.j7 = sess.model.joint(f"{arm}/joint7").qposadr[0]

    def read_joints(self):
        return self.s.data.qpos[self.s.qadr[self.arm]].copy()

    def read_gripper(self):
        return float(self.s.data.qpos[self.j7])

    def command_joints(self, q):
        if not self.stopped:
            self.s.data.ctrl[self.s.act[self.arm][:6]] = q

    def command_gripper(self, travel):
        if not self.stopped:
            self.s.data.ctrl[self.s.act[self.arm][6]] = travel

    def estop(self):
        self.stopped = True
        self.s.data.ctrl[self.s.act[self.arm][:6]] = self.read_joints()
