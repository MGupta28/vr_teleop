"""Real AgileX Piper over CAN via piper_sdk. UNTESTED (no hardware); written against piper_sdk's C_PiperInterface_V2.
Setup on the real machine: `pip install piper_sdk`, bring the CAN bus up (`can_activate.sh can0 1000000`).
--dry-run never imports piper_sdk and prints what it would send."""
import numpy as np
from sim2real.robot_interface import RobotArm

DEG_MILLI = 1000 * 180 / np.pi     # rad -> 0.001 deg (SDK joint unit)
MM_MILLI = 1000 * 1000             # m -> 0.001 mm (SDK gripper unit)


class PiperRobot(RobotArm):
    def __init__(self, can="can0", dry_run=True, speed_pct=30, gripper_effort=1000):
        self.dry, self.speed, self.effort = dry_run, speed_pct, gripper_effort
        self.q, self.grip = np.zeros(6), 0.0
        if dry_run:
            return
        from piper_sdk import C_PiperInterface_V2
        self.p = C_PiperInterface_V2(can)
        self.p.ConnectPort()
        while not self.p.EnablePiper():
            pass

    def read_joints(self):
        if self.dry:
            return self.q.copy()
        js = self.p.GetArmJointMsgs().joint_state
        return np.array([getattr(js, f"joint_{i}") for i in range(1, 7)]) / DEG_MILLI

    def read_gripper(self):
        # SDK reports total opening in 0.001 mm; two fingers share it
        return self.grip if self.dry else self.p.GetArmGripperMsgs().gripper_state.grippers_angle / MM_MILLI / 2

    def command_joints(self, q):
        v = [int(round(x * DEG_MILLI)) for x in q]
        if self.dry:
            print(f"[dry-run] MotionCtrl_2(0x01, 0x01, {self.speed}, 0x00); JointCtrl{tuple(v)}")
            self.q = np.asarray(q, float)
            return
        self.p.MotionCtrl_2(0x01, 0x01, self.speed, 0x00)
        self.p.JointCtrl(*v)

    def command_gripper(self, travel):
        v = int(round(2 * travel * MM_MILLI))
        if self.dry:
            print(f"[dry-run] GripperCtrl({v}, {self.effort}, 0x01, 0)")
            self.grip = travel
            return
        self.p.GripperCtrl(abs(v), self.effort, 0x01, 0)

    def estop(self):
        if self.dry:
            print("[dry-run] EmergencyStop / MotionCtrl_1(0x01, 0, 0)")
            return
        self.p.MotionCtrl_1(0x01, 0, 0)
