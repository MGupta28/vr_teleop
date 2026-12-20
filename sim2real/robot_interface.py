from abc import ABC, abstractmethod


class RobotArm(ABC):
    """One arm. Units: rad, metres (finger travel per finger), seconds."""

    @abstractmethod
    def read_joints(self): ...        # (6,) rad
    @abstractmethod
    def read_gripper(self): ...       # finger travel [m]
    @abstractmethod
    def command_joints(self, q): ...  # (6,) rad
    @abstractmethod
    def command_gripper(self, travel): ...
    @abstractmethod
    def estop(self): ...              # stop and hold; must be safe to call repeatedly
