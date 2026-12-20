from dataclasses import dataclass, field
import numpy as np


@dataclass
class Hand:
    pose: np.ndarray                 # 4x4 in the operator frame (x right, y forward, z up), metres
    trigger: float = 0.0             # 0 open .. 1 closed
    clutch: bool = False             # True = engaged
    valid: bool = True               # False = tracking lost


@dataclass
class TeleopFrame:
    t: float = 0.0                   # capture time on the source's clock [s]
    hands: dict = field(default_factory=dict)   # "left"/"right" -> Hand
    head: np.ndarray | None = None   # 4x4, logged only
    start: bool = False              # one-shot events
    pause: bool = False              # toggles pause
    reset: bool = False
