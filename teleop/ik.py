import numpy as np, mujoco, mink
from teleop.scene import ROOT


class ArmIK:
    """Single-arm IK in the arm base frame. Arm-only Piper model (no fingers) so limits/QP stay 6-D."""

    def __init__(self, cfg):
        k = cfg["ik"]
        spec = mujoco.MjSpec.from_file(str(ROOT / "assets/piper/piper.xml"))
        spec.body("link6").add_site(name="ee", pos=cfg["ee_offset"], size=[0.005] * 3)
        for e in list(spec.equalities):
            spec.delete(e)
        for n in ("link7", "link8"):
            spec.delete(spec.body(n))
        self.model = spec.compile()
        self.conf = mink.Configuration(self.model)
        self.task = mink.FrameTask("ee", "site", position_cost=1.0, orientation_cost=k["orientation_cost"], gain=1.0)
        self.post = mink.PostureTask(self.model, cost=k["posture_cost"])
        self.post.set_target(np.array(cfg["ready_q"]))
        self.limit = mink.ConfigurationLimit(self.model, gain=0.95, min_distance_from_limits=k["limit_margin"])
        self.lo, self.hi = self.model.jnt_range[:6].T
        self.margin = k["limit_margin"]
        self.k = k
        self.rot_tol = np.deg2rad(k["rot_tol_deg"])
        self.conv_pos, self.conv_rot = k["conv_pos_tol"], np.deg2rad(k["conv_rot_tol_deg"])

    def fk(self, q):
        self.conf.update(np.asarray(q, float))
        T = self.conf.get_transform_frame_to_world("ee", "site")
        return T.translation().copy(), T.rotation().as_matrix().copy()

    def solve(self, pos, R, q0):
        """Warm-started from q0. Returns (q, ok, at_limit[6]); q is q0 when not ok."""
        q0 = np.asarray(q0, float)
        self.conf.update(q0)
        self.task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), pos))
        for _ in range(self.k["iters"]):
            e = self.task.compute_error(self.conf)
            if np.linalg.norm(e[:3]) < self.conv_pos and np.linalg.norm(e[3:]) < self.conv_rot:
                break
            v = mink.solve_ik(self.conf, [self.task, self.post], 0.01, "daqp", damping=self.k["damping"], limits=[self.limit])
            self.conf.integrate_inplace(v, 0.01)
        e = self.task.compute_error(self.conf)
        ok = np.linalg.norm(e[:3]) < self.k["pos_tol"] and np.linalg.norm(e[3:]) < self.rot_tol      # converge tightly, fail only beyond the loose tolerance
        if not ok:
            return q0, False, self.at_limit(q0)
        q = self.conf.q.copy()
        return q, True, self.at_limit(q)

    def at_limit(self, q):
        tol = self.margin + 1e-3
        return (q - self.lo < tol) | (self.hi - q < tol)
