import time
import numpy as np, mujoco
from teleop.controller import TeleopController
from teleop.scene import ARMS, build_model, ee_pose, load_config, reset


class Session:
    """Sim + controller. tick() = one control period (physics_hz / control_hz physics steps)."""

    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.model = build_model(self.cfg)
        self.data = mujoco.MjData(self.model)
        reset(self.model, self.data, self.cfg)
        self.ctrl = TeleopController(self.cfg)
        r = self.cfg["rates"]
        self.sub = r["physics_hz"] // r["control_hz"]
        self.dt = 1.0 / r["control_hz"]
        self.every = r["control_hz"] // r["record_fps"]      # control ticks per recorded frame
        self.ticks, self.metrics = 0, None
        m = self.model
        self.qadr = {a: [m.joint(f"{a}/joint{i}").qposadr[0] for i in range(1, 7)] for a in ARMS}
        self.act = {a: [m.actuator(f"{a}/joint{i}").id for i in range(1, 7)] + [m.actuator(f"{a}/gripper").id] for a in ARMS}
        self.cubes = [m.joint(f"cube{i}") for i in (1, 2, 3)]
        self.cube_q0 = [self.data.qpos[j.qposadr[0]:j.qposadr[0] + 7].copy() for j in self.cubes]

    def q_meas(self):
        return {a: self.data.qpos[self.qadr[a]].copy() for a in ARMS}

    def state_vec(self):
        """observation.state: per arm 6 joints + finger travel."""
        d = self.data
        return np.concatenate([[*d.qpos[self.qadr[a]], d.qpos[self.model.joint(f"{a}/joint7").qposadr[0]]] for a in ARMS])

    def ee_world(self, arm):
        p, R = ee_pose(self.model, self.data, arm)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        return T

    def to_world(self, arm, pos, R):
        a = self.ctrl.arms[arm]
        return np.array(self.cfg["arms"][arm]["base_pos"]) + a.B @ pos, a.B @ R

    def reset_episode(self):
        reset(self.model, self.data, self.cfg)
        self.ctrl.reset()
        self.ticks = 0

    def respawn(self):
        for j, q0 in zip(self.cubes, self.cube_q0):
            self.data.qpos[j.qposadr[0]:j.qposadr[0] + 7] = q0
            self.data.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def tick(self, frame, age=0.0, rec=None):
        """rec: active Recorder. Observation is taken before the step, the action is what the controller commands for it."""
        obs = None
        if rec is not None and rec.recording:
            rec.log_input(frame, age, self.data.time, self.state_vec())
            if self.ticks % self.every == 0:
                obs = rec.observe(self)
        t_sim, c0 = self.data.time, time.perf_counter()
        out = self.ctrl.step(frame, self.q_meas(), age)
        compute = time.perf_counter() - c0
        if rec is not None and rec.recording:
            rec.log_action(out)
            if obs is not None:
                rec.add(obs, out, self)
        self.ticks += 1
        if out.respawn:
            self.respawn()
        for a, c in out.cmds.items():
            self.data.ctrl[self.act[a]] = [*c.q, c.grip]
        for _ in range(self.sub):
            mujoco.mj_step(self.model, self.data)
        if self.metrics is not None:
            self.metrics.update(self, frame, age, out, t_sim, compute)
        return out
