import json, time
from pathlib import Path
import numpy as np
from teleop.scene import ARMS

JOINT_NAMES = [f"joint{i}" for i in range(1, 7)]


def _pct(x):
    return {"p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)), "max": float(np.max(x))} if len(x) else None


def motion_lag(segments, dt, max_s=0.5):
    """segments: [(target (N,3), actual (N,3))] contiguous engaged stretches. Delay (s) of actual behind target that minimises the squared error."""
    K = int(max_s / dt)
    sse, n = np.zeros(K + 1), np.zeros(K + 1)
    for tgt, act in segments:
        if len(tgt) <= K + 10 or tgt.std(0).max() < 0.005:
            continue
        tgt, act = tgt - tgt.mean(0), act - act.mean(0)
        for k in range(K + 1):
            e = act[k:] - tgt[: len(tgt) - k]
            sse[k] += (e ** 2).sum()
            n[k] += e.size
    ok = n > 0
    return float(np.argmin(np.where(ok, sse / np.maximum(n, 1), np.inf)) * dt) if ok.all() else None


def _rot_angle(Ra, Rb):
    return float(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


class Metrics:
    """Per-session tracking error, latency, IK failures, joint-limit hits and events -> logs/<id>/{events.jsonl, metrics.json}.
    update() is called once per control tick by Session.tick; the same numbers come out of live teleop, replay and the synthetic trajectories."""

    def __init__(self, sess, root="logs", source="session", session_id=None):
        self.sess, self.source = sess, source
        self.id = session_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{source}"
        self.dir = Path(root) / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.events = open(self.dir / "events.jsonl", "w", buffering=1)
        self.ticks, self.t_end = 0, 0.0
        self.age, self.compute = [], []
        self.pos_err = {a: [] for a in ARMS}
        self.rot_err = {a: [] for a in ARMS}
        self.segs = {a: [] for a in ARMS}                 # contiguous engaged (target, actual) stretches
        self.cur = {a: None for a in ARMS}
        self.engaged_ticks = dict.fromkeys(ARMS, 0)
        self.ik_events, self.ik_ticks = dict.fromkeys(ARMS, 0), dict.fromkeys(ARMS, 0)
        self.limit_hits = {f"{a}_{j}": 0 for a in ARMS for j in JOINT_NAMES}
        self.limit_ticks = {f"{a}_{j}": 0 for a in ARMS for j in JOINT_NAMES}
        self.rate_ticks, self.clamp_ticks = dict.fromkeys(ARMS, 0), dict.fromkeys(ARMS, 0)
        self.lost = dict.fromkeys(ARMS, 0)
        self.watchdog = 0
        self.prev = {"state": dict.fromkeys(ARMS), "ik_bad": dict.fromkeys(ARMS, False), "lim": {a: np.zeros(6, bool) for a in ARMS},
                     "valid": dict.fromkeys(ARMS, True), "wd": False}

    def event(self, t, type_, **kw):
        self.events.write(json.dumps({"t_sim": round(float(t), 5), "type": type_, **kw}) + "\n")

    def update(self, sess, frame, age, out, t_sim, compute_s):
        P, w = self.prev, sess.cfg["mapping"]["watchdog_s"]
        self.ticks, self.t_end = self.ticks + 1, sess.data.time
        self.age.append(age)
        self.compute.append(compute_s)
        for name, on in (("start", frame.start), ("pause", frame.pause), ("reset", frame.reset)):
            if on:
                self.event(t_sim, name)
        if (age > w) != P["wd"] and age > w:
            self.watchdog += 1
            self.event(t_sim, "watchdog", age_ms=round(age * 1e3, 1))
        P["wd"] = age > w
        for a in ARMS:
            c = out.cmds[a]
            if c.state != P["state"][a]:
                self.event(t_sim, "state", arm=a, to=c.state, **({"from": P["state"][a]} if P["state"][a] else {}))
                P["state"][a] = c.state
            hand = frame.hands.get(a)
            valid = hand is not None and hand.valid
            if valid != P["valid"][a]:
                self.lost[a] += not valid
                self.event(t_sim, "tracking_regained" if valid else "tracking_lost", arm=a)
                P["valid"][a] = valid
            eng = c.state == "ENGAGED"
            if not eng:
                if self.cur[a] is not None:
                    self.segs[a].append(tuple(np.array(x) for x in zip(*self.cur[a])))
                    self.cur[a] = None
                P["ik_bad"][a], P["lim"][a][:] = False, False
                continue
            self.engaged_ticks[a] += 1
            tp, tR = sess.to_world(a, c.target_pos, c.target_R)
            T = sess.ee_world(a)                                   # after the physics step
            self.pos_err[a].append(float(np.linalg.norm(T[:3, 3] - tp)))
            self.rot_err[a].append(_rot_angle(tR, T[:3, :3]))
            self.cur[a] = (self.cur[a] or []) + [(tp, T[:3, 3].copy())]
            bad = not c.ik_ok
            self.ik_ticks[a] += bad
            if bad != P["ik_bad"][a]:
                self.ik_events[a] += bad
                self.event(t_sim, "ik_fail_start" if bad else "ik_fail_end", arm=a, target=np.round(tp, 4).tolist())
                P["ik_bad"][a] = bad
            for j in np.nonzero(c.at_limit)[0]:
                k = f"{a}_{JOINT_NAMES[j]}"
                self.limit_ticks[k] += 1
                if not P["lim"][a][j]:
                    self.limit_hits[k] += 1
                    self.event(t_sim, "joint_limit", arm=a, joint=JOINT_NAMES[j], q=round(float(c.q[j]), 4))
            P["lim"][a] = c.at_limit.copy()
            self.rate_ticks[a] += c.rate_limited
            self.clamp_ticks[a] += c.ws_clamped

    def summary(self):
        dt = self.sess.dt
        for a in ARMS:
            if self.cur[a] is not None:
                self.segs[a].append(tuple(np.array(x) for x in zip(*self.cur[a])))
                self.cur[a] = None
        tracking = {a: {"samples": len(self.pos_err[a]), "pos_rms_mm": float(np.sqrt(np.mean(np.square(self.pos_err[a]))) * 1e3), "pos_max_mm": float(np.max(self.pos_err[a]) * 1e3),
                        "rot_rms_deg": float(np.rad2deg(np.sqrt(np.mean(np.square(self.rot_err[a]))))), "rot_max_deg": float(np.rad2deg(np.max(self.rot_err[a])))} if self.pos_err[a] else None for a in ARMS}
        lag = {a: motion_lag(self.segs[a], dt) for a in ARMS}
        ms = lambda d: None if d is None else {k: v * 1e3 for k, v in d.items()}
        return {
            "session": self.id, "source": self.source, "sim_duration_s": self.t_end, "control_ticks": self.ticks, "engaged_ticks": self.engaged_ticks,
            "tracking_error": tracking,
            "latency": {"input_age_ms": ms(_pct(self.age)), "controller_ms": ms(_pct(self.compute)), "motion_lag_ms": {a: None if v is None else v * 1e3 for a, v in lag.items()}},
            "ik": {"failure_events": self.ik_events, "failed_ticks": self.ik_ticks},
            "joint_limit_hits": {k: v for k, v in self.limit_hits.items() if v}, "joint_limit_ticks": {k: v for k, v in self.limit_ticks.items() if v},
            "speed_limited_ticks": self.rate_ticks, "workspace_clamped_ticks": self.clamp_ticks,
            "watchdog_trips": self.watchdog, "tracking_lost_events": self.lost,
            "config": {"mapping": self.sess.cfg["mapping"], "ik": self.sess.cfg["ik"], "rates": self.sess.cfg["rates"]},
        }

    def close(self):
        s = self.summary()
        self.events.close()
        (self.dir / "metrics.json").write_text(json.dumps(s, indent=2))
        return s


def format_summary(s):
    f = lambda v, u="": "-" if v is None else f"{v:.1f}{u}"
    lines = [f"session {s['session']}: {s['sim_duration_s']:.1f} s sim, {s['control_ticks']} ticks, engaged {s['engaged_ticks']}"]
    for a, t in s["tracking_error"].items():
        if t:
            lines.append(f"  {a}: tracking pos rms/max {t['pos_rms_mm']:.1f}/{t['pos_max_mm']:.1f} mm, rot rms/max {t['rot_rms_deg']:.1f}/{t['rot_max_deg']:.1f} deg, motion lag {f(s['latency']['motion_lag_ms'][a], ' ms')}")
    L = s["latency"]
    lines.append(f"  latency: input age p50/p95 {f(L['input_age_ms']['p50'])}/{f(L['input_age_ms']['p95'])} ms, controller p50/p95 {L['controller_ms']['p50']:.2f}/{L['controller_ms']['p95']:.2f} ms")
    lines.append(f"  IK failures {s['ik']['failure_events']} ({s['ik']['failed_ticks']} ticks), joint-limit hits {s['joint_limit_hits'] or 0}, speed-limited ticks {s['speed_limited_ticks']}, workspace-clamped ticks {s['workspace_clamped_ticks']}, watchdog trips {s['watchdog_trips']}, tracking lost {s['tracking_lost_events']}")
    return "\n".join(lines)
