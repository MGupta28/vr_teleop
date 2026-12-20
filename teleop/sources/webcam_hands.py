import threading, time
import cv2, mediapipe as mp, numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from teleop.frame import Hand, TeleopFrame
from teleop.scene import ARMS, ROOT
from teleop.sources.keyboard_mouse import KeyboardMouse

M = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0.0]])   # camera (x right, y down, z away) -> operator (x right, y forward, z up); user faces the camera
PINCH_CLOSE, PINCH_OPEN = 0.35, 0.60                     # thumb-index distance / palm length
PALM_PAIRS = [(a, b) for i, a in enumerate((0, 1, 2, 5, 9, 13, 17)) for b in (0, 1, 2, 5, 9, 13, 17)[i + 1:]]   # rigid palm landmarks: 21 pairs average out depth noise
REF_DIST = 0.6                                           # m; depth error grows with distance squared, so filter cutoffs shrink beyond this
POS_CUTOFF = np.array([0.8, 0.3, 0.8])                   # One Euro min cutoff [Hz] for operator x, y, z; y (depth from palm size) is the noisiest
CURL_IN, CURL_OUT = 1.35, 1.60                           # finger tip-wrist / mcp-wrist: below = curled
MCP_TIP = {"middle": (9, 12), "ring": (13, 16), "pinky": (17, 20)}
MAX_JUMP, LOST_FRAMES = 0.25, 5                          # m per frame (glitch), frames without detection before valid=False
HELP = ["hand open = clutch in, fist = clutch out, thumb-index pinch = gripper", "keys: P pause  R reset  Esc quit  (Space = clutch with --clutch space)"]


def hand_features(lm, wl, w, h, f):
    """lm: (21,3) normalised image landmarks, wl: (21,3) metric hand-centred landmarks, camera axes. -> pos_op [m], R_op, pinch ratio, curl ratios."""
    segs = PALM_PAIRS
    px = np.array([w, h, w]) * lm                                         # z shares x's scale
    z = f * sum(np.linalg.norm(wl[a] - wl[b]) for a, b in segs) / sum(np.linalg.norm(px[a] - px[b]) for a, b in segs)
    c = px[[0, 5, 9, 13, 17], :2].mean(0)
    p_cam = np.array([(c[0] - w / 2) / f * z, (c[1] - h / 2) / f * z, z])
    y = wl[9] - wl[0]
    y /= np.linalg.norm(y)
    x = wl[5] - wl[17]
    x = x - (x @ y) * y
    x /= np.linalg.norm(x)
    R_cam = np.c_[x, y, np.cross(x, y)]
    palm = np.linalg.norm(wl[9] - wl[0])
    pinch = np.linalg.norm(wl[4] - wl[8]) / palm
    curl = {k: np.linalg.norm(wl[t] - wl[0]) / np.linalg.norm(wl[m] - wl[0]) for k, (m, t) in MCP_TIP.items()}
    return M @ p_cam, M @ R_cam, pinch, curl


class OneEuro:
    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.mc, self.beta, self.dc, self.x, self.dx, self.t = min_cutoff, beta, d_cutoff, None, 0.0, None

    def reset(self):
        self.x = None

    @staticmethod
    def _a(cut, dt):
        r = 2 * np.pi * cut * dt
        return r / (r + 1)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = np.array(x, float), np.zeros_like(x, float), t
            return self.x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        self.dx += self._a(self.dc, dt) * (dx - self.dx)
        cut = self.mc + self.beta * np.linalg.norm(self.dx)
        self.x = self.x + self._a(cut, dt) * (x - self.x)
        self.t = t
        return self.x.copy()


def _orthonormal(R):
    u, _, vt = np.linalg.svd(R)
    return u @ vt


class _ArmState:
    def __init__(self):
        self.fp, self.fr = OneEuro(POS_CUTOFF, 3.0), OneEuro(1.0, 0.1)
        self.out, self.was_valid = None, False
        self.missing, self.last_raw, self.pos, self.R = 99, None, np.zeros(3), np.eye(3)
        self.closed, self.curled = False, dict.fromkeys(MCP_TIP, False)
        self.pinch = 1.0


class WebcamHands:
    """Two-hand tracking from a webcam. Left/right user hand -> left/right arm. Keyboard (inside) supplies start/pause/reset/quit."""

    def __init__(self, sess, source=None, clutch="gesture", listen=True, run=True):
        cfg = sess.cfg
        wc = cfg["webcam"]
        self.sess, self.clutch_mode = sess, clutch
        self.w, self.h = wc["width"], wc["height"]
        self.alpha = 1 - np.exp(-sess.dt / wc.get("smooth_s", 0.08))     # control-rate smoothing of the 15-30 fps hand pose
        self.hfov = wc["hfov_deg"]                          # focal length is taken from the real frame width (cameras may ignore the requested size)
        self.f = self.w / (2 * np.tan(np.deg2rad(self.hfov) / 2))
        self.kb = KeyboardMouse(sess, listen=listen)
        self.arm = {a: _ArmState() for a in ARMS}
        self.lock, self.t_capture, self.latency, self.fps, self.preview = threading.Lock(), -1e9, 0.0, 0.0, None
        self.stop_flag = False
        if run:
            self.cap = cv2.VideoCapture(wc["index"] if source is None else source)
            if source is None:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.w), self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
            assert self.cap.isOpened(), f"cannot open webcam {wc['index'] if source is None else source}"
            opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ROOT / "assets/models/hand_landmarker.task")),
                                                running_mode=vision.RunningMode.VIDEO, num_hands=2,
                                                min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4, min_tracking_confidence=0.4)
            self.lm = vision.HandLandmarker.create_from_options(opts)
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def __getattr__(self, n):          # quit, active, show_ghost ... from the keyboard
        return getattr(self.__dict__["kb"], n)

    def _loop(self):
        n, t0 = 0, time.perf_counter()
        while not self.stop_flag:
            ok, img = self.cap.read()
            t = time.perf_counter()
            if not ok:
                break
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
            found = {}
            for lm, wl, hd in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
                lm3 = np.array([[p.x, p.y, p.z] for p in lm])
                wl3 = np.array([[p.x, p.y, p.z] for p in wl])
                arm = "left" if hd[0].category_name == "Left" else "right"     # category as reported for our raw (unmirrored) frames: confirmed swapped by live use
                if arm not in found or hd[0].score > found[arm][1]:
                    found[arm] = (hand_features(lm3, wl3, img.shape[1], img.shape[0], img.shape[1] / (2 * np.tan(np.deg2rad(self.hfov) / 2))), hd[0].score, lm3)
            self.update({a: v[0] for a, v in found.items()}, t)
            n += 1
            self.fps = n / (time.perf_counter() - t0)
            self.preview = self._draw(img, {a: v[2] for a, v in found.items()})

    def update(self, feats, t):
        """feats: {arm: (pos_op, R_op, pinch, curl)} measured at time t (one camera frame)."""
        with self.lock:
            for a, s in self.arm.items():
                if a not in feats:
                    s.missing += 1
                    continue
                pos, R, pinch, curl = feats[a]
                if s.last_raw is not None and s.missing <= LOST_FRAMES and np.linalg.norm(pos - s.last_raw) > MAX_JUMP:
                    s.missing += 1                                    # tracking glitch: drop this frame
                    continue
                if s.missing > LOST_FRAMES:
                    s.fp.reset(), s.fr.reset()
                s.missing, s.last_raw = 0, pos
                s.fp.mc = POS_CUTOFF * np.clip((REF_DIST / max(np.linalg.norm(pos), 1e-3)) ** 2, 0.15, 1.0)
                s.pos, s.R = s.fp(pos, t), _orthonormal(s.fr(R.ravel(), t).reshape(3, 3))
                s.pinch = pinch
                s.closed = pinch < PINCH_CLOSE if pinch < PINCH_CLOSE or pinch > PINCH_OPEN else s.closed
                for k, v in curl.items():
                    s.curled[k] = v < CURL_IN if v < CURL_IN or v > CURL_OUT else s.curled[k]
            self.t_capture = t

    def _draw(self, img, lms):
        img = cv2.flip(img, 1)
        for a, lm in lms.items():
            pts = [(int((1 - p[0]) * img.shape[1]), int(p[1] * img.shape[0])) for p in lm]
            for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]:
                cv2.line(img, pts[i], pts[j], (0, 255, 0), 2)
            for p in pts:
                cv2.circle(img, p, 3, (0, 0, 255), -1)
            s = self.arm[a]
            cv2.putText(img, f"{a}: {'FIST' if all(s.curled.values()) else 'open'} {'PINCH' if s.closed else ''}", (pts[0][0] - 40, pts[0][1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(img, f"{self.fps:4.1f} fps  latency {self.latency * 1e3:3.0f} ms", (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return img

    def age(self):
        return time.perf_counter() - self.t_capture

    def status(self):
        return [f"{a}: {'tracking' if s.missing <= LOST_FRAMES else 'LOST'}  pinch {s.pinch:4.2f}  fist {all(s.curled.values())}" for a, s in self.arm.items()] + [f"webcam {self.fps:3.0f} fps, latency {self.latency * 1e3:3.0f} ms"]

    def frame(self, t=0.0):
        k = self.kb.frame(t)
        with self.lock:
            hands = {}
            for a, s in self.arm.items():
                valid = s.missing <= LOST_FRAMES
                if valid and not s.was_valid or s.out is None:
                    s.out = s.pos.copy()                              # (re)acquired: start from the hand, no glide
                elif valid:
                    s.out += self.alpha * (s.pos - s.out)             # camera frames arrive at 15-30 fps, the controller runs at 120 Hz: no stair steps
                s.was_valid = valid
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = s.R, s.out
                clutch = valid and not all(s.curled.values())
                if self.clutch_mode == "space":
                    clutch = "space" in self.kb.down
                hands[a] = Hand(T, 1.0 if s.closed else 0.0, bool(clutch), valid or self.clutch_mode == "space")
            tc = self.t_capture
        self.latency = time.perf_counter() - tc if tc > 0 else 0.0
        return TeleopFrame(t=tc, hands=hands, start=k.start, pause=k.pause, reset=k.reset)

    def stop(self):
        self.stop_flag = True
        self.kb.stop()
        if hasattr(self, "thread"):
            self.thread.join(2)
            self.cap.release()
            self.lm.close()
