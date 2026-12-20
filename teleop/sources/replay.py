import json
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
from teleop.frame import Hand, TeleopFrame
from teleop.recorder import DATA_PATH
from teleop.scene import ARMS


def saved_mapping(root, episode=0):
    return json.loads(str(np.load(Path(root) / f"raw/episode_{episode:06d}.npz")["cfg_json"]))["mapping"]


def saved_ik(root, episode=0):
    return json.loads(str(np.load(Path(root) / f"raw/episode_{episode:06d}.npz")["cfg_json"])).get("ik")


class Replay:
    """Feeds a recorded episode's control-rate frames (raw/episode_<n>.npz) back through the controller.
    Call sess.reset_episode() first (every episode starts from the same state), and build the Session with saved_mapping().
    While replaying, the sim state is compared with the recorded observation.state at every recorded frame."""

    def __init__(self, sess, root, episode=0):
        self.sess, root = sess, Path(root)
        z = np.load(root / f"raw/episode_{episode:06d}.npz")
        saved = json.loads(str(z["cfg_json"]))
        assert saved["rates"] == sess.cfg["rates"], "recorded with different rates"
        assert saved["mapping"] == sess.cfg["mapping"], "recorded with a different mapping: build the Session with saved_mapping()"
        assert saved.get("ik", sess.cfg["ik"]) == sess.cfg["ik"], "recorded with different IK settings: build the Session with saved_ik()"
        self.z, self.n, self.i, self.quit = z, len(z["age"]), 0, False
        self.ref = np.array(pq.read_table(root / DATA_PATH.format(chunk_index=0, file_index=episode), columns=["observation.state"]).column(0).to_pylist())
        self.max_err, self.compared, self._age = 0.0, 0, 0.0

    @property
    def done(self):
        return self.i >= self.n

    def age(self):
        return self._age

    def frame(self, t=0.0):
        z, i = self.z, min(self.i, self.n - 1)
        if self.i < self.n and self.i % self.sess.every == 0 and self.i // self.sess.every < len(self.ref):
            self.max_err = max(self.max_err, float(np.abs(self.sess.state_vec() - self.ref[self.i // self.sess.every]).max()))
            self.compared += 1
        live = not self.done
        hands = {a: Hand(z["hands"][i][j], z["trigger"][i][j], bool(z["clutch"][i][j]) and live, bool(z["valid"][i][j])) for j, a in enumerate(ARMS)}
        st, pa, rs = z["events"][i] if live else (False, False, False)
        self._age = float(z["age"][i])
        f = TeleopFrame(t=float(z["t"][i]), hands=hands, start=bool(st), pause=bool(pa), reset=bool(rs))
        self.i += 1
        return f

    def status(self):
        return [f"replay {min(self.i, self.n)}/{self.n} ticks, max |state - recorded| {self.max_err:.2e}"]
