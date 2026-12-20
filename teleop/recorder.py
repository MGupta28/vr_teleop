import json
from pathlib import Path
import cv2, imageio.v2 as imageio
import mujoco, numpy as np, pyarrow as pa, pyarrow.parquet as pq
from teleop.scene import ARMS

CODEBASE_VERSION = "v3.0"
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
ROBOT_TYPE = "agilex_piper_bimanual"
CAMS = {"front": "front", "left_wrist": "left/wrist", "right_wrist": "right/wrist"}   # dataset name -> MuJoCo camera
JOINTS = [f"{a}_{n}" for a in ARMS for n in (*(f"joint{i}" for i in range(1, 7)), "gripper")]
POSE = [f"{a}_{n}" for a in ARMS for n in ("x", "y", "z", "qw", "qx", "qy", "qz")]
VECTORS = {"observation.state": JOINTS, "action": JOINTS, "observation.ee_pose": POSE, "action.ee_target": POSE}
INDEX = ("timestamp", "frame_index", "episode_index", "index", "task_index")
QUANTILES = {"q01": 0.01, "q10": 0.1, "q50": 0.5, "q90": 0.9, "q99": 0.99}
IMG_KEYS = [f"observation.images.{c}" for c in CAMS]


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def _stats(x):
    """x: (N, ...) -> LeRobot stats over axis 0 (arrays)."""
    s = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0), "count": np.array([len(x)])}
    s.update({k: np.quantile(x, q, axis=0) for k, q in QUANTILES.items()})
    return s


def _aggregate(all_):
    n = np.array([s["count"][0] for s in all_], float)
    w = n / n.sum()
    mean = sum(wi * s["mean"] for wi, s in zip(w, all_))
    out = {"min": np.min([s["min"] for s in all_], 0), "max": np.max([s["max"] for s in all_], 0), "mean": mean,
           "std": np.sqrt(sum(wi * (s["std"] ** 2 + (s["mean"] - mean) ** 2) for wi, s in zip(w, all_))), "count": np.array([int(n.sum())])}
    out.update({k: sum(wi * s[k] for wi, s in zip(w, all_)) for k in QUANTILES})
    return out


def _lists(d):
    return {k: np.asarray(v).tolist() for k, v in d.items()}


def _hf_metadata(images):
    """Arrow schema metadata that tells HF datasets (so LeRobot) how to decode each column."""
    f = {k: {"feature": {"dtype": "float32", "_type": "Value"}, "_type": "List"} for k in VECTORS}
    f.update({"timestamp": {"dtype": "float32", "_type": "Value"}, **{k: {"dtype": "int64", "_type": "Value"} for k in INDEX[1:]}})
    if images:
        f.update({k: {"_type": "Image"} for k in IMG_KEYS})
    return {b"huggingface": json.dumps({"info": {"features": f}}).encode()}


def _schema(images):
    png = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    fields = [pa.field(k, pa.list_(pa.field("element", pa.float32()))) for k in VECTORS]
    fields += [pa.field(k, png) for k in IMG_KEYS] if images else []
    fields += [pa.field("timestamp", pa.float32())] + [pa.field(k, pa.int64()) for k in INDEX[1:]]
    return pa.schema(fields, metadata=_hf_metadata(images))


def _action_vec(out):
    return np.concatenate([[*out.cmds[a].q, out.cmds[a].grip] for a in ARMS])


def _tasks_table(tasks):
    pandas = {"index_columns": ["task"], "column_indexes": [{"name": None, "field_name": None, "pandas_type": "unicode", "numpy_type": "object", "metadata": {"encoding": "UTF-8"}}],
              "columns": [{"name": "task_index", "field_name": "task_index", "pandas_type": "int64", "numpy_type": "int64", "metadata": None},
                          {"name": "task", "field_name": "task", "pandas_type": "unicode", "numpy_type": "object", "metadata": None}],
              "attributes": {}, "creator": {"library": "pyarrow", "version": pa.__version__}, "pandas_version": "2.3.3"}
    t = pa.table({"task_index": pa.array(range(len(tasks)), pa.int64()), "task": pa.array(tasks, pa.string())})
    return t.replace_schema_metadata({"pandas": json.dumps(pandas)})


class Recorder:
    """LeRobot dataset v3.0 writer, one data parquet per episode, metadata rewritten after each saved episode.
    images="image": every camera frame is a lossless PNG inside the parquet row (dtype image); images="video": one h264 mp4 per camera (dtype video).
    Frames are recorded every `control_hz / record_fps` control ticks, so state, action and all cameras share one sim-clock timestamp (index / fps)."""

    def __init__(self, root, sess, task="pick and place", images="image"):
        assert images in ("image", "video")
        self.root, self.task, self.recording, self.mode = Path(root), task, False, images
        cfg = sess.cfg
        self.fps = cfg["rates"]["record_fps"]
        self.h, self.w = cfg["camera"]["height"], cfg["camera"]["width"]
        self.cams = {k: mujoco.Renderer(sess.model, self.h, self.w) for k in CAMS}
        self.cfg_json = json.dumps({"mapping": cfg["mapping"], "rates": cfg["rates"], "ik": cfg["ik"]})
        self.rows, self.tasks = [], []
        if (self.root / "meta/info.json").exists():
            info = json.loads((self.root / "meta/info.json").read_text())
            assert info["fps"] == self.fps and info["robot_type"] == ROBOT_TYPE and info["codebase_version"] == CODEBASE_VERSION, "dataset exists with a different setup"
            assert info["features"][IMG_KEYS[0]]["dtype"] == self.mode, f"dataset stores cameras as {info['features'][IMG_KEYS[0]]['dtype']}, not {self.mode}"
            self.rows = pq.read_table(self.root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
            self.tasks = pq.read_table(self.root / "meta/tasks.parquet").column("task").to_pylist()

    @property
    def episode(self):
        return len(self.rows)

    @property
    def n_frames(self):
        return len(self.buf["action"]) if self.recording else 0

    def _video_path(self, k):
        return self.root / VIDEO_PATH.format(video_key=k, chunk_index=0, file_index=self.episode)

    def start(self):
        self.recording = True
        self.buf = {k: [] for k in VECTORS}
        self.samples = {k: [] for k in IMG_KEYS}
        self.raw = {k: [] for k in ("hands", "trigger", "clutch", "valid", "events", "age", "t", "sim_time", "state", "action")}
        self.start_index = self.rows[-1]["dataset_to_index"] if self.rows else 0
        self.task_index = self.tasks.index(self.task) if self.task in self.tasks else len(self.tasks)
        self.data_path = self.root / DATA_PATH.format(chunk_index=0, file_index=self.episode)
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        self.schema = _schema(self.mode == "image")
        self.pw, self.pending, self.writers = pq.ParquetWriter(self.data_path, self.schema), [], {}
        if self.mode == "video":
            for k in IMG_KEYS:
                self._video_path(k).parent.mkdir(parents=True, exist_ok=True)
                self.writers[k] = imageio.get_writer(self._video_path(k), fps=self.fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                                                     output_params=["-g", "2", "-crf", "23"], ffmpeg_log_level="error")

    def log_input(self, frame, age, sim_time, state):
        h = [frame.hands[a] for a in ARMS]
        self.raw["hands"].append(np.array([x.pose for x in h]))
        self.raw["trigger"].append([x.trigger for x in h])
        self.raw["clutch"].append([x.clutch for x in h])
        self.raw["valid"].append([x.valid for x in h])
        self.raw["events"].append([frame.start, frame.pause, frame.reset])
        self.raw["age"].append(age)
        self.raw["t"].append(frame.t)
        self.raw["sim_time"].append(sim_time)
        self.raw["state"].append(state)

    def log_action(self, out):
        self.raw["action"].append(_action_vec(out))

    def observe(self, sess):
        d = sess.data
        state = sess.state_vec()
        ee = np.concatenate([[*(sess.ee_world(a)[:3, 3]), *_quat(sess.ee_world(a)[:3, :3])] for a in ARMS])
        imgs = {}
        for k, name in CAMS.items():
            self.cams[k].update_scene(d, camera=name)
            imgs[f"observation.images.{k}"] = self.cams[k].render().copy()
        return {"observation.state": state, "observation.ee_pose": ee, "images": imgs}

    def _flush(self):
        if self.pending:
            self.pw.write_table(pa.Table.from_pylist(self.pending, schema=self.schema))
            self.pending = []

    def add(self, obs, out, sess):
        tgt = []
        for a in ARMS:
            p, R = sess.to_world(a, out.cmds[a].target_pos, out.cmds[a].target_R)
            tgt += [*p, *_quat(R)]
        vec = {"observation.state": obs["observation.state"], "observation.ee_pose": obs["observation.ee_pose"], "action": _action_vec(out), "action.ee_target": np.array(tgt)}
        i = len(self.buf["action"])
        for k, v in vec.items():
            self.buf[k].append(v)
        row = {k: v.astype(np.float32).tolist() for k, v in vec.items()}
        for k, img in obs["images"].items():
            if self.mode == "video":
                self.writers[k].append_data(img)
            else:
                row[k] = {"bytes": cv2.imencode(".png", img[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes(), "path": None}
            if i % 5 == 0:
                self.samples[k].append(img[::4, ::4])
        row.update(timestamp=i / self.fps, frame_index=i, episode_index=self.episode, index=self.start_index + i, task_index=self.task_index)
        self.pending.append(row)
        if len(self.pending) >= 30:
            self._flush()

    def _close_files(self):
        self.pw.close()
        for w in self.writers.values():
            w.close()

    def discard(self):
        self._close_files()
        self.data_path.unlink(missing_ok=True)
        for k in IMG_KEYS:
            self._video_path(k).unlink(missing_ok=True)
        self.recording = False

    def save(self):
        n, ep, fps = self.n_frames, self.episode, self.fps
        if n == 0:
            return self.discard()
        self._flush()
        self._close_files()
        if self.task not in self.tasks:
            self.tasks.append(self.task)
        start, ti = self.start_index, self.task_index
        ts = np.arange(n) / fps
        cols = {k: np.array(v, np.float32) for k, v in self.buf.items()}
        idx = {"timestamp": ts.astype(np.float32), "frame_index": np.arange(n), "episode_index": np.full(n, ep), "index": start + np.arange(n), "task_index": np.full(n, ti)}
        stats = {k: _stats(v.astype(np.float64)) for k, v in cols.items()}
        stats.update({k: _stats(v.astype(np.float64)[:, None]) for k, v in idx.items()})
        for k, s_ in self.samples.items():
            px = np.stack(s_).reshape(-1, 3).astype(np.float64) / 255.0
            stats[k] = {kk: np.asarray(v).reshape(3, 1, 1) for kk, v in _stats(px).items() if kk != "count"}
            stats[k]["count"] = np.array([n])
        row = {"episode_index": ep, "tasks": [self.task], "length": n, "data/chunk_index": 0, "data/file_index": ep, "dataset_from_index": start, "dataset_to_index": start + n}
        if self.mode == "video":
            for k in IMG_KEYS:
                row.update({f"videos/{k}/chunk_index": 0, f"videos/{k}/file_index": ep, f"videos/{k}/from_timestamp": 0.0, f"videos/{k}/to_timestamp": n / fps})
        row.update({f"stats/{k}/{s_}": np.asarray(v).tolist() for k, st in stats.items() for s_, v in st.items()})
        row.update({"meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0})
        self.rows.append(row)
        (self.root / "raw").mkdir(exist_ok=True)
        np.savez(self.root / f"raw/episode_{ep:06d}.npz", **{k: np.array(v) for k, v in self.raw.items()}, cfg_json=self.cfg_json)
        self._write_meta()
        self.recording = False

    def _write_meta(self):
        meta = self.root / "meta"
        (meta / "episodes/chunk-000").mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(self.rows), meta / "episodes/chunk-000/file-000.parquet")
        pq.write_table(_tasks_table(self.tasks), meta / "tasks.parquet")
        keys = [*VECTORS, *INDEX, *IMG_KEYS]
        agg = {}
        for k in keys:
            per = [{s: np.asarray(r[f"stats/{k}/{s}"]) for s in ("min", "max", "mean", "std", "count", *QUANTILES)} for r in self.rows]
            agg[k] = _lists(_aggregate(per))
        (meta / "stats.json").write_text(json.dumps(agg, indent=2))
        scalar = lambda dt: {"dtype": dt, "shape": [1], "names": None, "fps": self.fps}
        feats = {k: {"dtype": "float32", "shape": [len(v)], "names": v, "fps": self.fps} for k, v in VECTORS.items()}
        cam = {"dtype": self.mode, "shape": [self.h, self.w, 3], "names": ["height", "width", "channels"]}
        if self.mode == "video":
            cam["info"] = {"video.height": self.h, "video.width": self.w, "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                           "video.fps": self.fps, "video.channels": 3, "has_audio": False}
        feats.update({k: dict(cam) for k in IMG_KEYS})
        feats.update({"timestamp": scalar("float32"), "frame_index": scalar("int64"), "episode_index": scalar("int64"), "index": scalar("int64"), "task_index": scalar("int64")})
        info = {"codebase_version": CODEBASE_VERSION, "robot_type": ROBOT_TYPE, "total_episodes": len(self.rows), "total_frames": self.rows[-1]["dataset_to_index"],
                "total_tasks": len(self.tasks), "chunks_size": 1000, "data_files_size_in_mb": 100, "video_files_size_in_mb": 200, "fps": self.fps,
                "splits": {"train": f"0:{len(self.rows)}"}, "data_path": DATA_PATH, "video_path": VIDEO_PATH, "features": feats}
        (meta / "info.json").write_text(json.dumps(info, indent=2))
