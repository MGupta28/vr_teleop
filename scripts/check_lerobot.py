"""Open a recorded dataset with the official LeRobotDataset and sanity-check it.
Run with the check venv (lerobot is not a dependency of the main one):
  .venv-lerobot/bin/python scripts/check_lerobot.py datasets/piper_teleop"""
import sys
from pathlib import Path
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root = Path(sys.argv[1]).resolve()
ds = LeRobotDataset("local/" + root.name, root=root, video_backend="pyav")  # torchcodec needs matching system ffmpeg libs
m = ds.meta
print(f"lerobot dataset: {m.total_episodes} episodes, {m.total_frames} frames, fps {m.fps}, robot {m.robot_type}, tasks {list(m.tasks.index)}")
print("features:", {k: tuple(v["shape"]) for k, v in m.features.items()})
assert len(ds) == m.total_frames
for i in (0, len(ds) // 2, len(ds) - 1):
    s = ds[i]
    assert s["observation.state"].shape == (14,) and s["action"].shape == (14,)
    for k in m.camera_keys:
        assert s[k].shape == (3, 240, 320) and 0 <= s[k].min() and s[k].max() <= 1, k
    assert abs(float(s["timestamp"]) - int(s["frame_index"]) / m.fps) < 1e-4
ds2 = LeRobotDataset("local/" + root.name, root=root, video_backend="pyav", delta_timestamps={"observation.images.front": [-1 / m.fps, 0.0], "action": [0.0, 1 / m.fps]})
s = ds2[len(ds2) // 2]
print("delta_timestamps sample:", {k: tuple(v.shape) for k, v in s.items() if hasattr(v, "shape")})
loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
b = next(iter(loader))
print("batch:", {k: tuple(v.shape) for k, v in b.items() if hasattr(v, "shape")})
print("OK")
