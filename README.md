# vr_teleop

Simulation-first teleoperation of two AgileX Piper arms in MuJoCo. Every input (webcam hands, keyboard/mouse, replay, scripted trajectory, VR stub) goes through one controller and can be recorded as a LeRobot v3.0 dataset at 30 fps. No robot or headset needed.

Run every command from the repo root. Esc quits the window, P pauses, R resets.

> Note: Use ubuntu 22.04 or 24.04, with Python 3.10 and MuJoCo 2.4.4 (or 2.5). The `requirements.txt` pins the dependencies.

## 1. Setup

Python 3.10, Linux.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/
```

All tests should pass. (Plain `pytest` loads ROS plugins and fails.)

Optional, for step 4 (dataset check with the official LeRobot loader):

```bash
python3 -m venv .venv-lerobot
.venv-lerobot/bin/pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.venv-lerobot/bin/pip install lerobot==0.4.4
```

## 2. Run the scripted motion

Two-arm pick and place: the left arm moves the cube to the nest, the right arm drops it in the bin.

```bash
.venv/bin/python scripts/run_teleop.py --source traj
```

Add `--headless` to run without a window. Other motions: `--traj trajectories/circle.npz` or `trajectories/fast.npz`.

## 3. Record the scripted motion

```bash
.venv/bin/python scripts/run_teleop.py --source traj --headless --record datasets/scripted --task "pick and place"
```

One episode is saved (about 29 s, 862 frames). Add `--images video` for mp4 cameras instead of PNG frames. Running into an existing folder appends an episode.

## 4. Replay and verify

```bash
.venv/bin/python scripts/run_teleop.py --source replay --replay datasets/scripted --headless
.venv-lerobot/bin/python scripts/check_lerobot.py datasets/scripted
```

The replay goes through the same controller and should match the recording. The check opens the dataset with the LeRobot loader.

## 5. Keyboard and mouse teleop

```bash
.venv/bin/python scripts/run_teleop.py --source keyboard
```

- Keys: W/A/S/D move, Q/E down/up, J/L yaw, I/K pitch, 1/2 select arm, C clutch, G gripper, H show hand markers.
- Mouse: left-drag moves the active arm in the view plane, right-drag moves it forward/back.

**Record**

```bash
.venv/bin/python scripts/run_teleop.py --source keyboard --record datasets/my_keys --task "pick and place"
```

Wait for the arms to finish homing, then use these keys (they work in both keyboard and hand teleop):

| Key | Action |
|---|---|
| Enter | Start recording. While recording: save the episode and start the next one |
| Backspace | Discard the current episode |
| R | Reset the scene (cubes, arms back to ready). Resets the clutch and gripper too |
| P | Pause / resume |
| Esc | Save a running episode and quit |

Pressing Enter also resets the scene, so every episode starts from the same state. Don't use Ctrl-C to stop.

**Replay and verify**

```bash
.venv/bin/python scripts/run_teleop.py --source replay --replay datasets/my_keys --episode 0
.venv-lerobot/bin/python scripts/check_lerobot.py datasets/my_keys
```

## 6. Hand teleop (webcam)

```bash
.venv/bin/python scripts/run_teleop.py --source hands
```

- Open hand = clutch on, fist = off, thumb-index pinch = gripper. Your left hand drives the left arm, the right hand the right arm.
- After the arms finish homing, make a fist first, then open your hand and move.
- Keep both hands in view, palms toward the camera, 0.5-1 m away, in good light. Keep the camera level.
- No gesture clutch: add `--clutch space` and hold Space. Other camera: `--camera 1`.

**Record**

```bash
.venv/bin/python scripts/run_teleop.py --source hands --record datasets/my_hands --task "pick and place"
```

Use the same Enter / Backspace / R / P / Esc keys as in the table in step 5. The dataset has the simulated cameras; the webcam image is not recorded.

**Replay and verify**

```bash
.venv/bin/python scripts/run_teleop.py --source replay --replay datasets/my_hands --episode 0
.venv-lerobot/bin/python scripts/check_lerobot.py datasets/my_hands
```

## More

- Benchmark: `.venv/bin/python scripts/run_benchmark.py`. Grasp check: `.venv/bin/python scripts/test_grasp.py`.
- Regenerate the scripted motions: `.venv/bin/python scripts/make_trajectories.py`.
- Each run writes `logs/<session>/` (events and metrics). Use `--no-log` to skip.
- Dataset format, design choices and limitations: `notes.md`. Settings: `config/default.yaml`.

## Layout

```
assets/       Piper model, cell.xml, hand_landmarker.task
config/       default.yaml
teleop/       scene, session, controller, ik, recorder, metrics, view, sources/
sim2real/     RobotArm interface, SimRobot, PiperRobot (dry-run), Safety (not wired into run_teleop.py)
scripts/      run_teleop, run_benchmark, make_trajectories, test_grasp, check_lerobot
tests/        pytest suite
```
