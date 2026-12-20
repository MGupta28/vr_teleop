# Submission

A simulation-first teleoperation pipeline for two AgileX Piper arms in MuJoCo. No robot or VR headset was used. Every input (webcam hands, keyboard/mouse, replay, scripted trajectory) goes through the same controller (clutch, Mink IK, safety limits) and can be recorded as a LeRobot v3.0 dataset at 30 fps.

The task in all four videos is the same two-arm pick and place: the left arm picks the cube from the tray and places it in the nest, then the right arm picks it from the nest and drops it in the output bin.

## Videos

| # | Video | What it shows | Command | Link |
|---|---|---|---|---|
| 1 | Scripted pick and place | The saved two-arm trajectory running live in the window | `.venv/bin/python scripts/run_teleop.py --source traj` | https://drive.google.com/file/d/17ZWwR8Od6rX9MLg4EOoMgrnZxCD3FCPf/view?usp=sharing |
| 2 | Replay of the scripted pick and place | The recorded dataset replayed through the same controller | `.venv/bin/python scripts/run_teleop.py --source replay --replay datasets/scripted` | https://drive.google.com/file/d/1_S8jpA8o1Bsrh5l6kSGTMB6lNlXXlWSe/view?usp=sharing |
| 3 | Verification of the scripted pick and place | The replay compared with the recording, and the dataset opened with the official LeRobot loader | `.venv-lerobot/bin/python scripts/check_lerobot.py datasets/scripted` | https://drive.google.com/file/d/1KFkV9zhXMoq0hL3bHA2HkBKT70JoJ6S2/view?usp=sharing |
| 4 | Pick and place with hand motion | The same task done with webcam hand tracking | `.venv/bin/python scripts/run_teleop.py --source hands` | https://drive.google.com/file/d/1y8q-SgR0bwv7BX6pFv5PoFRUiENxqPje/view?usp=sharing |

Video 1 is recorded with `--record datasets/scripted --task "pick and place"` added. Setup and the other commands are in `README.md`.

## What is in the repo

- **Simulation:** official Piper model from MuJoCo Menagerie in a cell with a tray, nest, bin and cubes (`assets/`, `teleop/scene.py`).
- **Control:** relative-clutch mapping, Mink IK, joint-speed and workspace limits, pause, reset, watchdog (`teleop/controller.py`, `teleop/ik.py`).
- **Inputs:** webcam hands (MediaPipe), keyboard and mouse, scripted trajectories, replay, and a VR stub (`teleop/sources/`).
- **Data:** synchronised state, action and three cameras (front plus two wrist) in LeRobot v3.0, with raw 120 Hz logs for replay (`teleop/recorder.py`).
- **Metrics:** tracking error, input age, controller time, IK failures, joint-limit hits, watchdog trips (`scripts/run_benchmark.py`, `logs/`).
- **Sim-to-real:** `RobotArm` interface, `SimRobot`, a dry-run `PiperRobot` and a `Safety` layer (`sim2real/`).


## Limitations

- Hand tracking is the noisiest input. It works best with the palm toward a level camera within about 1 m, and gets worse with distance.
- The VR source is a stub, untested on a headset and not wired into `run_teleop.py`.
- Nothing was run on a real Piper. The sim-to-real code is untested on hardware.
- The pick and place is scripted for one cube position.

Design choices, full limitations and the steps for a real robot are in `notes.md`.
