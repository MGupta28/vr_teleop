# Notes

Design choices, known limitations, and what to do before this runs on a real Piper.

## Design choices

**One input interface.** Every source (webcam hands, keyboard/mouse, replay, saved trajectory, VR stub) produces a `TeleopFrame`: per-hand pose, trigger, clutch, valid flag, capture time. Nothing after that point knows the source. That is what lets a recorded session replay through the same controller and reproduce its metrics.

**Relative clutch mapping.** On engage the controller snapshots the hand pose and the current end-effector pose. While engaged, hand motion since the snapshot is scaled and added to the end-effector pose. Releasing holds the arm, and re-engaging takes a new snapshot, so the arm never jumps. Absolute mapping would need a calibrated hand-to-robot frame, which a webcam does not give.

**Mink for IK.** One solver per arm on a copy of the Piper without the gripper fingers. The fingers do not move the fixed end-effector site, and their narrow joint ranges made the QP infeasible. Tasks: a frame task on the end effector, a very weak posture task toward the ready pose. Constraints: joint limits with a 0.02 rad margin. Solver: DAQP, small damping, up to 10 warm-started iterations per tick. A solve that ends more than 5 mm or 3 degrees off counts as an IK failure and the arm holds its last command.

**Joint speed cap outside the QP.** The 2 rad/s cap is applied after the solve. "IK failure" then means unreachable or singular, and fast hand motion shows up as tracking lag. The fast benchmark shows this: 96% speed-limited ticks, no IK failures.

**Gripper is separate from IK.** The trigger sets a rate-limited finger travel sent to the gripper actuator. The second finger follows through the equality constraint in the model. Actuator gain was raised from 40 to 200 N/m after the grasp test: at 40 the cube did not slip but the squeeze was only about 1.6x its weight, now about 7x.

**Rates and clock.** Physics 600 Hz, control 120 Hz, dataset 30 fps. The sim clock (`data.time`) is the only time source for recording, sync and metrics. Wall time is used only to measure latency. A dataset frame is written every 4th control tick, so a row's state, action and all three cameras come from the same sim step, with `timestamp = frame_index / 30`.

**LeRobot v3.0 dataset, frames by default.** Cameras are stored as lossless PNG inside the data parquet. `--images video` gives one H.264 mp4 per camera instead. A dataset uses one mode. The 120 Hz inputs, state and action go to `raw/episode_N.npz`, which also drives replay. Checked with the official `LeRobotDataset` (0.4.4) in a separate venv so torch stays out of the main one.

**Deterministic replay.** Replay feeds the recorded control-rate inputs through the controller. It refuses mismatched mapping or IK settings. On the reference recording, replayed joint states match to 1.2e-7 and a re-recording is bit-identical. This only holds for the same code: a change to the IK or controller changes the result, and the reference dataset must be regenerated after such a change.

**OpenCV window, not the MuJoCo viewer.** The viewer's letter and number keys toggle render flags even with the panels hidden, which collided with the teleop keys. The OpenCV window also shows the wrist cameras. Rendering uses EGL on the NVIDIA GPU (about 3 ms per frame); the default was the integrated GPU at 50-90 ms.

**Operator view.** The window shows a view from behind the arms (screen right = +x, away = +y), so hand and key movements match what you see. The dataset's front camera faces the arms and would look mirrored to the operator; `--view front` shows it. Webcam hand poses are smoothed at the control rate, because the camera delivers 15-30 fps to a 120 Hz controller.

**Operator markers are hidden from cameras.** The hand markers are in a geom group no camera renders, so they never reach the dataset. H shows them in the front view of the teleop window only.

**Scene.** Cell derived from RoboViewer's pick-and-place station (Y-up there, Z-up here, `(x, y, z)_rv -> (x, -z, y)`). The arms are 0.5 m apart, so the tray is in the left arm's reach, the bin in the right arm's, and the nest at the table centre is the handover point at the edge of both. Cameras use the RealSense D435 mesh (Apache-2.0, from realsense-ros via RoboViewer). The front camera sits in front of the arms looking straight at them.
## Limitations

- **Webcam hand teleop works but is the noisiest input.** It has been run live with real hands (about 15 fps, about 47 ms camera-to-command, camera limited). Palm facing the camera works best. Quality drops as the hands get farther from the camera, because depth comes from the apparent palm size and its error grows with distance. Distance-aware filtering and control-rate smoothing reduce the jitter but add lag for far hands. Keep hands within about 1 m, with the camera level. Depth assumes a 65 degree field of view. Hand rotation is off by default because wrist rotation from one camera is noisy. The webcam image itself is not recorded, only the simulated cameras.
- **Left/right hand labels** come from MediaPipe and are checked by use only: the user's left hand drives the left arm. A different camera setup (mirrored image, camera in front of the user) would need that mapping rechecked.
- **VR is a stub.** `vr_stub.py` converts OpenXR poses and is untested on a headset. It is not wired into `run_teleop.py`, and head pose is not recorded.
- **Keyboard and mouse teleop** run live, including recording with Enter, Backspace, R, P and Esc. Ctrl-C saves a running episode, but Esc is the intended way out.
- **Reference dataset is scripted,** not a human teleoperated take. Keyboard and hand recordings are made by the same `--record` path, but none are checked in.
- **Tracking error includes servo lag and gravity sag.** 6-10 mm in position is mostly the position actuators following the target, not the IK. Rotation error includes sag. Raising actuator gains would reduce it.
- **Workspace box is small** (x 0.20-0.45, y +-0.25, z 0.02-0.14 m per arm, base frame), because with the orientation held, larger boxes have unreachable corners. The pick-and-place hits the box edge on 25% of ticks. `rotation: full` makes much of the box unreachable.
- **Pick and place is scripted for one cube** at its default position. Robustness to a shifted cube is untested. The handover is sequential (left finishes before right starts), with no simultaneous bimanual motion.
- **Dataset size.** PNG frames are about 130 MB per minute for three cameras. Use `--images video` for training runs.
- **Shutdown noise.** Harmless `AttributeError` messages from EGL or MediaPipe destructors may print at exit.
- **No collision checking** between the arms beyond what the scene geometry does. The saved trajectories are chosen to avoid it.

## Next steps for real robot deployment

`sim2real/` has the pieces, none of them tested on hardware. Suggested order: software wiring (1-2), dry run and bring-up (3-4), calibration (5-7), then VR and data collection (8-9). Do not skip ahead to the real arm before step 3 has passed.

1. **Wire it in.** `run_teleop.py` still writes controller output straight to the sim actuators. Route it through `Safety` and a `RobotArm` (`SimRobot` first, then `PiperRobot`), and step real and sim side by side.
2. **Check the SDK mapping.** `PiperRobot` is written against `piper_sdk`'s `C_PiperInterface_V2`. Confirm the joint unit (0.001 degree), the gripper unit and whether its opening is per finger or total (the code assumes total and halves it), the enable sequence, and the speed percentage. The default speed (30%) and gripper effort (1000) are guesses.
3. **Start with `--dry-run`,** compare printed commands to the sim, then run slowly with the arm clear and a hand on the e-stop.
4. **Safety layer.** `Safety` limits speed and acceleration, clips to joint limits, rejects commands outside the workspace, and holds on stale input, released deadman or e-stop. Tune the limits to the real arm, add a hardware e-stop, and keep the gripper force low at first.
5. **Match the model to the arm.** Compare real and simulated joint trajectories for the same commands (gains, friction, payload, gravity sag), and recalibrate the arm base poses, the camera mounts and the gripper pads.
6. **Real cameras.** They have their own capture time and delay. Log each frame's capture time and resample to the 30 fps grid, instead of the "one sample per sim step" used now.
7. **Close the loop on latency.** Measure input age and end-to-end delay on the real setup with the same metrics. The watchdog is 0.2 s now; set it from the measured numbers.
8. **VR.** Replace `poll` in `vr_stub.py` with a real OpenXR/Vuer reader, add the `--source` option, and record head pose.
9. **Collect data** with the same `--record` path, then train and run a policy through `RobotArm` and `Safety`, never directly to the arm.
