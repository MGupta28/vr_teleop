import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from teleop.metrics import Metrics, format_summary
from teleop.recorder import Recorder
from teleop.scene import load_config
from teleop.session import Session
from teleop.sources import keyboard_mouse, replay, trajectory, webcam_hands
from teleop.view import View

AUTO = ("traj", "replay")      # sources that run an episode on their own


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["keyboard", "hands", "traj", "replay"], default="keyboard")
    ap.add_argument("--camera", type=int, help="webcam index (hands)")
    ap.add_argument("--clutch", choices=["gesture", "space"], default="gesture", help="hands: open hand/fist, or hold Space")
    ap.add_argument("--rotation", choices=["off", "yaw", "full"], help="override mapping.rotation (hands default: off)")
    ap.add_argument("--scale", type=float, help="override mapping.scale")
    ap.add_argument("--view", choices=["operator", "front"], default="operator", help="window scene view: behind the arms (matches your hands) or the dataset front camera (mirrored)")
    ap.add_argument("--traj", default="trajectories/pick_place.npz", help="traj: saved world-frame hand trajectory")
    ap.add_argument("--replay", metavar="DATASET", help="replay: a recorded dataset dir")
    ap.add_argument("--episode", type=int, default=0, help="replay: episode index")
    ap.add_argument("--tail", type=float, help="traj/replay: seconds to keep running after the source ends (default: traj 1, replay 0)")
    ap.add_argument("--headless", action="store_true", help="no window, as fast as possible (traj/replay only)")
    ap.add_argument("--record", nargs="?", const="datasets/piper_teleop", metavar="DIR", help="record a LeRobot dataset (appends if DIR exists); interactive: Enter starts/saves an episode, traj/replay: records the whole run")
    ap.add_argument("--images", choices=["image", "video"], default="image", help="record cameras as lossless PNG frames inside the data parquet (image) or h264 mp4 per camera (video)")
    ap.add_argument("--log-dir", default="logs", help="session logs: <dir>/<session id>/{events.jsonl, metrics.json}")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--task", default="pick up the orange cube and place it in the nest", help="language instruction stored with each episode")
    args = ap.parse_args()
    auto = args.source in AUTO
    assert not args.headless or auto, "--headless needs --source traj or replay"
    cfg = load_config()
    if args.camera is not None:
        cfg["webcam"]["index"] = args.camera
    if args.source == "replay":
        cfg["mapping"] = replay.saved_mapping(args.replay, args.episode)
        cfg["ik"] = replay.saved_ik(args.replay, args.episode) or cfg["ik"]
    else:
        cfg["mapping"]["rotation"] = args.rotation or ("off" if args.source == "hands" else cfg["mapping"]["rotation"])
        cfg["mapping"]["scale"] = args.scale or cfg["mapping"]["scale"]
    sess = Session(cfg)
    if not args.no_log:
        sess.metrics = Metrics(sess, args.log_dir, args.source)
    src = {"keyboard": lambda: keyboard_mouse.KeyboardMouse(sess), "hands": lambda: webcam_hands.WebcamHands(sess, clutch=args.clutch),
           "traj": lambda: trajectory.Trajectory(sess, args.traj), "replay": lambda: replay.Replay(sess, args.replay, args.episode)}[args.source]()
    help_ = {"keyboard": keyboard_mouse.HELP, "hands": webcam_hands.HELP}.get(args.source, ["Esc quit"])
    view = None if args.headless else View(sess, src, view=args.view)
    rec = Recorder(args.record, sess, args.task, args.images) if args.record else None
    if auto:
        sess.reset_episode()
        rec and rec.start()
    every = cfg["rates"]["control_hz"] // cfg["rates"]["record_fps"]
    nxt, n, alive, tail = time.perf_counter(), 0, True, int((1.0 if args.tail is None and args.source == "traj" else args.tail or 0.0) / sess.dt)
    try:
        while alive and not getattr(src, "quit", False):
            for ev in src.take_events() if rec and hasattr(src, "take_events") else []:
                if ev == "record" and rec.recording:
                    rec.save()
                    print(f"saved episode {rec.episode - 1} ({rec.rows[-1]['length']} frames) -> {rec.root}")
                elif ev == "record":
                    sess.reset_episode(), src.restart()
                    rec.start()
                elif ev == "discard" and rec.recording:
                    rec.discard()
            out = sess.tick(src.frame(sess.data.time), age=src.age() if hasattr(src, "age") else 0.0, rec=rec)
            n += 1
            if auto and src.done:
                tail -= 1
                if tail < 0:
                    break
            if view and n % every == 0:
                st = [f"{a}{'*' if a == getattr(src, 'active', None) else ' '} {c.state:8s} grip {c.grip * 1e3:4.1f}mm{'' if c.ik_ok else '  IK FAIL'}" for a, c in out.cmds.items()]
                if rec:
                    st.append(f"REC episode {rec.episode}  {rec.n_frames} frames ({rec.n_frames / rec.fps:.1f} s)" if rec.recording else f"not recording ({rec.episode} episodes in {rec.root.name})")
                alive = view.draw(st + (src.status() if hasattr(src, "status") else []) + help_)
            if not args.headless:
                nxt += sess.dt
                time.sleep(max(0.0, nxt - time.perf_counter()))
    except KeyboardInterrupt:
        print("Ctrl-C: stopping")
    if rec and rec.recording:
        rec.save()
        print(f"saved episode {rec.episode - 1} ({rec.rows[-1]['length']} frames) -> {rec.root}")
    if args.source == "replay":
        print(f"replayed {src.n} ticks; compared {src.compared} recorded frames: max |state - recorded| = {src.max_err:.2e}")
    if sess.metrics:
        print(format_summary(sess.metrics.close()))
        print(f"logs: {sess.metrics.dir}")
    cubes = {f"cube{i}": sess.data.body(f"cube{i}").xpos.round(3).tolist() for i in (1, 2, 3)}
    print("final cube positions:", cubes)
    hasattr(src, "stop") and src.stop()
    view and view.close()


if __name__ == "__main__":
    main()
