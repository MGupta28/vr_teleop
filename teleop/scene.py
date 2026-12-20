from pathlib import Path
import numpy as np, mujoco, yaml

ROOT = Path(__file__).resolve().parent.parent
ARMS = ("left", "right")
CAMERAS = ("front", "left_wrist", "right_wrist")


def load_config(path=ROOT / "config/default.yaml"):
    return yaml.safe_load(open(path))


def _arm_spec(cfg):
    s = mujoco.MjSpec.from_file(str(ROOT / "assets/piper/piper.xml"))
    s.body("link6").add_site(name="ee", pos=cfg["ee_offset"], size=[0.005] * 3, rgba=[1, 0, 0, 1], group=4)
    return s


def _add_d435(spec, parent, name, pos, quat, cam_name):
    """RealSense D435 visual (mesh frame: origin bottom screw, +Y up, +Z optical axis) with its RGB camera on the front face."""
    b = parent.add_body(name=name, pos=pos, quat=quat)
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="d435", rgba=[0.2, 0.2, 0.22, 1], density=0, contype=0, conaffinity=0, group=2)
    # D435 RGB: 69 x 42 deg at 16:9 -> 55 deg vertical for our 4:3 frames; MuJoCo cameras look along -z, so flip the mesh frame
    b.add_camera(name=cam_name, pos=[0, 0.0125, 0.0149], quat=[0, 0, 1, 0], fovy=55)


def build_model(cfg=None):
    cfg = cfg or load_config()
    spec = mujoco.MjSpec.from_file(str(ROOT / "assets/cell.xml"))
    spec.option.timestep = 1.0 / cfg["rates"]["physics_hz"]
    spec.meshdir = str(ROOT / "assets/piper/assets")
    spec.add_mesh(name="d435", file=str(ROOT / "assets/camera/d435.stl"))
    # scene camera in front of the arms (+y), level, looking along -y; optical centre at (0, 0.85, 1.05)
    _add_d435(spec, spec.worldbody, "front_cam", [0, 0.8649, 1.0375], [np.sqrt(0.5), np.sqrt(0.5), 0, 0], "front")
    for name in ARMS:
        a = cfg["arms"][name]
        yaw = np.deg2rad(a["yaw_deg"])
        frame = spec.worldbody.add_frame(pos=a["base_pos"], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        spec.attach(_arm_spec(cfg), frame=frame, prefix=f"{name}/")
        g = spec.actuator(f"{name}/gripper")
        g.gainprm[0], g.biasprm[1] = cfg["mapping"]["gripper"]["kp"], -cfg["mapping"]["gripper"]["kp"]
        # wrist camera above the fingers: image up = -x of link6, looks along +z of link6
        spec.body(f"{name}/link6").add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.014, 0.02, 0.015], pos=[-0.031, 0, 0.06], rgba=[0.2, 0.2, 0.22, 1], density=0, contype=0, conaffinity=0, group=2)
        _add_d435(spec, spec.body(f"{name}/link6"), f"{name}/d435", [-0.045, 0, 0.06], [np.sqrt(0.5), 0, 0, np.sqrt(0.5)], f"{name}/wrist")
        t = spec.worldbody.add_body(name=f"{name}_target", mocap=True)
        t.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.012] * 3, rgba=[0.1, 0.8, 0.2, 0.5],
                   contype=0, conaffinity=0, group=4)
        for i, c in enumerate(np.eye(3)):
            t.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, *(0.04 * c)], size=[0.002] * 3,
                       rgba=[*c, 1], contype=0, conaffinity=0, group=4)
    return spec.compile()


def ee_pose(model, data, arm):
    sid = model.site(f"{arm}/ee").id
    return data.site_xpos[sid].copy(), data.site_xmat[sid].reshape(3, 3).copy()


def reset(model, data, cfg):
    mujoco.mj_resetData(model, data)
    for name in ARMS:
        for i, q in enumerate(cfg["arms"][name]["home_q"]):
            j = model.joint(f"{name}/joint{i + 1}")
            data.qpos[j.qposadr[0]] = q
            data.ctrl[model.actuator(f"{name}/joint{i + 1}").id] = q
    mujoco.mj_forward(model, data)
    for name in ARMS:
        p, R = ee_pose(model, data, name)
        mid = model.body(f"{name}_target").mocapid[0]
        data.mocap_pos[mid] = p
        mujoco.mju_mat2Quat(data.mocap_quat[mid], R.ravel())
    mujoco.mj_forward(model, data)
