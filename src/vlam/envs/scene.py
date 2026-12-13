"""Programmatic MuJoCo scene construction (MjSpec) around the menagerie Franka Panda.

The Panda model (meshes, inertias, actuators) comes unmodified from
google-deepmind/mujoco_menagerie (Apache-2.0). Everything else in the scene
(table, cubes, bin, sliding drawer, push target pad, cameras, TCP site) is
added here with the MjSpec editing API, so the upstream files stay untouched.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

# Pinned menagerie commit used for all results (see scripts/fetch_assets.sh).
MENAGERIE_COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"

N_CUBES = 3
CUBE_HALF = 0.02
BIN_INNER_HALF = 0.065
BIN_WALL_H = 0.05
DRAWER_HALF = (0.07, 0.07)  # outer half extents of the tray in x, y
DRAWER_WALL_H = 0.05
DRAWER_TRAVEL = 0.16
PAD_RADIUS = 0.045
TCP_OFFSET = 0.1034  # hand frame origin -> fingertip centre along hand z


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def find_panda_xml() -> Path:
    """Locate menagerie's franka_emika_panda/panda.xml.

    Search order: $VLAM_MENAGERIE, <repo>/third_party/mujoco_menagerie, ~/data/vla/mujoco_menagerie.
    """
    candidates = []
    if os.environ.get("VLAM_MENAGERIE"):
        candidates.append(Path(os.environ["VLAM_MENAGERIE"]))
    candidates.append(_repo_root() / "third_party" / "mujoco_menagerie")
    candidates.append(Path.home() / "data" / "vla" / "mujoco_menagerie")
    for c in candidates:
        p = c / "franka_emika_panda" / "panda.xml"
        if p.exists():
            return p
    raise FileNotFoundError(
        "menagerie Panda not found; run scripts/fetch_assets.sh or set VLAM_MENAGERIE"
    )


def _look_at_xyaxes(pos, target, up=(0.0, 0.0, 1.0)):
    pos, target, up = (np.asarray(v, dtype=float) for v in (pos, target, up))
    f = target - pos
    f /= np.linalg.norm(f)
    right = np.cross(f, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, f)
    return np.concatenate([right, cam_up]).tolist()


def build_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(find_panda_xml()))
    spec.modelname = "vlam_tabletop"
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    # Shadows are disabled: with software (llvmpipe) EGL rendering they cost ~30x
    # per frame, and they add little for these top-down views.
    spec.visual.quality.shadowsize = 0

    wb = spec.worldbody
    wb.add_light(pos=[0.5, 0.0, 1.6], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                 diffuse=[0.5, 0.5, 0.5], castshadow=0)
    wb.add_light(pos=[1.2, -0.6, 1.2], dir=[-1, 0.5, -1], diffuse=[0.3, 0.3, 0.3], castshadow=0)

    # Table surface = the ground plane (robot base sits on it).
    wb.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[1.5, 1.5, 0.05],
        rgba=[0.62, 0.52, 0.40, 1.0],
        friction=[0.5, 0.005, 0.0001],
    )

    # Push target pad (visual only: no collision).
    pad = wb.add_body(name="pad", pos=[0.5, 0.0, 0.0])
    pad.add_geom(
        name="pad_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[PAD_RADIUS, 0.0008, 0],
        pos=[0, 0, 0.0008],
        rgba=[0.95, 0.95, 0.95, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Cubes with free joints. Colours are assigned per episode via model.geom_rgba.
    for i in range(N_CUBES):
        b = wb.add_body(name=f"cube{i}", pos=[0.5, 0.1 * i, CUBE_HALF])
        b.add_joint(name=f"cube{i}_free", type=mujoco.mjtJoint.mjJNT_FREE)
        b.add_geom(
            name=f"cube{i}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[CUBE_HALF] * 3,
            mass=0.05,
            rgba=[0.5, 0.5, 0.5, 1.0],
            friction=[0.5, 0.005, 0.0001],  # finger contacts use max(.) = 1.0
            condim=4,
        )

    # Bin: static body (moved per episode via model.body_pos) with floor + 4 walls.
    bin_b = wb.add_body(name="bin", pos=[0.55, -0.3, 0.0])
    t = 0.005
    h = BIN_INNER_HALF + t
    bin_rgba = [0.25, 0.25, 0.30, 1.0]
    bin_b.add_geom(name="bin_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[h, h, 0.003], pos=[0, 0, 0.003], rgba=bin_rgba)
    for k, (px, py, sx, sy) in enumerate(
        [(h, 0, t, h), (-h, 0, t, h), (0, h, h, t), (0, -h, h, t)]
    ):
        bin_b.add_geom(
            name=f"bin_wall{k}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[sx, sy, BIN_WALL_H / 2],
            pos=[px, py, BIN_WALL_H / 2],
            rgba=bin_rgba,
        )

    # Drawer unit: a static frame (moved per episode via model.body_pos) with two side
    # rails and a back stop, plus a tray on a prismatic joint along x. The tray
    # opens towards the robot (negative x). A vertical handle post on the front
    # wall is grasped top-down. This is a simplified drawer (open-top tray).
    dhx, dhy = DRAWER_HALF
    frame = wb.add_body(name="drawer_frame", pos=[0.62, 0.30, 0.0])
    frame_rgba = [0.45, 0.30, 0.18, 1.0]
    for k, sgn in enumerate((-1, 1)):
        frame.add_geom(
            name=f"drawer_rail{k}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[dhx + 0.02, 0.008, 0.04],
            pos=[0.0, sgn * (dhy + 0.012), 0.04],
            rgba=frame_rgba,
        )
    frame.add_geom(
        name="drawer_back",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.008, dhy + 0.02, 0.04],
        pos=[dhx + 0.012, 0.0, 0.04],
        rgba=frame_rgba,
    )
    tray = frame.add_body(name="drawer", pos=[0, 0, 0])
    tray.add_joint(
        name="drawer_slide",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[1, 0, 0],
        range=[-DRAWER_TRAVEL, 0.0],
        damping=8.0,
        frictionloss=0.5,
        armature=0.01,
    )
    tray_rgba = [0.80, 0.62, 0.40, 1.0]
    tw = 0.004
    tray.add_geom(name="drawer_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[dhx, dhy, tw], pos=[0, 0, 0.006], rgba=tray_rgba, mass=0.3, friction=[0.2, 0.005, 0.0001])
    for k, (px, py, sx, sy) in enumerate(
        [(dhx, 0, tw, dhy), (-dhx, 0, tw, dhy), (0, dhy - tw, dhx, tw), (0, -dhy + tw, dhx, tw)]
    ):
        tray.add_geom(
            name=f"drawer_wall{k}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[sx, sy, DRAWER_WALL_H / 2],
            pos=[px, py, DRAWER_WALL_H / 2 + 0.004],
            rgba=tray_rgba,
            mass=0.05,
        )
    tray.add_geom(
        name="drawer_handle",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.01, 0.01, 0.03],
        pos=[-dhx - 0.018, 0.0, 0.05],
        rgba=[0.15, 0.15, 0.15, 1.0],
        mass=0.02,
        friction=[1.5, 0.005, 0.0001],
        condim=4,
    )
    # connect handle to tray front wall
    tray.add_geom(
        name="drawer_handle_bridge",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.01, 0.008, 0.006],
        pos=[-dhx - 0.006, 0.0, 0.074],
        rgba=[0.15, 0.15, 0.15, 1.0],
        mass=0.01,
    )
    tray.add_site(name="drawer_handle_site", pos=[-dhx - 0.018, 0.0, 0.05], size=[0.005, 0, 0])

    # TCP site and wrist camera on the hand.
    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.005, 0, 0], rgba=[1, 0, 0, 0])
    hand.add_camera(name="wrist", pos=[0.07, 0.0, 0.02], quat=_wrist_quat(), fovy=75)

    # Fixed external cameras.
    wb.add_camera(name="front", pos=[0.98, 0.0, 0.78], xyaxes=_look_at_xyaxes([0.98, 0, 0.78], [0.47, 0.0, 0.0]), fovy=52)
    wb.add_camera(name="overview", pos=[1.25, -0.75, 0.85], xyaxes=_look_at_xyaxes([1.25, -0.75, 0.85], [0.45, 0.0, 0.08]), fovy=45)
    return spec


def _wrist_quat():
    # Camera looks along its -z. Hand +z points from wrist to fingertips, so flip
    # about x (look along hand +z) and tilt ~25 deg back towards the fingers.
    flip = np.array([0.0, 1.0, 0.0, 0.0])
    ang = np.deg2rad(-25.0)
    tilt = np.array([np.cos(ang / 2), 0.0, np.sin(ang / 2), 0.0])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, flip, tilt)
    return q.tolist()


def build_model() -> mujoco.MjModel:
    return build_spec().compile()
