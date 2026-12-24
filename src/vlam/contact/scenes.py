"""MJCF scenes for the contact-rich task suite (built with MjSpec).

All three tasks use the Franka Panda from google-deepmind/mujoco_menagerie
(Apache-2.0), the same pinned commit as the rest of this repository, but its
``mjx_panda.xml`` variant. That file is the menagerie's MJX-oriented Panda: the
arm links do not collide at all, and only primitive geoms take part in contact
(a capsule around the hand and one box pad per fingertip). This keeps the
collision pair count small enough for batched MJX rollouts, and it is the reason
the arm links can pass through the table: they are not collision geoms.

Contact parameters (MuJoCo semantics, see docs/failure_modes.md):

* ``condim``   number of contact-frame dimensions: 1 frictionless, 3 sliding
               friction, 4 adds torsional friction, 6 adds rolling friction.
* ``friction`` (sliding, torsional, rolling). For a geom pair MuJoCo takes the
               element-wise max of the two geoms (default ``fricmix``).
* ``solref``   (timeconst, dampratio) of the soft-constraint reference
               acceleration: contact acts like a mass-spring-damper with this
               time constant. MuJoCo clamps timeconst to >= 2*timestep unless
               the ``refsafe`` flag is disabled.
* ``solimp``   (dmin, dmax, width, midpoint, power) impedance as a function of
               penetration: how much of the constraint force is "hard".
* ``margin``   distance at which a contact becomes active (0 = on touch).

Every value used by the suite is in :data:`CONTACT` and is written into the
model here, so the documented table and the model come from one place.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from vlam.envs.scene import find_panda_xml

TASKS = ("peg_in_hole", "stack3", "drawer")

TCP_OFFSET = 0.1034  # hand origin -> fingertip pad centre along hand z (same as the P7 scene)
HOME_Q = np.array([0.0, 0.3, 0.0, -1.57079, 0.0, 2.0, -0.7853])  # menagerie mjx "home" keyframe

# --- task geometry -----------------------------------------------------------
PEG_HALF = 0.010           # peg half width (square peg, 20 mm)
PEG_HALF_LEN = 0.040       # peg half length (80 mm)
PEG_TIP_BELOW_TCP = 0.050  # peg tip is 50 mm below the fingertip centre
HOLE_CLEARANCE = 0.0005    # radial clearance per side: 0.5 mm (socket is 21 mm wide)
HOLE_DEPTH = 0.040
HOLE_WALL = 0.015
HOLE_BASE_Z = 0.020        # top of the base plate the socket stands on
HOLE_CHAMFER = 0.003       # 45 deg entry chamfer, 3 mm (the 0.5 mm clearance is in the bore)

BLOCK_HALF = 0.020         # 40 mm cubes
N_BLOCKS = 3

DRAWER_TRAVEL = 0.20
DRAWER_HALF = (0.08, 0.08)
HANDLE_HALF = (0.010, 0.010, 0.030)

# --- contact parameters (single source of truth) ----------------------------
CONTACT = {
    "floor": dict(condim=3, friction=(1.0, 0.005, 0.0001), solref=(0.02, 1.0),
                  solimp=(0.9, 0.95, 0.001, 0.5, 2.0), margin=0.0),
    "peg": dict(condim=3, friction=(0.3, 0.005, 0.0001), solref=(0.005, 1.0),
                solimp=(0.95, 0.99, 0.0005, 0.5, 2.0), margin=0.0),
    "hole": dict(condim=3, friction=(0.3, 0.005, 0.0001), solref=(0.005, 1.0),
                 solimp=(0.95, 0.99, 0.0005, 0.5, 2.0), margin=0.0),
    "block": dict(condim=3, friction=(0.8, 0.005, 0.0001), solref=(0.01, 1.0),
                  solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0),
    "handle": dict(condim=3, friction=(1.0, 0.005, 0.0001), solref=(0.01, 1.0),
                   solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0),
    # The fingertip pads and the hand capsule keep the menagerie values:
    # condim 3, friction (1, 0.005, 0.0001), solref (0.01, 1), solimp (0.99, 0.995, 0.01).
}

# Drawer slide joint: viscous damping (N s/m) and dry friction (N).
DRAWER_JOINT = dict(damping=5.0, frictionloss=2.0, armature=0.01)
BLOCK_MASS = 0.05
DRAWER_MASS = 0.5

# Simulator options at the nominal setting (sweeps override them).
NOMINAL_OPTION = dict(timestep=0.002, solver="newton", iterations=20, ls_iterations=10,
                      integrator="implicitfast", cone="pyramidal")

SOLVERS = {"newton": mujoco.mjtSolver.mjSOL_NEWTON, "cg": mujoco.mjtSolver.mjSOL_CG,
           "pgs": mujoco.mjtSolver.mjSOL_PGS}
INTEGRATORS = {"euler": mujoco.mjtIntegrator.mjINT_EULER,
               "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
               "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
               "rk4": mujoco.mjtIntegrator.mjINT_RK4}
CONES = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL, "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}


def mjx_panda_xml() -> Path:
    return find_panda_xml().parent / "mjx_panda.xml"


def _contact_kw(kind: str) -> dict:
    c = CONTACT[kind]
    return dict(condim=c["condim"], friction=list(c["friction"]), solref=list(c["solref"]),
                solimp=list(c["solimp"]), margin=c["margin"])


def apply_option(model: mujoco.MjModel, timestep=None, solver=None, iterations=None,
                 ls_iterations=None, integrator=None, cone=None) -> mujoco.MjModel:
    """Set simulator options in place on a compiled model (no recompile needed).

    ``cone`` changes the constraint layout, so set it before an MjData is made.
    """
    o = model.opt
    if timestep is not None:
        o.timestep = float(timestep)
    if solver is not None:
        o.solver = SOLVERS[solver]
    if iterations is not None:
        o.iterations = int(iterations)
    if ls_iterations is not None:
        o.ls_iterations = int(ls_iterations)
    if integrator is not None:
        o.integrator = INTEGRATORS[integrator]
    if cone is not None:
        o.cone = CONES[cone]
    return model


def _look_at(pos, target, up=(0.0, 0.0, 1.0)):
    pos, target, up = (np.asarray(v, dtype=float) for v in (pos, target, up))
    f = target - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    return np.concatenate([r, np.cross(r, f)]).tolist()


def _base_spec(name: str) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(mjx_panda_xml()))
    spec.modelname = name
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480
    spec.visual.quality.shadowsize = 0
    wb = spec.worldbody
    wb.add_light(pos=[0.5, 0.0, 1.6], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                 diffuse=[0.6, 0.6, 0.6], castshadow=0)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, 0.05],
                rgba=[0.62, 0.52, 0.40, 1.0], contype=1, conaffinity=1, **_contact_kw("floor"))
    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.004, 0, 0], rgba=[1, 0, 0, 0])
    wb.add_camera(name="overview", pos=[1.15, -0.65, 0.65], fovy=45,
                  xyaxes=_look_at([1.15, -0.65, 0.65], [0.50, 0.0, 0.06]))
    return spec


def strip_visuals(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Remove everything that cannot affect the physics: geoms that never collide, meshes,
    materials, textures, lights and cameras. Bodies keep the mass and inertia of the full
    model, written as explicit inertials, so the dynamics are unchanged."""
    full = spec.compile()
    for body in spec.bodies:
        if body.name == "world":
            continue
        b = full.body(body.name)
        if float(b.mass[0]) > 0:
            body.explicitinertial = True
            body.mass, body.ipos, body.iquat, body.inertia = float(b.mass[0]), b.ipos, b.iquat, b.inertia
            body.fullinertia = [np.nan] + [0.0] * 5
    ids = {g.id: g for g in spec.geoms}
    for i, g in ids.items():
        if full.geom_contype[i] == 0 and full.geom_conaffinity[i] == 0:
            spec.delete(g)
    for items in (list(spec.lights), list(spec.cameras), list(spec.meshes), list(spec.materials), list(spec.textures)):
        for item in items:
            spec.delete(item)
    return spec


def _finish(spec: mujoco.MjSpec, option: dict | None, lean: bool = False) -> mujoco.MjModel:
    model = (strip_visuals(spec) if lean else spec).compile()
    opt = dict(NOMINAL_OPTION)
    opt.update(option or {})
    apply_option(model, **opt)
    return model


def build_peg_in_hole(option: dict | None = None, clearance: float = HOLE_CLEARANCE,
                      lean: bool = False) -> mujoco.MjModel:
    """Square peg mounted on the hand (a fixed tool, no grasp) and a square socket.

    The socket is a static body (moved per episode through ``model.body_pos``) made of a
    base plate and four walls; its inner half width is ``PEG_HALF + clearance``.
    """
    spec = _base_spec("contact_peg_in_hole")
    hand = spec.body("hand")
    z_c = TCP_OFFSET + PEG_TIP_BELOW_TCP - PEG_HALF_LEN
    hand.add_geom(name="peg", type=mujoco.mjtGeom.mjGEOM_BOX, size=[PEG_HALF, PEG_HALF, PEG_HALF_LEN],
                  pos=[0, 0, z_c], mass=0.1, rgba=[0.85, 0.25, 0.15, 1], contype=1, conaffinity=1,
                  **_contact_kw("peg"))
    hand.add_site(name="peg_tip", pos=[0, 0, TCP_OFFSET + PEG_TIP_BELOW_TCP], size=[0.003, 0, 0])

    hole = spec.worldbody.add_body(name="hole", pos=[0.55, 0.0, 0.0])
    inner = PEG_HALF + clearance
    outer = inner + HOLE_WALL
    rgba = [0.3, 0.35, 0.45, 1]
    hole.add_geom(name="hole_base", type=mujoco.mjtGeom.mjGEOM_BOX, size=[outer, outer, HOLE_BASE_Z / 2],
                  pos=[0, 0, HOLE_BASE_Z / 2], rgba=rgba, contype=1, conaffinity=1, **_contact_kw("hole"))
    top = HOLE_BASE_Z + HOLE_DEPTH
    c = HOLE_CHAMFER
    wall_h = HOLE_DEPTH - c  # straight walls stop below the chamfer
    zc = HOLE_BASE_Z + wall_h / 2
    hw = HOLE_WALL / 2
    for k, (px, py, sx, sy) in enumerate([(inner + hw, 0, hw, outer), (-inner - hw, 0, hw, outer),
                                          (0, inner + hw, inner, hw), (0, -inner - hw, inner, hw)]):
        hole.add_geom(name=f"hole_wall{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, wall_h / 2],
                      pos=[px, py, zc], rgba=rgba, contype=1, conaffinity=1, **_contact_kw("hole"))
    # Chamfer: four boxes tilted 45 deg whose inner faces run from (inner, top - c) to
    # (inner + c, top). Their backs point outwards and down, into the wall, never into the bore.
    th = 0.004
    s2 = np.sqrt(0.5)
    for k, (ax, sgn) in enumerate([(0, 1), (0, -1), (1, 1), (1, -1)]):
        n = np.zeros(3)
        n[ax] = -sgn * s2
        n[2] = s2  # face normal: towards the bore axis and up
        face = np.zeros(3)
        face[ax] = sgn * (inner + c / 2)
        face[2] = top - c / 2
        centre = face - n * th / 2
        if ax == 0:  # rotate about y so the box's local z becomes the face normal
            quat = [np.cos(-sgn * np.pi / 8), 0.0, np.sin(-sgn * np.pi / 8), 0.0]
            size = [c * s2, outer, th / 2]
        else:        # rotate about x
            quat = [np.cos(sgn * np.pi / 8), np.sin(sgn * np.pi / 8), 0.0, 0.0]
            size = [outer, c * s2, th / 2]
        hole.add_geom(name=f"hole_chamfer{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=size,
                      pos=centre.tolist(), quat=quat, rgba=rgba, contype=1, conaffinity=1,
                      **_contact_kw("hole"))
    hole.add_site(name="hole_top", pos=[0, 0, top], size=[0.003, 0, 0])
    return _finish(spec, option, lean)


def build_stack3(option: dict | None = None, lean: bool = False) -> mujoco.MjModel:
    """Three free 40 mm cubes; the task stacks block1 on block0, then block2 on block1."""
    spec = _base_spec("contact_stack3")
    colors = [[0.85, 0.1, 0.1, 1], [0.1, 0.65, 0.15, 1], [0.1, 0.25, 0.9, 1]]
    for i in range(N_BLOCKS):
        b = spec.worldbody.add_body(name=f"block{i}", pos=[0.5, -0.1 + 0.1 * i, BLOCK_HALF])
        b.add_freejoint(name=f"block{i}_free")
        b.add_geom(name=f"block{i}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLOCK_HALF] * 3,
                   mass=BLOCK_MASS, rgba=colors[i], contype=1, conaffinity=1, **_contact_kw("block"))
    return _finish(spec, option, lean)


def build_drawer(option: dict | None = None, lean: bool = False) -> mujoco.MjModel:
    """Tray on a prismatic joint (viscous damping + dry friction) with a vertical handle post.

    Only the handle collides (with the fingertip pads and the hand capsule); the tray is
    held by its joint, so its walls need no contacts.
    """
    spec = _base_spec("contact_drawer")
    dhx, dhy = DRAWER_HALF
    frame = spec.worldbody.add_body(name="drawer_frame", pos=[0.66, 0.0, 0.0])
    frgba = [0.45, 0.30, 0.18, 1]
    for k, s in enumerate((-1, 1)):
        frame.add_geom(name=f"rail{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[dhx + 0.02, 0.008, 0.035],
                       pos=[0, s * (dhy + 0.012), 0.035], rgba=frgba, contype=0, conaffinity=0)
    tray = frame.add_body(name="drawer", pos=[0, 0, 0])
    tray.add_joint(name="drawer_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0],
                   range=[-DRAWER_TRAVEL, 0.0], **DRAWER_JOINT)
    trgba = [0.80, 0.62, 0.40, 1]
    tw = 0.004
    tray.add_geom(name="tray_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[dhx, dhy, tw], pos=[0, 0, 0.01],
                  rgba=trgba, mass=DRAWER_MASS * 0.6, contype=0, conaffinity=0)
    for k, (px, py, sx, sy) in enumerate([(dhx, 0, tw, dhy), (-dhx, 0, tw, dhy),
                                          (0, dhy - tw, dhx, tw), (0, -dhy + tw, dhx, tw)]):
        tray.add_geom(name=f"tray_wall{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, 0.025],
                      pos=[px, py, 0.035], rgba=trgba, mass=DRAWER_MASS * 0.1, contype=0, conaffinity=0)
    hx, hy, hz = HANDLE_HALF
    hpos = [-dhx - 0.03, 0.0, 0.03 + hz]
    tray.add_geom(name="handle", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz], pos=hpos,
                  rgba=[0.15, 0.15, 0.15, 1], mass=0.02, contype=1, conaffinity=1, **_contact_kw("handle"))
    tray.add_geom(name="handle_bridge", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.015, 0.008, 0.006],
                  pos=[-dhx - 0.015, 0.0, 0.054], rgba=[0.15, 0.15, 0.15, 1], mass=0.01,
                  contype=0, conaffinity=0)
    tray.add_site(name="handle_site", pos=hpos, size=[0.004, 0, 0])
    return _finish(spec, option, lean)


BUILDERS = {"peg_in_hole": build_peg_in_hole, "stack3": build_stack3, "drawer": build_drawer}


def build(task: str, option: dict | None = None, **kw) -> mujoco.MjModel:
    if task not in BUILDERS:
        raise ValueError(f"unknown task {task!r}; choose from {TASKS}")
    return BUILDERS[task](option, **kw)
