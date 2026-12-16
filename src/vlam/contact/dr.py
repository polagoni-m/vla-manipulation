"""Seeded domain randomisation for the contact suite.

A :class:`DRConfig` holds sampling ranges. :func:`sample` draws one episode's parameters
from a NumPy generator (so a seed fully determines them), :func:`apply_cpu` writes them
into a compiled MjModel, and :func:`batch_model_fields` stacks N draws into per-env arrays
for a batched MJX model. Every draw is returned as a plain dict so it can be logged.

Physics parameters are scalar multipliers per episode:

* ``friction``     sliding friction of every geom
* ``mass``         mass of the task objects (blocks, drawer tray; the peg task has none)
* ``damping``      viscous damping of every dof (arm joints, drawer slide)
* ``frictionloss`` dry friction of the drawer slide
* ``actuator_gain`` kp of the 7 arm position servos (gainprm[0] and biasprm[1] together)
* ``timestep``     timestep jitter (CPU only: the MJX rollout keeps a fixed substep count)

Object poses: ``object_xy`` (m, uniform +-) and ``object_yaw`` (rad, uniform +-, blocks).

Changing ``body_mass`` in place does not recompute derived constants such as
``dof_invweight0`` (MuJoCo's ``mj_setConst``). The CPU and MJX paths treat it the same way.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from vlam.contact import scenes as S

PHYS_KEYS = ("friction", "mass", "damping", "frictionloss", "actuator_gain", "timestep")


@dataclass
class DRConfig:
    friction: tuple = (1.0, 1.0)
    mass: tuple = (1.0, 1.0)
    damping: tuple = (1.0, 1.0)
    frictionloss: tuple = (1.0, 1.0)
    actuator_gain: tuple = (1.0, 1.0)
    timestep: tuple = (1.0, 1.0)
    object_xy: float = 0.03
    object_yaw: float = 0.0
    name: str = "nominal"
    extra: dict = field(default_factory=dict)

    @staticmethod
    def nominal() -> "DRConfig":
        """Physics at nominal values; object poses still vary with the seed."""
        return DRConfig()

    @staticmethod
    def full() -> "DRConfig":
        return DRConfig(friction=(0.6, 1.4), mass=(0.7, 1.5), damping=(0.5, 1.5),
                        frictionloss=(0.5, 1.5), actuator_gain=(0.8, 1.2), timestep=(0.9, 1.1),
                        object_xy=0.04, object_yaw=np.deg2rad(15.0), name="full")

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


def _u(rng, lo_hi):
    lo, hi = lo_hi
    return float(lo) if lo == hi else float(rng.uniform(lo, hi))


def blocks_clear(p, q) -> bool:
    return bool(abs(p[0] - q[0]) > 0.13 or abs(p[1] - q[1]) > 0.08)


def _sample_layout(rng: np.random.Generator, task: str, cfg: DRConfig) -> dict:
    r = cfg.object_xy
    if task == "peg_in_hole":
        return {"hole_xy": [0.55 + rng.uniform(-r, r), 0.0 + rng.uniform(-r, r)]}
    if task == "drawer":
        return {"frame_xy": [0.66 + rng.uniform(-r / 2, r / 2), 0.0 + rng.uniform(-r, r)]}
    # stack3: base block near (0.55, 0); the other two clear of everything. The hand's
    # collision capsule spans +-10 cm along the finger-closing axis (world x in the top-down
    # grasp) and +-4 cm across it, so blocks need 13 cm in x or 8 cm in y between them.
    base = np.array([0.55 + rng.uniform(-r, r), 0.0 + rng.uniform(-r, r)])
    pts = [base]
    for _ in range(2):
        for _try in range(1000):
            p = np.array([rng.uniform(0.42, 0.62), rng.uniform(-0.22, 0.22)])
            if all(blocks_clear(p, q) for q in pts):
                break
        pts.append(p)
    yaw = [rng.uniform(-cfg.object_yaw, cfg.object_yaw) if cfg.object_yaw > 0 else 0.0 for _ in range(3)]
    return {"block_xy": [p.tolist() for p in pts], "block_yaw": yaw}


def sample(rng: np.random.Generator, task: str, cfg: DRConfig | None = None) -> dict:
    """Draw one episode: layout first, then physics multipliers (fixed order => reproducible)."""
    cfg = cfg or DRConfig.nominal()
    out = {"task": task, "config": cfg.name}
    out.update(_sample_layout(rng, task, cfg))
    for k in PHYS_KEYS:
        out[k] = _u(rng, getattr(cfg, k))
    return out


class Nominal:
    """Copies of the model fields that DR edits, so each reset starts from nominal values."""

    FIELDS = ("geom_friction", "body_mass", "dof_damping", "dof_frictionloss",
              "actuator_gainprm", "actuator_biasprm")

    def __init__(self, model: mujoco.MjModel):
        self.vals = {f: getattr(model, f).copy() for f in self.FIELDS}
        self.timestep = float(model.opt.timestep)

    def restore(self, model: mujoco.MjModel):
        for f, v in self.vals.items():
            getattr(model, f)[:] = v
        model.opt.timestep = self.timestep


def object_bodies(model: mujoco.MjModel, task: str) -> list[int]:
    names = {"stack3": [f"block{i}" for i in range(S.N_BLOCKS)], "drawer": ["drawer"], "peg_in_hole": []}[task]
    return [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]


def physics_arrays(nominal: Nominal, model: mujoco.MjModel, task: str, p: dict) -> dict:
    """Model field values for one draw (NumPy), shared by the CPU and MJX paths."""
    v = {f: a.copy() for f, a in nominal.vals.items()}
    v["geom_friction"][:, 0] *= p["friction"]
    for b in object_bodies(model, task):
        v["body_mass"][b] *= p["mass"]
    v["dof_damping"] *= p["damping"]
    v["dof_frictionloss"] *= p["frictionloss"]
    na = 7  # arm position servos
    v["actuator_gainprm"][:na, 0] *= p["actuator_gain"]
    v["actuator_biasprm"][:na, 1] *= p["actuator_gain"]
    return v


def apply_cpu(model: mujoco.MjModel, nominal: Nominal, task: str, p: dict) -> None:
    nominal.restore(model)
    for f, a in physics_arrays(nominal, model, task, p).items():
        getattr(model, f)[:] = a
    model.opt.timestep = nominal.timestep * p["timestep"]


def batch_model_fields(nominal: Nominal, model: mujoco.MjModel, task: str, draws: list[dict]) -> dict:
    """Stack per-env field arrays (N, ...) for a batched MJX model (timestep jitter excluded)."""
    per = [physics_arrays(nominal, model, task, p) for p in draws]
    return {f: np.stack([d[f] for d in per]) for f in Nominal.FIELDS}
