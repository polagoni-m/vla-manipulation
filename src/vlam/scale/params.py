"""Episode parameters: a counter-based random generator and the randomization ranges.

An episode is identified by ``(seed, episode_id)``. Its parameters are a pure function of those
two integers, so an episode is the same whichever backend runs it, in whichever environment slot,
in a batch of any size. The generator is the PCG output hash on uint32; the NumPy, JAX and Warp
versions return identical bits (tests/test_scale_params.py).

All functions take the array namespace ``xp`` (``numpy`` or ``jax.numpy``) and work on whole
batches: leading dimension N = environments.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from vlam.contact import scenes as S

# --- parameter vector layout -------------------------------------------------
FRICTION, MASS, DAMPING, FRICTIONLOSS, GAIN, CLEARANCE, ERR_X, ERR_Y = range(8)
LAYOUT = 8            # peg/drawer: x, y | stack: x0 y0 x1 y1 x2 y2 yaw0 yaw1 yaw2
NPARAM = 17
NAMES = ("friction", "mass", "damping", "frictionloss", "gain", "clearance", "err_x", "err_y")

STACK_TRIES = 64      # rejection-sampling candidates per block (acceptance is above 25 %)
STACK_X = (0.42, 0.62)
STACK_Y = (-0.22, 0.22)
CLEAR_X, CLEAR_Y = 0.13, 0.08   # hand capsule footprint, see contact/dr.py
TRY_STREAM = 64


@dataclass(frozen=True)
class Ranges:
    """Uniform sampling ranges. The first five are multipliers on the nominal model."""

    friction: tuple = (1.0, 1.0)
    mass: tuple = (1.0, 1.0)
    damping: tuple = (1.0, 1.0)
    frictionloss: tuple = (1.0, 1.0)
    gain: tuple = (1.0, 1.0)
    clearance: tuple = (S.HOLE_CLEARANCE, S.HOLE_CLEARANCE)  # m per side, peg-in-hole
    pose_error: float = 0.0    # m, uniform +- error per axis in the controller's object position
    object_xy: float = 0.03    # m, uniform +- placement
    object_yaw: float = 0.0    # rad, uniform +- block yaw
    name: str = "nominal"

    def lo_hi(self):
        e = self.pose_error
        rows = [self.friction, self.mass, self.damping, self.frictionloss, self.gain, self.clearance, (-e, e), (-e, e)]
        a = np.asarray(rows, dtype=np.float64)
        return a[:, 0], a[:, 1]


NOMINAL = Ranges()
# Same ranges as contact/dr.py DRConfig.full, without the timestep jitter.
FULL = Ranges(friction=(0.6, 1.4), mass=(0.7, 1.5), damping=(0.5, 1.5), frictionloss=(0.5, 1.5),
              gain=(0.8, 1.2), object_xy=0.04, object_yaw=float(np.deg2rad(15.0)), name="full")
# Ranges of the robustness map. Fixed from physical arguments before the large runs, and kept
# whatever those runs show (a controller that never fails inside them is a result):
#   friction     x0.2-2: peg/socket mu 0.06-0.6 and finger pads mu 0.2-2, oiled metal to rubber
#   mass         x0.5-3: 25-150 g blocks; a 0.3-1.6 kg drawer, empty to loaded
#   damping      x0.5-2 joint damping; gain x0.7-1.3 servo stiffness, +-30 % model error
#   frictionloss x0-15: 0-30 N drawer friction, the span studied in docs/failure_modes.md 4.3
#   clearance    0.2-2 mm per side on a 20 mm peg, close to loose fit
#   pose_error   +-6 mm per axis in the believed object position, twice the 3 mm socket chamfer
WIDE = Ranges(friction=(0.2, 2.0), mass=(0.5, 3.0), damping=(0.5, 2.0), frictionloss=(0.0, 15.0),
              gain=(0.7, 1.3), clearance=(0.0002, 0.002), pose_error=0.006, object_xy=0.04,
              object_yaw=float(np.deg2rad(20.0)), name="wide")
PRESETS = {"nominal": NOMINAL, "full": FULL, "wide": WIDE}


def get_ranges(r) -> Ranges:
    return PRESETS[r] if isinstance(r, str) else (r or NOMINAL)


def pcg(xp, x):
    """PCG RXS-M-XS 32-bit output hash (wraps modulo 2**32)."""
    u = xp.uint32
    s = x * u(747796405) + u(2891336453)
    w = ((s >> ((s >> u(28)) + u(4))) ^ s) * u(277803737)
    return (w >> u(22)) ^ w


def uniform(xp, seed: int, episode, stream):
    """Uniform in [0, 1) with 24 random bits (exact in float32 and float64)."""
    u = xp.uint32
    ep = xp.asarray(episode).astype(u)
    st = xp.asarray(stream).astype(u)
    h = pcg(xp, xp.asarray([seed & 0xFFFFFFFF], dtype=u))
    h = pcg(xp, ep + pcg(xp, st + h))
    return (h >> u(8)).astype(float) * (1.0 / 16777216.0)


def sample(xp, task: str, seed: int, episode, r: Ranges):
    """Parameter matrix (N, NPARAM) for the given episode ids."""
    episode = xp.asarray(episode)
    lo, hi = r.lo_hi()
    lo, hi = xp.asarray(lo), xp.asarray(hi)
    u = uniform(xp, seed, episode[:, None], xp.arange(NPARAM)[None])
    head = lo + u[:, :LAYOUT] * (hi - lo)
    v = 2.0 * u[:, LAYOUT:] - 1.0
    zero = xp.zeros_like(v[:, 0])
    if task == "peg_in_hole":
        cols = [0.55 + r.object_xy * v[:, 0], r.object_xy * v[:, 1]] + [zero] * 7
    elif task == "drawer":
        cols = [0.66 + 0.5 * r.object_xy * v[:, 0], r.object_xy * v[:, 1]] + [zero] * 7
    else:
        cols = _stack_layout(xp, seed, episode, 0.55 + r.object_xy * v[:, 0], r.object_xy * v[:, 1])
        cols += [r.object_yaw * v[:, 6 + i] for i in range(3)]
    return xp.concatenate([head, xp.stack(cols, axis=1)], axis=1)


def _stack_layout(xp, seed, episode, x0, y0):
    """Base block, then two blocks at the first candidate clear of the blocks already placed."""
    n = STACK_TRIES
    placed = [(x0, y0)]
    rows = xp.arange(episode.shape[0])
    for b in range(2):
        st = TRY_STREAM + 2 * (b * n + xp.arange(n))[None]
        cx = STACK_X[0] + (STACK_X[1] - STACK_X[0]) * uniform(xp, seed, episode[:, None], st)
        cy = STACK_Y[0] + (STACK_Y[1] - STACK_Y[0]) * uniform(xp, seed, episode[:, None], st + 1)
        ok = xp.ones(cx.shape, dtype=bool)
        for px, py in placed:
            ok = ok & ((xp.abs(cx - px[:, None]) > CLEAR_X) | (xp.abs(cy - py[:, None]) > CLEAR_Y))
        k = xp.where(ok.any(axis=1), xp.argmax(ok, axis=1), n - 1)
        placed.append((cx[rows, k], cy[rows, k]))
    return [c for p in placed for c in p]


def nominal_params(task: str, n: int = 1) -> np.ndarray:
    """Every multiplier at 1, no pose error, objects at the centre of their range."""
    r = replace(NOMINAL, object_xy=0.0)
    return sample(np, task, 0, np.arange(n), r)
