"""Batched MJX rollouts of the scripted baselines (jax.vmap over N environments).

The per-env initial state, socket/drawer placement and domain-randomisation draw are made
by the CPU :class:`~vlam.contact.env.ContactEnv` for the same seeds, so a CPU episode and
an MJX episode with the same seed start from the same state and run the same controller
(``control.py`` is shared). Randomised model fields are passed as per-env arrays and
written into the MJX model inside the vmapped function with ``Model.tree_replace``.

Timestep jitter is not applied here: the number of physics substeps per control tick is a
static loop bound in the compiled program, so the MJX path always runs the nominal timestep.
"""

from __future__ import annotations

import dataclasses
import time

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from vlam.contact import control as C
from vlam.contact import dr as DR
from vlam.contact.env import R_DOWN, ContactEnv

BATCH_FIELDS = ("body_pos",) + DR.Nominal.FIELDS


class MjxRollout:
    def __init__(self, task: str, option: dict | None = None, dr: DR.DRConfig | None = None,
                 impl: str = "jax", device=None):
        cfg = dataclasses.replace(dr or DR.DRConfig.nominal(), timestep=(1.0, 1.0))
        self.env = ContactEnv(task, option, dr=cfg, track_contacts=False)
        self.task = task
        m = self.env.model
        self.mx = mjx.put_model(m, impl=impl, device=device)
        self.device = device
        self.sid = int(self.env.ctrl_sid)
        self.bid = int(m.site_bodyid[self.sid])
        self.n_sub = self.env.n_substeps
        self.tick_dt = self.n_sub * float(m.opt.timestep)
        self.ticks = int(np.ceil(self.env.horizon / self.tick_dt - 1e-9))
        self._fns = {}

    # -------------------------------------------------------------- inputs
    def initial(self, seeds) -> dict:
        """Per-env initial qpos/ctrl, plan and randomised model fields, from the CPU env."""
        env, m, d = self.env, self.env.model, self.env.data
        out = {k: [] for k in ("qpos", "ctrl", "T", "W", "G", "E", *BATCH_FIELDS)}
        draws = []
        for s in seeds:
            env.reset(int(s))
            draws.append(env.draw)
            out["qpos"].append(d.qpos.copy())
            out["ctrl"].append(d.ctrl.copy())
            for k, a in zip("TWGE", env.plan):
                out[k].append(np.asarray(a, dtype=float))
            for f in BATCH_FIELDS:
                out[f].append(getattr(m, f).copy())
        arr = {k: np.stack(v) for k, v in out.items()}
        arr["draws"] = draws
        return arr

    # ------------------------------------------------------------- program
    def _episode_fn(self, record: bool):
        mx, sid, bid, n_sub, ticks, tick_dt = self.mx, self.sid, self.bid, self.n_sub, self.ticks, self.tick_dt
        lo = jnp.asarray(self.env.ctrl_lo)
        hi = jnp.asarray(self.env.ctrl_hi)
        r_down = jnp.asarray(R_DOWN)

        def episode(fields, qpos0, ctrl0, T, W, G, E):
            m = mx.tree_replace(fields)
            d = mjx.make_data(m)
            d = d.replace(qpos=qpos0, ctrl=ctrl0)
            d = mjx.forward(m, d)

            def tick(carry, k):
                d, e_int = carry
                t = k * tick_dt
                p, g, emax = C.target_at(jnp, T, W, G, E, t + C.CONTROL_DT)
                x = d.site_xpos[sid]
                R = d.site_xmat[sid].reshape(3, 3)
                jacp, jacr = mjx.jac(m, d, x, bid)
                arm, e_int = C.arm_ctrl(jnp, d.qpos[:7], x, R, jacp[:7].T, jacr[:7].T, d.qfrc_bias[:7],
                                        p, r_down, lo, hi, e_int, emax)
                d = d.replace(ctrl=jnp.concatenate([arm, C.grip_ctrl(jnp, g)[None]]))
                d = jax.lax.fori_loop(0, n_sub, lambda i, dd: mjx.step(m, dd), d)
                min_dist = jnp.min(d._impl.contact.dist) if d._impl.contact.dist.size else jnp.asarray(1.0)
                out = (d.qpos, min_dist) if record else min_dist
                return (d, e_int), out

            (d, _), outs = jax.lax.scan(tick, (d, jnp.zeros(3, dtype=d.qpos.dtype)), jnp.arange(ticks))
            return d.qpos, d.qvel, outs

        return jax.jit(jax.vmap(episode))

    def run(self, seeds, record: bool = True, init: dict | None = None) -> dict:
        """Roll out len(seeds) envs in one batch. Returns NumPy arrays and timing."""
        init = init or self.initial(seeds)
        key = bool(record)
        if key not in self._fns:
            self._fns[key] = self._episode_fn(record)
        fn = self._fns[key]
        put = (lambda a: jax.device_put(a, self.device)) if self.device is not None else jnp.asarray
        fields = {f: put(init[f]) for f in BATCH_FIELDS}
        args = [put(init[k]) for k in ("qpos", "ctrl", "T", "W", "G", "E")]
        t0 = time.perf_counter()
        qpos, qvel, outs = fn(fields, *args)
        jax.block_until_ready(qpos)
        wall = time.perf_counter() - t0
        res = {"qpos_final": np.asarray(qpos), "qvel_final": np.asarray(qvel), "wall_s": wall,
               "draws": init["draws"], "ticks": self.ticks, "n_sub": self.n_sub}
        if record:
            res["qpos_traj"] = np.asarray(outs[0])
            res["min_dist"] = np.asarray(outs[1])
        else:
            res["min_dist"] = np.asarray(outs)
        return res

    # ------------------------------------------------------------ scoring
    def success(self, seeds, qpos_final) -> list[bool]:
        """Score MJX final states with the CPU env's success detector (same definition)."""
        env, d = self.env, self.env.data
        out = []
        for s, q in zip(seeds, qpos_final):
            env.reset(int(s))
            if not np.all(np.isfinite(q)):
                out.append(False)
                continue
            d.qpos[:] = q
            mujoco.mj_forward(env.model, d)
            out.append(bool(env.success()))
        return out


def cpu_trajectory(task: str, seed: int, option: dict | None = None, dr: DR.DRConfig | None = None):
    """CPU MuJoCo reference: qpos after every control tick (ticks, nq) and the metrics."""
    cfg = dataclasses.replace(dr or DR.DRConfig.nominal(), timestep=(1.0, 1.0))
    env = ContactEnv(task, option, dr=cfg)
    traj = []
    met = env.rollout(seed, record=lambda e: traj.append(e.data.qpos.copy()))
    return np.stack(traj), met
