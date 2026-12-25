"""MJX (JAX implementation) backend, float32: one jitted tick over a vmapped physics step.

MJX reserves a fixed slot for every possible contact, so no contact can be dropped, and every
step pays for all slots. The controller, sampling, rewards and resets are the NumPy/JAX functions
of ``batched.py`` and ``params.py``.
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from mujoco import mjx

from vlam.scale import batched as B
from vlam.scale import params as P
from vlam.scale.api import SOLVER_LIMIT, UNSTABLE, BatchEnv, Step

MAX_QACC = 1e10   # mjMAXVAL, the limit C MuJoCo applies


@functools.partial(jax.tree_util.register_dataclass, data_fields=[
    "d", "fields", "p", "episode", "tick", "e_int", "acc", "flags", "finished", "count", "log",
    "obs", "reward", "done", "success", "ended"], meta_fields=[])
@dataclasses.dataclass
class State:
    d: mjx.Data            # batched physics state
    fields: dict           # randomized model fields (N, ...)
    p: jax.Array
    episode: jax.Array
    tick: jax.Array
    e_int: jax.Array
    acc: jax.Array         # return, max penetration, max contacts, constraint rows
    flags: jax.Array
    finished: jax.Array
    count: jax.Array
    log: jax.Array
    obs: jax.Array
    reward: jax.Array
    done: jax.Array
    success: jax.Array
    ended: jax.Array


class MjxEnv(BatchEnv):
    backend = "mjx"

    def __init__(self, task, num_envs, device=None, **kw):
        super().__init__(task, num_envs, **kw)
        self.device = device or jax.devices()[0]
        with jax.default_device(self.device):
            self.mx = mjx.put_model(self.tm.model, impl="jax", device=self.device)
            self.limit = jnp.asarray(self.max_ticks)
            self.axes = jax.tree.map(lambda _: None, self.mx).tree_replace({f: 0 for f in self.tm.field_names()})
            self._jit_reset = jax.jit(self._start)
            self._jit_tick = jax.jit(self._tick_fn, static_argnums=1, donate_argnums=0)
            self._jit_run = jax.jit(self._run_fn, donate_argnums=0)
        self.state = None

    # ------------------------------------------------------------- pure code
    def _params(self, episode):
        return P.sample(jnp, self.task, self.seed, episode, self.ranges).astype(jnp.float32)

    def _episode_start(self, p):
        """Data fields at the start of an episode, including the home kinematics the first
        controller call reads."""
        n, h = p.shape[0], self.tm.home
        rep = lambda a: jnp.tile(jnp.asarray(a, dtype=jnp.float32)[None], (n,) + (1,) * np.ndim(a))  # noqa: E731
        return {"qpos": self.tm.init_qpos(jnp, p), "qvel": jnp.zeros((n, self.tm.model.nv)),
                "qacc_warmstart": jnp.zeros((n, self.tm.model.nv)), "cdof7": rep(h["cdof"]), "com": rep(h["com"]),
                "bias": rep(h["bias"]), "tcp": rep(h["tcp"]), "pos": rep(h["ctrl_pos"]), "R": rep(h["R"]),
                "handle": jnp.concatenate([p[:, P.LAYOUT:P.LAYOUT + 2], jnp.zeros((n, 1))], axis=1)
                + jnp.asarray(self.tm.obj_offset)}

    def _write_start(self, d, s, mask):
        """Overwrite the masked environments' state with episode-start values ``s``."""
        tm = self.tm
        put = lambda old, new: jnp.where(mask.reshape((-1,) + (1,) * (old.ndim - 1)), new, old)  # noqa: E731
        site = d.site_xpos.at[:, tm.tcp_sid].set(put(d.site_xpos[:, tm.tcp_sid], s["tcp"]))
        site = site.at[:, tm.ctrl_sid].set(put(site[:, tm.ctrl_sid], s["pos"]))
        if tm.obj_sid >= 0:
            site = site.at[:, tm.obj_sid].set(put(site[:, tm.obj_sid], s["handle"]))
        return d.replace(
            qpos=put(d.qpos, s["qpos"]), qvel=put(d.qvel, s["qvel"]),
            qacc_warmstart=put(d.qacc_warmstart, s["qacc_warmstart"]), site_xpos=site,
            site_xmat=d.site_xmat.at[:, tm.ctrl_sid].set(put(d.site_xmat[:, tm.ctrl_sid], s["R"])),
            qfrc_bias=d.qfrc_bias.at[:, :7].set(put(d.qfrc_bias[:, :7], s["bias"])),
            cdof=d.cdof.at[:, :7].set(put(d.cdof[:, :7], s["cdof7"])),
            subtree_com=d.subtree_com.at[:, tm.root_bid].set(put(d.subtree_com[:, tm.root_bid], s["com"])))

    def _observe(self, d, p):
        tm = self.tm
        handle = d.site_xpos[:, tm.obj_sid] if tm.obj_sid >= 0 else None
        return B.observe(jnp, tm, p, d.qpos, d.qvel, d.site_xpos[:, tm.tcp_sid], d.site_xpos[:, tm.ctrl_sid], handle)

    def _start(self, episode, p):
        n = self.num_envs
        d = mjx.make_data(self.mx)
        d = jax.tree.map(lambda a: jnp.tile(a[None], (n,) + (1,) * a.ndim), d)
        d = self._write_start(d, self._episode_start(p), jnp.ones(n, dtype=bool))
        z, zi = jnp.zeros(n), jnp.zeros(n, dtype=jnp.int32)
        return State(d=d, fields=self.tm.fields(jnp, p), p=p, episode=episode, tick=zi, e_int=jnp.zeros((n, 3)),
                     acc=jnp.zeros((n, 4)), flags=zi, finished=jnp.zeros(n, dtype=bool), count=zi,
                     log=jnp.zeros((n, self.log_capacity, 11)), obs=self._observe(d, p), reward=z,
                     done=jnp.zeros(n, dtype=bool), success=jnp.zeros(n, dtype=bool), ended=episode)

    def _track(self, d, acc):
        dist = d._impl.contact.dist
        pen = jnp.max(-dist, axis=1, initial=0.0)
        ncon = jnp.sum(dist < 0, axis=1).astype(jnp.float32)
        rows = jnp.full_like(pen, d._impl.efc_D.shape[1])   # MJX solves every allocated row
        return acc.at[:, 1:].max(jnp.stack([pen, ncon, rows], axis=1))

    def _tick_fn(self, s: State, mode: str, given) -> State:
        tm, n, d = self.tm, self.num_envs, s.d
        e_int = s.e_int
        if mode == "ctrl":
            ctrl = given
        else:
            act, emax = B.plan_action(jnp, tm, s.p, s.tick)
            if mode == "action":
                act = given
            pos = d.site_xpos[:, tm.ctrl_sid]
            ang, lin = d.cdof[:, :7, :3], d.cdof[:, :7, 3:]
            lin = lin + jnp.cross(ang, (pos - d.subtree_com[:, tm.root_bid])[:, None, :])
            jac = jnp.swapaxes(jnp.concatenate([lin, ang], axis=2), 1, 2)
            ctrl, e_int = B.controller(jnp, tm, act, emax, d.qpos[:, :7], pos, d.site_xmat[:, tm.ctrl_sid], jac,
                                       d.qfrc_bias[:, :7], e_int)
        d = d.replace(ctrl=ctrl)
        step = jax.vmap(mjx.step, in_axes=(self.axes, 0))
        mx = self.mx.tree_replace(s.fields)
        cap = tm.model.opt.iterations

        def sub(_, c):
            d, acc, fl, bad = c
            d = step(mx, d)
            if self.track == "step":
                acc = self._track(d, acc)
            fl = fl | jnp.where(d._impl.solver_niter >= cap, SOLVER_LIMIT, 0)
            bad = bad | ~(jnp.max(jnp.abs(d.qacc), axis=1) <= MAX_QACC)   # also true for NaN
            return d, acc, fl, bad

        d, acc, flags, bad = jax.lax.fori_loop(0, tm.n_sub, sub, (d, s.acc, s.flags, jnp.zeros(n, dtype=bool)))
        if self.track == "tick":
            acc = self._track(d, acc)
        bad = bad | ~(jnp.isfinite(d.qpos).all(axis=1) & jnp.isfinite(d.qvel).all(axis=1))
        tick = s.tick + 1
        ok, dense, meas = B.outcome(jnp, tm, s.p, d.qpos, d.site_xpos[:, tm.ctrl_sid])
        ok = ok & ~bad
        rew = jnp.where(bad, 0.0, dense) + ok
        acc = acc.at[:, 0].add(rew)
        done = bad | (tick >= self.limit)
        new = done & ~s.finished
        fl = flags | jnp.where(bad, UNSTABLE, 0)
        row = jnp.concatenate([jnp.stack([s.episode, ok, fl, tick], axis=1).astype(jnp.float32), meas, acc], axis=1)
        i, slot = jnp.arange(n), s.count % self.log_capacity
        log = s.log.at[i, slot].set(jnp.where(new[:, None], row, s.log[i, slot]))
        s = dataclasses.replace(s, d=d, tick=tick, e_int=e_int, acc=acc, flags=flags, finished=s.finished | done,
                                count=s.count + new, log=log, reward=rew, done=done, success=ok, ended=s.episode)
        if self.auto_reset:
            s = jax.lax.cond(done.any(), self._restart, lambda x: x, s)
        return dataclasses.replace(s, obs=self._observe(s.d, s.p))

    def _restart(self, s: State) -> State:
        m = s.done
        put = lambda old, new: jnp.where(m.reshape((-1,) + (1,) * (old.ndim - 1)), new, old)  # noqa: E731
        ep = put(s.episode, s.episode + self.num_envs)
        p = put(s.p, self._params(ep))
        fields = {k: put(s.fields[k], v) for k, v in self.tm.fields(jnp, p).items()}
        return dataclasses.replace(
            s, d=self._write_start(s.d, self._episode_start(p), m), fields=fields, p=p, episode=ep,
            tick=put(s.tick, 0), e_int=put(s.e_int, 0.0), acc=put(s.acc, 0.0), flags=put(s.flags, 0),
            finished=s.finished & ~m)

    def _run_fn(self, s: State, ticks):
        return jax.lax.fori_loop(0, ticks, lambda _, x: self._tick_fn(x, "script", None), s)

    # ------------------------------------------------------------- interface
    def _reset(self, episodes, params):
        ep = jnp.asarray(episodes, dtype=jnp.int32)
        p = self._params(ep) if params is None else jnp.asarray(params, dtype=jnp.float32)
        self.state = self._jit_reset(ep, p)
        return np.asarray(self.state.obs)

    def _tick(self, action, ctrl):
        if action is not None:
            self.state = self._jit_tick(self.state, "action", jnp.asarray(action, dtype=jnp.float32))
        elif ctrl is not None:
            self.state = self._jit_tick(self.state, "ctrl", jnp.asarray(ctrl, dtype=jnp.float32))
        else:
            self.state = self._jit_tick(self.state, "script", None)

    def fetch(self) -> Step:
        s = self.state
        return Step(np.asarray(s.obs), np.asarray(s.reward), np.asarray(s.done), np.asarray(s.success),
                    np.asarray(s.ended, dtype=np.int64))

    def run(self, ticks):
        self.state = self._jit_run(self.state, ticks)

    def record_ctrl(self, ticks):
        out = []
        for _ in range(ticks):
            self._tick(None, None)
            out.append(self.state.d.ctrl + 0.0)   # copy: the state buffers are donated
        return jnp.stack(out)

    def _physics_fn(self, d, fields, ctrl):
        step = jax.vmap(mjx.step, in_axes=(self.axes, 0))
        mx = self.mx.tree_replace(fields)

        def tick(d, u):
            d = d.replace(ctrl=u)
            return jax.lax.fori_loop(0, self.tm.n_sub, lambda _, x: step(mx, x), d), None

        return jax.lax.scan(tick, d, ctrl)[0]

    def run_physics(self, ctrl):
        if not hasattr(self, "_jit_physics"):
            self._jit_physics = jax.jit(self._physics_fn, donate_argnums=0)
        d = self._jit_physics(self.state.d, self.state.fields, ctrl)
        self.state = dataclasses.replace(self.state, d=d)

    def sync(self):
        jax.block_until_ready((self.state.obs, self.state.d.qpos))

    def params(self):
        return np.asarray(self.state.p)

    def get_state(self):
        d = self.state.d
        return {"qpos": np.asarray(d.qpos), "qvel": np.asarray(d.qvel), "warmstart": np.asarray(d.qacc_warmstart),
                "qacc": np.asarray(d.qacc), "qacc_smooth": np.asarray(d.qacc_smooth),
                "tick": np.asarray(self.state.tick)}

    def set_state(self, qpos, qvel, warmstart=None, ctrl=None):
        f = lambda a: jnp.asarray(a, dtype=jnp.float32)  # noqa: E731
        d = self.state.d.replace(qpos=f(qpos), qvel=f(qvel), qacc_warmstart=jnp.zeros_like(self.state.d.qvel))
        if ctrl is not None:
            d = d.replace(ctrl=f(ctrl))
        if not hasattr(self, "_jit_fwd"):
            self._jit_fwd = jax.jit(jax.vmap(mjx.forward, in_axes=(self.axes, 0)))
        d = self._jit_fwd(self.mx.tree_replace(self.state.fields), d)
        if warmstart is not None:
            d = d.replace(qacc_warmstart=f(warmstart))
        self.state = dataclasses.replace(self.state, d=d, obs=self._observe(d, self.state.p))

    def contacts(self):
        c = self.state.d._impl.contact
        geom, dist = np.asarray(c.geom), np.asarray(c.dist)
        return [(np.broadcast_to(geom[i], (dist.shape[1], 2))[dist[i] < 0], dist[i][dist[i] < 0])
                for i in range(self.num_envs)]

    def inject_velocity(self, env: int, value: float):
        """Fault injection for tests: overwrite the first joint velocity of one environment."""
        d = self.state.d
        self.state = dataclasses.replace(self.state, d=d.replace(qvel=d.qvel.at[env, 0].set(value)))

    def _log(self):
        return np.asarray(self.state.log, dtype=np.float64), np.asarray(self.state.count, dtype=np.int64)
