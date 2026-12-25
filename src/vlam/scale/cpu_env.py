"""C MuJoCo backend (float64): the environments are split over persistent worker processes.

Each worker steps its environments with ``mj_step(model, data, nstep)`` (a single call into C per
control tick) and evaluates the controller, observations and rewards for all of them at once with
NumPy. In ``run`` the workers advance on their own, without synchronizing between ticks.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback

import mujoco
import numpy as np

from vlam.scale import batched as B
from vlam.scale import params as P
from vlam.scale.api import (OVERFLOW, RECORD_FIELDS, SOLVER_LIMIT, UNSTABLE, BatchEnv, Step)
from vlam.scale.model import DEFAULT_DISABLE, TaskModel

_BAD = [int(k) for k in (mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADQPOS,
                         mujoco.mjtWarning.mjWARN_BADQVEL)]
_FULL = [int(k) for k in (mujoco.mjtWarning.mjWARN_CONTACTFULL, mujoco.mjtWarning.mjWARN_CNSTRFULL)]


class Shard:
    """A group of environments stepped by one process. ``buf`` holds the shared outputs."""

    def __init__(self, tm: TaskModel, cfg: dict, lo: int, hi: int, buf: dict):
        self.tm, self.cfg, self.lo = tm, cfg, lo
        self.n = n = hi - lo
        self.buf = {k: v[lo:hi] for k, v in buf.items()}
        m = tm.model
        self.models = [mujoco.MjModel.__copy__(m) for _ in range(n)]
        self.data = [mujoco.MjData(mm) for mm in self.models]
        self.max_ticks = cfg["max_ticks"][lo:hi]
        self.episode = np.zeros(n, dtype=np.int64)
        self.tick = np.zeros(n, dtype=np.int64)
        self.p = np.zeros((n, P.NPARAM))
        self.e_int = np.zeros((n, 3))
        self.finished = np.zeros(n, dtype=bool)
        self.acc = {k: np.zeros(n) for k in ("pen", "ncon", "nefc", "ret", "flags")}
        self.jac = np.zeros((n, 6, m.nv))
        self.views = [(d.qpos, d.qvel, d.qfrc_bias, d.site_xpos, d.site_xmat, d.ctrl) for d in self.data]
        self.q, self.v = np.zeros((n, m.nq)), np.zeros((n, m.nv))
        self.bias, self.tcp, self.pos = np.zeros((n, 7)), np.zeros((n, 3)), np.zeros((n, 3))
        self.R, self.handle = np.zeros((n, 9)), np.zeros((n, 3))

    def _gather(self, jac: bool):
        tm = self.tm
        for i, (q, v, b, sp, sm, _) in enumerate(self.views):
            self.q[i], self.v[i] = q, v
            self.tcp[i], self.pos[i] = sp[tm.tcp_sid], sp[tm.ctrl_sid]
            if tm.obj_sid >= 0:
                self.handle[i] = sp[tm.obj_sid]
            if jac:
                self.bias[i], self.R[i] = b[:7], sm[tm.ctrl_sid]
                mujoco.mj_jacSite(self.models[i], self.data[i], self.jac[i, :3], self.jac[i, 3:], tm.ctrl_sid)

    def reset(self, idx, episodes, params=None):
        idx = np.asarray(idx)
        p = P.sample(np, self.tm.task, self.cfg["seed"], episodes, self.cfg["ranges"]) if params is None else params
        q0, fields = self.tm.init_qpos(np, p), self.tm.c_fields(p)
        for j, i in enumerate(idx):
            m, d = self.models[i], self.data[i]
            for f, a in fields.items():
                getattr(m, f)[:] = a[j]
            mujoco.mj_resetData(m, d)
            d.qpos[:] = q0[j]
            d.ctrl[:] = self.tm.home["ctrl"]
            mujoco.mj_forward(m, d)
        self.p[idx], self.episode[idx], self.tick[idx] = p, episodes, 0
        self.e_int[idx] = 0.0
        self.finished[idx] = False
        for a in self.acc.values():
            a[idx] = 0.0

    def observe(self):
        self._gather(False)
        self.buf["obs"][:] = B.observe(np, self.tm, self.p, self.q, self.v, self.tcp, self.pos, self.handle)

    def _track(self, i, d):
        a = self.acc
        if d.ncon:
            a["pen"][i] = max(a["pen"][i], -float(d.contact.dist.min()))
            a["ncon"][i] = max(a["ncon"][i], d.ncon)
        a["nefc"][i] = max(a["nefc"][i], d.nefc)

    def step(self, mode: str):
        """mode: "script", "action" or "ctrl" (inputs from the shared buffers)."""
        tm, buf, n_sub = self.tm, self.buf, self.tm.n_sub
        if mode == "ctrl":
            ctrl = buf["ctrl"]
        else:
            self._gather(True)
            act, emax = B.plan_action(np, tm, self.p, self.tick)
            if mode == "action":
                act = buf["action"]
            ctrl, self.e_int = B.controller(np, tm, act, emax, self.q[:, :7], self.pos, self.R.reshape(-1, 3, 3),
                                            self.jac[:, :, :7], self.bias, self.e_int)
        self.last_ctrl = ctrl
        track, cap = self.cfg["track"], tm.model.opt.iterations
        bad = np.zeros(self.n, dtype=bool)
        for i, d in enumerate(self.data):
            m = self.models[i]
            self.views[i][5][:] = ctrl[i]
            if track == "step":
                for _ in range(n_sub):
                    mujoco.mj_step(m, d)
                    self._track(i, d)
                    if d.solver_niter[0] >= cap:
                        self.acc["flags"][i] = int(self.acc["flags"][i]) | SOLVER_LIMIT
            else:
                mujoco.mj_step(m, d, n_sub)
                if track == "tick":
                    self._track(i, d)
            w = d.warning.number
            if w.any():
                bad[i] = w[_BAD].any()
                if w[_FULL].any():
                    self.acc["flags"][i] = int(self.acc["flags"][i]) | OVERFLOW
        self.tick += 1
        self._gather(False)
        bad |= ~(np.isfinite(self.q).all(axis=1) & np.isfinite(self.v).all(axis=1))
        ok, dense, meas = B.outcome(np, tm, self.p, self.q, self.pos)
        ok = ok & ~bad
        rew = np.where(bad, 0.0, dense) + ok
        self.acc["ret"] += rew
        done = bad | (self.tick >= self.max_ticks)
        buf["reward"][:], buf["done"][:], buf["success"][:] = rew, done, ok
        buf["episode"][:] = self.episode
        new = np.flatnonzero(done & ~self.finished)
        for i in new:
            fl = int(self.acc["flags"][i]) | (UNSTABLE if bad[i] else 0)
            slot = buf["count"][i] % self.cfg["log_capacity"]
            buf["log"][i, slot] = (self.episode[i], ok[i], fl, self.tick[i], *meas[i], self.acc["ret"][i],
                                   self.acc["pen"][i], self.acc["ncon"][i], self.acc["nefc"][i])
            buf["count"][i] += 1
        self.finished |= done
        if self.cfg["auto_reset"] and done.any():
            idx = np.flatnonzero(done)
            self.reset(idx, self.episode[idx] + self.cfg["num_envs"])

    def handle_cmd(self, cmd, arg):
        if cmd == "reset":
            ep, params = arg
            self.buf["count"][:] = 0
            sl = slice(self.lo, self.lo + self.n)
            self.reset(np.arange(self.n), ep[sl].astype(np.int64), None if params is None else params[sl])
            self.observe()
        elif cmd == "step":
            self.step(arg)
            self.observe()
        elif cmd == "run":
            for _ in range(arg):
                self.step("script")
            self.observe()
        elif cmd == "record":
            self.table = np.empty((arg, self.n, self.tm.model.nu))
            for k in range(arg):
                self.step("script")
                self.table[k] = self.last_ctrl
        elif cmd == "physics":
            n_sub = self.tm.n_sub
            for row in self.table:
                for m, d, v, u in zip(self.models, self.data, self.views, row):
                    v[5][:] = u
                    mujoco.mj_step(m, d, n_sub)
        elif cmd == "params":
            return self.p.copy()
        elif cmd == "get_state":
            return {"qpos": np.stack([d.qpos for d in self.data]), "qvel": np.stack([d.qvel for d in self.data]),
                    "warmstart": np.stack([d.qacc_warmstart for d in self.data]),
                    "qacc": np.stack([d.qacc for d in self.data]), "qacc_smooth": np.stack([d.qacc_smooth for d in self.data]),
                    "energy": np.stack([d.energy for d in self.data]), "tick": self.tick.copy()}
        elif cmd == "set_state":
            q, v, w, u = (None if a is None else a[self.lo:self.lo + self.n] for a in arg)
            for i, d in enumerate(self.data):
                d.qpos[:], d.qvel[:] = q[i], v[i]
                if u is not None:
                    d.ctrl[:] = u[i]
                mujoco.mj_forward(self.models[i], d)
                d.qacc_warmstart[:] = w[i]
            self.observe()
        elif cmd == "contacts":
            return [(d.contact.geom.copy(), d.contact.dist.copy()) for d in self.data]
        elif cmd == "inject":   # test hook: overwrite one velocity entry
            i, value = arg
            if self.lo <= i < self.lo + self.n:
                self.data[i - self.lo].qvel[0] = value


_SHARED = {"obs": ("d", None), "reward": ("d", ()), "done": ("b", ()), "success": ("b", ()), "episode": ("q", ()),
           "action": ("d", (4,)), "ctrl": ("d", None), "count": ("q", ()), "log": ("d", None)}
_DTYPE = {"d": np.float64, "b": np.int8, "q": np.int64}


def _wrap(raw, n, tm, cap):
    shape = {"obs": (tm.obs_dim,), "ctrl": (tm.model.nu,), "log": (cap, len(RECORD_FIELDS))}
    return {k: np.frombuffer(raw[k], dtype=_DTYPE[t]).reshape((n,) + (shape[k] if s is None else s))
            for k, (t, s) in _SHARED.items()}


def _worker(conn, tm_args, cfg, lo, hi, raw, cpu):
    try:
        if cpu is not None:
            os.sched_setaffinity(0, {cpu})
        tm = TaskModel(**tm_args)
        shard = Shard(tm, cfg, lo, hi, _wrap(raw, cfg["num_envs"], tm, cfg["log_capacity"]))
        conn.send(("ready", None))
        while True:
            cmd, arg = conn.recv()
            if cmd == "close":
                return
            conn.send(("ok", shard.handle_cmd(cmd, arg)))
    except (EOFError, KeyboardInterrupt):
        return
    except BaseException:  # report to the parent instead of dying silently
        conn.send(("error", traceback.format_exc()))


class CpuEnv(BatchEnv):
    backend = "cpu"

    def __init__(self, task, num_envs, workers: int = 0, pin: bool = False, edit=None, **kw):
        """``workers=0`` runs in the calling process. ``pin`` binds worker k to logical CPU k."""
        tm_args = dict(task=task, option=kw.get("option"), lean=kw.get("lean", True),
                       disable=kw.get("disable", DEFAULT_DISABLE), energy=kw.get("energy", False), edit=edit)
        super().__init__(task, num_envs, tm=TaskModel(**tm_args), **kw)
        n = self.num_envs
        cfg = {"num_envs": n, "seed": self.seed, "ranges": self.ranges, "auto_reset": self.auto_reset,
               "track": self.track, "log_capacity": self.log_capacity, "max_ticks": self.max_ticks}
        self.workers = min(int(workers), n)
        size = {"obs": self.obs_dim, "ctrl": self.tm.model.nu, "log": self.log_capacity * len(RECORD_FIELDS)}
        ctx = mp.get_context("spawn")
        raw = {k: ctx.RawArray(t, n * (size[k] if s is None else int(np.prod(s, dtype=int))))
               for k, (t, s) in _SHARED.items()}
        self.buf = _wrap(raw, n, self.tm, self.log_capacity)
        self._procs, self._conns, self._shard = [], [], None
        if self.workers == 0:
            self._shard = Shard(self.tm, cfg, 0, n, self.buf)
            return
        edges = np.linspace(0, n, self.workers + 1).astype(int)
        old = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
        os.environ.update({k: "1" for k in old})   # one process per core; no nested BLAS threads
        try:
            for k in range(self.workers):
                a, b = ctx.Pipe()
                pr = ctx.Process(target=_worker, daemon=True,
                                 args=(b, tm_args, cfg, int(edges[k]), int(edges[k + 1]), raw, k if pin else None))
                pr.start()
                b.close()
                self._procs.append(pr)
                self._conns.append(a)
        finally:
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        for c in self._conns:
            self._recv(c)

    def _recv(self, c):
        try:
            status, val = c.recv()
        except EOFError:
            raise RuntimeError("a CPU worker process died") from None
        if status == "error":
            raise RuntimeError("CPU worker failed:\n" + val)
        return val

    def _all(self, cmd, arg=None):
        if self._shard is not None:
            return [self._shard.handle_cmd(cmd, arg)]
        for c in self._conns:
            c.send((cmd, arg))
        return [self._recv(c) for c in self._conns]

    def _reset(self, episodes, params):
        self._all("reset", (episodes, params))
        return self.buf["obs"].copy()

    def _tick(self, action, ctrl):
        mode = "script"
        if action is not None:
            self.buf["action"][:], mode = action, "action"
        elif ctrl is not None:
            self.buf["ctrl"][:], mode = ctrl, "ctrl"
        self._all("step", mode)

    def fetch(self) -> Step:
        b = self.buf
        return Step(b["obs"].copy(), b["reward"].copy(), b["done"].astype(bool), b["success"].astype(bool),
                    b["episode"].copy())

    def run(self, ticks):
        self._all("run", int(ticks))

    def record_ctrl(self, ticks):
        self._all("record", int(ticks))   # kept in the workers, next to the environments they step
        return None

    def run_physics(self, ctrl=None):
        self._all("physics")

    def params(self):
        return np.concatenate(self._all("params"))

    def get_state(self):
        parts = self._all("get_state")
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def set_state(self, qpos, qvel, warmstart=None, ctrl=None):
        w = np.zeros_like(qvel) if warmstart is None else warmstart
        self._all("set_state", (np.asarray(qpos, float), np.asarray(qvel, float), np.asarray(w, float),
                                None if ctrl is None else np.asarray(ctrl, float)))

    def contacts(self):
        return [c for p in self._all("contacts") for c in p]

    def inject_velocity(self, env: int, value: float):
        """Fault injection for tests: overwrite the first joint velocity of one environment."""
        self._all("inject", (env, value))

    def _log(self):
        return self.buf["log"], self.buf["count"]

    def close(self):
        for c in self._conns:
            try:
                c.send(("close", None))
                c.close()
            except OSError:
                pass
        for p in self._procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        self._procs, self._conns = [], []

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
