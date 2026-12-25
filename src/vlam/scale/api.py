"""The backend-independent environment interface.

Usage::

    env = make_env("peg_in_hole", "warp", num_envs=2048, seed=0, ranges="full")
    obs = env.reset()                       # (N, obs_dim)
    out = env.step()                        # scripted controller; env.step(action) for your own
    out.obs, out.reward, out.done, out.success, out.episode
    env.run(100)                            # 100 control ticks without returning to the host
    records = env.run_episodes(10_000)      # one record per episode, ordered by episode id

Action (N, 4): target xyz of the controlled point (m, world frame) and gripper in [0, 1].

Episodes. Environment ``i`` runs episodes ``i, i + N, i + 2N, ...``; episode parameters depend on
``(seed, episode id)`` alone. An episode ends at the time limit or when the simulation becomes
unstable. With ``auto_reset`` a finished environment starts its next episode inside the same
``step`` call: ``reward``, ``done`` and ``success`` describe the episode that ended and ``obs`` is
the first observation of the next one.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from vlam.scale import params as P
from vlam.scale.model import DEFAULT_DISABLE, TaskModel

UNSTABLE = 1       # NaN/Inf or |qacc| above MuJoCo's limit
OVERFLOW = 2       # a contact or constraint buffer was full: contacts may have been dropped
SOLVER_LIMIT = 4   # the solver stopped at its iteration cap in at least one step (information)

RECORD_FIELDS = ("episode", "success", "flags", "ticks", "m0", "m1", "m2", "ret", "pen_max", "ncon_max", "nefc_max")
R_EP, R_OK, R_FLAGS, R_TICKS, R_M0, R_M1, R_M2, R_RET, R_PEN, R_NCON, R_NEFC = range(len(RECORD_FIELDS))
INT_FIELDS = ("episode", "success", "flags", "ticks", "ncon_max", "nefc_max")
TRACK = ("off", "tick", "step")


class Step(NamedTuple):
    obs: np.ndarray
    reward: np.ndarray
    done: np.ndarray
    success: np.ndarray
    episode: np.ndarray   # id of the episode this step belonged to


class BatchEnv:
    backend = "base"

    def __init__(self, task: str, num_envs: int, seed: int = 0, ranges="nominal", option: dict | None = None,
                 auto_reset: bool = True, track: str = "tick", log_capacity: int = 16, lean: bool = True,
                 disable: tuple = DEFAULT_DISABLE, energy: bool = False, max_ticks=None, tm: TaskModel | None = None):
        """``max_ticks``: time limit in control ticks, an int or one per environment (default: the
        length of the scripted plan). ``track``: how often penetration and contact counts are
        read, after every physics ``step``, every control ``tick``, or never (``off``). Buffer
        overflow and instability are always checked."""
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        if track not in TRACK:
            raise ValueError(f"track must be one of {TRACK}")
        self.tm = tm or TaskModel(task, option, lean=lean, disable=disable, energy=energy)
        self.task, self.num_envs, self.seed = task, int(num_envs), int(seed)
        self.ranges = P.get_ranges(ranges)
        self.auto_reset, self.track, self.log_capacity = bool(auto_reset), track, int(log_capacity)
        self.obs_dim, self.act_dim = self.tm.obs_dim, 4
        lim = self.tm.ticks if max_ticks is None else max_ticks
        self.max_ticks = np.broadcast_to(np.asarray(lim, dtype=np.int32), (self.num_envs,)).copy()
        if (self.max_ticks < 1).any():
            raise ValueError("max_ticks must be positive")
        self._log_seen = np.zeros(self.num_envs, dtype=np.int64)

    # ------------------------------------------------------------- required
    def reset(self, episodes=None, params=None) -> np.ndarray:
        """Start a new episode everywhere. Default ids are ``0..N-1``; ``params`` (N, NPARAM)
        replaces the sampled parameters of this first episode."""
        episodes, params = self._reset_args(episodes, params)
        self._log_seen[:] = 0
        return self._reset(episodes, params)

    def _reset_args(self, episodes, params):
        ep = np.arange(self.num_envs) if episodes is None else np.asarray(episodes)
        if ep.shape != (self.num_envs,):
            raise ValueError(f"episodes must have shape ({self.num_envs},), got {ep.shape}")
        if params is not None:
            params = np.asarray(params, dtype=float)
            if params.shape != (self.num_envs, P.NPARAM):
                raise ValueError(f"params must have shape ({self.num_envs}, {P.NPARAM}), got {params.shape}")
        return ep.astype(np.int32), params

    def _check(self, a, dim, what):
        a = np.asarray(a)
        if a.shape != (self.num_envs, dim):
            raise ValueError(f"{what} must have shape ({self.num_envs}, {dim}), got {a.shape}")
        return a

    def step(self, action=None) -> Step:
        """One control tick for every environment (scripted action when ``action`` is None)."""
        self._tick(None if action is None else self._check(action, 4, "action"), None)
        return self.fetch()

    def step_ctrl(self, ctrl) -> Step:
        """One control tick with raw actuator targets (N, nu), bypassing the controller."""
        self._tick(None, self._check(ctrl, self.tm.model.nu, "ctrl"))
        return self.fetch()

    def _reset(self, episodes, params): raise NotImplementedError   # noqa: E704
    def _tick(self, action, ctrl): raise NotImplementedError        # noqa: E704
    def fetch(self) -> Step: raise NotImplementedError              # noqa: E704

    def run(self, ticks: int) -> None:
        """``ticks`` control ticks of the scripted controller; results stay in the backend."""
        raise NotImplementedError

    def record_ctrl(self, ticks: int):
        """Run the scripted controller and return its actuator commands (ticks, N, nu)."""
        raise NotImplementedError

    def run_physics(self, ctrl) -> None:
        """Physics alone: replay ``ctrl`` from :meth:`record_ctrl` after a :meth:`reset`, with no
        controller, observation, reward, termination or reset work."""
        raise NotImplementedError

    def sync(self) -> None:
        """Block until all queued work is done."""

    def params(self) -> np.ndarray: raise NotImplementedError        # noqa: E704
    def get_state(self) -> dict: raise NotImplementedError           # noqa: E704
    def set_state(self, qpos, qvel, warmstart=None, ctrl=None) -> None:
        """Overwrite the state and evaluate it (forward pass), optionally with actuator targets."""
        raise NotImplementedError

    def contacts(self) -> list: raise NotImplementedError            # noqa: E704
    def _log(self): raise NotImplementedError                        # noqa: E704

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------ episodes
    def drain(self) -> dict:
        """Records of the episodes finished since the last call, as a dict of arrays."""
        log, count = self._log()
        new = count - self._log_seen
        if (new > self.log_capacity).any():
            raise RuntimeError("episode log overran: call drain() more often or raise log_capacity")
        rows = [log[np.flatnonzero(new > k), ((self._log_seen + k) % self.log_capacity)[new > k]]
                for k in range(int(new.max(initial=0)))]
        self._log_seen = count.astype(np.int64).copy()
        a = np.concatenate(rows) if rows else np.zeros((0, len(RECORD_FIELDS)))
        a = a[np.argsort(a[:, 0], kind="stable")]
        return {f: (a[:, i].astype(np.int64) if f in INT_FIELDS else a[:, i]) for i, f in enumerate(RECORD_FIELDS)}

    def run_episodes(self, n: int, chunk: int = 50) -> dict:
        """Run episodes ``0..n-1`` with auto-reset; returns their records ordered by id."""
        if not self.auto_reset:
            raise RuntimeError("run_episodes needs auto_reset=True")
        self.reset()
        parts, have = [], 0
        while have < n:
            self.run(chunk)
            r = self.drain()
            keep = r["episode"] < n
            have += int(keep.sum())
            parts.append({k: v[keep] for k, v in r.items()})
        out = {k: np.concatenate([p[k] for p in parts]) for k in RECORD_FIELDS}
        order = np.argsort(out["episode"], kind="stable")
        return {k: v[order] for k, v in out.items()}


def make_env(task: str, backend: str, num_envs: int, **kw) -> BatchEnv:
    if backend == "cpu":
        from vlam.scale.cpu_env import CpuEnv as cls
    elif backend == "mjx":
        from vlam.scale.mjx_env import MjxEnv as cls
    elif backend == "warp":
        from vlam.scale.warp_env import WarpEnv as cls
    else:
        raise ValueError(f"unknown backend {backend!r}; choose cpu, mjx or warp")
    return cls(task, num_envs, **kw)
