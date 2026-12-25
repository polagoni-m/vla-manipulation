"""MuJoCo Warp backend: physics, controller, rewards, resets and randomization on one device.

One control tick is recorded once as a CUDA graph and replayed, so nothing returns to the host
until results are requested. Works on Warp's CPU device too (slow; used by the tests in CI).

Buffers. MuJoCo Warp stores contacts in one pool shared by all worlds (``nconmax`` per world
times the number of worlds) and constraint rows per world (``njmax``). A full buffer drops
contacts, so its overflow bits are carried into every episode record as the ``OVERFLOW`` flag.
"""

from __future__ import annotations

import mujoco_warp as mjw
import numpy as np
import warp as wp

from vlam.scale import params as P
from vlam.scale import warp_kernels as K
from vlam.scale.api import BatchEnv, Step

# Per-world buffer sizes: measured high-water marks plus headroom (docs/gpu_scale.md).
BUFFERS = {"peg_in_hole": (24, 96), "stack3": (40, 160), "drawer": (24, 96)}


def _host(a: wp.array) -> np.ndarray:
    """A host copy. On Warp's CPU device ``numpy()`` is a view that later steps would overwrite."""
    return a.numpy().copy() if a.device.is_cpu else a.numpy()


class WarpEnv(BatchEnv):
    backend = "warp"

    def __init__(self, task, num_envs, device=None, nconmax: int | None = None, njmax: int | None = None,
                 nccdmax: int | None = None, graph_ticks: int = 1, reset_forward: bool = False,
                 mjw_options: dict | None = None, **kw):
        """``graph_ticks``: control ticks per captured graph in :meth:`run`. ``reset_forward``
        asks the host after every tick whether an environment finished and, if so, resets with a
        full forward pass, instead of the conditional reset inside the graph that writes the known
        home kinematics (kept to measure the difference; a forward pass allocates memory, which
        a conditional graph body cannot do). ``mjw_options``: MuJoCo Warp ``Option`` fields to override."""
        super().__init__(task, num_envs, **kw)
        wp.config.quiet = True
        wp.init()
        self.device = wp.get_device(device)
        self.nconmax = int(nconmax or BUFFERS[task][0])
        self.njmax = int(njmax or BUFFERS[task][1])
        self.graph_ticks, self.reset_forward = int(graph_ticks), bool(reset_forward)
        n, tm, m = self.num_envs, self.tm, self.tm.model
        with wp.ScopedDevice(self.device):
            self.m = mjw.put_model(m, batch_sizes={f: n for f in tm.field_names()})
            self.m.opt.warn_overflow = 0          # overflow is read from d.overflow, not printed
            for k, v in (mjw_options or {}).items():
                if not hasattr(self.m.opt, k):
                    raise ValueError(f"unknown MuJoCo Warp option {k!r}")
                setattr(self.m.opt, k, v)
            self.d = mjw.make_data(m, nworld=n, nconmax=self.nconmax, njmax=self.njmax, nccdmax=nccdmax)
            self._alloc()
        self._graphs = {}

    # ------------------------------------------------------------ allocation
    def _alloc(self):
        n, tm, m, h = self.num_envs, self.tm, self.tm.model, self.tm.home
        c = K.Cfg()
        sc = tm.field_scale()
        c.task, c.n_obj, c.ticks, c.auto_reset = K.TASK_ID[tm.task], tm.n_obj, tm.ticks, int(self.auto_reset)
        c.num_envs, c.seed = n, wp.uint32(self.seed & 0xFFFFFFFF)
        c.tcp_sid, c.ctrl_sid, c.obj_sid = tm.tcp_sid, tm.ctrl_sid, tm.obj_sid
        c.root_bid, c.place_bid = tm.root_bid, tm.place_bid
        c.peg_gid = getattr(tm, "peg_gid", -1)
        c.nq, c.nv, c.log_cap = m.nq, m.nv, self.log_capacity
        c.obj_offset = wp.vec3(*tm.obj_offset)
        c.object_xy, c.object_yaw = self.ranges.object_xy, self.ranges.object_yaw
        c.moving, c.arm = sc["moving"], sc["arm"]
        self.c = c
        f = lambda a, dtype=float: wp.array(np.asarray(a, dtype=np.float32), dtype=dtype)  # noqa: E731
        lo, hi = self.ranges.lo_hi()
        self.lo, self.hi = f(lo), f(hi)
        self.tab = {"base": f(tm.tab_base, wp.vec3), "coef": f(tm.tab_coef), "grip": f(tm.tab_grip),
                    "emax": f(tm.tab_emax)}
        self.ctrl_lo, self.ctrl_hi = f(tm.ctrl_lo), f(tm.ctrl_hi)
        v10 = self.m.actuator_gainprm.dtype
        types = {"geom_friction": wp.vec3, "body_inertia": wp.vec3, "body_pos": wp.vec3, "body_invweight0": wp.vec2,
                 "actuator_gainprm": v10, "actuator_biasprm": v10, "geom_size": wp.vec3}
        self.nom = {k: f(getattr(m, k), types.get(k, float)) for k in tm.field_names() if k != "geom_aabb"}
        self.own, self.sub, self.dofs = f(sc["own"]), f(sc["sub"]), f(sc["dofs"])
        self.home_qpos, self.home_bias = f(h["qpos"]), f(h["bias"])
        self.home_cdof = f(h["cdof"], wp.spatial_vector)
        self.home_vec = (wp.vec3(*h["tcp"]), wp.vec3(*h["ctrl_pos"]), wp.quat(*h["quat"]), wp.vec3(*h["com"]))
        self.p = wp.zeros((n, P.NPARAM), dtype=float)
        self.episode, self.tick = wp.zeros(n, dtype=int), wp.zeros(n, dtype=int)
        self.max_ticks_wp = wp.array(self.max_ticks, dtype=int)
        self.e_int = wp.zeros(n, dtype=wp.vec3)
        self.action = wp.zeros(n, dtype=wp.vec4)
        self.acc = wp.zeros((n, 4), dtype=float)          # return, max penetration, max ncon, max nefc
        self.ncon = wp.zeros(n, dtype=int)
        self.high = wp.zeros(2, dtype=int)
        self.finished, self.done = wp.zeros(n, dtype=int), wp.zeros(n, dtype=int)
        self.success, self.ended = wp.zeros(n, dtype=int), wp.zeros(n, dtype=int)
        self.any_done = wp.zeros(1, dtype=int)
        self.reward = wp.zeros(n, dtype=float)
        self.obs = wp.zeros((n, self.obs_dim), dtype=float)
        self.count = wp.zeros(n, dtype=int)
        self.log_i = wp.zeros((n, self.log_capacity, 4), dtype=int)
        self.log_f = wp.zeros((n, self.log_capacity, 7), dtype=float)

    # -------------------------------------------------------- kernel launches
    def _apply_params(self, mask):
        n, m, nom = self.num_envs, self.m, self.nom
        L = wp.launch
        L(K.field_geom_friction, (n, m.ngeom), [mask, self.p, nom["geom_friction"], m.geom_friction])
        L(K.field_scalar, (n, m.nv), [mask, self.p, P.DAMPING, nom["dof_damping"], m.dof_damping])
        L(K.field_gain, (n, m.nu),
          [mask, self.p, nom["actuator_gainprm"], nom["actuator_biasprm"], m.actuator_gainprm, m.actuator_biasprm])
        if self.tm.obj_bodies:
            L(K.field_mass, (n, m.nbody), [self.c, mask, self.p, self.own, self.sub, nom["body_mass"],
              nom["body_inertia"], nom["body_subtreemass"], nom["body_invweight0"], m.body_mass, m.body_inertia,
              m.body_subtreemass, m.body_invweight0])
            L(K.field_dof_invweight, (n, m.nv), [self.c, mask, self.p, self.dofs, nom["dof_invweight0"],
              m.dof_invweight0])
        if self.tm.place_bid >= 0:
            L(K.field_place, n, [self.c, mask, self.p, nom["body_pos"], m.body_pos])
            L(K.place_static_geoms, (n, m.ngeom), [self.c, mask, m.body_pos, m.geom_bodyid, m.geom_pos,
              self.d.geom_xpos])
        if self.task == "drawer":
            L(K.field_scalar, (n, m.nv), [mask, self.p, P.FRICTIONLOSS, nom["dof_frictionloss"], m.dof_frictionloss])
        if self.task == "peg_in_hole":
            L(K.field_peg, n, [self.c, mask, self.p, m.geom_size, m.geom_rbound, m.geom_aabb])

    def _reset_masked(self, mask, sample=True):
        d = self.d
        if sample:
            wp.launch(K.sample_params, self.num_envs, [self.c, mask, self.episode, self.lo, self.hi, self.p])
        self._apply_params(mask)
        wp.launch(K.reset_state, self.num_envs, [self.c, mask, self.p, self.home_qpos, self.home_cdof, self.home_bias,
                  *self.home_vec, d.qpos, d.qvel, d.qacc_warmstart, d.site_xpos, d.site_xquat, d.cdof, d.subtree_com,
                  d.qfrc_bias, d.time, d.overflow, self.tick, self.e_int, self.acc, self.finished])
        if self.reset_forward:
            mjw.forward(self.m, d)

    def _observe(self):
        d = self.d
        wp.launch(K.observe, self.num_envs, [self.c, self.p, d.qpos, d.qvel, d.site_xpos, self.obs])

    def _track(self):
        d = self.d
        wp.launch(K.track_contacts, d.contact.dist.shape[0], [d.nacon, d.contact.dist, d.contact.worldid, self.acc,
                                                              self.ncon])
        wp.launch(K.track_counts, self.num_envs, [d.nefc, self.acc, self.ncon])

    def _tick_ops(self, mode):
        c, d, n = self.c, self.d, self.num_envs
        if mode == "script":
            wp.launch(K.plan_action, n, [c, self.tick, self.p, self.tab["base"], self.tab["coef"], self.tab["grip"],
                                         self.action])
        if mode != "ctrl":
            wp.launch(K.controller, n, [c, self.tick, self.action, self.tab["emax"], self.ctrl_lo, self.ctrl_hi,
                      d.qpos, d.site_xpos, d.site_xquat, d.cdof, d.subtree_com, d.qfrc_bias, self.e_int, d.ctrl])
        for _ in range(self.tm.n_sub):
            mjw.step(self.m, d)
            wp.launch(K.track_pool, 1, [d.nacon, d.ncollision, self.high])
            if self.track == "step":
                self._track()
        if self.track == "tick":
            self._track()
        self.any_done.zero_()
        wp.launch(K.finish, n, [c, self.max_ticks_wp, self.p, d.qpos, d.qvel, d.site_xpos, d.overflow, self.tick,
                  self.episode, self.acc, self.finished, self.reward, self.done, self.success, self.ended,
                  self.any_done, self.count, self.log_i, self.log_f])
        if self.auto_reset and not self.reset_forward:
            wp.capture_if(self.any_done, on_true=lambda: self._reset_masked(self.done))
        self._observe()

    def _launch(self, mode, ticks=1):
        if self.reset_forward:
            for _ in range(ticks):
                self._launch_graph(mode)
                if self.auto_reset and self.any_done.numpy()[0]:
                    self._reset_masked(self.done)
                    self._observe()
            return
        self._launch_graph(mode, ticks)

    def _launch_graph(self, mode, ticks=1):
        if not self.device.is_cuda:
            for _ in range(ticks):
                self._tick_ops(mode)
            return
        key = (mode, ticks)
        if key not in self._graphs:
            with wp.ScopedCapture(self.device) as cap:
                for _ in range(ticks):
                    self._tick_ops(mode)
            self._graphs[key] = cap.graph
        wp.capture_launch(self._graphs[key])

    # ------------------------------------------------------------- interface
    def _reset(self, episodes, params):
        with wp.ScopedDevice(self.device):
            self.episode.assign(episodes)
            if params is not None:
                self.p.assign(params.astype(np.float32))
            self.count.zero_()
            self._reset_masked(wp.ones(self.num_envs, dtype=int), sample=params is None)
            self._observe()
        return _host(self.obs)

    def _tick(self, action, ctrl):
        with wp.ScopedDevice(self.device):
            if action is not None:
                self.action.assign(np.asarray(action, dtype=np.float32))
            if ctrl is not None:
                self.d.ctrl.assign(np.asarray(ctrl, dtype=np.float32))
            self._launch("action" if action is not None else "ctrl" if ctrl is not None else "script")

    def fetch(self) -> Step:
        return Step(_host(self.obs), _host(self.reward), self.done.numpy().astype(bool),
                    self.success.numpy().astype(bool), self.ended.numpy().astype(np.int64))

    def run(self, ticks):
        with wp.ScopedDevice(self.device):
            g = self.graph_ticks
            for _ in range(ticks // g):
                self._launch("script", g)
            for _ in range(ticks % g):
                self._launch("script", 1)

    def record_ctrl(self, ticks):
        out = wp.zeros((ticks, self.num_envs, self.tm.model.nu), dtype=float, device=self.device)
        for k in range(ticks):
            self.run(1)
            wp.copy(out[k], self.d.ctrl)
        self.sync()
        return out

    def run_physics(self, ctrl):
        key = ("physics", ctrl.ptr)
        with wp.ScopedDevice(self.device):
            if key not in self._graphs:
                self._k = wp.zeros(1, dtype=int)

                def ops():
                    wp.launch(K.replay_ctrl, self.d.ctrl.shape, [ctrl, self._k, self.d.ctrl])
                    wp.launch(K.advance_index, 1, [self._k])
                    for _ in range(self.tm.n_sub):
                        mjw.step(self.m, self.d)

                with wp.ScopedCapture(self.device) as cap:
                    ops()
                self._graphs[key] = cap.graph
            self._k.zero_()
            for _ in range(ctrl.shape[0]):
                wp.capture_launch(self._graphs[key])

    def sync(self):
        wp.synchronize_device(self.device)

    def params(self):
        return _host(self.p)

    def get_state(self):
        d = self.d
        return {"qpos": _host(d.qpos), "qvel": _host(d.qvel), "warmstart": _host(d.qacc_warmstart),
                "qacc": _host(d.qacc), "qacc_smooth": _host(d.qacc_smooth),
                "energy": _host(d.energy), "tick": _host(self.tick)}

    def set_state(self, qpos, qvel, warmstart=None, ctrl=None):
        d = self.d
        with wp.ScopedDevice(self.device):
            d.qpos.assign(np.asarray(qpos, dtype=np.float32))
            d.qvel.assign(np.asarray(qvel, dtype=np.float32))
            if ctrl is not None:
                d.ctrl.assign(np.asarray(ctrl, dtype=np.float32))
            d.qacc_warmstart.zero_()
            mjw.forward(self.m, d)
            if warmstart is not None:
                d.qacc_warmstart.assign(np.asarray(warmstart, dtype=np.float32))
            self._observe()

    def contacts(self):
        d = self.d
        k = min(int(d.nacon.numpy()[0]), d.contact.dist.shape[0])
        world, geom, dist = d.contact.worldid.numpy()[:k], d.contact.geom.numpy()[:k], d.contact.dist.numpy()[:k]
        return [(geom[world == w], dist[world == w]) for w in range(self.num_envs)]

    def buffer_use(self) -> dict:
        """Largest number of contacts and candidate pairs seen in one step, against capacity."""
        a, b = (int(v) for v in self.high.numpy())
        return {"contacts": a, "pairs": b, "capacity": int(self.d.naconmax), "nconmax": self.nconmax,
                "njmax": self.njmax}

    def inject_velocity(self, env: int, value: float):
        """Fault injection for tests: overwrite the first joint velocity of one environment."""
        v = _host(self.d.qvel)
        v[env, 0] = value
        self.d.qvel.assign(v)

    def _log(self):
        i, f = _host(self.log_i), _host(self.log_f)
        log = np.concatenate([i, f], axis=2).astype(np.float64)
        return log, self.count.numpy().astype(np.int64)
