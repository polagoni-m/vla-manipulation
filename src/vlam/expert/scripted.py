"""Privileged scripted expert: a closed-loop phase machine over TCP waypoints.

Every control step the expert re-reads the (privileged) object poses and
recomputes its current waypoint, so it corrects for perturbations injected
into the executed actions (DART-style noise during data collection).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from vlam.envs.scene import CUBE_HALF
from vlam.envs.tabletop import HOME_TCP
from vlam.envs.tasks import Task

CARRY_Z = 0.16
PUSH_Z = 0.045  # TCP height while pushing (tuned on seeds 1000-1029, see README)
PUSH_BEHIND = 0.034  # pusher offset behind the cube centre
PUSH_LAT_TOL = 0.005  # lateral alignment tolerance before advancing
BIN_SLOT_OFFSET = 0.040  # corner drop offset when the bin already holds a cube


@dataclass
class Phase:
    name: str
    target: Callable[[], np.ndarray]
    grip: float
    kind: str = "reach"  # "reach" (until within tol) or "wait" (fixed ticks)
    tol: float = 0.012
    ticks: int = 0  # for wait phases
    timeout: int = 40
    speed: float = 0.022


class ScriptedExpert:
    def __init__(self, env, task: Task):
        self.env = env
        self.task = task
        self.phases = self._build(task)
        self.idx = 0
        self.count = 0
        self._hold = None
        self._prev_cmd = None
        self._slot = None
        self.done = False

    # ---------------------------------------------------------------- helpers
    def _xyz(self, xy, z):
        return np.array([xy[0], xy[1], z])

    def _hold_here(self):
        if self._hold is None:
            self._hold = self._prev_cmd[:3].copy() if self._prev_cmd is not None else self.env.tcp_pos()
        return self._hold

    def notify_executed(self, action: np.ndarray) -> None:
        """Tell the expert which action was actually executed (e.g. after noise injection)."""
        self._prev_cmd = np.asarray(action, dtype=float).copy()

    def _bin_slot(self, obj: str) -> np.ndarray:
        """Where to drop `obj` in the bin: the centre if the bin is empty, otherwise the
        inner corner farthest from the cubes already in it (a cube dropped onto another
        one ends up above the rim and does not count as "in the bin")."""
        if self._slot is None:
            from vlam.envs.tasks import _in_bin

            e = self.env
            centre = e.bin_pos()[:2].copy()
            occupied = [e.cube_pos(c)[:2] for c in e.colors_present() if c != obj and _in_bin(e, c)]
            if not occupied:
                self._slot = centre
            else:
                corners = [centre + BIN_SLOT_OFFSET * np.array(d) for d in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
                self._slot = max(corners, key=lambda q: min(np.linalg.norm(q - o) for o in occupied))
        return self._slot

    def _home_phases(self):
        return [
            Phase("retreat", lambda: HOME_TCP.copy(), 0.0, tol=0.015, timeout=40, speed=0.03),
            Phase("idle", lambda: HOME_TCP.copy(), 0.0, kind="wait", ticks=6),
        ]

    def _build(self, task: Task) -> list[Phase]:
        e = self.env
        if task.skill in ("pick_place", "stack"):
            obj = task.args["object"]
            cube = lambda: e.cube_pos(obj)  # noqa: E731
            phases = [
                Phase("above", lambda: self._xyz(cube()[:2], 0.13), 0.0, tol=0.012, timeout=40, speed=0.03),
                Phase("descend", lambda: self._xyz(cube()[:2], max(cube()[2], 0.018)), 0.0, tol=0.008, timeout=20, speed=0.02),
                Phase("close", self._hold_here, 1.0, kind="wait", ticks=5),
                Phase("lift", lambda: self._xyz(self._hold_here()[:2], CARRY_Z), 1.0, tol=0.015, timeout=20, speed=0.025),
            ]
            if task.skill == "pick_place":
                goal = lambda: self._xyz(self._bin_slot(obj), CARRY_Z)  # noqa: E731
                phases += [
                    Phase("transport", goal, 1.0, tol=0.015, timeout=40, speed=0.03),
                    Phase("lower", lambda: self._xyz(self._bin_slot(obj), 0.10), 1.0, tol=0.015, timeout=15),
                    Phase("release", self._hold_here, 0.0, kind="wait", ticks=4),
                ]
            else:
                base = task.args["base"]
                bpos = lambda: e.cube_pos(base)  # noqa: E731
                phases += [
                    Phase("transport", lambda: self._xyz(bpos()[:2], CARRY_Z), 1.0, tol=0.012, timeout=40, speed=0.03),
                    Phase("lower", lambda: self._xyz(bpos()[:2], bpos()[2] + 2 * CUBE_HALF + 0.004), 1.0, tol=0.006, timeout=25, speed=0.012),
                    Phase("release", self._hold_here, 0.0, kind="wait", ticks=4),
                    Phase("clear", lambda: self._xyz(self._hold_here()[:2], 0.13), 0.0, tol=0.015, timeout=15),
                ]
            return phases + self._home_phases()

        if task.skill == "push":
            obj = task.args["object"]
            cube = lambda: e.cube_pos(obj)  # noqa: E731

            def direction():
                v = e.pad_pos()[:2] - cube()[:2]
                n = np.linalg.norm(v)
                return v / n if n > 1e-6 else np.array([1.0, 0.0])

            def pre(z):
                return lambda: self._xyz(cube()[:2] - direction() * 0.075, z)

            def push_target():
                # Pusher (closed fingers) stays on the far side of the cube from the
                # pad, on the cube-pad line. It advances only while laterally aligned;
                # otherwise it backs off slightly and re-aligns without dragging the cube.
                c = cube()[:2]
                d = direction()
                behind = c - d * PUSH_BEHIND
                tcp = e.tcp_pos()[:2]
                lat = (tcp - behind) - np.dot(tcp - behind, d) * d
                remaining = np.linalg.norm(e.pad_pos()[:2] - c)
                if np.linalg.norm(lat) < PUSH_LAT_TOL:
                    tgt = behind + d * min(0.012, remaining) - 0.5 * lat
                else:
                    tgt = behind - d * 0.012 - 0.5 * lat
                return self._xyz(tgt, PUSH_Z)

            return [
                Phase("above_pre", pre(0.10), 1.0, tol=0.012, timeout=40, speed=0.03),
                Phase("down", pre(PUSH_Z), 1.0, tol=0.008, timeout=20, speed=0.02),
                Phase("push", push_target, 1.0, kind="push", timeout=70, speed=0.008),
                Phase("up", lambda: self._xyz(self._hold_here()[:2], 0.12), 0.0, tol=0.015, timeout=15),
            ] + self._home_phases()

        if task.skill == "open_drawer":
            h = lambda: e.handle_pos()  # noqa: E731
            return [
                Phase("above_handle", lambda: self._xyz(h()[:2], h()[2] + 0.08), 0.0, tol=0.012, timeout=40, speed=0.03),
                Phase("descend", lambda: self._xyz(h()[:2], h()[2] - 0.005), 0.0, tol=0.008, timeout=20, speed=0.02),
                Phase("close", self._hold_here, 1.0, kind="wait", ticks=5),
                Phase("pull", lambda: self._xyz([h()[0] - 0.13 + e.drawer_opening(), h()[1]], h()[2] - 0.005), 1.0,
                      kind="pull", timeout=40, speed=0.015),
                Phase("release", self._hold_here, 0.0, kind="wait", ticks=4),
                Phase("up", lambda: self._xyz(self._hold_here()[:2], 0.15), 0.0, tol=0.015, timeout=15),
            ] + self._home_phases()
        raise ValueError(task.skill)

    # -------------------------------------------------------------------- act
    def _advance(self):
        self.idx += 1
        self.count = 0
        self._hold = None
        if self.idx >= len(self.phases):
            self.done = True

    def phase_name(self) -> str:
        return self.phases[min(self.idx, len(self.phases) - 1)].name

    def act(self) -> np.ndarray:
        e = self.env
        # Check termination of the current phase before computing the action.
        while not self.done:
            p = self.phases[self.idx]
            tcp = e.tcp_pos()
            finished = False
            if p.kind == "wait":
                finished = self.count >= p.ticks
            elif p.kind == "reach":
                finished = np.linalg.norm(p.target() - tcp) < p.tol
            elif p.kind == "push":
                finished = np.linalg.norm(e.cube_pos(self.task.args["object"])[:2] - e.pad_pos()[:2]) < 0.015
            elif p.kind == "pull":
                finished = e.drawer_opening() > 0.125
            if finished or self.count >= max(p.timeout, p.ticks):
                self._advance()
                continue
            break
        if self.done:
            return np.array([*HOME_TCP, 0.0])
        p = self.phases[self.idx]
        self.count += 1
        tcp = e.tcp_pos()
        # Integrate from the last commanded target (the joint servos lag ~0.1 s
        # behind it); fall back to the measured TCP if they have drifted apart.
        base = tcp
        if self._prev_cmd is not None and np.linalg.norm(self._prev_cmd[:3] - tcp) < 0.04:
            base = self._prev_cmd[:3]
        tgt = p.target()
        delta = tgt - base
        n = np.linalg.norm(delta)
        if n > p.speed:
            delta *= p.speed / n
        action = np.array([*(base + delta), p.grip])
        self._prev_cmd = action.copy()
        return action
