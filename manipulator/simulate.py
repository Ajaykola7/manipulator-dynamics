"""Simulation: torques held for 1 ms, fourth-order Runge-Kutta, and an optional wall the tool can push against."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import dynamics


@dataclass(frozen=True)
class Wall:
    """A flat, frictionless, slightly springy wall. It pushes only outwards, never pulls."""
    position: np.ndarray                 # distance of the surface along the normal, one per run
    normal: tuple = (-1.0, 0.0, 0.0)     # pointing out of the wall
    stiffness: float = 5e4               # N/m
    damping: float = 200.0               # N per m/s

    def force(self, point, velocity):
        n = np.asarray(self.normal)
        depth = -(self.position + point @ n)
        push = np.where(depth > 0, np.maximum(self.stiffness * depth - self.damping * (velocity @ n), 0.0), 0.0)
        return push[..., None] * n


@dataclass
class Run:
    t: np.ndarray
    q: np.ndarray                        # (steps, ..., n)
    qd: np.ndarray
    torque: np.ndarray
    force: np.ndarray                    # (steps, ..., 3) from the wall on the tool


def run(arm, controller, q0, qd0, seconds, wall=None, dt=1e-3, noise=(0.0, 0.0), seed=0):
    """noise: standard deviations of the measured joint angles (rad) and speeds (rad/s) the controller sees."""
    q, qd = np.array(q0, float), np.array(qd0, float)
    rng = np.random.default_rng(seed)

    def push(q, qd):
        if wall is None:
            return None
        point = dynamics.tool_pose(arm, q)[1]
        velocity = (dynamics.jacobian(arm, q)[..., :3, :] @ qd[..., None])[..., 0]
        return wall.force(point, velocity)

    def rates(q, qd, torque):
        return qd, dynamics.forward(arm, q, qd, torque, push(q, qd))

    log = {k: [] for k in ("t", "q", "qd", "torque", "force")}
    for k in range(int(round(seconds / dt))):
        seen = (q + noise[0] * rng.normal(size=q.shape), qd + noise[1] * rng.normal(size=q.shape)) if any(noise) else (q, qd)
        torque = np.clip(controller(k * dt, *seen, dt), -arm.torque_limit, arm.torque_limit)
        force = push(q, qd)
        for key, value in (("t", k * dt), ("q", q), ("qd", qd), ("torque", torque), ("force", np.zeros(q.shape[:-1] + (3,)) if force is None else force)):
            log[key].append(value)
        a1, b1 = rates(q, qd, torque)
        a2, b2 = rates(q + dt / 2 * a1, qd + dt / 2 * b1, torque)
        a3, b3 = rates(q + dt / 2 * a2, qd + dt / 2 * b2, torque)
        a4, b4 = rates(q + dt * a3, qd + dt * b3, torque)
        q, qd = q + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4), qd + dt / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        if not np.all(np.isfinite(q)):
            raise FloatingPointError(f"the simulation blew up at {k * dt:.3f} s")
    return Run(*(np.array(log[k]) for k in ("t", "q", "qd", "torque", "force")))
