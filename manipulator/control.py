"""Controllers. Each one is called as controller(t, q, qd, dt) and returns joint torques; all are batched."""

from __future__ import annotations

import numpy as np

from . import dynamics, spatial


class Sines:
    """A joint-space path made of sine waves: q = centre + sum of amplitude sin(frequency t + phase) over waves.
    amplitude, frequency and phase have shape (..., n, waves)."""

    def __init__(self, centre, amplitude, frequency, phase):
        self.centre, self.a, self.w, self.phase = (np.asarray(x, float) for x in (centre, amplitude, frequency, phase))

    def __call__(self, t):
        t = np.asarray(t, float)
        angle = t[..., None, None] * self.w + self.phase
        s, c = np.sin(angle), np.cos(angle)
        return (self.centre + (self.a * s).sum(-1), (self.a * self.w * c).sum(-1), -(self.a * self.w ** 2 * s).sum(-1))


def joint_gains(arm, frequency, posture=None):
    """Position and velocity gains (N m per rad, N m per rad/s) that would give each joint alone this natural
    frequency, critically damped, for the inertia it carries in a bent posture."""
    q = np.array([0.0, 0.6, 0.0, 1.2, 0.0, 0.6, 0.0]) if posture is None else posture
    inertia = np.diag(dynamics.mass_matrix(arm, q))
    return inertia * frequency ** 2, 2 * inertia * frequency


class PD:
    """Springs and dampers on each joint; gravity=True also carries the modelled arm's weight."""

    def __init__(self, model, path, frequency=15.0, gravity=False):
        self.model, self.path, self.gravity = model, path, gravity
        self.kp, self.kd = joint_gains(model, frequency)

    def __call__(self, t, q, qd, dt):
        qr, qdr, _ = self.path(t)
        torque = self.kp * (qr - q) + self.kd * (qdr - qd)
        return torque + dynamics.gravity_torque(self.model, q) if self.gravity else torque


class ComputedTorque:
    """Cancel the modelled dynamics, so that each joint's error behaves like a mass on a damped spring."""

    def __init__(self, model, path, frequency=15.0):
        self.model, self.path, self.kp, self.kd = model, path, frequency ** 2, 2 * frequency

    def __call__(self, t, q, qd, dt):
        qr, qdr, qddr = self.path(t)
        return dynamics.inverse(self.model, q, qd, qddr + self.kd * (qdr - qd) + self.kp * (qr - q))


_BASIS = spatial.pseudo_inertia(np.eye(10))                                    # pseudo-inertia is linear in the ten numbers
_DUAL = np.linalg.inv(np.einsum("kab,jba->kj", _BASIS, _BASIS))


class Adaptive:
    """Slotine and Li's adaptive controller (1987), learning the last link's ten inertial numbers while it works, so
    that an unknown payload does not have to be weighed first.

    The estimate moves along the natural gradient of the pseudo-inertia (Lee, Kwon and Park, 2018), stepped with a
    matrix exponential: it can never become a body that could not exist, such as one of negative mass.
    """

    def __init__(self, model, path, frequency=15.0, rate=5.0):
        self.model, self.path, self.slide, self.rate = model, path, frequency, rate
        self.kd = joint_gains(model, frequency)[1] / 2
        self.estimate = spatial.pseudo_inertia(model.links[-1])

    def __call__(self, t, q, qd, dt):
        qr, qdr, qddr = self.path(t)
        e, ed = qr - q, qdr - qd
        ref, ref_dot, s = qdr + self.slide * e, qddr + self.slide * ed, ed + self.slide * e
        Y = dynamics.regressor(self.model, q, qd, ref_dot, qd_ref=ref, motors=False)[..., -10:]
        known = dynamics.inverse(self.model, q, qd, ref_dot, qd_ref=ref) - Y @ self.model.links[-1]
        learned = spatial.from_pseudo_inertia(np.broadcast_to(self.estimate, q.shape[:-1] + (4, 4)))
        torque = known + (Y @ learned[..., None])[..., 0] + self.kd * s
        # Natural gradient: dP/dt = rate P L P, where trace(L P(pi)) = s' Y pi for every pi.
        slope = (np.swapaxes(Y, -1, -2) @ s[..., None])[..., 0]
        L = np.einsum("...k,kab->...ab", slope @ _DUAL, _BASIS)
        values, vectors = np.linalg.eigh(self.estimate)
        root = (vectors * np.sqrt(values)[..., None, :]) @ np.swapaxes(vectors, -1, -2)
        change, axes = np.linalg.eigh(dt * self.rate * root @ L @ root)
        self.estimate = root @ ((axes * np.exp(np.clip(change, -1, 1))[..., None, :]) @ np.swapaxes(axes, -1, -2)) @ root
        self.estimate = 0.5 * (self.estimate + np.swapaxes(self.estimate, -1, -2))
        return torque


def rotation_error(R, target):
    """World-frame rotation vector that turns R into target (exact for the axis, sine of the angle for the size)."""
    E = target @ np.swapaxes(R, -1, -2)
    return 0.5 * np.stack([E[..., 2, 1] - E[..., 1, 2], E[..., 0, 2] - E[..., 2, 0], E[..., 1, 0] - E[..., 0, 1]], -1)


def tool_inertia(arm, q):
    """(tool-space inertia (6, 6), Jacobian (6, n), joint inertia (n, n))"""
    J, M = dynamics.jacobian(arm, q), dynamics.mass_matrix(arm, q)
    return np.linalg.inv(J @ np.linalg.solve(M, np.swapaxes(J, -1, -2)) + 1e-9 * np.eye(6)), J, M


def critical_damping(inertia, stiffness, ratio=1.0):
    """The damping matrix that gives every coupled mode of (inertia, stiffness) this damping ratio."""
    L = np.linalg.cholesky(inertia)
    Li = np.linalg.inv(L)
    values, vectors = np.linalg.eigh(Li @ stiffness @ np.swapaxes(Li, -1, -2))
    root = (vectors * np.sqrt(np.maximum(values, 0))[..., None, :]) @ np.swapaxes(vectors, -1, -2)
    return 2 * ratio * L @ root @ np.swapaxes(L, -1, -2)


class ToolController:
    """Hold or move the tool, and keep the arm's posture with the one joint motion that does not move the tool.

    Impedance control (Hogan, 1985), stiffness=(linear N/m, angular N m/rad): the tool behaves like a damped spring
    attached to its target, so pushing against something gives a force that was chosen in advance.
    Position control, stiffness=None: the tool's error is driven to zero as fast as possible whatever is in the way.
    """

    def __init__(self, model, target, rotation, posture, stiffness=(1000.0, 100.0), frequency=20.0):
        self.model, self.target, self.rotation, self.posture, self.stiffness, self.w = model, target, rotation, posture, stiffness, frequency

    def __call__(self, t, q, qd, dt):
        x, xd, xdd = self.target(t)
        R, p = dynamics.tool_pose(self.model, q)
        inertia, J, M = tool_inertia(self.model, q)
        error = np.concatenate([x - p, rotation_error(R, self.rotation)], -1)
        velocity = np.concatenate([xd, np.zeros_like(xd)], -1) - (J @ qd[..., None])[..., 0]
        if self.stiffness is None:
            acceleration = np.concatenate([xdd, np.zeros_like(xdd)], -1) + 2 * self.w * velocity + self.w ** 2 * error
            wrench = (inertia @ acceleration[..., None])[..., 0]
        else:
            K = np.diag([self.stiffness[0]] * 3 + [self.stiffness[1]] * 3)
            wrench = error @ K + (critical_damping(inertia, K) @ velocity[..., None])[..., 0]
        to_joints = np.swapaxes(J, -1, -2)
        # Posture torques, with the part that would move the tool taken out (dynamically consistent null space).
        posture = (M @ (25.0 * (self.posture - q) - 10.0 * qd)[..., None])
        leak = to_joints @ (inertia @ (J @ np.linalg.solve(M, posture)))
        return (to_joints @ wrench[..., None] + posture - leak)[..., 0] + dynamics.bias(self.model, q, qd)
