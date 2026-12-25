"""The arm's equations of motion, computed link by link in time proportional to the number of joints.

    M(q) qdd + C(q, qd) qd + g(q) + armature qdd + friction(qd) = torque + J(q)' force

inverse():   motion to torques, recursive Newton-Euler
mass_matrix(): M(q), composite rigid bodies
forward():   torques to accelerations, articulated bodies, without ever forming M
regressor(): the same torques as a matrix times the inertial parameters

All take batches: q of shape (..., n).
"""

from __future__ import annotations

import numpy as np

from . import spatial
from .robot import GRAVITY

S = np.array([0.0, 0, 1, 0, 0, 0])                    # every joint turns about its own z axis


def transforms(arm, q):
    """One (..., 6, 6) motion transform per joint, parent frame to link frame."""
    q = np.asarray(q)
    return [spatial.motion_transform(arm.rotations[i] @ spatial.rot_z(q[..., i]), arm.offsets[i]) for i in range(arm.n)]


def apply(X, v):
    return (X @ v[..., None])[..., 0]


def _motion(arm, q, qd, qdd, qd_ref, gravity):
    """Velocity, reference velocity and acceleration of every link in its own frame, and the transforms.

    With qd_ref = qd these are the usual ones. A different qd_ref gives C(q, qd) qd_ref with the one factorisation of
    C for which dM/dt - 2 C is skew-symmetric, which adaptive control relies on.
    """
    X = transforms(arm, q)
    shape = np.shape(q)[:-1]
    v = v_ref = np.zeros(shape + (6,), np.result_type(q, qd, float))
    a = np.zeros(shape + (6,), v.dtype)
    a[..., 5] = gravity                                 # accelerating the base upwards feels like gravity
    out = []
    for i in range(arm.n):
        v = apply(X[i], v) + S * qd[..., i, None]
        v_ref = apply(X[i], v_ref) + S * qd_ref[..., i, None]
        a = apply(X[i], a) + S * qdd[..., i, None] + spatial.cross_motion(v, S * qd_ref[..., i, None])
        out.append((v, v_ref, a))
    return X, out


def inverse(arm, q, qd, qdd, qd_ref=None, gravity=GRAVITY, motors=True):
    """Torques for a motion. motors=False leaves out rotor inertia and friction."""
    q, qd, qdd = (np.asarray(x) for x in (q, qd, qdd))
    ref = qd if qd_ref is None else np.asarray(qd_ref)
    X, motion = _motion(arm, q, qd, qdd, ref, gravity)
    I = spatial.inertia_matrix(arm.links)
    forces = []
    for i, (v, w, a) in enumerate(motion):
        Iv, Iw = apply(I[i], v), apply(I[i], w)
        forces.append(apply(I[i], a) + 0.5 * (spatial.cross_force(v, Iw) + spatial.cross_force(w, Iv) - apply(I[i], spatial.cross_motion(v, w))))
    torque = np.zeros(np.broadcast_shapes(q.shape, qdd.shape), forces[0].dtype)
    for i in range(arm.n - 1, -1, -1):
        torque[..., i] = forces[i][..., 2]
        if i > 0:
            forces[i - 1] = forces[i - 1] + apply(np.swapaxes(X[i], -1, -2), forces[i])
    return torque + arm.armature * qdd + arm.friction(ref) if motors else torque


def mass_matrix(arm, q, motors=True):
    q = np.asarray(q)
    X = transforms(arm, q)
    composite = [np.broadcast_to(I, q.shape[:-1] + (6, 6)) for I in spatial.inertia_matrix(arm.links)]
    M = np.zeros(q.shape + (arm.n,), composite[0].dtype)
    for i in range(arm.n - 1, -1, -1):
        if i > 0:
            composite[i - 1] = composite[i - 1] + np.swapaxes(X[i], -1, -2) @ composite[i] @ X[i]
        force = composite[i][..., :, 2]
        M[..., i, i] = force[..., 2] + (arm.armature[i] if motors else 0.0)
        for j in range(i, 0, -1):
            force = apply(np.swapaxes(X[j], -1, -2), force)
            M[..., i, j - 1] = M[..., j - 1, i] = force[..., 2]
    return M


def gravity_torque(arm, q):
    return inverse(arm, q, np.zeros_like(q), np.zeros_like(q), motors=False)


def bias(arm, q, qd):
    """Everything in the torque except the part due to acceleration: C qd + g + friction."""
    return inverse(arm, q, qd, np.zeros_like(q))


def forward(arm, q, qd, torque, tool_force=None, gravity=GRAVITY):
    """Accelerations for joint torques and a force (..., 3) pushing on the tool point, in world coordinates."""
    q, qd, torque = (np.asarray(x, float) for x in (q, qd, torque))
    X = transforms(arm, q)
    I = spatial.inertia_matrix(arm.links)
    v = np.zeros(q.shape[:-1] + (6,))
    c, articulated, p = [], [], []
    for i in range(arm.n):
        joint = S * qd[..., i, None]
        v = apply(X[i], v) + joint
        c.append(spatial.cross_motion(v, joint))
        articulated.append(np.broadcast_to(I[i], q.shape[:-1] + (6, 6)))
        p.append(spatial.cross_force(v, apply(I[i], v)))
    if tool_force is not None:
        R, _ = tool_pose(arm, q)
        force = (np.swapaxes(R, -1, -2) @ np.asarray(tool_force, float)[..., None])[..., 0]
        p[-1] = p[-1] - np.concatenate([np.cross(arm.tool, force), force], -1)
    drive = torque - arm.friction(qd)
    U, D, u = [None] * arm.n, [None] * arm.n, [None] * arm.n
    for i in range(arm.n - 1, -1, -1):
        U[i] = articulated[i][..., :, 2]
        D[i] = U[i][..., 2] + arm.armature[i]
        u[i] = drive[..., i] - p[i][..., 2]
        if i > 0:
            Ia = articulated[i] - U[i][..., :, None] * U[i][..., None, :] / D[i][..., None, None]
            pa = p[i] + apply(Ia, c[i]) + U[i] * (u[i] / D[i])[..., None]
            Xt = np.swapaxes(X[i], -1, -2)
            articulated[i - 1] = articulated[i - 1] + Xt @ Ia @ X[i]
            p[i - 1] = p[i - 1] + apply(Xt, pa)
    a = np.zeros(q.shape[:-1] + (6,))
    a[..., 5] = gravity
    qdd = np.empty_like(q)
    for i in range(arm.n):
        a = apply(X[i], a) + c[i]
        qdd[..., i] = (u[i] - np.sum(U[i] * a, -1)) / D[i]
        a = a + S * qdd[..., i, None]
    return qdd


def regressor(arm, q, qd, qdd, qd_ref=None, gravity=GRAVITY, motors=True):
    """The matrix Y (..., n, 10 n + 3 n) with torque = Y [link parameters, motor parameters].

    Links come first, ten numbers each; then armature, viscous and Coulomb friction for each joint.
    """
    q, qd, qdd = (np.asarray(x) for x in (q, qd, qdd))
    ref = qd if qd_ref is None else np.asarray(qd_ref)
    n = arm.n
    X, motion = _motion(arm, q, qd, qdd, ref, gravity)
    Y = np.zeros(q.shape[:-1] + (n, 13 * n if motors else 10 * n), motion[0][0].dtype)
    for i, (v, w, a) in enumerate(motion):
        # I a + (v x* I w + w x* I v - I (v x w)) / 2, with I written as (matrix) (parameters)
        block = spatial.inertia_times(a) + 0.5 * (spatial.cross_force_matrix(v) @ spatial.inertia_times(w)
                                                  + spatial.cross_force_matrix(w) @ spatial.inertia_times(v)
                                                  - spatial.inertia_times(spatial.cross_motion(v, w)))
        for j in range(i, -1, -1):
            Y[..., j, 10 * i:10 * i + 10] = block[..., 2, :]
            block = np.swapaxes(X[j], -1, -2) @ block
    if motors:
        for i in range(n):
            Y[..., i, 10 * n + 3 * i] = qdd[..., i]
            Y[..., i, 10 * n + 3 * i + 1] = ref[..., i]
            Y[..., i, 10 * n + 3 * i + 2] = np.tanh(ref[..., i] / 0.05)
    return Y


def tool_pose(arm, q):
    """(rotation (..., 3, 3), position (..., 3)) of the tool in the world."""
    q = np.asarray(q)
    R, p = np.broadcast_to(np.eye(3), q.shape[:-1] + (3, 3)), np.zeros(q.shape[:-1] + (3,), q.dtype)
    for i in range(arm.n):
        p = p + R @ arm.offsets[i]
        R = R @ arm.rotations[i] @ spatial.rot_z(q[..., i])
    return R, p + R @ arm.tool


def jacobian(arm, q):
    """(..., 6, n): tool velocity (linear first, then angular, world axes) per joint speed."""
    q = np.asarray(q)
    R, p = np.broadcast_to(np.eye(3), q.shape[:-1] + (3, 3)), np.zeros(q.shape[:-1] + (3,), q.dtype)
    axes, origins = [], []
    for i in range(arm.n):
        p = p + R @ arm.offsets[i]
        R = R @ arm.rotations[i] @ spatial.rot_z(q[..., i])
        axes.append(R[..., :, 2])
        origins.append(p)
    tool = p + R @ arm.tool
    return np.stack([np.concatenate([np.cross(z, tool - o), z], -1) for z, o in zip(axes, origins)], -1)


def energy(arm, q, qd):
    """Kinetic plus potential energy of the links and rotors."""
    X = transforms(arm, q)
    v = np.zeros(np.shape(q)[:-1] + (6,))
    R, p = np.broadcast_to(np.eye(3), np.shape(q)[:-1] + (3, 3)), np.zeros(np.shape(q)[:-1] + (3,))
    I = spatial.inertia_matrix(arm.links)
    total = 0.5 * np.sum(arm.armature * qd ** 2, -1)
    for i in range(arm.n):
        v = apply(X[i], v) + S * qd[..., i, None]
        p = p + R @ arm.offsets[i]
        R = R @ arm.rotations[i] @ spatial.rot_z(q[..., i])
        total = total + 0.5 * np.sum(v * apply(I[i], v), -1) + GRAVITY * (arm.links[i, 0] * p[..., 2] + (R @ arm.links[i, 1:4])[..., 2])
    return total
