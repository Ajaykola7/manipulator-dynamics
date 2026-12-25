"""Spatial (6-D) vectors as in Featherstone's "Rigid Body Dynamics Algorithms": angular part first, linear part second.

Everything is batched: the last axis (or last two) holds the vector (or matrix), any axes before that are free.
"""

from __future__ import annotations

import numpy as np


def skew(v):
    v = np.asarray(v)
    out = np.zeros(v.shape[:-1] + (3, 3), v.dtype)
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    out[..., 1, 0], out[..., 2, 0], out[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return out


def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(angle):
    """Batched rotation about z."""
    angle = np.asarray(angle)
    c, s = np.cos(angle), np.sin(angle)
    out = np.zeros(angle.shape + (3, 3), angle.dtype)
    out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1], out[..., 2, 2] = c, -s, s, c, 1
    return out


def motion_transform(R, p):
    """6 x 6 matrix that turns a parent-frame motion vector into the child frame, for a child whose axes are the
    columns of R and whose origin is p, both in parent coordinates."""
    E = np.swapaxes(R, -1, -2)
    out = np.zeros(np.broadcast_shapes(R.shape[:-2], np.shape(p)[:-1]) + (6, 6), E.dtype)
    out[..., :3, :3] = out[..., 3:, 3:] = E
    out[..., 3:, :3] = -E @ skew(p)
    return out


def cross_motion(v, m):
    """v x m for two motion vectors."""
    w, u = v[..., :3], v[..., 3:]
    return np.concatenate([np.cross(w, m[..., :3]), np.cross(w, m[..., 3:]) + np.cross(u, m[..., :3])], -1)


def cross_force(v, f):
    """v x* f for a motion vector and a force vector."""
    w, u = v[..., :3], v[..., 3:]
    return np.concatenate([np.cross(w, f[..., :3]) + np.cross(u, f[..., 3:]), np.cross(w, f[..., 3:])], -1)


def cross_motion_matrix(v):
    out = np.zeros(v.shape[:-1] + (6, 6), v.dtype)
    out[..., :3, :3] = out[..., 3:, 3:] = skew(v[..., :3])
    out[..., 3:, :3] = skew(v[..., 3:])
    return out


def cross_force_matrix(v):
    return -np.swapaxes(cross_motion_matrix(v), -1, -2)


# The ten numbers of a rigid body: mass, mass times centre of mass (3), and the inertia about the link's own origin
# (xx, xy, xz, yy, yz, zz). In these the equations of motion are linear, which is what makes identification possible.

def parameters(mass, com, inertia_about_com):
    com = np.asarray(com, float)
    about_origin = np.asarray(inertia_about_com, float) + mass * (com @ com * np.eye(3) - np.outer(com, com))
    i = about_origin
    return np.array([mass, *(mass * com), i[0, 0], i[0, 1], i[0, 2], i[1, 1], i[1, 2], i[2, 2]])


def inertia_matrix(pi):
    """(..., 10) parameters to the (..., 6, 6) spatial inertia."""
    pi = np.asarray(pi)
    out = np.zeros(pi.shape[:-1] + (6, 6), pi.dtype)
    m, h, (xx, xy, xz, yy, yz, zz) = pi[..., 0], pi[..., 1:4], np.moveaxis(pi[..., 4:], -1, 0)
    for (r, c), value in {(0, 0): xx, (0, 1): xy, (0, 2): xz, (1, 1): yy, (1, 2): yz, (2, 2): zz}.items():
        out[..., r, c] = out[..., c, r] = value
    out[..., :3, 3:] = skew(h)
    out[..., 3:, :3] = -skew(h)
    out[..., 3, 3] = out[..., 4, 4] = out[..., 5, 5] = m
    return out


def inertia_times(a):
    """The (..., 6, 10) matrix B(a) with I(pi) a = B(a) pi."""
    w, u = a[..., :3], a[..., 3:]
    out = np.zeros(a.shape[:-1] + (6, 10), a.dtype)
    out[..., 3:, 0] = u
    out[..., :3, 1:4] = -skew(u)
    out[..., 3:, 1:4] = skew(w)
    x, y, z = w[..., 0], w[..., 1], w[..., 2]
    out[..., 0, 4], out[..., 0, 5], out[..., 0, 6] = x, y, z
    out[..., 1, 5], out[..., 1, 7], out[..., 1, 8] = x, y, z
    out[..., 2, 6], out[..., 2, 8], out[..., 2, 9] = x, y, z
    return out


def pseudo_inertia(pi):
    """The (..., 4, 4) matrix that is positive definite exactly when a real body could have these ten numbers
    (Wensing, Kim and Slotine, 2018): positive mass, and an inertia some spread of positive density can produce."""
    pi = np.asarray(pi)
    I = inertia_matrix(pi)[..., :3, :3]
    out = np.zeros(pi.shape[:-1] + (4, 4), pi.dtype)
    trace = np.trace(I, axis1=-2, axis2=-1)[..., None, None]
    out[..., :3, :3] = 0.5 * trace * np.eye(3) - I
    out[..., :3, 3] = out[..., 3, :3] = pi[..., 1:4]
    out[..., 3, 3] = pi[..., 0]
    return out


def from_pseudo_inertia(J):
    S = J[..., :3, :3]
    I = np.trace(S, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) - S
    return np.concatenate([J[..., 3:4, 3], J[..., :3, 3], I[..., 0, :], I[..., 1, 1:], I[..., 2, 2:]], -1)
