"""Find an arm's inertial and friction parameters from recorded motions and torques.

Torque is linear in the parameters, so least squares finds them, but it does not know what a body is: from short or
noisy data it returns links with negative mass or impossible inertia, and then a mass matrix that is not positive
definite, which breaks controllers built on it. fit_consistent() searches only among physically possible bodies, by
writing each link's pseudo-inertia as U U' with a positive diagonal (Rucker and Wensing, 2022).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from . import dynamics, robot, spatial

CENTRE = np.array([0.0, 0.5, 0.0, 1.2, 0.0, 0.5, 0.0])


class Fourier:
    """A periodic path, the usual choice for identification: five harmonics of a base frequency on every joint."""

    def __init__(self, rng, period=10.0, harmonics=5, reach=1.2, speed=2.5):
        n, self.w = 7, 2 * np.pi / period * np.arange(1, harmonics + 1)
        self.a, self.b = rng.normal(size=(2, n, harmonics)) / np.sqrt(np.arange(1, harmonics + 1))
        q, qd, _ = self(np.linspace(0, period, 200))
        shrink = np.maximum(np.abs(q - CENTRE).max(0) / reach, np.abs(qd).max(0) / speed)
        self.a, self.b = self.a / shrink[:, None], self.b / shrink[:, None]

    def __call__(self, t):
        angle = np.asarray(t, float)[..., None, None] * self.w
        s, c = np.sin(angle), np.cos(angle)
        return (CENTRE + (self.a * s + self.b * c).sum(-1), (self.w * (self.a * c - self.b * s)).sum(-1),
                -(self.w ** 2 * (self.a * s + self.b * c)).sum(-1))


def condition(arm, path, seconds):
    """How evenly a path excites the parameters: ratio of largest to smallest singular value over the combinations
    that can be identified at all, columns scaled to equal size. Lower is better."""
    Y = dynamics.regressor(arm, *path(np.linspace(0, seconds, 100))).reshape(-1, 13 * arm.n)
    size = np.linalg.norm(Y, axis=0)
    values = np.linalg.svd(Y[:, size > 1e-9] / size[size > 1e-9], compute_uv=False)
    return values[0] / values[identifiable(arm) - 1]


_COUNT = {}


def identifiable(arm):
    """How many independent combinations of the 13 n parameters the torques depend on."""
    key = arm.n
    if key not in _COUNT:
        q, qd, qdd = np.random.default_rng(0).normal(0, 1.5, (3, 300, arm.n))
        values = np.linalg.svd(dynamics.regressor(arm, q, qd, qdd).reshape(-1, 13 * arm.n), compute_uv=False)
        _COUNT[key] = int(np.sum(values > 1e-9 * values[0]))
    return _COUNT[key]


def exciting_path(arm, rng, seconds, tries=60):
    """The best conditioned of many random paths. Only the arm's geometry matters here, not its parameters."""
    paths = [Fourier(rng) for _ in range(tries)]
    return min(paths, key=lambda path: condition(arm, path, seconds))


def record(arm, path, seconds, rng, torque_noise=0.01, encoder_noise=5e-5):
    """What an experiment would log at 100 Hz: joint motion from noisy encoders read at 1 kHz and differentiated with
    a Savitzky-Golay filter, and torques with noise of 1% of each motor's limit. Returns (q, qd, qdd, torque)."""
    t = np.arange(-0.05, seconds + 0.05, 1e-3)
    q = path(t)[0] + rng.normal(0, encoder_noise, (len(t), arm.n))
    smooth = [savgol_filter(q, 61, 4, deriv=k, delta=1e-3, axis=0)[50:-50:10] for k in range(3)]
    clean = dynamics.inverse(arm, *path(t[50:-50:10]))
    return (*smooth, clean + torque_noise * arm.torque_limit * rng.normal(size=clean.shape))


def rough_guess(arm, rng):
    """What a drawing and a set of scales might give: masses and motor numbers off by up to 40%, centres of mass by up
    to 3 cm, and plain cylinders for the inertias."""
    links = []
    for pi in arm.links:
        mass = pi[0] * rng.uniform(0.6, 1.4)
        links.append(spatial.parameters(mass, pi[1:4] / pi[0] + rng.uniform(-0.03, 0.03, 3), robot.cylinder(mass, 0.2, 0.06, int(rng.integers(3)))))
    return np.array(links), arm.motor_parameters() * rng.uniform(0.6, 1.4, (arm.n, 3))


def _stack(arm, data):
    """Regressor and torques as one weighted least-squares problem (every row's noise has unit size), compressed by QR."""
    q, qd, qdd, torque = data
    weight = 1 / (0.01 * arm.torque_limit)
    Y = (dynamics.regressor(arm, q, qd, qdd) * weight[:, None]).reshape(-1, 13 * arm.n)
    Q, R = np.linalg.qr(np.vstack([Y, np.zeros((13 * arm.n, 13 * arm.n))]))
    return R, Q[:len(Y)].T @ (torque * weight).ravel()


def _split(arm, x):
    return x[:10 * arm.n].reshape(arm.n, 10), x[10 * arm.n:].reshape(arm.n, 3)


def fit_least_squares(arm, data):
    """Ordinary least squares. Combinations the data cannot tell apart are left at zero (minimum norm)."""
    R, b = _stack(arm, data)
    return _split(arm, np.linalg.lstsq(R, b, rcond=1e-9)[0])


def fit_ridge(arm, data, guess):
    """Least squares pulled towards the rough guess, but with nothing to keep the links possible."""
    R, b = _stack(arm, data)
    x0 = np.concatenate([guess[0].ravel(), guess[1].ravel()])
    typical = np.concatenate([np.tile(0.4 * np.abs(guess[0]).max(0), arm.n), (0.4 * guess[1]).ravel()])
    A = np.vstack([R, np.diag(1 / typical)])
    return _split(arm, np.linalg.lstsq(A, np.concatenate([b, x0 / typical]), rcond=None)[0])


def to_possible(theta):
    """(..., 10) free numbers to a physically possible link's parameters."""
    theta = np.asarray(theta)
    U = np.zeros(theta.shape[:-1] + (4, 4), theta.dtype)
    for k in range(3):
        U[..., k, k] = np.exp(theta[..., 1 + k])
    U[..., 0, 1], U[..., 0, 2], U[..., 1, 2] = theta[..., 4], theta[..., 5], theta[..., 6]
    U[..., :3, 3], U[..., 3, 3] = theta[..., 7:], 1.0
    return spatial.from_pseudo_inertia(np.exp(2 * theta[..., 0, None, None]) * U @ np.swapaxes(U, -1, -2))


def from_possible(pi):
    """The inverse of to_possible."""
    P = spatial.pseudo_inertia(pi)
    flip = np.eye(4)[::-1]
    U = flip @ np.linalg.cholesky(flip @ P @ flip) @ flip
    scale = U[3, 3]
    U = U / scale
    return np.array([np.log(scale), *np.log(np.diag(U)[:3]), U[0, 1], U[0, 2], U[1, 2], *U[:3, 3]])


def fit_consistent(arm, data, guess, spread=0.4):
    """The most likely physically possible arm given the data, with the rough guess as a prior: each free number is
    expected within about `spread` of the guess (0.4 in a logarithm is roughly 40%)."""
    R, b = _stack(arm, data)
    n = arm.n
    theta0 = np.concatenate([np.array([from_possible(pi) for pi in guess[0]]).ravel(), np.log(guess[1]).ravel()])
    # Shears and offsets of a link are lengths, not logarithms; they get a spread in metres.
    size = np.tile([spread] * 4 + [0.05] * 6, n)
    size = np.concatenate([size, np.full(3 * n, spread)])

    def unpack(theta):
        return np.concatenate([to_possible(theta[:10 * n].reshape(n, 10)).ravel(), np.exp(theta[10 * n:])])

    def residual(theta):
        return np.concatenate([R @ unpack(theta) - b, (theta - theta0) / size])

    def slope(theta):
        links = theta[:10 * n].reshape(n, 1, 10) + 1e-30j * np.eye(10)            # complex-step derivatives
        D = np.zeros((13 * n, 13 * n))
        for i, block in enumerate(np.imag(to_possible(links)) / 1e-30):
            D[10 * i:10 * i + 10, 10 * i:10 * i + 10] = block.T
        D[10 * n:, 10 * n:] = np.diag(np.exp(theta[10 * n:]))
        return np.vstack([R @ D, np.diag(1 / size)])

    return _split(arm, unpack(least_squares(residual, theta0, slope, method="lm", x_scale=size).x))
