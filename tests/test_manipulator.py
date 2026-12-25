import unittest

import numpy as np

from manipulator import control, dynamics, identify, robot, simulate, spatial

ARM = robot.seven_joint_arm()
RNG = np.random.default_rng(0)
Q, QD, QDD = RNG.normal(0, 1, (3, 6, 7))
ALL = np.concatenate([ARM.links.ravel(), ARM.motor_parameters().ravel()])
UNIT = np.eye(7)


def slope(f, x, h=1e-6):
    """Central differences of f along each joint; the joint is the last axis of the result."""
    return np.stack([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in UNIT], -1)


class Bodies(unittest.TestCase):
    def test_parameters_are_linear(self):
        a = RNG.normal(size=(5, 6))
        for pi in ARM.links:
            np.testing.assert_allclose(spatial.inertia_times(a) @ pi, a @ spatial.inertia_matrix(pi), atol=1e-12)

    def test_moving_a_body_with_a_transform(self):
        """The kinetic energy of a body is the same seen from any frame."""
        R, p = spatial.rot_x(0.7) @ spatial.rot_z(np.array(-1.1)), np.array([0.3, -0.2, 0.5])
        X, I, v = spatial.motion_transform(R, p), spatial.inertia_matrix(ARM.links[0]), RNG.normal(size=6)
        self.assertAlmostEqual((X @ v) @ I @ (X @ v), v @ (X.T @ I @ X) @ v)
        spin = np.array([0, 0, 2.0, 0, 0, 0])                                      # turning about z: the child's origin moves sideways
        np.testing.assert_allclose((X @ spin)[3:], R.T @ np.cross([0, 0, 2.0], p), atol=1e-12)

    def test_possible_and_impossible_bodies(self):
        self.assertGreater(np.linalg.eigvalsh(spatial.pseudo_inertia(ARM.links)).min(), 0)
        disc = spatial.parameters(1.0, [0, 0, 0], np.diag([1.0, 1.0, 2.5]))         # no body has one inertia above the sum of the others
        self.assertLess(np.linalg.eigvalsh(spatial.pseudo_inertia(disc)).min(), 0)
        np.testing.assert_allclose(spatial.from_pseudo_inertia(spatial.pseudo_inertia(ARM.links)), ARM.links, atol=1e-12)


class Dynamics(unittest.TestCase):
    def test_mass_matrix(self):
        M = dynamics.mass_matrix(ARM, Q)
        columns = np.stack([dynamics.inverse(ARM, Q, 0 * Q, np.broadcast_to(e, Q.shape), gravity=0.0) for e in UNIT], -1)
        np.testing.assert_allclose(M, columns, atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(M).min(), 0)

    def test_forward_undoes_inverse(self):
        np.testing.assert_allclose(dynamics.forward(ARM, Q, QD, dynamics.inverse(ARM, Q, QD, QDD)), QDD, atol=1e-9)

    def test_regressor(self):
        np.testing.assert_allclose(dynamics.regressor(ARM, Q, QD, QDD) @ ALL, dynamics.inverse(ARM, Q, QD, QDD), atol=1e-10)
        other = RNG.normal(size=Q.shape)
        np.testing.assert_allclose(dynamics.regressor(ARM, Q, QD, QDD, qd_ref=other) @ ALL, dynamics.inverse(ARM, Q, QD, QDD, qd_ref=other), atol=1e-10)

    def test_gravity_is_the_slope_of_potential_energy(self):
        np.testing.assert_allclose(dynamics.gravity_torque(ARM, Q), slope(lambda q: dynamics.energy(ARM, q, 0 * q), Q), atol=1e-6)

    def test_jacobian(self):
        J = dynamics.jacobian(ARM, Q)
        np.testing.assert_allclose(J[:, :3], slope(lambda q: dynamics.tool_pose(ARM, q)[1], Q), atol=1e-8)
        dR = slope(lambda q: dynamics.tool_pose(ARM, q)[0], Q)
        spin = np.einsum("bijk,blj->bilk", dR, dynamics.tool_pose(ARM, Q)[0])
        np.testing.assert_allclose(J[:, 3:], np.stack([spin[:, 2, 1], spin[:, 0, 2], spin[:, 1, 0]], 1), atol=1e-8)

    def test_a_push_on_the_tool_is_the_jacobian_transposed(self):
        push, torque = RNG.normal(0, 50, (6, 3)), RNG.normal(0, 20, (6, 7))
        same = torque + np.einsum("bij,bi->bj", dynamics.jacobian(ARM, Q)[:, :3], push)
        np.testing.assert_allclose(dynamics.forward(ARM, Q, QD, torque, push), dynamics.forward(ARM, Q, QD, same), atol=1e-9)

    def test_passivity(self):
        """dM/dt - 2C is skew-symmetric: the property adaptive control's proof stands on."""
        C = np.stack([dynamics.inverse(ARM, Q, QD, 0 * Q, qd_ref=np.broadcast_to(e, Q.shape), gravity=0.0, motors=False) for e in UNIT], -1)
        h = 1e-6
        N = (dynamics.mass_matrix(ARM, Q + h * QD) - dynamics.mass_matrix(ARM, Q - h * QD)) / (2 * h) - 2 * C
        np.testing.assert_allclose(N, -np.swapaxes(N, 1, 2), atol=1e-7)
        self.assertGreater(np.abs(N).max(), 0.1)

    def test_energy_is_kept_without_motors_or_friction(self):
        free = ARM.with_parameters(ARM.links, ARM.motor_parameters() * [1, 0, 0])
        run = simulate.run(free, lambda t, q, qd, dt: 0 * q, Q[:2], QD[:2], 0.3)
        energy = dynamics.energy(free, run.q, run.qd)
        self.assertLess(np.abs(energy - energy[0]).max(), 1e-5 * np.abs(energy[0]).max())


class Control(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        centre = np.array([0.0, 0.6, 0.0, 1.2, 0.0, 0.6, 0.0])
        self.path = control.Sines(centre, rng.uniform(0.2, 0.4, (7, 2)), 2 * np.pi * rng.uniform(0.2, 0.6, (7, 2)), rng.uniform(0, 6, (7, 2)))
        self.heavy = ARM.with_payload(2.5, [0.02, 0.0, 0.12])

    def error(self, controller, seconds, start=None):
        q, qd, _ = self.path(0.0)
        run = simulate.run(self.heavy, controller, q if start is None else q + start, qd, seconds, dt=2e-3)
        return np.linalg.norm(run.q - self.path(run.t)[0], axis=1)

    def test_path_derivatives(self):
        q, qd, qdd = self.path(1.3)
        h = 1e-5
        np.testing.assert_allclose((self.path(1.3 + h)[0] - self.path(1.3 - h)[0]) / (2 * h), qd, atol=1e-8)
        np.testing.assert_allclose((self.path(1.3 + h)[1] - self.path(1.3 - h)[1]) / (2 * h), qdd, atol=1e-7)

    def test_computed_torque_with_the_right_model(self):
        """The error then behaves like a critically damped mass: (1 + w t) exp(-w t) of what it was."""
        error = self.error(control.ComputedTorque(self.heavy, self.path, frequency=15.0), 0.6, start=0.05 * np.ones(7))
        t = 2e-3 * np.arange(len(error))
        np.testing.assert_allclose(error, error[0] * (1 + 15 * t) * np.exp(-15 * t), atol=0.05 * error[0])

    def test_adaptive_control_learns_the_payload(self):
        adaptive = control.Adaptive(ARM, self.path)
        learned, fixed = self.error(adaptive, 1.2), self.error(control.ComputedTorque(ARM, self.path), 1.2)
        self.assertLess(learned[-200:].max(), 0.4 * fixed[-200:].max())
        self.assertGreater(adaptive.estimate[3, 3], 2.0)                          # started from 0.5 kg; the truth is 3.0
        self.assertGreater(np.linalg.eigvalsh(adaptive.estimate).min(), 0)

    def test_adaptive_control_starts_from_the_model(self):
        """On the path, before it has learned anything, it asks for exactly the modelled arm's torques."""
        q, qd, qdd = self.path(0.4)
        np.testing.assert_allclose(control.Adaptive(ARM, self.path)(0.4, q, qd, 2e-3), dynamics.inverse(ARM, q, qd, qdd), atol=1e-9)

    def test_critical_damping(self):
        A = RNG.normal(size=(2, 6, 6))
        inertia, K = A[0] @ A[0].T + np.eye(6), A[1] @ A[1].T + np.eye(6)
        D = control.critical_damping(inertia, K)
        system = np.block([[np.zeros((6, 6)), np.eye(6)], [-np.linalg.solve(inertia, K), -np.linalg.solve(inertia, D)]])
        self.assertLess(np.abs(np.linalg.eigvals(system).imag).max(), 1e-3)          # no mode oscillates
        softer = control.critical_damping(inertia, K, 0.5)
        np.testing.assert_allclose(softer, D / 2)

    def test_posture_torques_do_not_move_the_tool(self):
        q = np.array([0.1, 0.5, -0.2, 1.7, 0.3, 0.9, 0.0])
        R, x = dynamics.tool_pose(ARM, q)
        controller = control.ToolController(ARM, lambda t: (x, np.zeros(3), np.zeros(3)), R, q + 0.3)
        qdd = dynamics.forward(ARM, q, np.zeros(7), controller(0.0, q, np.zeros(7), 1e-3))
        self.assertGreater(np.abs(qdd).max(), 0.5)                                 # the elbow does move
        np.testing.assert_allclose(dynamics.jacobian(ARM, q) @ qdd, 0, atol=1e-6)

    def test_impedance_pushes_with_the_chosen_force(self):
        q = np.array([0.0, 0.5, 0.0, 1.7, 0.0, 0.9, 0.0])
        R, x = dynamics.tool_pose(ARM, q)
        controller = control.ToolController(ARM, lambda t: (x + [0.04, 0, 0], np.zeros(3), np.zeros(3)), R, q, (1000.0, 100.0))
        run = simulate.run(ARM, controller, q, np.zeros(7), 0.7, wall=simulate.Wall(position=x[0] + 0.01))
        self.assertAlmostEqual(-run.force[-1, 0], 1000 * 5e4 / (1000 + 5e4) * 0.03, delta=0.3)

    def test_wall_only_pushes(self):
        wall = simulate.Wall(position=np.array(0.5))
        np.testing.assert_allclose(wall.force(np.array([0.4, 0, 0]), np.zeros(3)), 0)
        np.testing.assert_allclose(wall.force(np.array([0.51, 0, 0]), np.zeros(3)), [-500, 0, 0])
        np.testing.assert_allclose(wall.force(np.array([0.501, 0, 0]), np.array([-1.0, 0, 0])), 0)      # leaving fast: no pull


class Identification(unittest.TestCase):
    def test_possible_body_numbers(self):
        theta = np.array([identify.from_possible(pi) for pi in ARM.links])
        np.testing.assert_allclose(identify.to_possible(theta), ARM.links, atol=1e-12)
        wild = identify.to_possible(np.random.default_rng(3).normal(0, 2, (50, 10)))
        self.assertGreater(np.linalg.eigvalsh(spatial.pseudo_inertia(wild)).min(), 0)

    def test_perfect_data_gives_perfect_torques(self):
        """Without noise, least squares predicts torques exactly, although not every single parameter can be known."""
        self.assertEqual(identify.identifiable(ARM), 62)
        motion = identify.Fourier(np.random.default_rng(1))(np.linspace(0, 10, 300))
        links, motors = identify.fit_least_squares(ARM, (*motion, dynamics.inverse(ARM, *motion)))
        found = ARM.with_parameters(links, motors)
        np.testing.assert_allclose(dynamics.inverse(found, Q, QD, QDD), dynamics.inverse(ARM, Q, QD, QDD), atol=1e-5)
        self.assertGreater(np.abs(links - ARM.links).max(), 0.1)

    def test_possible_fit_on_little_data(self):
        rng = np.random.default_rng(2)
        path, guess = identify.exciting_path(ARM, rng, 1.0, tries=20), identify.rough_guess(ARM, rng)
        data = identify.record(ARM, path, 1.0, rng)
        plain, possible = identify.fit_least_squares(ARM, data), identify.fit_consistent(ARM, data, guess)
        self.assertGreater(np.linalg.eigvalsh(spatial.pseudo_inertia(possible[0])).min(), 0)
        self.assertTrue(np.all(possible[1] > 0))
        lowest = lambda fit: np.linalg.eigvalsh(dynamics.mass_matrix(ARM.with_parameters(*fit), Q)).min()       # noqa: E731
        self.assertLess(lowest(plain), 0)
        self.assertGreater(lowest(possible), 0)


if __name__ == "__main__":
    unittest.main()
