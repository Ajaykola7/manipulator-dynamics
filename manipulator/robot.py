"""A seven-joint arm, about the size of a small collaborative robot: 0.33 m to the shoulder, a 0.40 m upper arm, a
0.38 m forearm, a 0.12 m hand. The dimensions and masses are made up for this project, not those of a product.

Every joint turns about its own z axis. With all joints at zero the arm points straight up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import spatial

GRAVITY = 9.81
UP, DOWN = np.pi / 2, -np.pi / 2


def cylinder(mass, length, radius, axis):
    """Inertia about the centre of a solid cylinder along one of the link's axes."""
    along, across = 0.5 * mass * radius ** 2, mass * (3 * radius ** 2 + length ** 2) / 12
    return np.diag([along if k == axis else across for k in range(3)])


@dataclass(frozen=True)
class Arm:
    rotations: np.ndarray            # (n, 3, 3) each joint's axes in its parent's frame, at zero angle
    offsets: np.ndarray              # (n, 3) each joint's origin in its parent's frame
    links: np.ndarray                # (n, 10) inertial parameters of every link
    armature: np.ndarray             # (n,) kg m^2: rotor inertia seen through the gears
    viscous: np.ndarray              # (n,) N m per rad/s
    coulomb: np.ndarray              # (n,) N m
    tool: np.ndarray                 # (3,) tool point in the last link's frame
    torque_limit: np.ndarray         # (n,) N m

    @property
    def n(self):
        return len(self.links)

    def motor_parameters(self):
        return np.stack([self.armature, self.viscous, self.coulomb], 1)

    def friction(self, qd):
        """Viscous plus Coulomb friction, the latter smoothed over 0.05 rad/s so that it can be integrated."""
        return self.viscous * qd + self.coulomb * np.tanh(qd / 0.05)

    def with_payload(self, mass, com, size=0.05):
        """The same arm holding a solid sphere: com in the last link's frame, size its radius."""
        links = self.links.copy()
        links[-1] = links[-1] + spatial.parameters(mass, com, 0.4 * mass * size ** 2 * np.eye(3))
        return Arm(self.rotations, self.offsets, links, self.armature, self.viscous, self.coulomb, self.tool, self.torque_limit)

    def with_parameters(self, links, motors=None):
        armature, viscous, coulomb = (self.armature, self.viscous, self.coulomb) if motors is None else motors.T
        return Arm(self.rotations, self.offsets, np.asarray(links), armature, viscous, coulomb, self.tool, self.torque_limit)


def seven_joint_arm():
    turns = [np.eye(3), spatial.rot_x(DOWN), spatial.rot_x(UP), spatial.rot_x(UP), spatial.rot_x(DOWN), spatial.rot_x(DOWN), spatial.rot_x(UP)]
    offsets = [[0, 0, 0.33], [0, 0, 0], [0, -0.40, 0], [0, 0, 0], [0, 0.38, 0], [0, 0, 0], [0, 0, 0]]
    # mass, centre of mass, cylinder length, radius, and which axis the cylinder lies along
    bodies = [(4.0, (0.0, -0.02, -0.08), 0.20, 0.07, 2), (4.2, (0.0, -0.18, 0.03), 0.30, 0.07, 1), (3.0, (0.0, 0.03, -0.07), 0.18, 0.06, 2),
              (2.8, (0.0, 0.16, 0.03), 0.28, 0.06, 1), (1.7, (0.0, 0.02, -0.08), 0.18, 0.05, 2), (1.6, (0.0, 0.00, 0.01), 0.12, 0.05, 1),
              (0.5, (0.01, 0.0, 0.06), 0.08, 0.035, 2)]
    links = [spatial.parameters(m, com, cylinder(m, length, radius, axis)) for m, com, length, radius, axis in bodies]
    return Arm(np.array(turns), np.array(offsets, float), np.array(links), armature=np.array([0.40, 0.40, 0.25, 0.25, 0.12, 0.08, 0.06]),
               viscous=np.array([1.2, 1.2, 0.8, 0.8, 0.4, 0.3, 0.2]), coulomb=np.array([2.0, 2.0, 1.5, 1.5, 0.8, 0.6, 0.4]),
               tool=np.array([0.0, 0.0, 0.12]), torque_limit=np.array([300.0, 300, 170, 170, 100, 40, 40]))
