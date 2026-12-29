"""SELENE adapter for open-source Apollo lunar descent polar dynamics.

The translational equations are adapted from eliotthp/lunar-lander,
sim/simulation.py, revision 6abb08b4766b2efde99b57f18fc2b2f10e0505a3.
See third_party/eliotthp-lunar-lander/LICENSE for the MIT license.
Lunar GM and reference radius use NASA's GRAIL GRGM1200A constants.
"""

import numpy as np

from dynamics.lander_model import LanderConfig, LanderModel, LanderState


MOON_RADIUS_M = 1_738_000.0
MOON_GRAVITATIONAL_PARAMETER_M3_S2 = 4.90280011526323e12


class ApolloPolarLanderModel(LanderModel):
    """Open-source polar lunar translation with SELENE attitude dynamics."""

    name = "apollo-polar"

    def __init__(
        self,
        config: LanderConfig | None = None,
        moon_radius_m: float = MOON_RADIUS_M,
        gravitational_parameter_m3_s2: float = MOON_GRAVITATIONAL_PARAMETER_M3_S2,
    ):
        super().__init__(config)
        parameters = (moon_radius_m, gravitational_parameter_m3_s2)
        if any(not np.isfinite(value) or value <= 0 for value in parameters):
            raise ValueError("Lunar radius and gravitational parameter must be positive.")
        self.moon_radius_m = float(moon_radius_m)
        self.gravitational_parameter_m3_s2 = float(
            gravitational_parameter_m3_s2
        )

    def derivatives(
        self,
        _time: float,
        y: np.ndarray,
        thrust: float,
        torque: float,
        disturbance_accel: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        cfg = self.config
        values = np.asarray(y, dtype=float)
        disturbance = np.asarray(disturbance_accel, dtype=float)
        if values.shape != (7,) or not np.all(np.isfinite(values)):
            raise ValueError("Lander state must contain seven finite values.")
        if not np.isfinite(thrust) or not np.isfinite(torque):
            raise ValueError("Thrust and torque must be finite.")
        if disturbance.shape != (2,) or not np.all(np.isfinite(disturbance)):
            raise ValueError("Disturbance must contain finite horizontal and vertical values.")

        x, altitude, vx, vh, attitude, angular_rate, raw_mass = values
        radial_coordinate = self.moon_radius_m + altitude
        radius = float(np.hypot(x, radial_coordinate))
        if radius <= 0:
            raise ValueError("Lander radius from lunar center must be positive.")
        polar_angle = float(np.arctan2(x, radial_coordinate))
        radial_velocity = vx * np.sin(polar_angle) + vh * np.cos(polar_angle)
        tangential_velocity = vx * np.cos(polar_angle) - vh * np.sin(polar_angle)
        polar_rate = tangential_velocity / radius

        mass = max(float(raw_mass), cfg.dry_mass)
        thrust = float(np.clip(thrust, 0.0, cfg.max_thrust))
        torque = float(np.clip(torque, -cfg.max_torque, cfg.max_torque))
        if mass <= cfg.dry_mass:
            thrust = 0.0
            torque = 0.0

        disturbance_radial = (
            disturbance[0] * np.sin(polar_angle)
            + disturbance[1] * np.cos(polar_angle)
        )
        disturbance_tangential = (
            disturbance[0] * np.cos(polar_angle)
            - disturbance[1] * np.sin(polar_angle)
        )
        thrust_acceleration = thrust / mass
        radial_acceleration = (
            thrust_acceleration * np.cos(attitude)
            - self.gravitational_parameter_m3_s2 / radius**2
            + radius * polar_rate**2
            + disturbance_radial
        )
        polar_acceleration = (
            thrust_acceleration * np.sin(attitude)
            - 2.0 * radial_velocity * polar_rate
            + disturbance_tangential
        ) / radius

        horizontal_acceleration = (
            radial_acceleration * np.sin(polar_angle)
            + 2.0 * radial_velocity * polar_rate * np.cos(polar_angle)
            - radius * polar_rate**2 * np.sin(polar_angle)
            + radius * polar_acceleration * np.cos(polar_angle)
        )
        vertical_acceleration = (
            radial_acceleration * np.cos(polar_angle)
            - 2.0 * radial_velocity * polar_rate * np.sin(polar_angle)
            - radius * polar_rate**2 * np.cos(polar_angle)
            - radius * polar_acceleration * np.sin(polar_angle)
        )
        return np.array(
            [
                vx,
                vh,
                horizontal_acceleration,
                vertical_acceleration,
                angular_rate,
                torque / cfg.inertia,
                -thrust / (cfg.specific_impulse * cfg.standard_gravity),
            ]
        )

    def discrete_jacobian(
        self, state: LanderState, thrust: float, torque: float, dt: float
    ) -> np.ndarray:
        """Finite-difference the adapted plant for EKF covariance propagation."""
        values = state.as_array()
        jacobian = np.empty((7, 7))
        for index, value in enumerate(values):
            step = 1e-5 * max(abs(float(value)), 1.0)
            plus = values.copy()
            minus = values.copy()
            plus[index] += step
            minus[index] -= step
            high = self.rk4_step(
                LanderState.from_array(plus), thrust, torque, dt
            ).as_array()
            low = self.rk4_step(
                LanderState.from_array(minus), thrust, torque, dt
            ).as_array()
            difference = high - low
            difference[4] = (difference[4] + np.pi) % (2.0 * np.pi) - np.pi
            jacobian[:, index] = difference / (2.0 * step)
        return jacobian
