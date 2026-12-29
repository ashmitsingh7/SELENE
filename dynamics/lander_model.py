from dataclasses import dataclass

import numpy as np


@dataclass
class LanderState:
    x: float = 200.0
    h: float = 1000.0
    vx: float = 10.0
    vh: float = -30.0
    theta: float = np.deg2rad(10.0)
    omega: float = 0.0
    mass: float = 1000.0

    def as_array(self) -> np.ndarray:
        return np.array(
            [self.x, self.h, self.vx, self.vh, self.theta, self.omega, self.mass],
            dtype=float,
        )

    @classmethod
    def from_array(cls, values: np.ndarray) -> "LanderState":
        return cls(*map(float, values))


@dataclass(frozen=True)
class LanderConfig:
    gravity: float = 1.62
    dry_mass: float = 700.0
    initial_mass: float = 1000.0
    max_thrust: float = 4000.0
    max_thrust_rate: float = 8000.0
    specific_impulse: float = 300.0
    touchdown_vertical_speed_limit_mps: float = 3.0
    touchdown_horizontal_speed_limit_mps: float = 2.0
    max_tilt: float = np.deg2rad(35.0)
    max_torque: float = 1200.0
    max_torque_rate: float = 6000.0
    inertia: float = 2500.0
    standard_gravity: float = 9.80665
    physics_dt: float = 0.01
    control_dt: float = 0.05
    target_x: float = 0.0
    profile_name: str = "SELENE"
    landing_site_latitude_deg: float | None = None
    landing_site_longitude_deg: float | None = None

    def __post_init__(self) -> None:
        positive = (
            self.gravity,
            self.dry_mass,
            self.initial_mass,
            self.max_thrust,
            self.max_thrust_rate,
            self.specific_impulse,
            self.touchdown_vertical_speed_limit_mps,
            self.touchdown_horizontal_speed_limit_mps,
            self.max_torque,
            self.max_torque_rate,
            self.inertia,
            self.standard_gravity,
            self.physics_dt,
            self.control_dt,
        )
        if any(not np.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Physical parameters and timesteps must be finite and positive.")
        if self.initial_mass < self.dry_mass:
            raise ValueError("initial_mass must be at least dry_mass.")
        if not 0 < self.max_tilt < np.pi / 2:
            raise ValueError("max_tilt must be between zero and 90 degrees.")
        if not np.isfinite(self.target_x):
            raise ValueError("target_x must be finite.")
        if not self.profile_name:
            raise ValueError("profile_name must not be empty.")
        latitude = self.landing_site_latitude_deg
        longitude = self.landing_site_longitude_deg
        if (latitude is None) != (longitude is None):
            raise ValueError("Landing-site latitude and longitude must be set together.")
        if latitude is not None and longitude is not None:
            if (
                not np.isfinite(latitude)
                or not np.isfinite(longitude)
                or not -90 <= latitude <= 90
                or not -180 <= longitude <= 180
            ):
                raise ValueError("Landing-site coordinates must be valid latitude/longitude.")


class LanderModel:
    """Planar rigid lander with a body-axis engine and fixed lunar gravity."""

    def __init__(self, config: LanderConfig | None = None):
        self.config = config or LanderConfig()

    def derivatives(
        self,
        _time: float,
        y: np.ndarray,
        thrust: float,
        torque: float,
        disturbance_accel: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        cfg = self.config
        mass = max(float(y[6]), cfg.dry_mass)
        thrust = float(np.clip(thrust, 0.0, cfg.max_thrust))
        torque = float(np.clip(torque, -cfg.max_torque, cfg.max_torque))
        if mass <= cfg.dry_mass:
            thrust = 0.0
            torque = 0.0
        theta = float(y[4])
        return np.array(
            [
                y[2],
                y[3],
                thrust * np.sin(theta) / mass + disturbance_accel[0],
                thrust * np.cos(theta) / mass - cfg.gravity + disturbance_accel[1],
                y[5],
                torque / cfg.inertia,
                -thrust / (cfg.specific_impulse * cfg.standard_gravity),
            ],
            dtype=float,
        )

    def rk4_step(
        self,
        state: LanderState,
        thrust: float,
        torque: float,
        dt: float,
        disturbance_accel: tuple[float, float] = (0.0, 0.0),
    ) -> LanderState:
        y = state.as_array()
        k1 = self.derivatives(0.0, y, thrust, torque, disturbance_accel)
        k2 = self.derivatives(dt / 2, y + dt * k1 / 2, thrust, torque, disturbance_accel)
        k3 = self.derivatives(dt / 2, y + dt * k2 / 2, thrust, torque, disturbance_accel)
        k4 = self.derivatives(dt, y + dt * k3, thrust, torque, disturbance_accel)
        next_y = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if next_y[4] > self.config.max_tilt:
            next_y[4] = self.config.max_tilt
            next_y[5] = min(next_y[5], 0.0)
        elif next_y[4] < -self.config.max_tilt:
            next_y[4] = -self.config.max_tilt
            next_y[5] = max(next_y[5], 0.0)
        next_y[6] = max(self.config.dry_mass, next_y[6])
        return LanderState.from_array(next_y)
