from dataclasses import dataclass

import numpy as np


@dataclass
class SpatialLanderState:
    position: tuple[float, float, float] = (200.0, 0.0, 1000.0)
    velocity: tuple[float, float, float] = (10.0, 0.0, -30.0)
    quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mass: float = 1000.0

    def as_array(self) -> np.ndarray:
        values = np.asarray(
            (*self.position, *self.velocity, *self.quaternion, *self.angular_velocity, self.mass),
            dtype=float,
        )
        if values.shape != (14,) or not np.all(np.isfinite(values)):
            raise ValueError("Spatial lander state must have 14 finite components.")
        if values[13] <= 0:
            raise ValueError("Spatial lander mass must be positive.")
        quaternion = values[6:10]
        norm = np.linalg.norm(quaternion)
        if norm < 1e-12:
            raise ValueError("Attitude quaternion must have nonzero norm.")
        values[6:10] = quaternion / norm
        return values

    @classmethod
    def from_array(cls, values: np.ndarray) -> "SpatialLanderState":
        state = np.asarray(values, dtype=float)
        if state.shape != (14,) or not np.all(np.isfinite(state)):
            raise ValueError("Spatial lander state must have 14 finite components.")
        if state[13] <= 0:
            raise ValueError("Spatial lander mass must be positive.")
        quaternion = state[6:10]
        norm = np.linalg.norm(quaternion)
        if norm < 1e-12:
            raise ValueError("Attitude quaternion must have nonzero norm.")
        normalized = state.copy()
        normalized[6:10] /= norm
        return cls(
            tuple(normalized[0:3]),
            tuple(normalized[3:6]),
            tuple(normalized[6:10]),
            tuple(normalized[10:13]),
            float(normalized[13]),
        )


@dataclass(frozen=True)
class SpatialLanderConfig:
    gravity: float = 1.62
    dry_mass: float = 700.0
    max_thrust: float = 4000.0
    specific_impulse: float = 300.0
    inertia: tuple[float, float, float] = (2500.0, 2500.0, 1800.0)
    max_torque: float = 1200.0
    standard_gravity: float = 9.80665
    gear_length: float = 2.0
    gear_half_span: float = 1.0
    terrain_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    terrain_offset: float = 0.0
    restitution: float = 0.0
    friction_coefficient: float = 0.6
    max_touchdown_normal_speed: float = 3.0
    max_touchdown_tangential_speed: float = 2.0
    max_touchdown_tilt: float = 0.15
    max_touchdown_rate: float = 0.25

    def __post_init__(self) -> None:
        positive = (
            self.gravity,
            self.dry_mass,
            self.max_thrust,
            self.specific_impulse,
            self.max_torque,
            self.standard_gravity,
            self.gear_length,
            self.gear_half_span,
            self.max_touchdown_normal_speed,
            self.max_touchdown_tangential_speed,
            self.max_touchdown_tilt,
            self.max_touchdown_rate,
        )
        if any(not np.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Spatial model physical parameters must be finite and positive.")
        inertia = np.asarray(self.inertia, dtype=float)
        if inertia.shape != (3,) or not np.all(np.isfinite(inertia)) or np.any(inertia <= 0):
            raise ValueError("Inertia must contain three finite positive principal moments.")
        normal = np.asarray(self.terrain_normal, dtype=float)
        normal_norm = np.linalg.norm(normal)
        if normal.shape != (3,) or not np.all(np.isfinite(normal)) or normal_norm < 1e-12:
            raise ValueError("Terrain normal must be a finite nonzero 3-vector.")
        if not np.isfinite(self.terrain_offset):
            raise ValueError("Terrain offset must be finite.")
        if not 0.0 <= self.restitution <= 1.0:
            raise ValueError("Restitution must be between zero and one.")
        if not np.isfinite(self.friction_coefficient) or self.friction_coefficient < 0:
            raise ValueError("Friction coefficient must be finite and non-negative.")
        object.__setattr__(self, "inertia", tuple(map(float, inertia)))
        object.__setattr__(
            self, "terrain_normal", tuple(map(float, normal / normal_norm))
        )


@dataclass(frozen=True)
class LandingContactEvent:
    normal_impact_speed: float
    tangential_impact_speed: float
    tilt_angle: float
    angular_rate: float
    safe: bool


class SpatialLanderModel:
    """3D rigid-body lander with quaternion attitude and four-point gear contact."""

    _body_up = np.array([0.0, 0.0, 1.0])

    def __init__(self, config: SpatialLanderConfig | None = None):
        self.config = config or SpatialLanderConfig()

    def derivatives(
        self,
        values: np.ndarray,
        thrust: float,
        torque: tuple[float, float, float] | np.ndarray,
        disturbance: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        cfg = self.config
        y = np.asarray(values, dtype=float)
        if y.shape != (14,) or not np.all(np.isfinite(y)):
            raise ValueError("Spatial lander state must have 14 finite components.")
        if not np.isfinite(thrust):
            raise ValueError("Thrust must be finite.")
        mass = max(float(y[13]), cfg.dry_mass)
        thrust = float(np.clip(thrust, 0.0, cfg.max_thrust))
        body_torque = np.clip(np.asarray(torque, dtype=float), -cfg.max_torque, cfg.max_torque)
        acceleration_disturbance = np.asarray(disturbance, dtype=float)
        if body_torque.shape != (3,) or acceleration_disturbance.shape != (3,):
            raise ValueError("Torque and disturbance must be finite 3-vectors.")
        if not np.all(np.isfinite(body_torque)) or not np.all(np.isfinite(acceleration_disturbance)):
            raise ValueError("Torque and disturbance must be finite 3-vectors.")
        if mass <= cfg.dry_mass:
            thrust = 0.0
            body_torque = np.zeros(3)

        quaternion = _normalize_quaternion(y[6:10])
        rotation = _rotation_matrix(quaternion)
        angular_velocity = y[10:13]
        inertia = np.asarray(cfg.inertia)
        angular_momentum = inertia * angular_velocity
        angular_acceleration = (
            body_torque - np.cross(angular_velocity, angular_momentum)
        ) / inertia
        quaternion_derivative = 0.5 * _quaternion_multiply(
            quaternion, np.concatenate(([0.0], angular_velocity))
        )
        gravity = np.array([0.0, 0.0, -cfg.gravity])
        force_acceleration = (
            thrust * (rotation @ self._body_up) / mass
            + gravity
            + acceleration_disturbance
        )
        return np.concatenate(
            (
                y[3:6],
                force_acceleration,
                quaternion_derivative,
                angular_acceleration,
                [-thrust / (cfg.specific_impulse * cfg.standard_gravity)],
            )
        )

    def rk4_step(
        self,
        state: SpatialLanderState,
        thrust: float,
        torque: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
        dt: float = 0.01,
        disturbance: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> SpatialLanderState:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Spatial model timestep must be finite and positive.")
        y = state.as_array()
        k1 = self.derivatives(y, thrust, torque, disturbance)
        k2 = self.derivatives(y + dt * k1 / 2, thrust, torque, disturbance)
        k3 = self.derivatives(y + dt * k2 / 2, thrust, torque, disturbance)
        k4 = self.derivatives(y + dt * k3, thrust, torque, disturbance)
        next_state = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        next_state[13] = max(self.config.dry_mass, next_state[13])
        next_state[6:10] = _normalize_quaternion(next_state[6:10])
        return SpatialLanderState.from_array(next_state)

    def resolve_landing_gear_contact(
        self, state: SpatialLanderState
    ) -> tuple[SpatialLanderState, LandingContactEvent | None]:
        cfg = self.config
        values = state.as_array()
        normal = np.asarray(cfg.terrain_normal)
        rotation = _rotation_matrix(values[6:10])
        offsets = np.array(
            [
                [sx * cfg.gear_half_span, sy * cfg.gear_half_span, -cfg.gear_length]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
            ]
        )
        world_offsets = offsets @ rotation.T
        feet = values[:3] + world_offsets
        clearances = feet @ normal - cfg.terrain_offset
        lowest = int(np.argmin(clearances))
        if clearances[lowest] > 0.0:
            return state, None

        angular_velocity_world = rotation @ values[10:13]
        foot_velocity = (
            values[3:6]
            + np.cross(angular_velocity_world, world_offsets[lowest])
        )
        normal_velocity = float(np.dot(foot_velocity, normal))
        tangent_velocity = foot_velocity - normal_velocity * normal
        body_up_world = rotation @ self._body_up
        tilt = float(
            np.arccos(np.clip(np.dot(body_up_world, normal), -1.0, 1.0))
        )
        normal_impact = max(0.0, -normal_velocity)
        tangent_impact = float(np.linalg.norm(tangent_velocity))
        angular_rate = float(np.linalg.norm(values[10:13]))
        event = LandingContactEvent(
            normal_impact,
            tangent_impact,
            tilt,
            angular_rate,
            normal_impact <= cfg.max_touchdown_normal_speed
            and tangent_impact <= cfg.max_touchdown_tangential_speed
            and tilt <= cfg.max_touchdown_tilt
            and angular_rate <= cfg.max_touchdown_rate,
        )

        values[:3] += normal * -clearances[lowest]
        post_impact_normal = -cfg.restitution * normal_velocity
        values[3:6] += (post_impact_normal - normal_velocity) * normal
        tangential_speed = np.linalg.norm(tangent_velocity)
        friction_delta = min(
            tangential_speed, cfg.friction_coefficient * normal_impact
        )
        if tangential_speed > 1e-12:
            values[3:6] -= tangent_velocity / tangential_speed * friction_delta
        return SpatialLanderState.from_array(values), event

    def step(
        self,
        state: SpatialLanderState,
        thrust: float,
        torque: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
        dt: float = 0.01,
        disturbance: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> tuple[SpatialLanderState, LandingContactEvent | None]:
        advanced = self.rk4_step(state, thrust, torque, dt, disturbance)
        return self.resolve_landing_gear_contact(advanced)


def _normalize_quaternion(quaternion: np.ndarray) -> np.ndarray:
    values = np.asarray(quaternion, dtype=float)
    norm = np.linalg.norm(values)
    if values.shape != (4,) or not np.all(np.isfinite(values)) or norm < 1e-12:
        raise ValueError("Attitude quaternion must contain four finite values and be nonzero.")
    return values / norm


def _quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def _rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = _normalize_quaternion(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
