import numpy as np

from dynamics.lander_model import LanderConfig, LanderModel, LanderState
from navigation.sensor_models import SensorConfig, SensorSuite


class StateEstimator:
    """EKF with slowly varying sensor-bias states and known actuator inputs."""

    def __init__(
        self,
        seed: int = 0,
        noise_scale: float = 0.0,
        vehicle: LanderConfig | None = None,
        sensors: SensorConfig | None = None,
        model: LanderModel | None = None,
    ):
        self.sensors = SensorSuite(seed, noise_scale, sensors)
        self.model = model or LanderModel(vehicle)
        self.x = np.zeros(14)
        self.h = np.hstack((np.eye(7), np.eye(7)))
        self.r = np.diag(
            np.maximum(self.sensors.measurement_noise_variances, 1e-12)
        )
        state_variances = np.maximum(np.diag(self.r), 1e-3)
        bias_variances = np.maximum(self.sensors.bias_prior_variances, 1e-9)
        self.p = np.diag(np.concatenate((state_variances, bias_variances)))
        self.process_noise_rate = np.diag(
            [
                1e-4,
                1e-4,
                5e-3,
                5e-3,
                1e-5,
                1e-3,
                1e-4,
                *np.maximum(self.sensors.bias_prior_variances * 1e-4, 1e-12),
            ]
        )
        self.initialized = False
        self.last_nis: float | None = None
        self.last_nees: float | None = None

    def estimate(
        self,
        truth: LanderState,
        dt: float,
        thrust: float = 0.0,
        torque: float = 0.0,
    ) -> LanderState:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Estimator timestep must be finite and positive.")
        measurement = self.sensors.measure(truth)
        if not self.initialized:
            self.x[:7] = measurement
            self.initialized = True
            return LanderState.from_array(self.x[:7].copy())

        cfg = self.model.config
        predicted = self.x.copy()
        predicted[:7] = self.model.rk4_step(
            LanderState.from_array(self.x[:7]), thrust, torque, dt
        ).as_array()
        transition = np.eye(14)
        discrete_jacobian = getattr(self.model, "discrete_jacobian", None)
        if callable(discrete_jacobian):
            transition[:7, :7] = discrete_jacobian(
                LanderState.from_array(self.x[:7]), thrust, torque, dt
            )
        else:
            transition[0, 2] = transition[1, 3] = transition[4, 5] = dt
            mass = max(self.x[6], cfg.dry_mass)
            if mass > cfg.dry_mass:
                applied_thrust = float(np.clip(thrust, 0.0, cfg.max_thrust))
                theta = self.x[4]
                ax_theta = applied_thrust * np.cos(theta) / mass
                ax_mass = -applied_thrust * np.sin(theta) / mass**2
                ah_theta = -applied_thrust * np.sin(theta) / mass
                ah_mass = -applied_thrust * np.cos(theta) / mass**2
                transition[2, 4] = ax_theta * dt
                transition[2, 6] = ax_mass * dt
                transition[3, 4] = ah_theta * dt
                transition[3, 6] = ah_mass * dt
                transition[0, 4] = 0.5 * ax_theta * dt**2
                transition[0, 5] = ax_theta * dt**3 / 6.0
                transition[0, 6] = 0.5 * ax_mass * dt**2
                transition[1, 4] = 0.5 * ah_theta * dt**2
                transition[1, 5] = ah_theta * dt**3 / 6.0
                transition[1, 6] = 0.5 * ah_mass * dt**2

        covariance = (
            transition @ self.p @ transition.T + self.process_noise_rate * dt
        )
        innovation = measurement - self.h @ predicted
        innovation[4] = (innovation[4] + np.pi) % (2 * np.pi) - np.pi
        innovation_covariance = self.h @ covariance @ self.h.T + self.r
        gain = np.linalg.solve(innovation_covariance, self.h @ covariance).T
        self.x = predicted + gain @ innovation
        self.last_nis = float(
            innovation @ np.linalg.solve(innovation_covariance, innovation)
        )
        residual_map = np.eye(14) - gain @ self.h
        self.p = (
            residual_map @ covariance @ residual_map.T + gain @ self.r @ gain.T
        )
        self.p = (self.p + self.p.T) / 2
        self.last_nees = self.normalized_estimation_error_squared(truth)
        return LanderState.from_array(self.x[:7].copy())

    def normalized_estimation_error_squared(self, truth: LanderState) -> float:
        error = self.x[:7] - truth.as_array()
        error[4] = (error[4] + np.pi) % (2 * np.pi) - np.pi
        covariance = self.p[:7, :7]
        return float(error @ np.linalg.solve(covariance, error))
