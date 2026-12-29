from dataclasses import dataclass

import numpy as np

from dynamics.lander_model import LanderState


@dataclass(frozen=True)
class SensorConfig:
    """One-sigma errors for the simulated navigation solution channels."""

    position_x_std: float = 1.5
    altitude_std: float = 0.5
    velocity_x_std: float = 0.2
    velocity_h_std: float = 0.2
    attitude_std: float = np.deg2rad(0.5)
    gyro_std: float = np.deg2rad(0.1)
    mass_std: float = 2.0
    bias_fraction: float = 0.25

    def __post_init__(self) -> None:
        values = self.standard_deviations
        if np.any(~np.isfinite(values)) or np.any(values <= 0):
            raise ValueError("Sensor standard deviations must be finite and positive.")
        if not np.isfinite(self.bias_fraction) or self.bias_fraction < 0:
            raise ValueError("Sensor bias fraction must be finite and non-negative.")

    @property
    def standard_deviations(self) -> np.ndarray:
        return np.array(
            [
                self.position_x_std,
                self.altitude_std,
                self.velocity_x_std,
                self.velocity_h_std,
                self.attitude_std,
                self.gyro_std,
                self.mass_std,
            ],
            dtype=float,
        )


class SensorSuite:
    """Noisy position, radar-altimeter, velocity, attitude, gyro and mass channels."""

    def __init__(
        self,
        seed: int = 0,
        noise_scale: float = 0.0,
        config: SensorConfig | None = None,
    ):
        if not np.isfinite(noise_scale) or noise_scale < 0:
            raise ValueError("noise_scale must be finite and non-negative.")
        self.config = config or SensorConfig()
        self.noise_scale = noise_scale
        self.rng = np.random.default_rng(seed)
        self.standard_deviations = self.config.standard_deviations * noise_scale
        self.bias_standard_deviations = (
            self.config.standard_deviations * self.config.bias_fraction * noise_scale
        )
        self.measurement_noise_variances = self.standard_deviations**2
        self.bias_prior_variances = self.bias_standard_deviations**2
        self.measurement_variances = (
            self.measurement_noise_variances + self.bias_prior_variances
        )
        self.bias = self.rng.normal(
            0.0, self.bias_standard_deviations
        )

    def measure(self, truth: LanderState) -> np.ndarray:
        return (
            truth.as_array()
            + self.bias
            + self.rng.normal(0.0, self.standard_deviations)
        )
