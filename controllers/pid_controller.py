import numpy as np

from dynamics.lander_model import LanderConfig, LanderState
from dynamics.actuator_model import ActuatorState
from guidance.landing_guidance import LandingGuidance


class PIDController:
    """Cascaded guidance/PID attitude controller used as the default baseline."""

    name = "pid"

    def __init__(self, config: LanderConfig):
        self.config = config
        self.guidance = LandingGuidance(config)
        self.integral = 0.0

    def reset(self) -> None:
        self.integral = 0.0

    def control(
        self,
        state: LanderState,
        dt: float,
        _actuators: ActuatorState | None = None,
    ) -> tuple[float, float]:
        command = self.guidance.command(state)
        error = command.desired_theta - state.theta
        self.integral = float(np.clip(self.integral + error * dt, -0.5, 0.5))
        torque = 1800.0 * error + 60.0 * self.integral - 6000.0 * state.omega
        return command.thrust, float(
            np.clip(torque, -self.config.max_torque, self.config.max_torque)
        )
