from dataclasses import dataclass

import numpy as np

from dynamics.lander_model import LanderConfig


@dataclass(frozen=True)
class ActuatorState:
    thrust: float = 0.0
    torque: float = 0.0


class ActuatorModel:
    """Bounded command actuators with finite thrust and torque slew rates."""

    def __init__(self, config: LanderConfig):
        self.config = config

    @staticmethod
    def _slew(current: float, target: float, rate: float, dt: float) -> float:
        return current + float(np.clip(target - current, -rate * dt, rate * dt))

    @staticmethod
    def _interval_average(current: float, target: float, rate: float, dt: float, end: float) -> float:
        ramp_duration = min(dt, abs(target - current) / rate)
        ramp_average = (current + end) / 2.0
        if ramp_duration >= dt:
            return ramp_average
        return (
            ramp_duration * ramp_average + (dt - ramp_duration) * target
        ) / dt

    def advance(
        self,
        state: ActuatorState,
        thrust_command: float,
        torque_command: float,
        dt: float,
    ) -> tuple[ActuatorState, ActuatorState]:
        if dt <= 0 or not np.isfinite(dt):
            raise ValueError("Actuator timestep must be finite and positive.")
        if not np.isfinite(thrust_command) or not np.isfinite(torque_command):
            raise ValueError("Actuator commands must be finite.")

        cfg = self.config
        thrust_command = float(np.clip(thrust_command, 0.0, cfg.max_thrust))
        torque_command = float(np.clip(torque_command, -cfg.max_torque, cfg.max_torque))
        next_state = ActuatorState(
            self._slew(state.thrust, thrust_command, cfg.max_thrust_rate, dt),
            self._slew(state.torque, torque_command, cfg.max_torque_rate, dt),
        )
        applied = ActuatorState(
            self._interval_average(
                state.thrust,
                thrust_command,
                cfg.max_thrust_rate,
                dt,
                next_state.thrust,
            ),
            self._interval_average(
                state.torque,
                torque_command,
                cfg.max_torque_rate,
                dt,
                next_state.torque,
            ),
        )
        return next_state, applied
