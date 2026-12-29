from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np

from controllers.pid_controller import PIDController
from dynamics.actuator_model import ActuatorModel, ActuatorState
from dynamics.apollo_lunar_model import ApolloPolarLanderModel
from dynamics.lander_model import LanderConfig, LanderModel, LanderState
from navigation.state_estimator import StateEstimator


@dataclass
class SimulationResult:
    time: np.ndarray
    states: np.ndarray
    thrust: np.ndarray
    torque: np.ndarray
    landed: bool
    computation_time_s: float
    thrust_command: np.ndarray
    torque_command: np.ndarray
    estimated_states: np.ndarray
    estimator_time: np.ndarray
    estimator_nis: np.ndarray
    estimator_nees: np.ndarray
    solver_call_count: int
    solver_failure_count: int
    safety_fallback_count: int
    solver_time_total_s: float
    solver_max_time_s: float

    @property
    def final_state(self) -> LanderState:
        return LanderState.from_array(self.states[-1])


class SimulationRunner:
    def __init__(
        self,
        controller=None,
        config: LanderConfig | None = None,
        initial_state: LanderState | None = None,
        duration: float = 180.0,
        sensor_noise: float = 0.0,
        seed: int = 0,
        disturbance_accel: tuple[float, float] = (0.0, 0.0),
        plant_model: Literal["selene", "apollo-polar"] = "apollo-polar",
    ):
        self.config = config or LanderConfig()
        if plant_model == "selene":
            self.model = LanderModel(self.config)
        elif plant_model == "apollo-polar":
            self.model = ApolloPolarLanderModel(self.config)
        else:
            raise ValueError(f"Unknown plant model: {plant_model}")
        self.plant_model = plant_model
        self.actuator_model = ActuatorModel(self.config)
        self.controller = controller or PIDController(self.config)
        self.initial_state = (
            initial_state
            if initial_state is not None
            else LanderState(mass=self.config.initial_mass)
        )
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Simulation duration must be finite and positive.")
        initial_values = self.initial_state.as_array()
        if not np.all(np.isfinite(initial_values)):
            raise ValueError("Initial state must contain only finite values.")
        if self.initial_state.h <= 0 or self.initial_state.mass < self.config.dry_mass:
            raise ValueError("Initial altitude must be positive and mass at least dry mass.")
        self.duration = duration
        self.estimator = StateEstimator(
            seed, sensor_noise, self.config, model=self.model
        )
        if len(disturbance_accel) != 2 or not np.all(np.isfinite(disturbance_accel)):
            raise ValueError("disturbance_accel must contain finite horizontal and vertical values.")
        self.disturbance_accel = tuple(map(float, disturbance_accel))

    def run(self) -> SimulationResult:
        start_time = perf_counter()
        cfg = self.config
        if hasattr(self.controller, "reset"):
            self.controller.reset()
        state = LanderState.from_array(self.initial_state.as_array())
        times = [0.0]
        states = [state.as_array()]
        thrusts = [0.0]
        torques = [0.0]
        thrust_commands = [0.0]
        torque_commands = [0.0]
        estimated_states = []
        estimator_times = []
        estimator_nis = []
        estimator_nees = []
        elapsed = 0.0
        next_control = 0.0
        actuator_state = ActuatorState()
        thrust_command = torque_command = 0.0
        landed = False
        while elapsed < self.duration and state.h > 0.0:
            if elapsed + 1e-10 >= next_control:
                estimate = self.estimator.estimate(
                    state,
                    cfg.control_dt,
                    thrust=actuator_state.thrust,
                    torque=actuator_state.torque,
                )
                if estimated_states:
                    estimated_states[-1] = estimate.as_array()
                else:
                    estimated_states.append(estimate.as_array())
                if (
                    self.estimator.last_nis is not None
                    and self.estimator.last_nees is not None
                ):
                    estimator_times.append(elapsed)
                    estimator_nis.append(self.estimator.last_nis)
                    estimator_nees.append(self.estimator.last_nees)
                thrust_command, torque_command = self.controller.control(
                    estimate, cfg.control_dt, actuator_state
                )
                thrust_command = float(np.clip(thrust_command, 0.0, cfg.max_thrust))
                torque_command = float(
                    np.clip(torque_command, -cfg.max_torque, cfg.max_torque)
                )
                next_control += cfg.control_dt
            step = min(cfg.physics_dt, self.duration - elapsed)
            actuator_state, applied = self.actuator_model.advance(
                actuator_state, thrust_command, torque_command, step
            )
            state = self.model.rk4_step(
                state, applied.thrust, applied.torque, step, self.disturbance_accel
            )
            elapsed += step
            if state.h <= 0.0:
                state.h = 0.0
                landed = True
            times.append(elapsed)
            states.append(state.as_array())
            thrusts.append(applied.thrust)
            torques.append(applied.torque)
            thrust_commands.append(thrust_command)
            torque_commands.append(torque_command)
            estimated_states.append(estimate.as_array())
            if state.mass <= cfg.dry_mass and state.vh < 0 and state.h < 50:
                break
        return SimulationResult(
            np.asarray(times),
            np.asarray(states),
            np.asarray(thrusts),
            np.asarray(torques),
            landed,
            perf_counter() - start_time,
            np.asarray(thrust_commands),
            np.asarray(torque_commands),
            np.asarray(estimated_states),
            np.asarray(estimator_times),
            np.asarray(estimator_nis),
            np.asarray(estimator_nees),
            int(getattr(self.controller, "solver_call_count", 0)),
            int(getattr(self.controller, "solver_failure_count", 0)),
            int(getattr(self.controller, "safety_fallback_count", 0)),
            float(getattr(self.controller, "solver_time_total_s", 0.0)),
            float(getattr(self.controller, "solver_max_time_s", 0.0)),
        )
