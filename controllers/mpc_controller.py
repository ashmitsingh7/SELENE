import warnings

import numpy as np
from scipy.optimize import minimize

from dynamics.actuator_model import ActuatorModel, ActuatorState
from dynamics.lander_model import LanderConfig, LanderModel, LanderState
from guidance.landing_guidance import LandingGuidance


class MPCController:
    """Nonlinear receding-horizon controller over bounded thrust and torque."""

    name = "adaptive-mpc"

    def __init__(
        self,
        config: LanderConfig,
        horizon: int = 10,
        adaptive: bool = False,
        prediction_dt: float = 0.3,
        solve_interval: float = 0.5,
    ):
        if horizon < 2 or prediction_dt <= 0 or solve_interval <= 0:
            raise ValueError("MPC horizon and time intervals must be positive (horizon >= 2).")
        self.config = config
        self.model = LanderModel(config)
        self.actuator_model = ActuatorModel(config)
        self.horizon = horizon
        self.adaptive = adaptive
        self.name = "adaptive-mpc" if adaptive else "mpc"
        self.prediction_dt = prediction_dt
        self.solve_interval = solve_interval
        self.guidance = LandingGuidance(config)
        self.last_solution = np.zeros((horizon, 2))
        self.last_solver_success: bool | None = None
        self._has_plan = False
        self._held_action: tuple[float, float] | None = None
        self._time_since_solve = 0.0

    def reset(self) -> None:
        self.last_solution.fill(0.0)
        self.last_solver_success = None
        self._has_plan = False
        self._held_action = None
        self._time_since_solve = 0.0

    def _horizon(self, altitude: float) -> int:
        if not self.adaptive:
            return self.horizon
        return int(np.clip(6 + altitude / 200.0, 6, self.horizon))

    def _initial_guess(self, state: LanderState, horizon: int) -> np.ndarray:
        if self._has_plan:
            guess = np.vstack([self.last_solution[1:], self.last_solution[-1:]])
            if len(guess) >= horizon:
                return guess[:horizon].copy()
            return np.vstack([guess, np.repeat(guess[-1:], horizon - len(guess), axis=0)])

        command = self.guidance.command(state)
        torque = 1800.0 * (command.desired_theta - state.theta) - 6000.0 * state.omega
        normalized = np.array(
            [
                np.clip(command.thrust / self.config.max_thrust, 0.0, 1.0),
                np.clip(torque / self.config.max_torque, -1.0, 1.0),
            ]
        )
        return np.tile(normalized, (horizon, 1))

    def _predict(
        self,
        state: LanderState,
        normalized_controls: np.ndarray,
        actuators: ActuatorState,
    ) -> tuple[LanderState, ActuatorState]:
        next_actuators, applied = self.actuator_model.advance(
            actuators,
            normalized_controls[0] * self.config.max_thrust,
            normalized_controls[1] * self.config.max_torque,
            self.prediction_dt,
        )
        predicted = self.model.rk4_step(
            state, applied.thrust, applied.torque, self.prediction_dt
        )
        return predicted, next_actuators

    def _objective(
        self,
        flat_controls: np.ndarray,
        state: LanderState,
        horizon: int,
        actuators: ActuatorState,
    ) -> float:
        controls = flat_controls.reshape(horizon, 2)
        predicted = LanderState.from_array(state.as_array())
        predicted_actuators = actuators
        initial_altitude = max(state.h, 0.0)
        initial_descent_rate = min(15.0, np.sqrt(1.3 * initial_altitude))
        cost = 0.0
        previous = controls[0]

        for index, control in enumerate(controls):
            predicted, predicted_actuators = self._predict(
                predicted, control, predicted_actuators
            )
            altitude = max(predicted.h, 0.0)
            desired_vh = -min(15.0, np.sqrt(1.3 * altitude))
            desired_vx = float(
                np.clip(-0.1 * (predicted.x - self.config.target_x), -12.0, 12.0)
            )
            desired_h = max(
                initial_altitude - initial_descent_rate * (index + 1) * self.prediction_dt,
                0.0,
            )
            cost += (
                0.025 * (predicted.x - self.config.target_x) ** 2
                + 1.4 * (predicted.vx - desired_vx) ** 2
                + 0.04 * (predicted.h - desired_h) ** 2
                + 3.0 * (predicted.vh - desired_vh) ** 2
                + 0.15 * predicted.theta**2
                + 0.4 * predicted.omega**2
                + 0.02 * (state.mass - predicted.mass)
                + 0.02 * control[0] ** 2
                + 0.01 * control[1] ** 2
                + 0.12 * np.sum((control - previous) ** 2)
            )
            if predicted.h < 0.0:
                cost += 1000.0 * predicted.h**2
            previous = control

        cost += (
            0.25 * (predicted.x - self.config.target_x) ** 2
            + 5.0 * predicted.vx**2
            + 0.25
            * (
                predicted.h
                - max(
                    initial_altitude
                    - initial_descent_rate * horizon * self.prediction_dt,
                    0.0,
                )
            )
            ** 2
            + 10.0 * predicted.vh**2
            + 12.0 * predicted.theta**2
            + 2.0 * predicted.omega**2
        )
        return float(cost)

    def control(
        self,
        state: LanderState,
        dt: float,
        actuators: ActuatorState | None = None,
    ) -> tuple[float, float]:
        self._time_since_solve += dt
        if self._held_action is not None and self._time_since_solve < self.solve_interval:
            return self._held_action

        self._time_since_solve = 0.0
        actuators = actuators or ActuatorState()
        horizon = self._horizon(max(state.h, 0.0))
        initial = self._initial_guess(state, horizon)
        bounds = [(0.0, 1.0), (-1.0, 1.0)] * horizon
        result = minimize(
            self._objective,
            initial.ravel(),
            args=(state, horizon, actuators),
            method="SLSQP",
            bounds=bounds,
            options={"maxiter": 18, "ftol": 2e-3, "disp": False},
        )
        baseline_cost = self._objective(initial.ravel(), state, horizon, actuators)
        candidate_finite = np.isfinite(result.fun) and np.all(np.isfinite(result.x))
        improved = bool(candidate_finite and result.fun <= baseline_cost)
        usable = bool(candidate_finite and (result.success or improved))
        self.last_solver_success = bool(result.success and candidate_finite)
        if usable:
            controls = result.x.reshape(horizon, 2)
        else:
            controls = initial
        if not result.success or not candidate_finite:
            disposition = (
                "accepting its improved feasible iterate"
                if improved
                else "using its shifted prior plan"
                if self._has_plan
                else "using the guidance seed"
            )
            warnings.warn(
                f"MPC optimizer did not converge ({result.message}); {disposition}.",
                RuntimeWarning,
                stacklevel=2,
            )

        if len(controls) < self.horizon:
            controls = np.vstack(
                [controls, np.repeat(controls[-1:], self.horizon - len(controls), axis=0)]
            )
        self.last_solution = controls[: self.horizon].copy()
        self._has_plan = usable
        self._held_action = (
            float(controls[0, 0] * self.config.max_thrust),
            float(controls[0, 1] * self.config.max_torque),
        )
        return self._held_action
