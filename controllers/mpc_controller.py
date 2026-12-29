import warnings
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from dynamics.actuator_model import ActuatorModel, ActuatorState
from dynamics.lander_model import LanderConfig, LanderModel, LanderState
from guidance.landing_guidance import LandingGuidance


class _SolverTimeLimit(Exception):
    pass


class MPCController:
    """Nonlinear receding-horizon controller over bounded thrust and torque."""

    name = "adaptive-mpc"

    def __init__(
        self,
        config: LanderConfig,
        horizon: int | None = None,
        adaptive: bool = False,
        prediction_dt: float | None = None,
        solve_interval: float = 0.5,
        constrained: bool = False,
        solver_maxiter: int | None = None,
        solver_time_budget_s: float | None = None,
    ):
        horizon = horizon if horizon is not None else (4 if constrained else 10)
        prediction_dt = (
            prediction_dt if prediction_dt is not None else (0.75 if constrained else 0.3)
        )
        solver_maxiter = (
            solver_maxiter if solver_maxiter is not None else (8 if constrained else 18)
        )
        solver_time_budget_s = (
            solver_time_budget_s
            if solver_time_budget_s is not None
            else (0.15 if constrained else 0.45)
        )
        if (
            horizon < 2
            or prediction_dt <= 0
            or solve_interval <= 0
            or solver_maxiter < 1
            or not np.isfinite(solver_time_budget_s)
            or solver_time_budget_s <= 0
        ):
            raise ValueError(
                "MPC horizon must be >= 2, solver iterations and time budget positive."
            )
        self.config = config
        self.model = LanderModel(config)
        self.actuator_model = ActuatorModel(config)
        self.horizon = horizon
        self.adaptive = adaptive
        self.constrained = constrained
        self.name = (
            "adaptive-mpc" if adaptive else "safe-mpc" if constrained else "mpc"
        )
        self.prediction_dt = prediction_dt
        self.solve_interval = solve_interval
        self.solver_maxiter = solver_maxiter
        self.solver_time_budget_s = solver_time_budget_s
        self.guidance = LandingGuidance(config)
        self.last_solution = np.zeros((horizon, 2))
        self.last_solver_success: bool | None = None
        self.last_solver_time_s = 0.0
        self.solver_call_count = 0
        self.solver_failure_count = 0
        self.safety_fallback_count = 0
        self.solver_time_total_s = 0.0
        self.solver_max_time_s = 0.0
        self._has_plan = False
        self._held_action: tuple[float, float] | None = None
        self._time_since_solve = 0.0

    def reset(self) -> None:
        self.last_solution.fill(0.0)
        self.last_solver_success = None
        self.last_solver_time_s = 0.0
        self.solver_call_count = 0
        self.solver_failure_count = 0
        self.safety_fallback_count = 0
        self.solver_time_total_s = 0.0
        self.solver_max_time_s = 0.0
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

    def _safety_constraints(
        self,
        flat_controls: np.ndarray,
        state: LanderState,
        horizon: int,
        actuators: ActuatorState,
    ) -> np.ndarray:
        controls = flat_controls.reshape(horizon, 2)
        predicted = LanderState.from_array(state.as_array())
        predicted_actuators = actuators
        constraints = []
        for control in controls:
            predicted, predicted_actuators = self._predict(
                predicted, control, predicted_actuators
            )
            altitude = max(predicted.h, 0.0)
            mass = max(predicted.mass, self.config.dry_mass)
            vertical_braking = max(
                0.0,
                self.config.max_thrust * np.cos(self.config.max_tilt) / mass
                - self.config.gravity,
            )
            lateral_braking = (
                self.config.max_thrust * np.sin(self.config.max_tilt) / mass
            )
            vertical_speed_limit = np.sqrt(2.0 * vertical_braking * altitude)
            lateral_speed_limit = np.sqrt(2.0 * lateral_braking * altitude)
            constraints.extend(
                (
                    predicted.h,
                    predicted.vh + vertical_speed_limit,
                    lateral_speed_limit - predicted.vx,
                    lateral_speed_limit + predicted.vx,
                )
            )
        return np.asarray(constraints)

    def _safety_fallback(self, state: LanderState) -> tuple[float, float]:
        command = self.guidance.command(state)
        desired_theta = command.desired_theta
        torque = 1800.0 * (desired_theta - state.theta) - 6000.0 * state.omega
        return (
            command.thrust,
            float(np.clip(torque, -self.config.max_torque, self.config.max_torque)),
        )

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
        solve_started = perf_counter()
        self.solver_call_count += 1

        def check_deadline(_controls: np.ndarray) -> None:
            if perf_counter() - solve_started > self.solver_time_budget_s:
                raise _SolverTimeLimit

        try:
            result = minimize(
                self._objective,
                initial.ravel(),
                args=(state, horizon, actuators),
                method="SLSQP",
                bounds=bounds,
                constraints=(
                    [
                        {
                            "type": "ineq",
                            "fun": self._safety_constraints,
                            "args": (state, horizon, actuators),
                        }
                    ]
                    if self.constrained
                    else ()
                ),
                callback=check_deadline,
                options={
                    "maxiter": self.solver_maxiter,
                    "ftol": 2e-3,
                    "disp": False,
                },
            )
        except _SolverTimeLimit:
            self.last_solver_success = False
            self.last_solver_time_s = perf_counter() - solve_started
            self.solver_time_total_s += self.last_solver_time_s
            self.solver_max_time_s = max(
                self.solver_max_time_s, self.last_solver_time_s
            )
            self.solver_failure_count += 1
            warning_text = (
                f"MPC solver exceeded its {self.solver_time_budget_s:.3f} s budget."
            )
            if self.constrained:
                self._has_plan = False
                self.safety_fallback_count += 1
                self._held_action = self._safety_fallback(state)
                warning_text += " Using its safety fallback."
            else:
                self._held_action = (
                    float(initial[0, 0] * self.config.max_thrust),
                    float(initial[0, 1] * self.config.max_torque),
                )
                self._has_plan = False
                warning_text += " Using the shifted prior plan or guidance seed."
            warnings.warn(warning_text, RuntimeWarning, stacklevel=2)
            return self._held_action
        self.last_solver_time_s = perf_counter() - solve_started
        self.solver_time_total_s += self.last_solver_time_s
        self.solver_max_time_s = max(self.solver_max_time_s, self.last_solver_time_s)
        baseline_cost = self._objective(initial.ravel(), state, horizon, actuators)
        candidate_finite = np.isfinite(result.fun) and np.all(np.isfinite(result.x))
        feasible = bool(
            not self.constrained
            or (
                candidate_finite
                and np.min(
                    self._safety_constraints(result.x, state, horizon, actuators)
                )
                >= -1e-2
            )
        )
        improved = bool(candidate_finite and feasible and result.fun <= baseline_cost)
        usable = bool(
            candidate_finite
            and feasible
            and (result.success or improved or self.constrained)
        )
        self.last_solver_success = bool(result.success and candidate_finite and feasible)
        if not self.last_solver_success:
            self.solver_failure_count += 1
        if usable:
            controls = result.x.reshape(horizon, 2)
        else:
            controls = initial
        if not result.success or not candidate_finite or not feasible:
            if self.constrained and not usable:
                disposition = "using its safety fallback"
            elif self.constrained and usable:
                disposition = "accepting its feasible constrained iterate"
            elif improved:
                disposition = "accepting its improved feasible iterate"
            elif self._has_plan:
                disposition = "using its shifted prior plan"
            else:
                disposition = "using the guidance seed"
            warnings.warn(
                f"MPC optimizer did not converge ({result.message}); {disposition}.",
                RuntimeWarning,
                stacklevel=2,
            )
        if self.constrained and not usable:
            self.safety_fallback_count += 1
            self._has_plan = False
            self._held_action = self._safety_fallback(state)
            return self._held_action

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
