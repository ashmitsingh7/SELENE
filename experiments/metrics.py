import numpy as np

from dynamics.lander_model import LanderConfig
from simulation.simulation_runner import SimulationResult


SAFE_LANDING_LIMITS = {
    "landing_error_m": 10.0,
    "touchdown_vertical_speed_mps": 3.0,
    "touchdown_horizontal_speed_mps": 2.0,
    "touchdown_attitude_rad": 0.15,
    "touchdown_rate_rad_s": 0.25,
}


def landing_failure_reasons(
    metrics: dict[str, str | float | bool], config: LanderConfig | None = None
) -> list[str]:
    failures = []
    if not metrics["landed"]:
        failures.append("no_surface_contact")
    else:
        limits = SAFE_LANDING_LIMITS.copy()
        if config is not None:
            limits["touchdown_vertical_speed_mps"] = (
                config.touchdown_vertical_speed_limit_mps
            )
            limits["touchdown_horizontal_speed_mps"] = (
                config.touchdown_horizontal_speed_limit_mps
            )
        failures.extend(
            name
            for name, limit in limits.items()
            if float(metrics[name]) > limit
        )
    return failures


def calculate_metrics(
    result: SimulationResult, config: LanderConfig
) -> dict[str, str | float | bool]:
    final = result.final_state
    fuel_used = max(0.0, result.states[0, 6] - final.mass)
    metrics: dict[str, str | float | bool] = {
        "landed": result.landed,
        "vehicle_profile": config.profile_name,
        "initial_mass_kg": float(result.states[0, 6]),
        "touchdown_vertical_speed_limit_mps": (
            config.touchdown_vertical_speed_limit_mps
        ),
        "touchdown_horizontal_speed_limit_mps": (
            config.touchdown_horizontal_speed_limit_mps
        ),
        "landing_error_m": abs(final.x - config.target_x),
        "touchdown_vertical_speed_mps": abs(final.vh),
        "touchdown_horizontal_speed_mps": abs(final.vx),
        "touchdown_attitude_rad": abs(final.theta),
        "touchdown_rate_rad_s": abs(final.omega),
        "fuel_used_kg": fuel_used,
        "max_thrust_n": float(result.thrust.max(initial=0.0)),
        "max_thrust_command_n": float(result.thrust_command.max(initial=0.0)),
        "max_torque_nm": float(np.max(np.abs(result.torque), initial=0.0)),
        "flight_time_s": float(result.time[-1]),
        "computation_time_s": result.computation_time_s,
        "mean_nis": float(result.estimator_nis.mean()) if result.estimator_nis.size else 0.0,
        "mean_nees": (
            float(result.estimator_nees.mean()) if result.estimator_nees.size else 0.0
        ),
        "solver_call_count": result.solver_call_count,
        "solver_failure_count": result.solver_failure_count,
        "safety_fallback_count": result.safety_fallback_count,
        "solver_failure_rate": (
            result.solver_failure_count / result.solver_call_count
            if result.solver_call_count
            else 0.0
        ),
        "solver_mean_time_s": (
            result.solver_time_total_s / result.solver_call_count
            if result.solver_call_count
            else 0.0
        ),
        "solver_max_time_s": result.solver_max_time_s,
    }
    metrics["safe"] = not landing_failure_reasons(metrics, config)
    return metrics
