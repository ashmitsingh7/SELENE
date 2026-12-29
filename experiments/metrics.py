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


def landing_failure_reasons(metrics: dict[str, float | bool]) -> list[str]:
    failures = []
    if not metrics["landed"]:
        failures.append("no_surface_contact")
    else:
        failures.extend(
            name
            for name, limit in SAFE_LANDING_LIMITS.items()
            if float(metrics[name]) > limit
        )
    return failures


def calculate_metrics(result: SimulationResult, config: LanderConfig) -> dict[str, float | bool]:
    final = result.final_state
    fuel_used = max(0.0, result.states[0, 6] - final.mass)
    metrics: dict[str, float | bool] = {
        "landed": result.landed,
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
    }
    metrics["safe"] = not landing_failure_reasons(metrics)
    return metrics
