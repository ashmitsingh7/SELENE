import json
from pathlib import Path

from dynamics.lander_model import LanderConfig
from experiments.metrics import calculate_metrics
from simulation.simulation_runner import SimulationResult


def save_dashboard(
    result: SimulationResult,
    config: LanderConfig,
    controller: str,
    output_path: str | Path,
    comparison: list[dict[str, str | float | bool]] | None = None,
    sensor_noise: float = 0.0,
    plant_model: str = "apollo-polar",
) -> Path:
    """Write a browser replay with synchronized state and actuator telemetry."""
    template_path = Path(__file__).with_name("dashboard.html")
    template = template_path.read_text(encoding="utf-8")
    flight = {
        "controller": controller,
        "plant_model": plant_model,
        "vehicle_profile": config.profile_name,
        "initial_mass": config.initial_mass,
        "landing_site": (
            {
                "latitude_deg": config.landing_site_latitude_deg,
                "longitude_deg": config.landing_site_longitude_deg,
            }
            if config.landing_site_latitude_deg is not None
            else None
        ),
        "touchdown_limits": {
            "vertical_speed_mps": config.touchdown_vertical_speed_limit_mps,
            "horizontal_speed_mps": config.touchdown_horizontal_speed_limit_mps,
        },
        "sensor_noise": sensor_noise,
        "target_x": config.target_x,
        "gravity": config.gravity,
        "max_thrust": config.max_thrust,
        "time": result.time.tolist(),
        "states": result.states.tolist(),
        "estimates": result.estimated_states.tolist(),
        "thrust": result.thrust.tolist(),
        "thrust_command": result.thrust_command.tolist(),
        "torque": result.torque.tolist(),
        "torque_command": result.torque_command.tolist(),
        "estimator_time": result.estimator_time.tolist(),
        "estimator_nis": result.estimator_nis.tolist(),
        "estimator_nees": result.estimator_nees.tolist(),
        "metrics": calculate_metrics(result, config),
        "comparison": comparison or [],
    }
    encoded = json.dumps(flight, allow_nan=False, separators=(",", ":"))
    encoded = encoded.replace("</", "<\\/")
    html = template.replace("__FLIGHT_DATA__", encoded)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html, encoding="utf-8")
    return destination
