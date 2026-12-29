import csv
from pathlib import Path
from typing import Literal

from controllers.lqr_controller import LQRController
from controllers.mpc_controller import MPCController
from controllers.pid_controller import PIDController
from dynamics.lander_model import LanderConfig, LanderState
from experiments.metrics import calculate_metrics
from simulation.simulation_runner import SimulationResult, SimulationRunner


def run_nominal_comparison(
    config: LanderConfig,
    duration: float,
    sensor_noise: float,
    seed: int,
    existing_result: SimulationResult,
    existing_controller: str,
    plant_model: Literal["selene", "apollo-polar"] = "apollo-polar",
) -> list[dict[str, str | float | bool]]:
    rows = []
    for name, make_controller in (
        ("pid", PIDController),
        ("lqr", LQRController),
        ("mpc", MPCController),
        ("safe-mpc", lambda config: MPCController(config, constrained=True)),
    ):
        if name == existing_controller:
            result = existing_result
        else:
            result = SimulationRunner(
                make_controller(config),
                config,
                LanderState(mass=config.initial_mass),
                duration,
                sensor_noise,
                seed,
                plant_model=plant_model,
            ).run()
        rows.append(
            {
                "controller": name,
                "plant_model": plant_model,
                **calculate_metrics(result, config),
            }
        )
    return rows


def run_comparison(
    config: LanderConfig | None = None,
    duration: float = 180.0,
    sensor_noise: float = 0.0,
    seed: int = 0,
    plant_model: Literal["selene", "apollo-polar"] = "apollo-polar",
) -> list[dict[str, str | float | bool]]:
    config = config or LanderConfig()
    scenarios = {
        "nominal": LanderState(mass=config.initial_mass),
        "lateral_drift": LanderState(
            x=250.0, h=1000.0, vx=15.0, vh=-30.0, mass=config.initial_mass
        ),
        "lower_altitude": LanderState(
            x=50.0, h=400.0, vx=-5.0, vh=-18.0, mass=config.initial_mass
        ),
    }
    rows = []
    for scenario, initial_state in scenarios.items():
        for name, make_controller in (
            ("pid", PIDController),
            ("lqr", LQRController),
            ("mpc", MPCController),
            ("safe-mpc", lambda cfg: MPCController(cfg, constrained=True)),
            ("adaptive-mpc", lambda cfg: MPCController(cfg, adaptive=True)),
        ):
            result = SimulationRunner(
                make_controller(config),
                config,
                initial_state,
                duration,
                sensor_noise,
                seed,
                plant_model=plant_model,
            ).run()
            rows.append(
                {
                    "scenario": scenario,
                    "controller": name,
                    "plant_model": plant_model,
                    **calculate_metrics(result, config),
                }
            )
    return rows


def write_comparison_csv(
    rows: list[dict[str, str | float | bool]], path: str | Path
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
