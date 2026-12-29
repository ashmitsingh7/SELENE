from typing import Literal

import numpy as np

from controllers.lqr_controller import LQRController
from controllers.mpc_controller import MPCController
from controllers.pid_controller import PIDController
from dynamics.lander_model import LanderConfig, LanderState
from experiments.metrics import calculate_metrics, landing_failure_reasons
from simulation.simulation_runner import SimulationRunner


CONTROLLERS = {
    "pid": PIDController,
    "lqr": LQRController,
    "mpc": MPCController,
    "safe-mpc": lambda config: MPCController(config, constrained=True),
    "adaptive-mpc": lambda config: MPCController(config, adaptive=True),
}


def run_robustness(
    controller_name: str = "pid",
    runs: int = 20,
    duration: float = 180.0,
    sensor_noise: float = 1.0,
    seed: int = 0,
    config: LanderConfig | None = None,
    plant_model: Literal["selene", "apollo-polar"] = "apollo-polar",
) -> dict:
    if controller_name not in CONTROLLERS:
        raise ValueError(f"Unknown controller: {controller_name}")
    if runs < 1:
        raise ValueError("runs must be at least 1")

    config = config or LanderConfig()
    rng = np.random.default_rng(seed)
    records = []
    for run_index in range(runs):
        initial = LanderState(
            x=float(rng.uniform(150.0, 250.0)),
            h=float(rng.uniform(800.0, 1200.0)),
            vx=float(rng.uniform(5.0, 15.0)),
            vh=float(rng.uniform(-35.0, -25.0)),
            theta=float(rng.uniform(-np.deg2rad(15.0), np.deg2rad(15.0))),
            mass=config.initial_mass,
        )
        disturbance = (
            float(rng.uniform(-0.03, 0.03)),
            float(rng.uniform(-0.03, 0.03)),
        )
        result = SimulationRunner(
            CONTROLLERS[controller_name](config),
            config,
            initial,
            duration,
            sensor_noise,
            seed + run_index,
            disturbance,
            plant_model,
        ).run()
        records.append(
            {
                "run": run_index,
                "controller": controller_name,
                "plant_model": plant_model,
                "initial_x_m": initial.x,
                "initial_altitude_m": initial.h,
                "initial_vx_mps": initial.vx,
                "initial_vh_mps": initial.vh,
                "disturbance_ax_mps2": disturbance[0],
                "disturbance_az_mps2": disturbance[1],
                **calculate_metrics(result, config),
                "failure_reasons": "",
            }
        )
        records[-1]["failure_reasons"] = ";".join(
            landing_failure_reasons(records[-1], config)
        )

    numeric_metrics = [
        "landing_error_m",
        "touchdown_vertical_speed_mps",
        "touchdown_horizontal_speed_mps",
        "touchdown_attitude_rad",
        "touchdown_rate_rad_s",
        "fuel_used_kg",
        "computation_time_s",
    ]
    summary = {
        "controller": controller_name,
        "plant_model": plant_model,
        "vehicle_profile": config.profile_name,
        "runs": runs,
        "safe_landing_rate": float(np.mean([record["safe"] for record in records])),
        "landing_rate": float(np.mean([record["landed"] for record in records])),
        "p95_landing_error_m": float(
            np.percentile([record["landing_error_m"] for record in records], 95)
        ),
        "safe_landing_rate_wilson_95": _wilson_interval(
            sum(bool(record["safe"]) for record in records), runs
        ),
        "failure_counts": {
            reason: sum(
                reason in str(record["failure_reasons"]).split(";")
                for record in records
            )
            for reason in (
                "no_surface_contact",
                "landing_error_m",
                "touchdown_vertical_speed_mps",
                "touchdown_horizontal_speed_mps",
                "touchdown_attitude_rad",
                "touchdown_rate_rad_s",
            )
        },
        "mean_metrics": {
            metric: float(np.mean([record[metric] for record in records]))
            for metric in numeric_metrics
        },
    }
    return {"summary": summary, "runs": records}


def run_paired_robustness(
    runs: int = 20,
    duration: float = 180.0,
    sensor_noise: float = 1.0,
    seed: int = 0,
    config: LanderConfig | None = None,
    plant_model: Literal["selene", "apollo-polar"] = "apollo-polar",
) -> dict:
    if runs < 1:
        raise ValueError("runs must be at least 1")
    if not np.isfinite(sensor_noise) or sensor_noise < 0:
        raise ValueError("sensor_noise must be finite and non-negative")

    config = config or LanderConfig()
    rng = np.random.default_rng(seed)
    records = []
    for run_index in range(runs):
        initial = LanderState(
            x=float(rng.uniform(150.0, 250.0)),
            h=float(rng.uniform(800.0, 1200.0)),
            vx=float(rng.uniform(5.0, 15.0)),
            vh=float(rng.uniform(-35.0, -25.0)),
            theta=float(rng.uniform(-np.deg2rad(15.0), np.deg2rad(15.0))),
            mass=config.initial_mass,
        )
        disturbance = (
            float(rng.uniform(-0.03, 0.03)),
            float(rng.uniform(-0.03, 0.03)),
        )
        for name, make_controller in CONTROLLERS.items():
            result = SimulationRunner(
                make_controller(config),
                config,
                initial,
                duration,
                sensor_noise,
                seed + run_index,
                disturbance,
                plant_model,
            ).run()
            metrics = calculate_metrics(result, config)
            records.append(
                {
                    "run": run_index,
                    "controller": name,
                    "plant_model": plant_model,
                    "initial_x_m": initial.x,
                    "initial_altitude_m": initial.h,
                    "initial_vx_mps": initial.vx,
                    "initial_vh_mps": initial.vh,
                    "initial_attitude_rad": initial.theta,
                    "disturbance_ax_mps2": disturbance[0],
                    "disturbance_az_mps2": disturbance[1],
                    **metrics,
                    "failure_reasons": ";".join(
                        landing_failure_reasons(metrics, config)
                    ),
                }
            )

    by_controller = {
        name: [record for record in records if record["controller"] == name]
        for name in CONTROLLERS
    }
    summary = {}
    for name, controller_records in by_controller.items():
        safe_count = sum(bool(record["safe"]) for record in controller_records)
        summary[name] = {
            "runs": runs,
            "safe_landing_rate": safe_count / runs,
            "safe_landing_rate_wilson_95": _wilson_interval(safe_count, runs),
            "landing_rate": float(np.mean([record["landed"] for record in controller_records])),
            "p95_landing_error_m": float(
                np.percentile(
                    [record["landing_error_m"] for record in controller_records], 95
                )
            ),
            "mean_landing_error_m": float(
                np.mean([record["landing_error_m"] for record in controller_records])
            ),
            "mean_touchdown_vertical_speed_mps": float(
                np.mean(
                    [
                        record["touchdown_vertical_speed_mps"]
                        for record in controller_records
                    ]
                )
            ),
            "mean_fuel_used_kg": float(
                np.mean([record["fuel_used_kg"] for record in controller_records])
            ),
            "mean_computation_time_s": float(
                np.mean(
                    [record["computation_time_s"] for record in controller_records]
                )
            ),
            "mean_solver_failure_rate": float(
                np.mean(
                    [record["solver_failure_rate"] for record in controller_records]
                )
            ),
            "mean_safety_fallback_count": float(
                np.mean(
                    [record["safety_fallback_count"] for record in controller_records]
                )
            ),
            "p95_solver_time_s": float(
                np.percentile(
                    [record["solver_max_time_s"] for record in controller_records], 95
                )
            ),
            "mean_nis": float(np.mean([record["mean_nis"] for record in controller_records])),
            "mean_nees": float(np.mean([record["mean_nees"] for record in controller_records])),
            "failure_counts": {
                reason: sum(
                    reason in str(record["failure_reasons"]).split(";")
                    for record in controller_records
                )
                for reason in (
                    "no_surface_contact",
                    "landing_error_m",
                    "touchdown_vertical_speed_mps",
                    "touchdown_horizontal_speed_mps",
                    "touchdown_attitude_rad",
                    "touchdown_rate_rad_s",
                )
            },
        }
    baseline = by_controller["mpc"]
    summary["paired_delta_vs_mpc"] = {
        name: {
            "safe_landing_rate": summary[name]["safe_landing_rate"]
            - summary["mpc"]["safe_landing_rate"],
            "mean_landing_error_m": float(
                np.mean(
                    [
                        candidate["landing_error_m"] - reference["landing_error_m"]
                        for candidate, reference in zip(
                            by_controller[name], baseline, strict=True
                        )
                    ]
                )
            ),
            "mean_fuel_used_kg": float(
                np.mean(
                    [
                        candidate["fuel_used_kg"] - reference["fuel_used_kg"]
                        for candidate, reference in zip(
                            by_controller[name], baseline, strict=True
                        )
                    ]
                )
            ),
        }
        for name in CONTROLLERS
    }
    return {
        "summary": {
            "plant_model": plant_model,
            "vehicle_profile": config.profile_name,
            **summary,
        },
        "runs": records,
    }


def _wilson_interval(successes: int, trials: int, z_score: float = 1.96) -> list[float]:
    rate = successes / trials
    denominator = 1 + z_score**2 / trials
    center = (rate + z_score**2 / (2 * trials)) / denominator
    margin = (
        z_score
        * np.sqrt(rate * (1 - rate) / trials + z_score**2 / (4 * trials**2))
        / denominator
    )
    return [float(max(0.0, center - margin)), float(min(1.0, center + margin))]
