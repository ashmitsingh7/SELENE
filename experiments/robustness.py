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
    "adaptive-mpc": lambda config: MPCController(config, adaptive=True),
}


def run_robustness(
    controller_name: str = "pid",
    runs: int = 20,
    duration: float = 180.0,
    sensor_noise: float = 1.0,
    seed: int = 0,
    config: LanderConfig | None = None,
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
        ).run()
        records.append(
            {
                "run": run_index,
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
            landing_failure_reasons(records[-1])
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
