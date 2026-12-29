import argparse
import json

from controllers.lqr_controller import LQRController
from controllers.mpc_controller import MPCController
from controllers.pid_controller import PIDController
from dynamics.lander_model import LanderConfig, LanderState
from experiments.controller_comparison import (
    run_comparison,
    run_nominal_comparison,
    write_comparison_csv,
)
from experiments.metrics import calculate_metrics
from experiments.plot_results import save_plots
from experiments.robustness import run_robustness
from simulation.simulation_runner import SimulationRunner
from visualisation.dashboard import save_dashboard


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SELENE lunar landing simulation.")
    parser.add_argument("--controller", choices=["pid", "lqr", "mpc", "adaptive-mpc"], default="pid")
    parser.add_argument("--duration", type=float, default=180.0)
    parser.add_argument(
        "--sensor-noise",
        type=float,
        default=None,
        help="Scale per-channel sensor noise (0=noiseless; 1=nominal profile).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot-dir", default="outputs")
    parser.add_argument("--dashboard", help="Write interactive standalone HTML flight replay.")
    parser.add_argument("--compare", action="store_true", help="Run controller/scenario comparison and write CSV.")
    parser.add_argument("--robustness-runs", type=int, default=0, help="Run seeded disturbance/noise trials.")
    args = parser.parse_args()

    if args.compare and args.robustness_runs:
        parser.error("--compare and --robustness-runs cannot be used together.")
    if args.robustness_runs < 0:
        parser.error("--robustness-runs must be non-negative.")

    sensor_noise = 0.0 if args.sensor_noise is None else args.sensor_noise
    config = LanderConfig()
    if args.compare:
        rows = run_comparison(config, args.duration, sensor_noise, args.seed)
        csv_path = f"{args.plot_dir}/controller_comparison.csv"
        write_comparison_csv(rows, csv_path)
        print(json.dumps(rows, indent=2))
        print(f"Comparison results written to {csv_path}")
        return

    if args.robustness_runs:
        evaluation = run_robustness(
            args.controller,
            args.robustness_runs,
            args.duration,
            1.0 if args.sensor_noise is None else sensor_noise,
            args.seed,
            config,
        )
        csv_path = f"{args.plot_dir}/robustness.csv"
        write_comparison_csv(evaluation["runs"], csv_path)
        print(json.dumps(evaluation["summary"], indent=2))
        print(f"Robustness results written to {csv_path}")
        return

    initial = LanderState()
    controllers = {
        "pid": PIDController(config),
        "lqr": LQRController(config),
        "mpc": MPCController(config),
        "adaptive-mpc": MPCController(config, adaptive=True),
    }
    result = SimulationRunner(
        controllers[args.controller],
        config,
        initial,
        args.duration,
        sensor_noise,
        args.seed,
    ).run()
    print(json.dumps(calculate_metrics(result, config), indent=2))
    save_plots(result, args.plot_dir)
    print(f"Telemetry plot written to {args.plot_dir}/landing_telemetry.png")
    if args.dashboard:
        comparison = run_nominal_comparison(
            config,
            args.duration,
            sensor_noise,
            args.seed,
            result,
            args.controller,
        )
        dashboard_path = save_dashboard(
            result,
            config,
            controllers[args.controller].name,
            args.dashboard,
            comparison,
        )
        print(f"Interactive flight replay written to {dashboard_path}")


if __name__ == "__main__":
    main()
