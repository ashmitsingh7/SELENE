import argparse
import json

from controllers.lqr_controller import LQRController
from controllers.mpc_controller import MPCController
from controllers.pid_controller import PIDController
from dynamics.lander_model import LanderState
from dynamics.mission_profiles import make_mission_profile
from experiments.controller_comparison import (
    run_comparison,
    run_nominal_comparison,
    write_comparison_csv,
)
from experiments.metrics import calculate_metrics
from experiments.plot_results import save_plots
from experiments.robustness import run_paired_robustness, run_robustness
from simulation.simulation_runner import SimulationRunner
from visualisation.dashboard import save_dashboard
from visualisation.video_demo import save_demo_gif


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SELENE lunar landing simulation.")
    parser.add_argument(
        "--controller",
        choices=["pid", "lqr", "mpc", "safe-mpc", "adaptive-mpc"],
        default="pid",
    )
    parser.add_argument(
        "--plant",
        choices=["selene", "apollo-polar"],
        default="apollo-polar",
        help="Select SELENE's local model or the adapted open-source Apollo polar plant.",
    )
    parser.add_argument(
        "--vehicle-profile",
        choices=["selene", "apollo-lm", "chandrayaan3"],
        default="chandrayaan3",
        help="Select a generic SELENE, NASA Apollo LM, or ISRO Chandrayaan-3 profile.",
    )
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
    parser.add_argument("--video", help="Write an animated GIF flight demo.")
    parser.add_argument("--compare", action="store_true", help="Run controller/scenario comparison and write CSV.")
    parser.add_argument("--robustness-runs", type=int, default=0, help="Run seeded disturbance/noise trials.")
    parser.add_argument(
        "--paired-runs",
        type=int,
        default=0,
        help="Compare all controllers on the same seeded randomized trials.",
    )
    args = parser.parse_args()

    selected_modes = sum(
        (args.compare, bool(args.robustness_runs), bool(args.paired_runs))
    )
    if selected_modes > 1:
        parser.error(
            "--compare, --robustness-runs, and --paired-runs are mutually exclusive."
        )
    if args.robustness_runs < 0:
        parser.error("--robustness-runs must be non-negative.")
    if args.paired_runs < 0:
        parser.error("--paired-runs must be non-negative.")

    sensor_noise = 0.0 if args.sensor_noise is None else args.sensor_noise
    config = make_mission_profile(args.vehicle_profile)
    if args.compare:
        rows = run_comparison(
            config, args.duration, sensor_noise, args.seed, args.plant
        )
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
            args.plant,
        )
        csv_path = f"{args.plot_dir}/robustness.csv"
        write_comparison_csv(evaluation["runs"], csv_path)
        print(json.dumps(evaluation["summary"], indent=2))
        print(f"Robustness results written to {csv_path}")
        return

    if args.paired_runs:
        evaluation = run_paired_robustness(
            args.paired_runs,
            args.duration,
            1.0 if args.sensor_noise is None else sensor_noise,
            args.seed,
            config,
            args.plant,
        )
        csv_path = f"{args.plot_dir}/paired_controller_comparison.csv"
        write_comparison_csv(evaluation["runs"], csv_path)
        print(json.dumps(evaluation["summary"], indent=2))
        print(f"Paired controller results written to {csv_path}")
        return

    initial = LanderState(mass=config.initial_mass)
    controllers = {
        "pid": PIDController(config),
        "lqr": LQRController(config),
        "mpc": MPCController(config),
        "safe-mpc": MPCController(config, constrained=True),
        "adaptive-mpc": MPCController(config, adaptive=True),
    }
    result = SimulationRunner(
        controllers[args.controller],
        config,
        initial,
        args.duration,
        sensor_noise,
        args.seed,
        plant_model=args.plant,
    ).run()
    print(json.dumps(calculate_metrics(result, config), indent=2))
    print(f"Plant model: {args.plant}")
    print(f"Vehicle profile: {config.profile_name}")
    if config.landing_site_latitude_deg is not None:
        print(
            "Landing site: "
            f"{config.landing_site_latitude_deg:.6f}°, "
            f"{config.landing_site_longitude_deg:.6f}°"
        )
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
            args.plant,
        )
        dashboard_path = save_dashboard(
            result,
            config,
            controllers[args.controller].name,
            args.dashboard,
            comparison,
            sensor_noise,
            args.plant,
        )
        print(f"Interactive flight replay written to {dashboard_path}")
    if args.video:
        video_path = save_demo_gif(
            result,
            config,
            controllers[args.controller].name,
            args.video,
            plant_model=args.plant,
        )
        print(f"Animated flight demo written to {video_path}")


if __name__ == "__main__":
    main()
