from pathlib import Path

import matplotlib.pyplot as plt

from simulation.simulation_runner import SimulationResult


def save_plots(result: SimulationResult, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    y = result.states
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), constrained_layout=True)
    axes[0, 0].plot(y[:, 0], y[:, 1])
    axes[0, 0].set(xlabel="Horizontal position (m)", ylabel="Altitude (m)", title="Trajectory")
    axes[0, 1].plot(result.time, y[:, 3], label="vertical")
    axes[0, 1].plot(result.time, y[:, 2], label="horizontal")
    axes[0, 1].set(xlabel="Time (s)", ylabel="Velocity (m/s)", title="Velocity")
    axes[0, 1].legend()
    axes[1, 0].plot(result.time, y[:, 4] * 180 / 3.141592653589793)
    axes[1, 0].set(xlabel="Time (s)", ylabel="Attitude (deg)", title="Attitude")
    axes[1, 1].plot(result.time, y[:, 6])
    axes[1, 1].set(xlabel="Time (s)", ylabel="Mass (kg)", title="Mass")
    axes[2, 0].plot(result.time, result.thrust_command, label="command")
    axes[2, 0].plot(result.time, result.thrust, label="actual")
    axes[2, 0].set(xlabel="Time (s)", ylabel="Thrust (N)", title="Thrust actuator")
    axes[2, 0].legend()
    axes[2, 1].plot(result.time, result.torque_command, label="command")
    axes[2, 1].plot(result.time, result.torque, label="actual")
    axes[2, 1].set(xlabel="Time (s)", ylabel="Torque (N m)", title="Torque actuator")
    axes[2, 1].legend()
    fig.savefig(output / "landing_telemetry.png", dpi=150)
    plt.close(fig)
