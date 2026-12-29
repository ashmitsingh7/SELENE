import numpy as np

from controllers.pid_controller import PIDController
from dynamics.lander_model import LanderConfig, LanderState
from experiments.metrics import calculate_metrics
from simulation.simulation_runner import SimulationRunner


def test_default_pid_reaches_surface_and_metrics_are_finite():
    config = LanderConfig()
    result = SimulationRunner(
        PIDController(config), config, LanderState(), duration=180.0
    ).run()
    metrics = calculate_metrics(result, config)
    assert result.landed
    assert metrics["safe"]
    assert metrics["touchdown_vertical_speed_mps"] < 3.0
    assert metrics["landing_error_m"] < 10.0
    assert len(result.thrust_command) == len(result.time)
    assert len(result.estimated_states) == len(result.time)
    assert len(result.estimator_time) == len(result.estimator_nis) == len(result.estimator_nees)
    assert np.all(np.isfinite(result.estimator_nis))
    assert np.all(np.isfinite(result.estimator_nees))
    assert result.thrust_command[1] > result.thrust[1]


def test_simulation_runner_accepts_open_source_polar_plant():
    config = LanderConfig()
    result = SimulationRunner(
        PIDController(config), config, LanderState(), plant_model="apollo-polar"
    ).run()

    assert result.landed
    assert np.all(np.isfinite(result.states))
