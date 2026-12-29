import numpy as np

from controllers.lqr_controller import LQRController
from controllers.mpc_controller import MPCController
from dynamics.actuator_model import ActuatorModel, ActuatorState
from dynamics.lander_model import LanderConfig, LanderModel, LanderState
from navigation.sensor_models import SensorSuite
from navigation.state_estimator import StateEstimator
from experiments.robustness import run_robustness


def test_lqr_and_mpc_commands_respect_actuator_limits():
    config = LanderConfig()
    state = LanderState()
    for controller in (LQRController(config), MPCController(config, horizon=6)):
        thrust, torque = controller.control(state, config.control_dt)
        assert 0.0 <= thrust <= config.max_thrust
        assert abs(torque) <= config.max_torque


def test_mpc_prediction_propagates_rotation_and_propellant():
    config = LanderConfig()
    controller = MPCController(config)
    state = LanderState(theta=0.2, omega=0.1)
    predicted, _ = controller._predict(
        state, np.array([0.8, 0.5]), ActuatorState(thrust=1000.0)
    )
    assert predicted.theta != state.theta
    assert predicted.mass < state.mass
    assert predicted.vx != state.vx


def test_seeded_state_estimator_is_repeatable():
    state = LanderState()
    first = StateEstimator(seed=9, noise_scale=0.1).estimate(state, 0.05)
    second = StateEstimator(seed=9, noise_scale=0.1).estimate(state, 0.05)
    assert np.array_equal(first.as_array(), second.as_array())


def test_estimator_predicts_with_known_actuator_input():
    config = LanderConfig()
    estimator = StateEstimator(seed=1, vehicle=config)
    initial = LanderState(h=100.0, vh=-1.0, theta=0.0)
    estimator.estimate(initial, 0.05)
    actual = LanderModel(config).rk4_step(initial, 2000.0, 0.0, 0.05)
    estimate = estimator.estimate(actual, 0.05, thrust=2000.0)
    assert np.allclose(estimate.as_array(), actual.as_array(), atol=1e-5)


def test_sensor_channels_have_seeded_per_sensor_noise():
    first = SensorSuite(seed=13, noise_scale=1.0)
    second = SensorSuite(seed=13, noise_scale=1.0)
    assert np.array_equal(first.bias, second.bias)
    assert first.standard_deviations[0] > first.standard_deviations[4]
    assert np.array_equal(
        first.measure(LanderState()), second.measure(LanderState())
    )


def test_ekf_covariance_remains_symmetric_and_positive_semidefinite():
    estimator = StateEstimator(seed=4, noise_scale=1.0)
    truth = LanderState()
    for _ in range(20):
        truth = LanderModel().rk4_step(truth, 2000.0, 0.0, 0.05)
        estimator.estimate(truth, 0.05, thrust=2000.0)
    assert np.allclose(estimator.p, estimator.p.T, atol=1e-12)
    assert np.linalg.eigvalsh(estimator.p).min() >= -1e-10


def test_actuator_rate_limits_and_applied_midpoint():
    config = LanderConfig()
    actuators = ActuatorModel(config)
    next_state, applied = actuators.advance(ActuatorState(), 4000.0, 1200.0, 0.1)
    assert next_state.thrust == config.max_thrust_rate * 0.1
    assert next_state.torque == config.max_torque_rate * 0.1
    assert applied.thrust == next_state.thrust / 2.0


def test_actuator_average_accounts_for_target_reached_mid_step():
    actuator = ActuatorModel(LanderConfig())
    _, applied = actuator.advance(ActuatorState(), 4000.0, 0.0, 1.0)
    assert applied.thrust == 3000.0


def test_robustness_trials_repeat_initial_conditions():
    first = run_robustness(runs=2, duration=0.1, seed=7)
    second = run_robustness(runs=2, duration=0.1, seed=7)
    assert first["runs"][0]["initial_x_m"] == second["runs"][0]["initial_x_m"]
    assert first["summary"]["safe_landing_rate"] == second["summary"]["safe_landing_rate"]
    lower, upper = first["summary"]["safe_landing_rate_wilson_95"]
    assert 0.0 <= lower <= first["summary"]["safe_landing_rate"] <= upper <= 1.0
