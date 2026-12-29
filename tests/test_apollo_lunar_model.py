import numpy as np

from dynamics.apollo_lunar_model import (
    MOON_GRAVITATIONAL_PARAMETER_M3_S2,
    MOON_RADIUS_M,
    ApolloPolarLanderModel,
)
from dynamics.lander_model import LanderState


def test_open_source_model_uses_inverse_square_lunar_gravity():
    model = ApolloPolarLanderModel()
    surface = LanderState(x=0.0, h=0.0, vx=0.0, vh=0.0, theta=0.0)
    high_altitude = LanderState(x=0.0, h=10_000.0, vx=0.0, vh=0.0, theta=0.0)

    surface_acceleration = model.derivatives(
        0.0, surface.as_array(), 0.0, 0.0
    )[3]
    high_altitude_acceleration = model.derivatives(
        0.0, high_altitude.as_array(), 0.0, 0.0
    )[3]

    assert np.isclose(
        surface_acceleration,
        -MOON_GRAVITATIONAL_PARAMETER_M3_S2 / MOON_RADIUS_M**2,
    )
    assert abs(high_altitude_acceleration) < abs(surface_acceleration)


def test_open_source_model_preserves_mass_flow_and_rigid_body_attitude():
    model = ApolloPolarLanderModel()
    state = LanderState(theta=0.1, omega=0.05)
    derivative = model.derivatives(0.0, state.as_array(), 1000.0, 200.0)
    next_state = model.rk4_step(state, 1000.0, 200.0, 0.05)

    assert derivative[4] == state.omega
    assert derivative[5] == 200.0 / model.config.inertia
    assert next_state.mass < state.mass
    assert next_state.theta > state.theta


def test_open_source_model_linearization_is_finite():
    model = ApolloPolarLanderModel()
    jacobian = model.discrete_jacobian(LanderState(), 1500.0, 20.0, 0.05)
    assert jacobian.shape == (7, 7)
    assert np.all(np.isfinite(jacobian))
