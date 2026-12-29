import numpy as np
import pytest

from dynamics.spatial_lander_model import (
    SpatialLanderConfig,
    SpatialLanderModel,
    SpatialLanderState,
)


def test_spatial_rk4_uses_quaternion_thrust_and_normalizes_attitude():
    angle = np.deg2rad(20.0)
    state = SpatialLanderState(
        quaternion=(np.cos(angle / 2), 0.0, np.sin(angle / 2), 0.0)
    )
    model = SpatialLanderModel()
    derivative = model.derivatives(state.as_array(), 1000.0, (0.0, 0.0, 0.0))
    next_state = model.rk4_step(state, 1000.0, (0.0, 0.0, 0.0), 0.05)

    assert derivative[3] > 0.0
    assert np.isclose(np.linalg.norm(next_state.as_array()[6:10]), 1.0)
    assert next_state.mass < state.mass


def test_spatial_torque_produces_axis_specific_angular_acceleration():
    config = SpatialLanderConfig(inertia=(2.0, 4.0, 8.0))
    model = SpatialLanderModel(config)
    derivative = model.derivatives(
        SpatialLanderState().as_array(), 0.0, (2.0, 8.0, 8.0)
    )
    assert np.allclose(derivative[10:13], [1.0, 2.0, 1.0])


def test_four_leg_contact_reports_impact_and_resolves_penetration():
    config = SpatialLanderConfig()
    model = SpatialLanderModel(config)
    state = SpatialLanderState(
        position=(0.0, 0.0, 1.8),
        velocity=(0.0, 0.0, -2.0),
    )

    settled, event = model.resolve_landing_gear_contact(state)

    assert event is not None
    assert event.safe
    assert event.normal_impact_speed == 2.0
    assert abs(settled.velocity[2]) < 1e-12
    feet = np.asarray(settled.position) + np.array(
        [
            [sx * config.gear_half_span, sy * config.gear_half_span, -config.gear_length]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
        ]
    )
    assert np.min(feet @ np.asarray(config.terrain_normal)) >= -1e-12


def test_spatial_contact_rejects_excess_lateral_impact_and_ignores_airborne():
    model = SpatialLanderModel()
    airborne, no_event = model.resolve_landing_gear_contact(
        SpatialLanderState(position=(0.0, 0.0, 10.0))
    )
    assert no_event is None
    assert airborne.position[2] == 10.0

    _, event = model.resolve_landing_gear_contact(
        SpatialLanderState(
            position=(0.0, 0.0, 1.8),
            velocity=(2.5, 0.0, -1.0),
        )
    )
    assert event is not None
    assert not event.safe
    assert event.tangential_impact_speed > model.config.max_touchdown_tangential_speed


def test_spatial_state_rejects_nonpositive_mass():
    state = SpatialLanderState().as_array()
    state[13] = 0.0
    with pytest.raises(ValueError, match="mass must be positive"):
        SpatialLanderState.from_array(state)
