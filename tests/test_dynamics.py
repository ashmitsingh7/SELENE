import numpy as np

from dynamics.lander_model import LanderConfig, LanderModel, LanderState


def test_free_fall_matches_lunar_gravity():
    model = LanderModel()
    state = LanderState(h=100.0, vh=0.0, theta=0.0)
    result = model.rk4_step(state, 0.0, 0.0, 1.0)
    assert np.isclose(result.vh, -1.62)
    assert np.isclose(result.h, 99.19)


def test_fuel_depletion_respects_dry_mass():
    config = LanderConfig(dry_mass=999.9, max_thrust=4000.0)
    model = LanderModel(config)
    result = model.rk4_step(LanderState(mass=1000.0, vh=0.0), 4000.0, 0.0, 10.0)
    assert result.mass == config.dry_mass


def test_external_acceleration_is_integrated():
    model = LanderModel()
    state = LanderState(h=100.0, vh=0.0, theta=0.0)
    nominal = model.rk4_step(state, 0.0, 0.0, 1.0)
    disturbed = model.rk4_step(state, 0.0, 0.0, 1.0, (0.2, 0.0))
    assert np.isclose(disturbed.vx - nominal.vx, 0.2)
