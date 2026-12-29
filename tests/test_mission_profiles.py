import pytest

from dynamics.apollo_lunar_model import (
    MOON_GRAVITATIONAL_PARAMETER_M3_S2,
    MOON_RADIUS_M,
)
from dynamics.mission_profiles import make_mission_profile
from experiments.metrics import calculate_metrics, landing_failure_reasons
from simulation.simulation_runner import SimulationRunner


def test_chandrayaan3_profile_uses_published_isro_parameters():
    config = make_mission_profile("chandrayaan3")

    assert config.profile_name == "Chandrayaan-3"
    assert config.initial_mass == 1752.0
    assert config.max_thrust == 3200.0
    assert config.gravity == MOON_GRAVITATIONAL_PARAMETER_M3_S2 / MOON_RADIUS_M**2
    assert config.touchdown_vertical_speed_limit_mps == 2.0
    assert config.touchdown_horizontal_speed_limit_mps == 0.5
    assert config.landing_site_latitude_deg == -69.367621
    assert config.landing_site_longitude_deg == 32.348126
    assert config.dry_mass == 700.0
    assert config.specific_impulse == 300.0


def test_apollo_lm_profile_uses_nasa_mass_and_engine_data():
    config = make_mission_profile("apollo-lm")

    assert config.profile_name == "Apollo LM"
    assert config.initial_mass == 15_264.0
    assert config.dry_mass == 6_910.0
    assert config.max_thrust == 45_000.0
    assert config.specific_impulse == 306.9
    assert config.gravity == MOON_GRAVITATIONAL_PARAMETER_M3_S2 / MOON_RADIUS_M**2


def test_chandrayaan3_touchdown_limits_are_used_for_safe_landing():
    config = make_mission_profile("chandrayaan3")
    metrics = {
        "landed": True,
        "landing_error_m": 0.0,
        "touchdown_vertical_speed_mps": 1.0,
        "touchdown_horizontal_speed_mps": 0.75,
        "touchdown_attitude_rad": 0.0,
        "touchdown_rate_rad_s": 0.0,
    }

    assert landing_failure_reasons(metrics, config) == [
        "touchdown_horizontal_speed_mps"
    ]
    assert config.touchdown_vertical_speed_limit_mps == 2.0
    assert config.touchdown_horizontal_speed_limit_mps == 0.5


def test_simulation_runner_starts_at_profile_initial_mass():
    config = make_mission_profile("chandrayaan3")
    result = SimulationRunner(config=config, duration=0.1).run()
    metrics = calculate_metrics(result, config)

    assert result.states[0, 6] == config.initial_mass
    assert metrics["vehicle_profile"] == "Chandrayaan-3"
    assert metrics["initial_mass_kg"] == 1752.0
    assert metrics["touchdown_vertical_speed_limit_mps"] == 2.0
    assert metrics["touchdown_horizontal_speed_limit_mps"] == 0.5


def test_unknown_mission_profile_is_rejected():
    with pytest.raises(ValueError, match="Unknown mission profile"):
        make_mission_profile("unknown")  # type: ignore[arg-type]
