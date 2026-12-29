from dataclasses import replace

from dynamics.apollo_lunar_model import (
    MOON_GRAVITATIONAL_PARAMETER_M3_S2,
    MOON_RADIUS_M,
)
from dynamics.lander_model import LanderConfig


def make_mission_profile(name: str) -> LanderConfig:
    """Create a vehicle profile while retaining explicit SELENE assumptions."""
    config = LanderConfig()
    nasa_environment = replace(
        config,
        gravity=MOON_GRAVITATIONAL_PARAMETER_M3_S2 / MOON_RADIUS_M**2,
    )
    if name == "selene":
        return config
    if name == "apollo-lm":
        return replace(
            nasa_environment,
            profile_name="Apollo LM",
            initial_mass=15_264.0,
            dry_mass=6_910.0,
            max_thrust=45_000.0,
            specific_impulse=306.9,
        )
    if name == "chandrayaan3":
        return replace(
            nasa_environment,
            profile_name="Chandrayaan-3",
            initial_mass=1_752.0,
            max_thrust=3_200.0,
            touchdown_vertical_speed_limit_mps=2.0,
            touchdown_horizontal_speed_limit_mps=0.5,
            landing_site_latitude_deg=-69.367621,
            landing_site_longitude_deg=32.348126,
        )
    raise ValueError(f"Unknown mission profile: {name}")
