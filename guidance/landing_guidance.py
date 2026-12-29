from dataclasses import dataclass

import numpy as np

from dynamics.lander_model import LanderConfig, LanderState


@dataclass(frozen=True)
class GuidanceCommand:
    desired_ax: float
    desired_az: float
    desired_theta: float
    thrust: float


class LandingGuidance:
    """Velocity-profile guidance with lateral position/velocity feedback."""

    def __init__(self, config: LanderConfig):
        self.config = config

    def command(self, state: LanderState) -> GuidanceCommand:
        cfg = self.config
        altitude = max(state.h, 0.0)
        vertical_speed_limit = min(15.0, np.sqrt(2.0 * 0.65 * altitude))
        desired_vh = -vertical_speed_limit
        az = float(np.clip(0.9 * (desired_vh - state.vh), -1.0, 2.0))

        position_error = state.x - cfg.target_x
        ax = float(np.clip(-0.04 * position_error - 0.4 * state.vx, -2.0, 2.0))
        # Reserve the final 20 m for attitude settling and touchdown braking.
        ax *= min(1.0, altitude / 20.0)
        theta = float(
            np.clip(np.arctan2(ax, cfg.gravity + az), -cfg.max_tilt, cfg.max_tilt)
        )
        thrust = float(
            np.clip(
                state.mass * (cfg.gravity + az) / max(np.cos(theta), 0.5),
                0.0,
                cfg.max_thrust,
            )
        )
        return GuidanceCommand(ax, az, theta, thrust)
