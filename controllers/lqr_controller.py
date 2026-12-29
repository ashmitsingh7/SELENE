import numpy as np
from scipy.linalg import solve_continuous_are

from dynamics.lander_model import LanderConfig, LanderState
from dynamics.actuator_model import ActuatorState
from guidance.landing_guidance import LandingGuidance


class LQRController:
    """Locally linearized hover LQR with guidance-generated reference commands."""

    name = "lqr"

    def __init__(self, config: LanderConfig):
        self.config = config
        self.guidance = LandingGuidance(config)
        mass = (1000.0 + config.dry_mass) / 2.0
        a = np.zeros((6, 6))
        a[0, 2] = a[1, 3] = a[4, 5] = 1.0
        a[2, 4] = config.gravity
        b = np.zeros((6, 2))
        b[3, 0] = 1.0 / mass
        b[5, 1] = 1.0 / config.inertia
        q = np.diag([0.04, 0.01, 1.2, 3.0, 80.0, 30.0])
        r = np.diag([0.003, 0.0002])
        p = solve_continuous_are(a, b, q, r)
        self.gain = np.linalg.solve(r, b.T @ p)

    def control(
        self,
        state: LanderState,
        _dt: float,
        _actuators: ActuatorState | None = None,
    ) -> tuple[float, float]:
        command = self.guidance.command(state)
        mass = max(state.mass, self.config.dry_mass)
        reference = np.array(
            [self.config.target_x, state.h, 0.0, state.vh, command.desired_theta, 0.0]
        )
        current = np.array(
            [state.x, state.h, state.vx, state.vh, state.theta, state.omega]
        )
        corrections = self.gain @ (reference - current)
        thrust = mass * self.config.gravity + mass * corrections[0]
        torque = corrections[1] * self.config.inertia
        # Retain the guidance descent/braking command around the hover trim.
        thrust += mass * command.desired_az
        return (
            float(np.clip(thrust, 0.0, self.config.max_thrust)),
            float(np.clip(torque, -self.config.max_torque, self.config.max_torque)),
        )
