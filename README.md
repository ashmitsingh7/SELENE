# SELENE

SELENE is a deterministic, physics-based 2D lunar lander Guidance, Navigation,
and Control (GNC) simulation. It is an engineering/research starting point,
not a flight-qualified model or a claim that the example parameters describe a
real vehicle. No machine learning is used.

## Features

- Planar translational/rotational dynamics, variable mass, thrust and torque
  limits and slew rates, lunar gravity, and fixed-step RK4 integration.
- Cascaded PID baseline, locally linearized LQR, and nonlinear receding-horizon
  MPC (including an altitude-dependent horizon option).
- Separate sensor, estimator, controller, actuator, and plant interfaces.
- Per-channel sensor noise/bias and a control-aware extended Kalman filter.
- Seeded Monte Carlo evaluation with initial-state variation, sensor noise, and
  unmodelled acceleration disturbances.
- Landing metrics, per-run CSV results, and trajectory/velocity/attitude plots.

## Quick start

Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pytest
python main.py
```

Select controllers with `--controller pid|lqr|mpc|adaptive-mpc`. Example:

```bash
python main.py --controller adaptive-mpc --sensor-noise 1.0 --seed 42
```

Metrics are printed as JSON, and `outputs/landing_telemetry.png` is generated.
The configurable initial condition and vehicle assumptions are in
`dynamics/lander_model.py`.

Generate a detailed browser replay from any controller run:

```bash
python main.py --controller mpc \
  --plot-dir outputs/demo/mpc \
  --dashboard outputs/demo/mpc/flight.html
```

Open the HTML file locally. The replay includes a scrub-able 2D lander scene,
playback/speed controls, live state and landing metrics, and interactive
trajectory, velocity, attitude, fuel, thrust and torque charts. It uses
[Plotly.js 4.4.0](https://github.com/plotly/plotly.js), an MIT-licensed
open-source charting library loaded from jsDelivr; charts need an internet
connection, while the canvas animation and live telemetry work offline. Dashboard
generation also runs any remaining nominal PID, LQR, and MPC cases with the same
settings and adds their touchdown and fuel results in a comparison table.

Run all four controllers over the nominal, lateral-drift, and lower-altitude
scenarios and write a CSV comparison with `python main.py --compare --duration
180`. The comparison reuses the same assumptions and seed for every run;
reported computation time is wall-clock time and varies by machine.

Run seeded noisy/disturbed trials for one controller and report aggregate
landing statistics with:

```bash
python main.py --controller mpc --robustness-runs 20 --seed 42
```

Robustness runs default to the nominal per-channel sensor-noise profile; pass
`--sensor-noise 0` for noiseless measurements or another value to scale it.
This writes each trial to `outputs/robustness.csv` and prints the safe-landing
rate and mean performance metrics.

## Plant and numerical model

The state is `[x, h, vx, vh, theta, omega, mass]`. Positive altitude is up,
positive horizontal position is right, and positive attitude tilts thrust
toward positive horizontal acceleration. The body-fixed engine points along
the lander's positive vertical axis at zero attitude.

The translational and rotational equations are

```text
xdot = vx                         hdot = vh
vxdot = T/m sin(theta) + dx      vhdot = T/m cos(theta) - gMoon + dh
thetadot = omega                 omegadot = tau / I
mdot = -T / (Isp g0)             (while m > mdry)
```

`T` and `tau` here are the **actual** actuator outputs. Thrust is forced to
zero at dry mass; `dx` and `dh` are optional constant external accelerations
used by robustness experiments. Rotation uses a constant moment of inertia.
RK4 integrates the plant at 0.01 s by default; guidance/control runs every
0.05 s. `LanderConfig` validates positive physical parameters and time steps.

The actuator model rate-limits thrust to 8,000 N/s and torque to 6,000 N m/s
by default. These are example assumptions, not measurements of a real engine.
The simulator records requested commands separately from applied actuator
outputs; the plots show both.

## Navigation and sensor assumptions

`SensorSuite` creates seven idealized navigation channels, in state order:
horizontal position (1.5 m 1-sigma), radar altitude (0.5 m), horizontal and
vertical velocity (0.2 m/s each), attitude (0.5 deg), gyro rate (0.1 deg/s),
and mass (2 kg). Each channel has a fixed per-run bias plus independent
Gaussian white noise. These represent processed measurements, not raw IMU
samples. The CLI's `--sensor-noise` is a multiplier of this profile: zero is
noise-free and 1.0 is nominal.

The EKF propagates state through the vehicle model using the previous applied
thrust and torque, builds a local discrete transition approximation, and
corrects with the seven measurement channels. Covariance updates use the
Joseph form to preserve symmetry/positive semidefiniteness numerically. The
simulated sensor and estimator objects are separate from the controller; the
controller receives only an estimated `LanderState`. Static sensor-bias
uncertainty is included in the measurement covariance, but bias states are not
estimated online.

## Guidance and control

The baseline guidance law creates a descent-speed profile bounded by a
braking-distance estimate and requests horizontal acceleration from position
and velocity errors. Horizontal acceleration is faded over the final 20 m to
give the attitude loop time to settle. PID and LQR use the same guidance
requests to make their controller comparison meaningful. LQR is a local hover
linearization, not a globally optimal controller for the full nonlinear descent.

MPC directly optimizes a sequence of normalized thrust and torque commands
`u_k = [Tcmd/Tmax, tau_cmd/taumax]` over a 10-step horizon with 0.3 s prediction
steps (3 s nominal foresight). Its nonlinear prediction uses RK4 plant
dynamics, fuel depletion, attitude limits, and the rate-limited actuators.
The objective penalizes target position error, desired horizontal/vertical
velocity error, path-altitude deviation, attitude/rate, fuel use, and command
variation, with additional terminal-state penalties. Command bounds are
`0 <= Tcmd <= Tmax` and `|tau_cmd| <= taumax`; actuator slew limits and
`|theta| <= theta_max` apply in the plant. It warm-starts from its prior plan
and replans at 2 Hz by default. Adaptive MPC varies the horizon from 6 to 10
steps with altitude; this schedule is an experimental hypothesis.

The optimizer uses numerical SLSQP gradients. It reports non-convergence and
accepts only a finite iterate that improves its warm start; otherwise it holds
the prior plan (or guidance seed before a plan exists). An improved iterate
may still be non-converged, so the warning is meaningful and the computation
time should be reported. None of these controllers is flight-qualified.

## Research workflow

Success is defined numerically: surface contact, horizontal error <= 10 m,
touchdown vertical speed <= 3 m/s, horizontal speed <= 2 m/s, attitude error
<= 0.15 rad, and angular rate <= 0.25 rad/s. `experiments/metrics.py` is the
single source of these thresholds. This 2D point-mass touchdown check does not
model landing legs, surface slope, or body contact; it must not be interpreted
as a certified landing envelope.

Use identical initial conditions, vehicle configuration, sensor seeds, and
success thresholds when comparing controllers. The robustness runner varies
initial position, altitude, velocity and attitude, draws a fixed sensor bias
and white noise, and applies constant unmodelled horizontal/vertical
acceleration. Report success rate, tail landing error, touchdown state, fuel,
actuator demand, and wall-clock control time. The robustness summary includes
a Wilson 95% interval for the safe-landing fraction and counts each failed
terminal criterion; this interval describes only the configured scenario
distribution, not certified safety. Reserve held-out seeds after tuning. The
environment still omits terrain/obstacle avoidance, flexible-body
and slosh effects, engine failure modes, and hardware timing deadlines.

### Reproducible development baseline

On the current baseline, the PID controller was evaluated with 20 held-out
trials using seed 100 and the nominal sensor profile:

```bash
python main.py --controller pid --robustness-runs 20 --seed 100
```

This produced 20/20 surface contacts and 18/20 safe landings; the safe rate's
Wilson 95% interval was 0.699–0.972, the 95th-percentile landing error was
7.37 m, and both safe-criterion failures were touchdown attitude. These are
small-sample development results from the implemented scenario distribution,
not an independent validation campaign. Wall-clock timings vary by machine;
compare controllers on the same host and keep held-out seeds untouched during
tuning.

## Engineering basis and references

SELENE adopts the separation of vehicle plant, navigation, guidance, control,
actuation, and telemetry used by engineering GNC simulations. The following
sources informed scope and validation choices; their results are not claimed
for this simulator:

- Açikmeşe et al., [“Implementation and Experimental Demonstration of Onboard
  Powered-Descent Guidance”](https://doi.org/10.2514/1.G000399), describes
  constrained powered-descent trajectory generation paired with onboard state
  estimation and feedback tracking, and reports terrestrial VTVL test flights.
- NASA, [“Enhancements on the Convex Programming Based Powered Descent
  Guidance Algorithm for Mars Landing”](https://ntrs.nasa.gov/citations/20150014802),
  covers constrained powered-descent optimization using second-order cone
  programming. SELENE's SLSQP controller is **not** an implementation of
  lossless convexification or G-FOLD.
- [eliotthp/lunar-lander](https://github.com/eliotthp/lunar-lander) demonstrates
  modular plant/GNC separation, propellant depletion, actuator limits, and
  command-versus-actual telemetry in a simplified Apollo-style 2D simulation.
- [mraad/lunar-mpc](https://github.com/mraad/lunar-mpc) is a separate
  Gymnasium LunarLander-v3 MPC experiment. Its observation-only controller,
  explicit engine-fault cases, and strict landing checks are useful evaluation
  patterns, but its Box2D environment is not a lunar-gravity flight model.

## Package layout

`dynamics/` vehicle model and integrator; `guidance/` reference commands;
`controllers/` PID, LQR, and MPC; `navigation/` state estimation;
`simulation/` deterministic loop; `experiments/` metrics and plots; `tests/`
physics and end-to-end checks.
