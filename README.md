# SELENE | Lunar Descent GNC

**SELENE** is a control-systems research simulator for lunar powered descent.
It defaults to an MIT-licensed open-source Apollo descent model, with
PID/LQR/nonlinear MPC baselines, a bias-aware EKF, and an experimental 3D
rigid-body/contact plant.

> Research software only. The vehicle, sensors, contact model, and controller
> are simplified; results are not flight-qualified or a safety certification.

| Capability | Included |
| --- | --- |
| Plant | Open-source 2D lunar polar model with NASA GRAIL lunar constants; SELENE Cartesian and experimental 3D models |
| Vehicle profiles | ISRO Chandrayaan-3 by default; NASA Apollo LM and generic SELENE profiles |
| Controllers | PID, LQR, MPC, safe-MPC, adaptive-MPC |
| Estimation | EKF with seven estimated sensor biases, NIS/NEES diagnostics |
| Evaluation | Paired seeded trials, Wilson intervals, failure and solver statistics |
| Demos | Interactive HTML replays and animated GIFs |

## Flight demos

Each animation is generated from a simulated controller run; use the command
below to create the interactive HTML replay as well.
The checked-in GIFs use the generic SELENE vehicle profile; profile-specific
simulation runs and metrics are available through the CLI.

<p align="center">
  <img src="docs/demos/pid-landing.gif" alt="PID lunar landing demo" width="48%">
  <img src="docs/demos/lqr-landing.gif" alt="LQR lunar landing demo" width="48%">
</p>
<p align="center">
  <img src="docs/demos/mpc-landing.gif" alt="Nonlinear MPC lunar landing demo" width="48%">
  <img src="docs/demos/safe-mpc-landing.gif" alt="Safety-constrained MPC lunar landing demo" width="48%">
</p>

## Quick start

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pytest
python main.py
```

Run a controller and create both an interactive replay and animated GIF:

```bash
python main.py --controller safe-mpc \
  --plot-dir outputs/demo/safe-mpc \
  --dashboard outputs/demo/safe-mpc/flight.html \
  --video docs/demos/safe-mpc-landing.gif
```

The CLI defaults to the ISRO Chandrayaan-3 vehicle profile. Select
`--vehicle-profile apollo-lm` for NASA Apollo LM data or
`--vehicle-profile selene` for the generic research vehicle. For example:

```bash
python main.py --vehicle-profile apollo-lm --controller safe-mpc \
  --dashboard outputs/apollo-lm/flight.html
```

The HTML replay shows the flight scene, live telemetry, estimator consistency,
actuator response, and a matched nominal comparison against PID, LQR, MPC, and
safe-MPC. Charts use [Plotly.js 4.4.0](https://github.com/plotly/plotly.js)
(MIT); the charts need an internet connection, while the animation and
telemetry work offline. `--video` writes an animated GIF.

Regenerate all four GIF demos:

```bash
for controller in pid lqr mpc safe-mpc; do
  python main.py --controller "$controller" \
    --plot-dir "outputs/demo/$controller" \
    --video "docs/demos/$controller-landing.gif"
done
```

## Controller experiments

Run one consistent nominal/lateral-drift/low-altitude case per controller:

```bash
python main.py --compare --duration 180 --plot-dir outputs/comparison
```

Run paired noisy trials for all five controllers. Each controller gets the same
randomized initial state, disturbance, and sensor seed within a trial:

```bash
python main.py --paired-runs 3 --seed 42 --plot-dir outputs/paired
```

This writes per-trial rows to `paired_controller_comparison.csv` and prints
per-controller safe-landing Wilson intervals, paired deltas versus MPC,
touchdown/fuel metrics, EKF NIS/NEES, solver failures, and run times. MPC
benchmarks are compute-intensive; start with a small trial count and increase
it for stronger statistical evidence. For repeated trials of just one
controller, use `--controller safe-mpc --robustness-runs 20 --seed 42`.
The constrained controller is an experimental candidate, not a demonstrated
universal improvement over PID, LQR, or unconstrained MPC; judge it using the
same paired trials and report tradeoffs in landing quality, fuel, and solver
fallbacks.

### Example paired result

A 3-run noisy development comparison with seed 42 gives a reproducible
smoke-test snapshot, not independent held-out evidence; this seed was used
during fallback tuning. These values were captured with the generic SELENE
vehicle before mission profiles were added; use `--vehicle-profile selene` to
compare against the same vehicle assumptions:

| Controller | Safe | Target error (m) | Vertical impact (m/s) | Fuel (kg) | Runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PID | 2/3 | 3.776 | 1.755 | 49.30 | 3.11 |
| LQR | 3/3 | 0.814 | 1.621 | 46.85 | 2.99 |
| MPC | 3/3 | 0.280 | 0.889 | 52.55 | 37.98 |
| safe-MPC | 3/3 | 0.887 | 0.460 | 59.69 | 15.36 |
| adaptive-MPC | 3/3 | 0.342 | 0.527 | 56.90 | 22.56 |

Here safe-MPC traded 7.14 kg more fuel and 0.61 m more target error than MPC
for lower vertical impact speed and less runtime; it did not beat LQR on fuel
or runtime. Its optimizer failed to converge on many calls (94.8%), with an
average of 10.3 guided safety fallbacks per run. The 3/3 safe-landing Wilson
interval is wide (0.438–1.000), so these results do not establish general
superiority.

## Plant and numerical model

### Open-source Apollo polar plant

The default `--plant apollo-polar` adapts the 2D polar translational equations
from [eliotthp/lunar-lander](https://github.com/eliotthp/lunar-lander/blob/6abb08b4766b2efde99b57f18fc2b2f10e0505a3/sim/simulation.py),
an MIT-licensed Apollo Lunar Module powered-descent simulation. SELENE maps
its Cartesian state into polar coordinates, applies the source model's
inverse-square lunar gravity, centrifugal and Coriolis terms, then maps the
accelerations back. SELENE retains its own vehicle parameters, attitude
dynamics, actuator model, EKF, and controllers; the upstream model itself has
translational dynamics only. The required upstream license is included at
`third_party/eliotthp-lunar-lander/LICENSE`. Because upstream currently
requires Python 3.13 while SELENE supports Python 3.10+, the small plant
equations are adapted to SELENE's interface instead of installing the upstream
package; no additional runtime dependency is required.

### NASA and ISRO mission data

The lunar point-mass environment uses the NASA GRAIL GRGM1200A reference
radius (1,738.0 km) and gravitational parameter (4,902.80011526323 km³/s²).
The polar model applies these in a monopole inverse-square gravity field; it
does not load the full GRAIL harmonic field or local terrain.

The default `--vehicle-profile chandrayaan3` applies ISRO-published values:
1,752 kg Lander Module mass (including the 26 kg rover), four throttleable
800 N engines (3,200 N total), vertical touchdown speed <= 2 m/s, horizontal
touchdown speed <= 0.5 m/s, and the published prime landing-site coordinates
69.367621° S, 32.348126° E. The interactive replay identifies the profile and
displays its target coordinates. ISRO also lists eight 58 N attitude
thrusters and a <= 12° landing slope; SELENE's planar torque actuator does not
model thruster layout, and its planar touchdown check cannot evaluate surface
slope. Site coordinates are replay metadata; the planar model's local target
remains `x = 0` and is not projected onto lunar geography.

The `apollo-lm` profile uses NASA NSSDCA's catalogued 15,264 kg LM mass, 45 kN
maximum descent-engine thrust, and stage masses. The 6,910 kg dry-mass cutoff
is derived by subtracting the cited 8,354 kg initial descent propellant from
the catalogued mass. Its 306.9 s specific impulse is the measured Apollo 16
LM-11 descent-system average reported by NASA NTRS.

These are vehicle-parameter scenarios, not replays of either mission's
trajectory. ISRO's cited fact sheet does not publish Chandrayaan-3 dry mass or
specific impulse, so that profile explicitly retains SELENE's assumed 700 kg
dry mass and 300 s specific impulse; these are not ISRO values. Initial
conditions, attitude inertia, actuator slew rates, sensor errors, and
controller models are still SELENE research assumptions. The Apollo profile
also combines catalog values and an engine-performance measurement from
different Apollo missions and is not a flight reconstruction. The existing
controllers are not calibrated to reproduce either mission; with the
Chandrayaan-3 mass/thrust profile and generic SELENE initial state, runs may
fail the stricter ISRO touchdown limits. Treat that as a parameterized
research case, not a successful Chandrayaan-3 landing simulation.

Sources: [NASA GRAIL GRGM1200A metadata](https://trek.nasa.gov/moon/TrekWS/rest/cat/metadata/fgdc/html?label=gggrx_1200a_boug_l180.eq),
[NASA NSSDCA Apollo 14 LM data](https://nssdc.gsfc.nasa.gov/nmc/spacecraft/display.action?id=1971-008C),
[NASA Apollo 16 LM-11 descent propulsion evaluation](https://ntrs.nasa.gov/api/citations/19740024177/downloads/19740024177.pdf),
[ISRO Chandrayaan-3 details](https://www.isro.gov.in/Chandrayaan3_Details.html), and
[ISRO Chandrayaan-3 landing brochure](https://www.isro.gov.in/ISRO_HINDI/NSPD2025/assets/pdf/CH3_Landing_Brochure.pdf).

Use `--plant selene` to select SELENE's original local Cartesian, constant-
gravity plant. Both plants share the same state and output interfaces; MPC
controllers retain their SELENE prediction model, making `apollo-polar` a
useful cross-model evaluation case as well as the CLI default.

The state is `[x, h, vx, vh, theta, omega, mass]`. Positive altitude is up,
positive horizontal position is right, and positive attitude tilts thrust
toward positive horizontal acceleration. The body-fixed engine points along
the lander's positive vertical axis at zero attitude.

The following translational and rotational equations describe the `selene`
Cartesian plant:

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

### Experimental spatial plant

`dynamics/spatial_lander_model.py` adds a 14-state 3D rigid body:
position/velocity, a scalar-first attitude quaternion, body angular velocity,
and mass. It integrates body-axis thrust and Euler rotational dynamics with
RK4. A sloped-plane model checks four landing-gear points, records normal and
tangential impact speed/tilt, and resolves penetration with a simplified
frictional impact.

This spatial plant is an experimental dynamics module, not yet connected to the
planar controllers or paired benchmark. Its touchdown response uses the lowest
gear contact and does not model compliant legs or rotational contact impulses.

## Navigation and sensor assumptions

`SensorSuite` creates seven idealized navigation channels, in state order:
horizontal position (1.5 m 1-sigma), radar altitude (0.5 m), horizontal and
vertical velocity (0.2 m/s each), attitude (0.5 deg), gyro rate (0.1 deg/s),
and mass (2 kg). Each channel has a fixed per-run bias plus independent
Gaussian white noise. These represent processed measurements, not raw IMU
samples. The CLI's `--sensor-noise` is a multiplier of this profile: zero is
noise-free and 1.0 is nominal.

The EKF estimates the seven vehicle states plus seven slowly varying sensor
biases. It propagates state using previous applied thrust and torque, corrects
with the seven measurement channels, and uses Joseph-form covariance updates.
NIS and truth-based NEES are recorded as estimator-consistency diagnostics
(their expected mean is approximately seven degrees of freedom when the
assumptions are calibrated). The controller receives only the estimated
`LanderState`; bias and consistency diagnostics are simulator-side outputs.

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

The optimizer uses numerical SLSQP gradients, an 18-iteration cap, and a
0.45-second callback deadline checked between major iterations for baseline
and adaptive MPC. They accept a finite iterate only when it converges or
improves the warm start; otherwise they use the shifted prior plan/guidance
seed. `safe-mpc` uses a shorter 4-step horizon with 0.75-second prediction
steps, an 8-iteration cap, and a 0.15-second callback deadline. It imposes
predicted nonnegative-altitude and vertical/lateral braking-envelope
constraints, accepts finite feasible iterates, and switches to the guided
fallback if the solve times out or returns no feasible iterate. These guards
are model-based, not formal safety proofs; actuator-delay uncertainty is only
partly represented. The callback deadline is not a hard real-time guarantee.
None of the controllers is flight-qualified.

## Research workflow

Success is defined numerically: surface contact, horizontal error <= 10 m,
profile-specific touchdown speed limits (3/2 m/s for SELENE and 2/0.5 m/s for
Chandrayaan-3, vertical/horizontal), attitude error <= 0.15 rad, and angular
rate <= 0.25 rad/s. `experiments/metrics.py` applies these criteria from the
selected vehicle configuration. This 2D point-mass touchdown check does not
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
and slosh effects, and engine failure modes; solver timing has no
target-hardware guarantee.

### SELENE Cartesian development baseline

The original constant-gravity plant remains as a comparison model. The PID
controller was evaluated on it with 20 seeded trials and the nominal sensor
profile:

```bash
python main.py --controller pid --plant selene --robustness-runs 20 --seed 100
```

This produced 20/20 surface contacts and 18/20 safe landings; the safe rate's
Wilson 95% interval was 0.699–0.972, the 95th-percentile landing error was
7.63 m, and both safe-criterion failures were touchdown attitude. These are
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

`dynamics/` open-source Apollo adapter, SELENE Cartesian and experimental
spatial plants; `guidance/` reference
commands; `controllers/` PID, LQR, and MPC variants; `navigation/` the
bias-augmented EKF; `simulation/` the deterministic 2D loop;
`experiments/` metrics and paired/robustness studies; `visualisation/` HTML and
GIF renderers; `tests/` physics and end-to-end checks.
