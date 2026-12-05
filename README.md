# trajectory_ascent_guess — launch vehicle ascent optimisation

A Python tool that optimises a launch vehicle's ascent to a target orbit by **direct single
shooting**. A configurable sequence of flight phases is propagated with fixed-step RK4, and
SLSQP adjusts the design variables subject to orbit, propellant and path constraints. A
physics-based initial guess (`auto_guess`) seeds the optimiser so new vehicles and missions
converge without hand-tuning.

> The shipped example is a **generic two-stage launcher with illustrative numbers — not a
> real vehicle.**

## Features

- **Objectives:** maximise payload (default), maximise a stage's propellant margin at fixed
  payload, or maximise/minimise any quantity at a named point.
- **Design variables:** payload, launch azimuth, kick angle, free phase durations, free
  event times (e.g. fairing jettison), pitch/yaw control points, and optionally the S1/S2
  propellant split (`PropSplit`).
- **Constraints:** target orbit (`perigee_injection` or `apsides`), per-stage propellant
  reserves, max-Q, point constraints (`<phase>.start|end|<event>`), path constraints at
  every integration step (`PhaseConstraint`), condition-ended phases (`Until`).
- **Guidance laws per phase:** `vertical`, `kick`, `hold` (optionally until AoA = 0),
  `zero_aoa` (gravity turn), `control_points` (pitch/yaw nodes), `none` (coast).
- **Fails loudly:** every modelling choice is an explicit config field; anything undefined
  or inconsistent raises with a message naming the phase/variable — no silent fallbacks.

## Model

- 3-DOF point mass in ECI, rotating Earth, WGS84 ellipsoid, J2 gravity.
- Exponential atmosphere (placeholder for US76/NRLMSISE).
- Constant mass flow per stage; Isp blended sea level → vacuum with ambient pressure.
- Drag D = ½ρv_rel²·C_D(M)·A_ref along −v_rel, with the lowest attached stage's reference
  area and Mach-dependent C_D look-up table (`DragTable`, PCHIP); Mach from the local speed
  of sound √(γRT) of the atmosphere; no wind (co-rotating air), no lift.
- Guidance angles in the local geodetic frame (pitch above horizontal, yaw from north,
  degrees). SI units internally.

The module docstring in [`src/auto_guess/main.py`](src/auto_guess/main.py) is the
authoritative model description.

## Installation

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MarcelScherrmann/auto_guess.git
cd auto_guess
uv sync
```

## Usage

Run the shipped example (Andøya, 500 × 500 km, i = 97.4°):

```bash
uv run auto-guess            # or: uv run python src/auto_guess/main.py
```

This prints the iteration log and a summary, and writes:

| File | Contents |
|---|---|
| `ascent_opt.png` | trajectory: altitude, speed, pitch/yaw, q and AoA, mass, ground track |
| `ascent_opt_elements.png` | osculating orbital elements over time |
| `ascent_opt_traj.csv` | trajectory log, one row per RK4 step |
| `ascent_opt_history.png` | every design variable (physical units, bounds dashed) vs optimizer iteration; pitch/yaw control points grouped per phase; objective and constraint violation |
| `ascent_opt_attitude_history.png` | commanded pitch and yaw over time for every iterate (overlay coloured by iteration, control points marked, final bold), plus a zoom from T0 to 5 s after the gravity-turn (`zero_aoa`) phase start |

Expected result: payload ≈ 540.5 kg in ~15 SLSQP iterations.

From Python:

```python
import auto_guess.main as a

prob = a.example()  # or build your own AscentProblem
x0 = a.auto_guess(
    prob,
    kick_phase="pitch_over",
    s1_burnout_phase="s1_gravity_turn",
    s2_phase="s2_burn",
    gamma_burnout=35.0,
    s2_prop_fraction=0.98,
)
sol = prob.solve(x0=x0)
a.report(prob, sol.x)
a.plot_history(prob, sol.history)  # iterates: guess, feasibility pass, SLSQP 1..nit
```

### Defining a problem

An `AscentProblem` is built from four parts (all frozen dataclasses, see
[`example.py`](src/auto_guess/example.py)):

| Part | Contents |
|---|---|
| `Vehicle` | `Stage`s (masses, reserve, mdot, Isp, A_ref, C_D(M) `DragTable`), fairing mass, optional `PropSplit` sizing |
| `Phase` list | guidance law, powered/coast, duration (`float`, `FreeVar`, `"burnout"`, `"aligned"`, `Until`), events (`separate_stage`, `jettison_fairing`) |
| `Mission` | launch site, `OrbitTarget`, payload, `Objective`, launch azimuth, constraints |
| `Atmosphere` | density/pressure model; temperature and speed of sound via the ideal-gas law |

Any value given as `FreeVar(lo, hi, guess)` becomes a design variable.

## Project layout

```
src/auto_guess/
  main.py           model docstring, public API re-exports, entry point
  ascent_problem.py simulation, constraints, objective, solve
  guess.py          auto_guess() initial-guess generator
  helper.py         constants, geometry and orbit functions
  example.py        regression baseline case
  report.py         summary printout, trajectory and optimizer-history plots
  *.py              one module per config class (Stage, Phase, Mission, ...)
tests/              pytest suite
AGENTS.md           detailed developer / coding-agent guide
```

## Tests

```bash
uv run ruff check && uv run ruff format --check   # lint + format
uv run pytest            # fast unit, validation and FD-smoothness tests (~10 s)
uv run pytest -m slow    # full optimisations against the baselines (~4 min)
```

CI (`.github/workflows/ci.yml`) runs ruff and the fast tests on every push and pull request.

## Limitations

S1 steering is kick + gravity turn only; linear interpolation of control nodes (no yaw
wrap handling across ±180°); exponential atmosphere; fixed S1 landing reserve; no launch
epoch (RAAN relative to the launch meridian). See [`AGENTS.md`](AGENTS.md) for the full list,
design principles, baselines and extension recipes.

## License

MIT — see [`LICENSE`](LICENSE).
