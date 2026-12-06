# AGENTS.md — ascent_opt

Guide for coding agents working on `ascent_opt.py`. Read it fully before changing code.
(For Claude Code, add a `CLAUDE.md` containing the single line `@AGENTS.md`.)

## What this project is

A Python tool that optimises a launch vehicle ascent to a target orbit by **direct single
shooting**: a configurable phase sequence is propagated with fixed-step RK4, and SLSQP
adjusts the design variables subject to orbit, propellant and path constraints.

- **Objectives** (`Objective`): maximise payload (default) · maximise a stage's propellant
  margin at fixed payload · maximise/minimise any quantity at a named point.
- **Design variables:** payload (optional), launch azimuth, kick angle, free phase
  durations, free event times (e.g. fairing jettison), pitch/yaw control points, and
  optionally the S1/S2 propellant split (`PropSplit`).
- Single file `ascent_opt.py` (~1220 lines). Dependencies: `numpy`, `scipy`, `matplotlib`.
- Run: `python3 ascent_opt.py` → iteration log + summary; writes `ascent_opt.png`,
  `ascent_opt_elements.png`, `ascent_opt_traj.csv`, `ascent_opt_history.png` (design
  variables vs iteration) and `ascent_opt_attitude_history.png` (pitch/yaw profile per iterate).
- The module docstring at the top is the authoritative model description. Keep it in sync
  with every change.

## Design principles (non-negotiable)

1. **No hidden assumptions or fallbacks — fail loudly.** Every physical or modelling choice
   is an explicit config field or a documented assumption in the docstring. Anything
   undefined, inconsistent or unbracketable raises `ValueError`/`RuntimeError` with a
   message naming the phase/variable and the offending values. Never silently clamp,
   default, skip or "best-effort" a value. New dataclass fields that carry physics or
   constraint values must be **required** (no default), unless the default means
   "feature off" (`()`, `False`, `None` for an optional feature such as `Vehicle.sizing`).
2. **The shooting map must stay smooth** in the design variables (gradients are finite
   differences, `eps=1e-7` on [0,1]-scaled variables). See *Smoothness rules*.
3. **Validate at construction.** `AscentProblem._validate()` (and dataclass
   `__post_init__`) check phases, guidance/duration combinations, event names, constraint
   and objective locations, sizing consistency. Add a check for every new config option.
4. **SI units internally; angles in degrees at the config/API boundary**, radians inside
   math. Orbit altitudes are referenced to the WGS84 equatorial radius `RE`; trajectory
   altitude is geodetic (WGS84).
5. **Look design variables up by key, never by index** (the vector layout depends on the
   configuration).

## Model summary

- 3-DOF point mass, state `s = [x, y, z, vx, vy, vz, m]` in ECI (ECI ≡ ECEF at t = 0,
  no epoch), rotating Earth `OMEGA`, WGS84 ellipsoid, J2 gravity.
- `Atmosphere`: exponential density and pressure (placeholder — swap for US76/NRLMSISE);
  temperature `T = p/(ρR)` from the same model, speed of sound `a = √(γRT)` (`gamma`,
  `r_gas` fields).
- Thrust: constant `mdot` per stage, Isp blended linearly sea level → vacuum with `p/p0`.
- Drag: `D = ½ρv_rel²·C_D(M)·A_ref` along −v_rel, `a_ref` and `cd` (`DragTable`) of the
  lowest attached stage; `M = |v_rel|/a(h)`; no wind (air co-rotates, v_rel = v − ω×r). No lift.
  `DragTable`: PCHIP (C¹, exact at points, no overshoot), must start at M = 0 (M < 0 raises)
  and end on a plateau (last two C_D equal); constant above the last Mach point.
- **Guidance frame is geodetic** (ellipsoid-normal up/east/north, `local_frame()`):
  pitch = elevation above the local geodetic horizontal, yaw = azimuth from geodetic
  north, clockwise, degrees. This makes `vertical` thrust follow the plumb line (no
  sideways drift). The terminal-constraint flight-path angle is geocentric/osculating
  (`orbit_state()`).
- Optional sizing `PropSplit`: total propellant fixed, `m_prop_S1 = f·total`,
  `m_dry_i = dry_fixed_i + dry_per_prop_i · m_prop_i`; engines (`mdot`, Isp) unchanged.

## Code map

### File layout (`src/auto_guess/`)

One module per class (`free_var.py`, `stage.py`, `prop_split.py`, `vehicle.py`, `until.py`,
`drag_table.py`, `point_constraint.py`, `phase_constraint.py`, `objective.py`, `orbit_target.py`, `phase.py`,
`atmosphere.py`, `mission.py`, `ascent_problem.py`); shared constants, `QUANTITIES` and the
geometry/orbit functions in `helper.py`; `guess.py` (`auto_guess`), `example.py`,
`report.py` (`report`, `plot_elements`, `plot_history`, `var_unit`). `main.py` keeps the model docstring, re-exports the
whole public API (`import auto_guess.main as a` works as before) and is the entry point:
`uv run auto-guess` (= `main.main()`) or `python src/auto_guess/main.py`.

### Configuration (frozen dataclasses)

| Item | Purpose |
|---|---|
| `FreeVar(lo, hi, guess)` | An optimisation variable, physical units. |
| `Stage` | Masses, reserve, `mdot`, Isp SL/vac, drag `a_ref` + `cd: DragTable`. `m_dry`/`m_prop` are `None` when `Vehicle.sizing` is set. `prop_reserve` = unburnable (S1 landing propellant, S2 deorbit). |
| `PropSplit` | Optional `Vehicle.sizing`: two-stage propellant split, design var `sizing.s1_fraction`. |
| `Vehicle` | `stages`, `fairing_mass`, `sizing`. |
| `Phase` | One flight segment: `guidance`, `burn`, `duration`, `n_steps`, events, guidance parameters (`kick_angle`, `pitch_nodes`, `yaw_nodes`, `align_window`, `continuous_start`). |
| `Until` | Phase ends when a quantity crosses a value (root-solved). |
| `PointConstraint` | Bound a quantity at `<phase>.start`, `<phase>.end`, `<phase>.<event>`. |
| `PhaseConstraint` | Bound a quantity at every RK4 step of a phase (optionally from a timed event on). |
| `OrbitTarget` | Target orbit as equality constraints at a named point (`perigee_injection` · `apsides`). |
| `Objective` | `payload` · `prop_margin` (`stage`) · `point` (`where`, `quantity`, `sense`). |
| `DragTable(mach, cd)` | C_D(M) look-up, PCHIP; range policy see *Model summary*. |
| `Atmosphere` | `__call__(h) -> (rho, p)`, `temperature(h)`, `speed_of_sound(h)`. |
| `Mission` | Site, `target`, `payload` (float or `FreeVar`), `objective`, `launch_azimuth`, `q_max`, `point_constraints`, `phase_constraints`, constraint scales. |

### `AscentProblem`

| Method | Purpose |
|---|---|
| `__init__` | Builds the design vector (`self.vars`), validates, nominal stages `_stages_nom`. |
| `stages_for(prm)` | Stages with masses resolved for the design — **use this for masses, never `self.veh.stages`.** |
| `_stage_at_phase_start()` | Lowest attached stage index per phase (validation). |
| `simulate(x, record)` | Phase manager: initial state, events, durations, segments, bookkeeping. |
| `_propagate()` | Fixed-step RK4 kernel over one segment — the only integrator; reuse it. |
| `_rhs()` | Physics: ds/dt (gravity J2, drag, thrust, mass flow) and q. |
| `_drag_accel()` | Drag acceleration with C_D(Mach) — the only drag formula. |
| `_guidance()` | Builds the phase's thrust-direction closure `guid(tau, s)`. |
| `_quantities()` | Single source of truth for constrainable quantities (`QUANTITIES`). |
| `_solve_until()`, `_solve_alignment()`, `_root_in_window()` | Root-solved durations (warm-started `brentq`). |
| `objective()` / `objective_value()` | Scaled value to minimise / physical value for reporting. |
| `target_orbit(res)` | Osculating orbit at the `OrbitTarget` point. |
| `eq_constraints()` / `ineq_constraints()` | Constraint vectors (see below). |
| `solve(x0=..., ftol=1e-6)` | Feasibility pass + SLSQP. Result carries `history`: `[{"stage": "initial"\|"feas"\|"opt", "it", "x"}]` (scaled `x`; copied in the callback, no extra simulations). |

### Module functions

`geodetic_to_ecef`, `geodetic_lat_alt` (Bowring), `local_frame`, `direction`,
`inertial_azimuth`, `rotating_azimuth`, `orbit_state`, `kepler_elements`,
`linear_tangent`, `auto_guess`, `example`, `report`, `plot_elements`, `plot_history`
(design variables by key in physical units vs iteration + pitch/yaw profile overlay per
iterate, full flight and zoomed on T0 .. `zoom_point` + `zoom_after` (default first
`zero_aoa` phase start + 5 s); yaw shifted onto the `azimuth` branch), `var_unit` (unit from a
design-variable key; raises for an unknown key — extend it with every new variable kind).

### `simulate` result dict

`t`, `state`, `orbit` (at trajectory end), `points` (quantities + `_r`/`_v` at every named
point), `phase_samples` (per-step quantities for constrained phases, tagged with passed
events), `prop_margin` (per stage, usable propellant left above reserve), `q_max`,
`att_in` (attitude entering each phase), `payload`, `stages` (resolved), `params`, `log`
(only with `record=True`).

### Guidance laws (`Phase.guidance`)

`vertical` · `kick` (needs `kick_angle`) · `hold` (previous commanded attitude; powered or
coast; with `duration="aligned"` ends at AoA = 0 in the pitch plane) · `zero_aoa` ·
`control_points` · `none` (coast).

- Clean gravity turn = `vertical → kick → hold(aligned) → zero_aoa`.
- `control_points`: nodes evenly spaced in normalised **phase** time τ ∈ [0, 1] (they
  scale with the phase duration), linear interpolation (`np.interp`).
  `continuous_start=True` pins node 0 to the previous phase's final attitude; the listed
  `pitch_nodes`/`yaw_nodes` are then nodes 1…n. τ is relative to the whole phase, so a
  timed event inside the phase does not restart the profile.

### Durations (`Phase.duration`)

| Value | `T` (actual) | `T_nom` (step allocation) |
|---|---|---|
| `float` | fixed | same |
| `FreeVar` | design variable | its guess |
| `"burnout"` | usable propellant ÷ mdot − burn already used | same formula on `_stages_nom` and `burn_used_nom` |
| `"aligned"` (hold only) / `Until` | root-solved | same as `T` (no timed events allowed) |

### Events

`events_start` (at phase start) and `events_timed` `((t | FreeVar, name), ...)`. Known
events: `separate_stage` (drops dry mass + remaining propellant of the lowest stage, next
stage becomes active), `jettison_fairing`. Names unique per phase. A timed event splits
the phase into segments; the state just before the event is stored as point
`<phase>.<event>`.

### Design-variable keys (vector order)

`payload` (only if `Mission.payload` is a `FreeVar`), `azimuth`, `sizing.s1_fraction` (only
with `Vehicle.sizing`), then per phase: `<phase>.kick`, `<phase>.duration`,
`<phase>.<event>.t`, `<phase>.pitch[i]`, `<phase>.yaw[i]`. All scaled to [0, 1] in `x`.

### Objective

`objective(x)` = ±`objective_value(x)` / `Objective.scale` (minimised; sign flipped for
maximisation). Choose `scale` ≈ expected magnitude. Validation rejects: `payload`
objective with a fixed payload; `prop_margin` for a stage that burns in a `"burnout"`
phase (margin identically 0); unknown points/quantities.

### Constraint vectors

All rows scaled by their `scale` so one unit ≈ a comparably bad violation.

- Equality `eq_constraints` (= 0): target orbit at `OrbitTarget.where`.
  `perigee_injection`: r, v, γ, i (scales 1 km, 10 m/s, 0.1°, 0.1°).
  `apsides`: a, |h|, i (rejected for near-circular targets — d|h|/dγ = 0 at e = 0).
- Inequality `ineq_constraints` (≥ 0, "allowed − actual"): per-stage propellant margin,
  `q_max`, point constraints, phase constraints (one row per sample; ~140 rows for heat
  flux after jettison in the baseline).

### Solve strategy

1. **Feasibility pass:** `least_squares` on `[c_eq, min(c_ineq, 0)]`; payload frozen at its
   guess only for the `payload` objective (otherwise all variables free).
2. **SLSQP** on the objective from there, `ftol=1e-6` (≈ 0.003 kg on the payload scale;
   tighter only polishes constraints already at 1e-6 and doubles the runtime).

SLSQP started from an infeasible point stalls with "Positive directional derivative" —
don't remove pass 1. Seed new vehicles/missions with `auto_guess()`:

1. rotating-Earth launch azimuth for the target inclination;
2. kick root-solved for a target Earth-relative γ at S1 burnout (`gamma_burnout`);
3. S2 duration = `s2_prop_fraction` of usable S2 propellant;
4. S2 pitch from the linear-tangent law, θ_f root-solved for γ = 0 at the target point;
5. constant S2 yaw root-solved for the inclination (4/5 iterated 3×).

It raises if a root cannot be bracketed or a value lands outside its bounds.

### Reading the iteration log

```
[feas] 11 evals, max scaled violation 5.0e-11
[opt] it  5  payload [kg]   623.4  |c_eq|_inf 2.8e-06  min c_ineq 0.0e+00
```

- `|c_eq|_inf`: worst orbit miss in scaled units (1 = 1 km / 10 m/s / 0.1°).
- `min c_ineq`: tightest limit margin; 0 = some limit active, negative = violated (tiny
  negatives ~1e-9 are numerical noise on active constraints).
- Typical healthy run: objective settles in a few iterations, then constraint polishing;
  non-monotonic `|c_eq|` between iterations is normal for SQP (merit-function trade-off).
- Each iteration ≈ 13 simulations (1 + one per design variable) plus line-search steps.

## Smoothness rules (read before touching `simulate`)

- **Step counts never depend on design variables.** Each segment's `n` comes from nominal
  times (see *Durations*). Free durations and sizing change `dt`, not `n`.
- **Condition-ended phases are root-solved** on a fixed-`n` propagation
  (`_root_in_window`, tight `xtol`), never detected by "first step past the threshold".
- **Path constraints are per-sample rows**, not `max()` over a phase. Legacy exception:
  `Mission.q_max` uses a running max — tolerable while inactive, non-smooth at argmax
  switches; prefer `PhaseConstraint(..., "q", ...)` for new work.
- **Events at state-independent times**; ordering is checked on actual and nominal times.
- Caching: `_sim(x)` caches one simulation per `x` (objective and constraints share it);
  `_align_cache` warm-starts root brackets — it may change speed, never *which* root.

Smooth reformulations to use when adding constraints or models:

| Instead of | Use |
|---|---|
| `max(quantity over phase) ≤ lim` | `PhaseConstraint` (row per sample) or a KS aggregate |
| `\|x\| ≤ a` | two rows `a − x ≥ 0`, `a + x ≥ 0` |
| `min`/`max`/`clip` inside a model | softplus / smooth-min |
| step-crossing event detection | `Until` (root-solved) or `FreeVar` time + constraint |
| linear-interpolated tables (aero, atmosphere, Isp) | cubic spline / PCHIP (≥ C¹) |
| constraint active "only while X" | a defined window (`start_at=<event>` or own phase) |
| integral quantities (heat load) | extra integrated state in `_rhs` |
| discrete choices (node counts, recovery mode) | outer loop / continuation, not inside SLSQP |

## Modelling choices and trade-offs (keep unless asked)

- **Fairing jettison as a free timed event inside `s2_burn` + heat-flux `PhaseConstraint`**
  (current) vs. **splitting S2** into `s2_fairing_on` (`hold`, `Until("heat_flux", 1135,
  "falling", ...)`) and `s2_main` (`events_start=("jettison_fairing",)`,
  `continuous_start=True`). Both give the same optimum (549.22 vs 549.30 kg, jettison
  6.76 s after S2 ignition; measured with the former constant C_D = 0.3). The split mirrors a flight-software rule but is only defined
  where the condition crosses inside its window: at kick 0.5° S2 ignites at 123 km already
  below the limit, at 8° at 52 km and never drops below within 100 s — the simulation then
  raises and kills `auto_guess`/line searches. Use the free-time formulation for
  optimisation and design-space work; the split only for reproducing a rule from a
  converged solution.
- **Separation phase** (`hold`, unpowered, 5 s) + `continuous_start` on S2: attitude is
  continuous across staging (cost vs. a free jump ≈ 0.2 kg).
- **`perigee_injection`** for circular targets; **`apsides`** frees the injection point for
  elliptical ones (300 × 700 km: +10.6 kg, cutoff at γ ≈ 1°).

## Baseline (regression reference)

`python3 ascent_opt.py` with the shipped `example()` — generic two-stage launcher,
illustrative numbers, **not a real vehicle**; Andøya 69.29° N, 500 × 500 km, i = 97.4°,
S1 landing reserve 3.5 t, max-Q ≤ 45 kPa, heat flux ≤ 1135 W/m² after fairing jettison,
q ≤ 10 Pa at S1 burnout, objective payload:

- 12 design variables; feasibility pass ≈ 10 evals; SLSQP ≈ 15 iterations; ≈ 25–30 s.
- **Payload 540.51 kg**; at `s2_burn.end`: 500.00 × 500.00 km, i = 97.400°, γ = 0.
- Active: S2 propellant (full burn 297.5 s), heat flux at jettison (≈ 6.9 s after S2
  ignition). Inactive: max-Q (27.9 kPa), q at S1 burnout (8.95 Pa, Mach 9.0).
- Vertical rise (`Until` alt 150 m) ends at 7.76 s; gravity-turn handover attitude step
  ≈ 0.024° (Coriolis residual; pitch plane exact).
- `auto_guess` robustness: `gamma_burnout` ∈ {20, 28, 35, 45}° all converge to 540.51 kg.
- Drag: illustrative `DragTable` in `example()` (transonic peak 0.55 at M 1.1). With a
  constant table C_D = 0.3 the former `cd_a = 0.3·3.14` baseline (549.22 kg) is reproduced
  exactly; the Mach-dependent table costs 8.7 kg.

Variants (build from `example()` with `dataclasses.replace`):

| Variant | Result |
|---|---|
| `payload=500.0`, `Objective("prop_margin", scale=100, stage="S2")` | S2 margin **36.22 kg**, S2 burn 296.6 s |
| same with `Objective("point", 100, where="s2_burn.end", quantity="mass", sense="max")` | **1936.22 kg** (= 500 + 1300 + 100 + 36.22) |
| `PropSplit(72 t, FreeVar(0.70, 0.92, 60/72), dry_fixed=(2500, 700), dry_per_prop=(0.05, 0.05))`, stage masses `None`, S2 duration `FreeVar(100, 600, 280)` | s1_fraction **0.820** (59.05 / 12.95 t), payload **567.68 kg** (+27.2 kg), 17 it, from `gamma_burnout=20` (start-sensitive, see *Known limitations*) |
| `OrbitTarget(..., 300e3, 700e3, ..., "apsides")` vs `"perigee_injection"` | 804.1 vs 793.5 kg |
| 600 s `none` coast appended after `s2_burn` | 540.5 kg; target still met at `s2_burn.end` |

If a change moves a baseline by more than ~0.1 kg without a modelling reason, treat it as
a bug.

## Verification checklist (run after every change)

1. `python3 ascent_opt.py` converges ("Optimization terminated successfully"),
   `|c_eq|_inf < 1e-6`, min inequality ≥ −1e-6, baseline payload reproduced. Re-run the
   variants your change can affect.
2. **FD smoothness check** for every variable your change touches — derivatives must
   agree across step sizes (~4 significant digits; scatter = broken smoothness):
   ```python
   import ascent_opt as a, numpy as np

   p = a.example()
   x = a.auto_guess(p, "pitch_over", "s1_gravity_turn", "s2_burn", 35.0, 0.98, verbose=False)
   j = [k for k, _ in p.vars].index("pitch_over.kick")  # or any other key
   for h in (1e-5, 1e-6, 1e-7):
       e = np.zeros_like(x)
       e[j] = h
       print(h, (p.eq_constraints(x + e) - p.eq_constraints(x)) / h)
   ```
   For sizing changes check `"sizing.s1_fraction"` on the `PropSplit` variant.
3. Validation: every misconfiguration raises with a clear message (add a negative test
   per new option).
4. Inspect the plots: attitude continuity, AoA, q, phase boundaries, orbital elements.
5. Update the module docstring, this file (code map, baseline) if behaviour changed.

Test suite (`tests/`, pytest): `uv run pytest` runs the fast unit, validation and
FD-smoothness tests (~10 s); `uv run pytest -m slow` runs the full optimisations against
the baseline and variants above (~4 min). Add a negative test per new config option.

## Performance

- One simulation ≈ 48 ms (~310 RK4 steps + root-solve propagations); the profile is
  dominated by Python call overhead on 3-/7-element numpy arrays in `_rhs`,
  `geodetic_lat_alt`, `local_frame`, `direction` — not arithmetic.
- A solve ≈ 400–750 simulations.
- Speed-ups, in order of effort: (1) reuse the S1 trajectory for gradient columns of
  S2-only variables (9 of 12) via a custom `jac`; (2) evaluate FD columns in parallel;
  (3) plain-float math in the hot loop, geodetic latitude once per evaluation;
  (4) Numba-compiled propagator (guidance as data + compiled dispatch);
  (5) AD gradients (JAX) or collocation (Dymos/IPOPT) for MDO-scale work. Any of these
  must reproduce the baselines exactly.

## How to extend (recipes)

- **New constrainable quantity:** add to `QUANTITIES` and compute in `_quantities()` (only
  place). Then available to `PointConstraint`, `PhaseConstraint`, `Until`, `Objective`.
- **New constraint kind** (integral, relation between points, sub-simulation): append
  scaled "allowed − actual" rows in `ineq_constraints` (or residuals in
  `eq_constraints`), validate its references in `_validate`, keep it smooth.
- **New objective kind:** extend `Objective` (`__post_init__` field rules, `label`),
  `objective_value`, validation; decide whether the feasibility pass freezes anything.
- **New guidance law:** name in `known` (`_validate`), closure in `_guidance()` returning a
  unit vector `u(tau, s)`, parameter validation, new `FreeVar`s in `__init__` with key
  `<phase>.<name>`, and its unit in `var_unit()` (report.py) so `plot_history` can label it.
- **New event:** handle in `apply()` inside `simulate()`; document in `Phase`.
- **New duration type:** resolve `T` and a design-independent `T_nom` in `simulate()`;
  state-dependent → `_root_in_window` with a fixed-`n` propagation.
- **New sizing model** (MERs, N stages, engine sizing): implement like `PropSplit.stages()`
  returning resolved `Stage`s; register its `FreeVar`s in `__init__`; make `stages_for`
  dispatch to it; keep `_stages_nom` from the guesses.
- **Swap atmosphere / gravity / propulsion model:** keep signatures
  (`Atmosphere.__call__(h) -> (rho, p)`, `speed_of_sound(h)`, `_rhs`), keep it ≥ C¹.
- **New target formulation:** add an `OrbitTarget` mode with validation of degenerate cases.

## Known limitations / open items

- S1 steering is kick + gravity turn only → S1 lofts, S2 pitches from ~45° to −27°. A
  `control_points` phase late in S1 (above the sensible atmosphere) is the obvious lever.
- `control_points` interpolates yaw linearly in degrees **without wrap handling** — breaks
  for azimuths crossing ±180° (southbound launches). Fix before using such cases.
- Linear node interpolation → pitch-rate jumps at nodes (PCHIP would fix it).
- S1 landing reserve is a fixed mass: not coupled to staging conditions or to `PropSplit`
  (a smaller S1 stages faster and needs more landing propellant) → split optima for a
  reusable S1 are optimistic. No return-trajectory modelling.
- `PropSplit` variant is start-sensitive: from `auto_guess` with `gamma_burnout` 28/35° SLSQP
  stops at a spurious local optimum (≈ 524 kg, f = 0.8375 — below the baseline the variant
  contains); 20/45° reach 567.68 kg. Pre-existing: on the constant-C_D model a rounding-level
  change flips the 35° run from 579.0 to 509.2 kg, and a warm start from the baseline stops
  after one iteration. Treat split results from a single start with suspicion.
- `PropSplit`: two stages, engines fixed (`mdot`, Isp), linear dry-mass model.
- No attitude-rate limits inside control-point phases.
- Example C_D(M) table is illustrative (generic slender launcher), not vehicle data; one
  table per stage, no AoA or base-drag (engine on/off) dependence.
- Exponential atmosphere: its ideal-gas temperature falls without bound with altitude
  (≈ 194 K at 100 km), so Mach above ~80 km is unphysical (C_D sits on the plateau there).
- Exponential atmosphere overestimates density near 100 km; heat-flux results are
  model-dependent.
- No launch epoch: RAAN relative to the launch meridian at t = 0 (needed for SSO LTAN).
- Argument of perigee / true anomaly in the element plots are ill-defined near e = 0.
- `Mission.q_max` running-max constraint (see Smoothness rules).
- Single-file layout; a later split could be `models/` (earth, atmosphere, propulsion),
  `config.py` (dataclasses), `sim.py` (propagation, guidance, events), `problem.py`
  (constraints, objective, solve), `sizing.py`, `guess.py`, `report.py`. Keep public names
  stable if you split.

## Conventions

- Python ≥ 3.10, type hints on public functions, frozen dataclasses for configuration.
- Comments explain *why*; physics assumptions go in the module docstring.
- Don't change the example vehicle numbers casually — they are the regression baseline.
- Output files (`*.png`, `*.csv`) are generated, not committed.