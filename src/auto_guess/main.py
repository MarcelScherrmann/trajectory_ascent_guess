#!/usr/bin/env python3
"""
ascent_opt.py - launch vehicle ascent optimisation by direct (single) shooting.

Objective (Mission.objective): maximise payload, maximise a stage's propellant margin at
a fixed payload, or maximise/minimise any quantity at a named point.
Vehicle sizing (Vehicle.sizing = PropSplit): optionally optimise the S1/S2 propellant split
at fixed total propellant, with dry mass = fixed + k * propellant per stage; engines
(mdot, Isp) unchanged, so burn times and T/W follow the split.

Model - every assumption is explicit; anything undefined raises instead of falling back:
  * 3-DOF point mass, integrated in ECI (ECI == ECEF at t = 0), rotating Earth.
  * WGS84 ellipsoid for launch site and geodetic altitude; J2 gravity.
  * Atmosphere: exponential density/pressure (swap `Atmosphere` for US76/NRLMSISE).
    Temperature from the ideal-gas law on the same model, T = p / (rho R); speed of sound
    a = sqrt(gamma R T) (calorically perfect gas; gamma, R are Atmosphere fields). T falls
    without bound with altitude (unphysical above ~80 km, where drag is negligible).
  * Thrust: constant mdot per stage, Isp blended linearly sea-level -> vacuum with p/p0.
  * Drag: D = 0.5 rho v_rel^2 C_D(M) A_ref along -v_rel; no lift. A_ref (Stage.a_ref) and
    C_D(M) (Stage.cd, a DragTable) of the lowest attached stage. No wind: the air
    co-rotates with the Earth, v_rel = v - omega x r, Mach M = |v_rel| / a(h).
    DragTable: PCHIP interpolation (C^1, exact at the points, no overshoot); the table
    must start at M = 0 (M < 0 raises) and end on a plateau (last two C_D equal), above
    its last Mach point C_D is held constant (hypersonic Mach independence, C^1).
    The example table is illustrative (generic slender launcher), not vehicle data.
  * Guidance laws per phase:
      'vertical'        thrust along local geodetic up (ellipsoid normal)
      'kick'            pitch 90 -> 90-kick linearly in time, yaw = launch azimuth
      'hold'            hold the previous phase's final local pitch/yaw, powered or
                        unpowered (e.g. stage separation). With duration='aligned' it
                        lasts until the Earth-relative velocity has rotated onto the held
                        attitude (AoA = 0); that duration is solved, not optimised
      'zero_aoa'        thrust along Earth-relative velocity (gravity turn)
      'control_points'  pitch / yaw linearly interpolated between evenly spaced nodes;
                        continuous_start=True pins node 0 to the previous phase's final
                        attitude (pitch_nodes / yaw_nodes then define nodes 1..n)
      'none'            coast, no thrust
    Clean gravity turn = vertical -> kick -> hold -> zero_aoa: attitude is continuous and
    the zero-AoA phase starts with AoA exactly 0 in the pitch plane.
    Pitch = elevation of thrust above local geodetic horizontal,
    yaw   = azimuth from geodetic north, clockwise.  [deg]
    (Injection flight-path angle in the terminal constraint is geocentric/osculating.)
  * Constraints beyond the target orbit (all in Mission / Phase definitions):
      PointConstraint   bound any quantity at '<phase>.start', '<phase>.end' or at an
                        event '<phase>.<event>' (e.g. q at S1 burnout, heat flux at
                        fairing jettison)
      PhaseConstraint   bound a quantity at every integration step of a phase,
                        optionally only from an event inside it onwards (e.g. heat flux
                        after fairing jettison); one smooth inequality per step
      Until             phase ends when a quantity crosses a value (root-solved)
      FreeVar event time timed events (e.g. fairing jettison) can be optimised
    Quantities: t, alt, q, heat_flux (free-molecular 0.5*rho*v_rel^3), v_rel, mach,
    v_inertial, gamma_rel, aoa, mass.
  * Target orbit: OrbitTarget, equality constraints at a named point (e.g. 's2_burn.end'
    = S2 burnout), so phases may follow it (coast, deorbit, ...). Two formulations:
      'perigee_injection'  r = r_p, v = v_p, gamma = 0, i  (required for circular targets)
      'apsides'            a, |h|, i; injection point free (elliptical targets only - for
                           e = 0 the |h| constraint is degenerate, dh/dgamma = 0)
    Orbit altitudes are referenced to the WGS84 equatorial radius.
  * Optimiser: SLSQP with finite-difference gradients. Fixed-step RK4 with step counts
    fixed per segment (from nominal durations) so the shooting map is smooth in the
    free phase durations. The 'aligned' hold duration is found by root-finding on a
    fixed-step-count propagation, so it is a smooth function of the design variables.
  * Optimiser history: solve() returns the scaled design vector of the initial guess, the
    feasibility-pass result and every SLSQP iterate as `history` (copies only, no extra
    simulations, so results are unchanged); plot_history() turns it into a per-variable
    plot vs iteration and pitch/yaw profile overlays, full flight and zoomed on T0 .. a named
    point + margin (default: gravity-turn start + 5 s; iterates re-simulated).
"""

from __future__ import annotations

# Re-export the public API so `import auto_guess.main` keeps working.
from auto_guess.ascent_problem import AscentProblem
from auto_guess.atmosphere import Atmosphere
from auto_guess.drag_table import DragTable
from auto_guess.example import example
from auto_guess.free_var import FreeVar
from auto_guess.guess import auto_guess
from auto_guess.helper import (
    B_WGS,
    D2R,
    E2,
    EP2,
    F_WGS,
    G0,
    J2,
    MU,
    OMEGA,
    QUANTITIES,
    RE,
    direction,
    geodetic_lat_alt,
    geodetic_to_ecef,
    inertial_azimuth,
    kepler_elements,
    linear_tangent,
    local_frame,
    orbit_state,
    rotating_azimuth,
)
from auto_guess.mission import Mission
from auto_guess.objective import Objective
from auto_guess.orbit_target import OrbitTarget
from auto_guess.phase import Phase
from auto_guess.phase_constraint import PhaseConstraint
from auto_guess.point_constraint import PointConstraint
from auto_guess.prop_split import PropSplit
from auto_guess.report import plot_elements, plot_history, report, var_unit
from auto_guess.stage import Stage
from auto_guess.until import Until
from auto_guess.vehicle import Vehicle

__all__ = [
    "AscentProblem",
    "Atmosphere",
    "DragTable",
    "FreeVar",
    "Mission",
    "Objective",
    "OrbitTarget",
    "Phase",
    "PhaseConstraint",
    "PointConstraint",
    "PropSplit",
    "Stage",
    "Until",
    "Vehicle",
    "B_WGS",
    "D2R",
    "E2",
    "EP2",
    "F_WGS",
    "G0",
    "J2",
    "MU",
    "OMEGA",
    "QUANTITIES",
    "RE",
    "auto_guess",
    "direction",
    "example",
    "geodetic_lat_alt",
    "geodetic_to_ecef",
    "inertial_azimuth",
    "kepler_elements",
    "linear_tangent",
    "local_frame",
    "orbit_state",
    "plot_elements",
    "plot_history",
    "report",
    "rotating_azimuth",
    "var_unit",
]


def main() -> None:
    """Entry point (`auto-guess` command): optimise the shipped example and report."""
    import time

    prob = example()
    print(f"{len(prob.vars)} design variables")
    t0 = time.time()
    x0 = auto_guess(
        prob,
        kick_phase="pitch_over",
        s1_burnout_phase="s1_gravity_turn",
        s2_phase="s2_burn",
        gamma_burnout=35.0,
        s2_prop_fraction=0.98,
    )
    print(f"auto_guess took {time.time() - t0:.1f} s")
    sol = prob.solve(x0=x0)
    print(f"\n{sol.message} ({sol.nit} iterations, {time.time() - t0:.0f} s)")
    report(prob, sol.x)
    plot_history(prob, sol.history)


if __name__ == "__main__":
    main()
