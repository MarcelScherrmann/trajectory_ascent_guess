"""Physics-based initial guess for the design vector."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from auto_guess.ascent_problem import AscentProblem
from auto_guess.free_var import FreeVar
from auto_guess.helper import linear_tangent, rotating_azimuth


def auto_guess(
    prob: AscentProblem,
    kick_phase: str,
    s1_burnout_phase: str,
    s2_phase: str,
    gamma_burnout: float,
    s2_prop_fraction: float,
    verbose=True,
):
    """Physics-based initial guess (scaled design vector). Overwrites the guesses of
    launch azimuth, kick angle, S2 duration and S2 pitch / yaw nodes; payload and any
    other variable keep their configured guess.

      1. azimuth      rotating-Earth launch azimuth for the target inclination
      2. kick         root-solved so Earth-relative gamma at end of `s1_burnout_phase`
                      equals `gamma_burnout` [deg] (geodetic frame)
      3. S2 duration  `s2_prop_fraction` of the usable S2 propellant (above reserve)
      4. S2 pitch     linear-tangent from the S2 start attitude to theta_f, with theta_f
                      root-solved for zero flight-path angle at the OrbitTarget point
      5. S2 yaw       constant, root-solved for the target inclination (4 and 5 iterated)
    Anything that cannot be bracketed or ends up outside its bounds raises."""
    by_name = {ph.name: ph for ph in prob.phases}
    for n in (kick_phase, s1_burnout_phase, s2_phase):
        if n not in by_name:
            raise ValueError(f"auto_guess: unknown phase '{n}'")
    kph, s2 = by_name[kick_phase], by_name[s2_phase]
    if kph.guidance != "kick" or s2.guidance != "control_points":
        raise ValueError("auto_guess: kick_phase must be 'kick', s2_phase 'control_points'")
    if not isinstance(s2.duration, FreeVar):
        raise ValueError("auto_guess: s2_phase duration must be a FreeVar")
    if not 0.0 < s2_prop_fraction <= 1.0:
        raise ValueError("auto_guess: s2_prop_fraction must be in (0, 1]")

    keys = [k for k, _ in prob.vars]
    fvs = dict(prob.vars)
    x = prob.x0()

    def put(key, val):
        f = fvs[key]
        if not f.lo <= val <= f.hi:
            raise ValueError(f"auto_guess: {key} = {val:.3f} outside bounds [{f.lo}, {f.hi}]")
        x[keys.index(key)] = (val - f.lo) / (f.hi - f.lo)

    def bracket_root(fun, lo, hi, what):
        f_lo, f_hi = fun(lo), fun(hi)
        if f_lo * f_hi > 0:
            raise ValueError(f"auto_guess: cannot bracket {what} in [{lo}, {hi}] (residuals {f_lo:.3f}, {f_hi:.3f})")
        return brentq(fun, lo, hi, xtol=1e-6)

    mis = prob.mis
    tg = mis.target
    rp, ra, vp = tg.rp_ra_vp()

    # 1. azimuth
    az = rotating_azimuth(mis.site_lat, tg.inclination, vp, mis.launch_azimuth.guess)
    put("azimuth", az)

    # 3. S2 duration (stage index = separations before/at the S2 phase)
    n_sep = sum(
        ev == "separate_stage"
        for ph in prob.phases[: prob.phases.index(s2) + 1]
        for ev in list(ph.events_start) + [e for _, e in ph.events_timed]
    )
    st2 = prob.stages_for(prob.params(x))[n_sep]
    T2 = s2_prop_fraction * (st2.m_prop - st2.prop_reserve) / st2.mdot
    put(f"{s2.name}.duration", T2)

    # 2. kick for target burnout gamma (S2 part of the run is irrelevant here)
    kf = fvs[f"{kph.name}.kick"]

    def g_kick(k):
        put(f"{kph.name}.kick", k)
        return prob.simulate(x)["points"][f"{s1_burnout_phase}.end"]["gamma_rel"] - gamma_burnout

    kick = bracket_root(g_kick, kf.lo, kf.hi, "kick angle")
    put(f"{kph.name}.kick", kick)

    # 4./5. S2 pitch (linear tangent) and constant yaw
    n_tot = len(s2.pitch_nodes) + (1 if s2.continuous_start else 0)
    tau_p = np.linspace(0.0, 1.0, n_tot)[(1 if s2.continuous_start else 0) :]
    ny_tot = len(s2.yaw_nodes) + (1 if s2.continuous_start else 0)
    res0 = prob.simulate(x)
    theta0 = res0["att_in"][s2.name][0] if s2.continuous_start else res0["points"][f"{s2.name}.start"]["gamma_rel"]

    def set_pitch(thf):
        for i, v in enumerate(linear_tangent(theta0, thf, tau_p)):
            put(f"{s2.name}.pitch[{i}]", float(v))

    def set_yaw(y):
        for i in range(len(s2.yaw_nodes)):
            put(f"{s2.name}.yaw[{i}]", y)

    p_lo = max(f.lo for f in s2.pitch_nodes) + 1e-6
    p_hi = min(theta0, min(f.hi for f in s2.pitch_nodes)) - 1e-6
    y_lo = max(f.lo for f in s2.yaw_nodes) + 1e-6
    y_hi = min(f.hi for f in s2.yaw_nodes) - 1e-6
    yaw = res0["att_in"][s2.name][1] if s2.continuous_start else az
    yaw = min(max(yaw, y_lo), y_hi)
    set_yaw(yaw)
    for _ in range(3):

        def g_pitch(thf):
            set_pitch(thf)
            return prob.target_orbit(prob.simulate(x))["gamma"]

        thf = bracket_root(g_pitch, p_lo, p_hi, "S2 final pitch")
        set_pitch(thf)

        def g_yaw(y):
            set_yaw(y)
            return prob.target_orbit(prob.simulate(x))["inc"] - tg.inclination

        yaw = bracket_root(g_yaw, y_lo, y_hi, "S2 yaw")
        set_yaw(yaw)

    if verbose:
        o = prob.target_orbit(prob.simulate(x))
        print(
            f"auto_guess: azimuth {az:.3f} deg, kick {kick:.3f} deg "
            f"(gamma_bo {gamma_burnout} deg), S2 {T2:.1f} s, "
            f"theta {theta0:.2f} -> {thf:.2f} deg, yaw {yaw:.3f} deg"
        )
        print(
            f"            guess orbit: hp {o['hp'] / 1e3:.1f} km, ha {o['ha'] / 1e3:.1f} km, "
            f"i {o['inc']:.3f} deg, gamma {o['gamma']:.4f} deg"
        )
    return x
