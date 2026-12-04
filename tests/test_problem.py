"""AscentProblem: design vector, validation, simulation and smoothness (fast)."""

import dataclasses
import math

import numpy as np
import pytest
from conftest import prop_split_problem, rebuild, replace_phase

import auto_guess.main as a

KEYS = [
    "payload",
    "azimuth",
    "pitch_over.kick",
    "s2_burn.duration",
    "s2_burn.jettison_fairing.t",
    *(f"s2_burn.pitch[{i}]" for i in range(5)),
    "s2_burn.yaw[0]",
    "s2_burn.yaw[1]",
]


# ---- design vector
def test_design_vector_layout(prob):
    assert [k for k, _ in prob.vars] == KEYS
    x0 = prob.x0()
    assert np.all((0.0 <= x0) & (x0 <= 1.0))
    prm = prob.params(x0)
    for k, fv in prob.vars:
        assert prm[k] == pytest.approx(fv.guess)
    np.testing.assert_allclose(prob.to_phys(np.zeros(len(KEYS))), prob.lo)
    np.testing.assert_allclose(prob.to_phys(np.ones(len(KEYS))), prob.hi)


def test_fixed_payload_drops_variable(prob):
    p = rebuild(prob, payload=500.0, objective=a.Objective("prop_margin", scale=100, stage="S2"))
    assert [k for k, _ in p.vars] == KEYS[1:]


def test_prop_split_variable_and_stages(prob):
    p = prop_split_problem(prob)
    keys = [k for k, _ in p.vars]
    assert keys[:3] == ["payload", "azimuth", "sizing.s1_fraction"]
    s1, s2 = p.stages_for({"sizing.s1_fraction": 0.8})
    assert s1.m_prop == pytest.approx(57600.0) and s2.m_prop == pytest.approx(14400.0)
    assert s1.m_dry == pytest.approx(2500 + 0.05 * 57600) and s2.m_dry == pytest.approx(700 + 0.05 * 14400)
    nom = p._stages_nom
    assert nom[0].m_prop == pytest.approx(60000.0)


def test_stages_for_without_sizing(prob):
    assert prob.stages_for({}) is prob.veh.stages


def test_stage_at_phase_start(prob):
    assert prob._stage_at_phase_start() == [0, 0, 0, 0, 1, 1]


# ---- validation (each misconfiguration raises)
def test_duplicate_phase_names(prob):
    with pytest.raises(ValueError, match="phase names must be unique"):
        rebuild(prob, phases=list(prob.phases) + [prob.phases[-1]])


@pytest.mark.parametrize(
    "name, changes, msg",
    [
        ("separation", dict(events_start=("separate_stage", "separate_stage")), "event names must be unique"),
        ("vertical_rise", dict(events_timed=((1.0, "jettison_fairing"),)), "no timed events in an 'Until'"),
        ("pitch_over", dict(guidance="foo"), "unknown guidance"),
        ("pitch_over", dict(kick_angle=None), "'kick' needs kick_angle"),
        ("s2_burn", dict(yaw_nodes=()), "needs pitch_nodes and yaw_nodes"),
        ("pitch_over", dict(pitch_nodes=(a.FreeVar(0, 1, 0.5),)), "control nodes given"),
        ("separation", dict(guidance="zero_aoa"), "coast phases take"),
        ("pitch_over", dict(guidance="none", kick_angle=None), "burning phase needs a guidance law"),
        ("separation", dict(duration="burnout"), "'burnout' only valid for burning"),
        ("s1_gravity_turn", dict(duration="aligned"), "'aligned' requires 'hold'"),
        ("aoa_decay", dict(burn=False), "'aligned' hold must be powered"),
        ("aoa_decay", dict(events_start=("jettison_fairing",)), "no events allowed"),
        ("aoa_decay", dict(align_window=None), "align_window"),
        ("aoa_decay", dict(align_window=(5.0, 1.0)), "align_window"),
        ("pitch_over", dict(continuous_start=True), "continuous_start"),
        ("vertical_rise", dict(guidance="hold"), "'hold' needs an earlier phase"),
    ],
)
def test_phase_validation(prob, name, changes, msg):
    with pytest.raises(ValueError, match=msg):
        rebuild(prob, phases=replace_phase(prob, name, **changes))


def test_aligned_must_precede_zero_aoa(prob):
    with pytest.raises(ValueError, match="must be followed by 'zero_aoa'"):
        rebuild(prob, phases=replace_phase(prob, "s1_gravity_turn", guidance="kick", kick_angle=a.FreeVar(0, 1, 0.5)))


@pytest.mark.parametrize(
    "changes, msg",
    [
        (dict(target=a.OrbitTarget("nowhere.end", 500e3, 500e3, 97.4, "perigee_injection")), "OrbitTarget location"),
        (dict(point_constraints=(a.PointConstraint("x.end", "q", None, 1.0, 1.0),)), "PointConstraint location"),
        (dict(phase_constraints=(a.PhaseConstraint("x", "q", None, 1.0, 1.0, None),)), "unknown phase"),
        (
            dict(phase_constraints=(a.PhaseConstraint("s2_burn", "q", None, 1.0, 1.0, "nope"),)),
            "not a timed event",
        ),
        (dict(phase_constraints=(a.PhaseConstraint("separation", "q", None, 1.0, 1.0, None),)), None),
        (dict(payload=500.0), "needs Mission.payload as a FreeVar"),
        (dict(objective=a.Objective("point", 1.0, where="x.end", quantity="mass", sense="max")), "Objective location"),
        (dict(objective=a.Objective("prop_margin", 1.0, stage="S3")), "not in"),
        (dict(objective=a.Objective("prop_margin", 1.0, stage="S1")), "burns to burnout"),
    ],
)
def test_mission_validation(prob, changes, msg):
    if msg is None:  # valid configuration
        rebuild(prob, **changes)
        return
    with pytest.raises(ValueError, match=msg):
        rebuild(prob, **changes)


def test_aoa_constraint_in_coast_rejected(prob):
    phases = replace_phase(prob, "separation", guidance="none")
    with pytest.raises(ValueError, match="aoa undefined in coast"):
        rebuild(
            prob,
            phases=phases,
            phase_constraints=(a.PhaseConstraint("separation", "aoa", None, 1.0, 1.0, None),),
        )


# ---- simulation
def test_simulate_result_structure(prob):
    res = prob.simulate(prob.x0())
    assert set(res) == {
        "t",
        "state",
        "orbit",
        "points",
        "phase_samples",
        "prop_margin",
        "q_max",
        "att_in",
        "payload",
        "stages",
        "params",
        "log",
    }
    assert res["log"] == []
    names = [ph.name for ph in prob.phases]
    expected = {f"{n}.{w}" for n in names for w in ("start", "end")}
    expected |= {"separation.separate_stage", "s2_burn.jettison_fairing"}
    assert set(res["points"]) == expected
    for qd in res["points"].values():
        assert set(a.QUANTITIES) <= set(qd)
    assert set(res["phase_samples"]) == {"s2_burn"}
    assert res["att_in"]["vertical_rise"] is None
    assert res["payload"] == 500.0
    assert res["t"] == pytest.approx(res["points"]["s2_burn.end"]["t"])


def test_simulate_physics(prob):
    res = prob.simulate(prob.x0())
    pts = res["points"]
    # vertical rise ends at 150 m geodetic altitude (Until, root-solved)
    assert pts["vertical_rise.end"]["alt"] == pytest.approx(150.0, abs=1e-6)
    # aligned hold ends at zero AoA
    assert pts["aoa_decay.end"]["aoa"] == pytest.approx(0.0, abs=0.1)
    # S1 burns to burnout: margin exactly zero
    assert res["prop_margin"][0] == pytest.approx(0.0, abs=1e-6)
    # event points hold the state before the event; '<phase>.start' is after start events
    s1 = prob.veh.stages[0]
    dm_sep = pts["separation.separate_stage"]["mass"] - pts["separation.start"]["mass"]
    assert dm_sep == pytest.approx(s1.m_dry + s1.prop_reserve, abs=1e-6)
    assert pts["separation.end"]["mass"] == pts["separation.start"]["mass"]  # unpowered
    passed = [p for p, _ in res["phase_samples"]["s2_burn"]]
    i = passed.index(("jettison_fairing",))
    m_before = pts["s2_burn.jettison_fairing"]["mass"]
    assert m_before - res["phase_samples"]["s2_burn"][i][1]["mass"] == pytest.approx(300.0, abs=1e-6)
    m0 = sum(st.m_dry + st.m_prop for st in prob.veh.stages) + prob.veh.fairing_mass + 500.0
    assert pts["vertical_rise.start"]["mass"] == pytest.approx(m0)


def test_simulate_record_log(prob):
    res = prob.simulate(prob.x0(), record=True)
    log = res["log"]
    assert log[-1]["phase"] == "end"
    assert {r["phase"] for r in log} == {ph.name for ph in prob.phases} | {"end"}
    t = np.array([r["t"] for r in log])
    assert np.all(np.diff(t) > 0)
    assert {"alt", "pitch", "yaw", "aoa", "oe_a", "oe_inc", "gamma_inertial"} <= set(log[0])


def test_step_counts_fixed(prob):
    """Step counts do not depend on design variables (smoothness rule)."""
    x = prob.x0()
    n0 = len(prob.simulate(x, record=True)["log"])
    x2 = x.copy()
    x2[KEYS.index("s2_burn.duration")] = 0.9
    x2[KEYS.index("s2_burn.jettison_fairing.t")] = 0.5
    assert len(prob.simulate(x2, record=True)["log"]) == n0


def test_simulate_deterministic_and_cached(prob):
    x = prob.x0()
    r1 = prob._sim(x)
    assert prob._sim(x.copy()) is r1
    # re-simulating only differs by the warm-started root bracket (brentq xtol 1e-11)
    np.testing.assert_allclose(prob.simulate(x)["state"], r1["state"], rtol=1e-9)


def test_event_outside_phase_raises(prob):
    phases = replace_phase(prob, "s2_burn", events_timed=((400.0, "jettison_fairing"),))
    p = rebuild(prob, phases=phases)
    with pytest.raises(ValueError, match="strictly inside the phase"):
        p.simulate(p.x0())


# ---- objective and constraints
def test_objective_scaling(prob):
    x = prob.x0()
    assert prob.objective_value(x) == pytest.approx(500.0)
    assert prob.objective(x) == pytest.approx(-500.0 / 3000.0)
    p = rebuild(
        prob,
        payload=500.0,
        objective=a.Objective("point", 100.0, where="s2_burn.end", quantity="mass", sense="min"),
    )
    xp = p.x0()
    assert p.objective(xp) == pytest.approx(p.objective_value(xp) / 100.0)
    assert p.objective_value(xp) == pytest.approx(p.simulate(xp)["points"]["s2_burn.end"]["mass"])


def test_constraint_shapes(prob):
    x = prob.x0()
    assert prob.eq_constraints(x).shape == (4,)
    c = prob.ineq_constraints(x)
    res = prob._sim(x)
    n_hf = sum("jettison_fairing" in passed for passed, _ in res["phase_samples"]["s2_burn"])
    assert c.shape == (2 + 1 + 1 + n_hf,)
    assert c[0] == pytest.approx(res["prop_margin"][0] / 10.0)
    assert c[2] == pytest.approx((45e3 - res["q_max"]) / 1000.0)


def test_apsides_constraints(prob):
    p = rebuild(prob, target=a.OrbitTarget("s2_burn.end", 300e3, 700e3, 97.4, "apsides"))
    assert p.eq_constraints(p.x0()).shape == (3,)


# ---- auto_guess
def test_auto_guess(guess):
    p, x = guess
    assert np.all((0.0 <= x) & (x <= 1.0))
    o = p.target_orbit(p.simulate(x))
    assert o["gamma"] == pytest.approx(0.0, abs=1e-4)
    assert o["inc"] == pytest.approx(97.4, abs=1e-4)
    gamma_bo = p.simulate(x)["points"]["s1_gravity_turn.end"]["gamma_rel"]
    assert gamma_bo == pytest.approx(35.0, abs=1e-4)
    prm = p.params(x)
    assert prm["s2_burn.duration"] == pytest.approx(0.98 * (12000 - 100) / 40)
    assert prm["payload"] == pytest.approx(500.0)


@pytest.mark.parametrize(
    "args, msg",
    [
        (("nope", "s1_gravity_turn", "s2_burn", 35.0, 0.98), "unknown phase"),
        (("aoa_decay", "s1_gravity_turn", "s2_burn", 35.0, 0.98), "kick_phase must be 'kick'"),
        (("pitch_over", "s1_gravity_turn", "s2_burn", 35.0, 0.0), "s2_prop_fraction"),
        (("pitch_over", "s1_gravity_turn", "s2_burn", 89.0, 0.98), "cannot bracket kick"),
    ],
)
def test_auto_guess_invalid(prob, args, msg):
    with pytest.raises(ValueError, match=msg):
        a.auto_guess(prob, *args, verbose=False)


# ---- finite-difference smoothness (AGENTS.md checklist item 2)
@pytest.mark.parametrize(
    "key", ["pitch_over.kick", "s2_burn.duration", "s2_burn.jettison_fairing.t", "s2_burn.pitch[2]"]
)
def test_fd_smoothness(guess, key):
    p, x = guess
    j = KEYS.index(key)
    c0 = np.concatenate((p.eq_constraints(x), p.ineq_constraints(x)))
    d = []
    for h in (1e-5, 1e-6):
        e = np.zeros_like(x)
        e[j] = h
        d.append((np.concatenate((p.eq_constraints(x + e), p.ineq_constraints(x + e))) - c0) / h)
    big = np.abs(d[0]) > 1e-3 * np.max(np.abs(d[0]))
    np.testing.assert_allclose(d[1][big], d[0][big], rtol=1e-3)


def test_fd_smoothness_prop_split(prob):
    p = prop_split_problem(prob)
    x = p.x0()
    j = [k for k, _ in p.vars].index("sizing.s1_fraction")
    c0 = p.eq_constraints(x)
    d = []
    for h in (1e-5, 1e-6):
        e = np.zeros_like(x)
        e[j] = h
        d.append((p.eq_constraints(x + e) - c0) / h)
    np.testing.assert_allclose(d[1], d[0], rtol=1e-3)
    assert not any(math.isnan(v) for v in d[0])


# ---- Mach number and drag
def air_state(alt, airspeed, mass=10000.0):
    """ECI state at t = 0 with the given geodetic altitude and Earth-relative speed (east)."""
    r = a.geodetic_to_ecef(45.0, 10.0, alt)
    _, east, _ = a.local_frame(r)
    v = np.array([-a.OMEGA * r[1], a.OMEGA * r[0], 0.0]) + airspeed * east
    return np.concatenate((r, v, [mass]))


def test_mach_is_airspeed_over_local_speed_of_sound(prob):
    for alt, vr in ((1e3, 250.0), (12e3, 600.0), (40e3, 1500.0)):
        qd = prob._quantities(0.0, air_state(alt, vr), np.zeros(3))
        assert qd["v_rel"] == pytest.approx(vr, rel=1e-9)
        assert qd["mach"] == pytest.approx(qd["v_rel"] / prob.atm.speed_of_sound(qd["alt"]), rel=1e-12)


def test_mach_follows_temperature(prob):
    """Same altitude and airspeed, two atmospheres with different temperature:
    M1 / M2 = sqrt(T2 / T1), consistent with a = sqrt(gamma R T)."""
    cold = dataclasses.replace(prob.atm, rho0=1.40)  # T0 = p0 / (rho0 R) ~ 252 K
    p_cold = a.AscentProblem(prob.veh, list(prob.phases), prob.mis, cold)
    s = air_state(5e3, 400.0)
    q_warm = prob._quantities(0.0, s, np.zeros(3))
    q_cold = p_cold._quantities(0.0, s, np.zeros(3))
    h = q_warm["alt"]
    T_warm, T_cold = prob.atm.temperature(h), cold.temperature(h)
    assert T_cold < T_warm
    assert q_cold["mach"] / q_warm["mach"] == pytest.approx(math.sqrt(T_warm / T_cold), rel=1e-12)
    assert q_cold["mach"] == pytest.approx(400.0 / math.sqrt(1.4 * 287.053 * T_cold), rel=1e-9)


@pytest.mark.parametrize("alt, vr", [(2e3, 150.0), (11e3, 380.0), (20e3, 900.0)])
def test_drag_uses_table_cd_rho_airspeed_and_area(prob, alt, vr):
    st = prob.veh.stages[0]
    st2 = dataclasses.replace(st, a_ref=2.0 * st.a_ref)  # drag doubles, nothing else changes
    s = air_state(alt, vr)
    d_acc = prob._rhs(s, np.zeros(3), False, st2)[0][3:6] - prob._rhs(s, np.zeros(3), False, st)[0][3:6]
    qd = prob._quantities(0.0, s, np.zeros(3))
    rho, _ = prob.atm(qd["alt"])
    vrel = s[3:6] - np.array([-a.OMEGA * s[1], a.OMEGA * s[0], 0.0])
    cd = st.cd(qd["mach"])
    expected = -0.5 * rho * vr * cd * st.a_ref / s[6] * vrel  # D/m along -v_rel
    np.testing.assert_allclose(d_acc, expected, rtol=1e-6, atol=1e-12)
    assert np.linalg.norm(expected) * s[6] == pytest.approx(0.5 * rho * vr**2 * cd * st.a_ref, rel=1e-9)
