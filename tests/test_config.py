"""Construction-time validation of the configuration dataclasses."""

import dataclasses
import math

import pytest

import auto_guess.main as a


def stage(**kw):
    d = dict(name="S", m_dry=1000.0, m_prop=5000.0, prop_reserve=0.0, mdot=10.0, isp_sl=280.0, isp_vac=310.0, cd_a=1.0)
    d.update(kw)
    return a.Stage(**d)


# ---- FreeVar
def test_freevar_ok():
    fv = a.FreeVar(0.0, 1.0, 0.5)
    assert (fv.lo, fv.hi, fv.guess) == (0.0, 1.0, 0.5)
    a.FreeVar(0.0, 1.0, 0.0)
    a.FreeVar(0.0, 1.0, 1.0)


@pytest.mark.parametrize("args", [(1.0, 1.0, 1.0), (2.0, 1.0, 1.5), (0.0, 1.0, -0.1), (0.0, 1.0, 1.1)])
def test_freevar_inconsistent(args):
    with pytest.raises(ValueError, match="inconsistent FreeVar"):
        a.FreeVar(*args)


def test_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.FreeVar(0.0, 1.0, 0.5).lo = 2.0


# ---- PropSplit / Vehicle
def split(**kw):
    d = dict(total_prop=1000.0, s1_fraction=a.FreeVar(0.5, 0.9, 0.7), dry_fixed=(100.0, 50.0), dry_per_prop=(0.1, 0.2))
    d.update(kw)
    return a.PropSplit(**d)


def test_propsplit_stages():
    base = (stage(name="S1", m_dry=None, m_prop=None), stage(name="S2", m_dry=None, m_prop=None))
    s1, s2 = split().stages(base, 0.8)
    assert s1.m_prop == pytest.approx(800.0) and s2.m_prop == pytest.approx(200.0)
    assert s1.m_dry == pytest.approx(100.0 + 80.0) and s2.m_dry == pytest.approx(50.0 + 40.0)
    assert (s1.name, s2.name, s1.mdot) == ("S1", "S2", 10.0)


@pytest.mark.parametrize(
    "kw, msg",
    [
        (dict(s1_fraction=a.FreeVar(0.0, 0.9, 0.5)), "inside"),
        (dict(s1_fraction=a.FreeVar(0.5, 1.0, 0.7)), "inside"),
        (dict(total_prop=0.0), "non-negative"),
        (dict(dry_fixed=(-1.0, 0.0)), "non-negative"),
        (dict(dry_per_prop=(0.1, -0.1)), "non-negative"),
    ],
)
def test_propsplit_invalid(kw, msg):
    with pytest.raises(ValueError, match=msg):
        split(**kw)


def test_vehicle_masses_required_without_sizing():
    a.Vehicle(stages=(stage(),), fairing_mass=100.0)
    with pytest.raises(ValueError, match="required without sizing"):
        a.Vehicle(stages=(stage(m_dry=None),), fairing_mass=100.0)


def test_vehicle_sizing_rules():
    none = dict(m_dry=None, m_prop=None)
    veh = a.Vehicle(stages=(stage(**none), stage(**none)), fairing_mass=0.0, sizing=split())
    assert veh.sizing is not None
    with pytest.raises(ValueError, match="two-stage"):
        a.Vehicle(stages=(stage(**none),), fairing_mass=0.0, sizing=split())
    with pytest.raises(ValueError, match="must be None"):
        a.Vehicle(stages=(stage(), stage(**none)), fairing_mass=0.0, sizing=split())


# ---- Until / constraints
def test_until():
    a.Until("alt", 150.0, "rising", (1.0, 30.0))
    with pytest.raises(ValueError, match="bad Until"):
        a.Until("foo", 1.0, "rising", (1.0, 2.0))
    with pytest.raises(ValueError, match="bad Until"):
        a.Until("alt", 1.0, "up", (1.0, 2.0))
    with pytest.raises(ValueError, match="bad Until window"):
        a.Until("alt", 1.0, "rising", (0.0, 2.0))
    with pytest.raises(ValueError, match="bad Until window"):
        a.Until("alt", 1.0, "rising", (3.0, 2.0))


@pytest.mark.parametrize("cls, first", [(a.PointConstraint, "x.end"), (a.PhaseConstraint, "x")])
def test_constraints(cls, first):
    extra = {"start_at": None} if cls is a.PhaseConstraint else {}
    cls(first, "q", lower=None, upper=1.0, scale=1.0, **extra)
    with pytest.raises(ValueError, match="unknown quantity"):
        cls(first, "nope", lower=None, upper=1.0, scale=1.0, **extra)
    with pytest.raises(ValueError, match="no bound"):
        cls(first, "q", lower=None, upper=None, scale=1.0, **extra)


# ---- Objective
def test_objective_ok_and_labels():
    assert a.Objective("payload", 1.0).label() == "payload [kg]"
    assert a.Objective("prop_margin", 1.0, stage="S2").label() == "S2 prop margin [kg]"
    o = a.Objective("point", 1.0, where="p.end", quantity="mass", sense="max")
    assert o.label() == "max mass @ p.end"


@pytest.mark.parametrize(
    "args, kw, msg",
    [
        (("foo", 1.0), {}, "unknown Objective kind"),
        (("payload", 0.0), {}, "scale must be > 0"),
        (("payload", 1.0), dict(stage="S1"), "'stage' not allowed"),
        (("prop_margin", 1.0), {}, "'stage' required"),
        (("point", 1.0), dict(where="p.end", quantity="mass"), "'sense' required"),
        (("point", 1.0), dict(where="p.end", quantity="nope", sense="max"), "bad point Objective"),
        (("point", 1.0), dict(where="p.end", quantity="mass", sense="up"), "bad point Objective"),
    ],
)
def test_objective_invalid(args, kw, msg):
    with pytest.raises(ValueError, match=msg):
        a.Objective(*args, **kw)


# ---- OrbitTarget
def test_orbit_target_rp_ra_vp():
    tg = a.OrbitTarget("p.end", 500e3, 500e3, 97.4, "perigee_injection")
    rp, ra, vp = tg.rp_ra_vp()
    assert rp == ra == a.RE + 500e3
    assert vp == pytest.approx(math.sqrt(a.MU / rp))


def test_orbit_target_invalid():
    with pytest.raises(ValueError, match="unknown OrbitTarget mode"):
        a.OrbitTarget("p.end", 500e3, 500e3, 97.4, "foo")
    with pytest.raises(ValueError, match="apogee below perigee"):
        a.OrbitTarget("p.end", 600e3, 500e3, 97.4, "perigee_injection")
    with pytest.raises(ValueError, match="degenerate"):
        a.OrbitTarget("p.end", 500e3, 505e3, 97.4, "apsides")
    a.OrbitTarget("p.end", 300e3, 700e3, 97.4, "apsides")


# ---- Atmosphere
def test_atmosphere():
    atm = a.Atmosphere(rho0=1.225, h_rho=7200.0, p0=101325.0, h_p=7000.0)
    assert atm(0.0) == (1.225, 101325.0)
    assert atm(-100.0) == (1.225, 101325.0)  # clamped below sea level
    rho, p = atm(7200.0)
    assert rho == pytest.approx(1.225 / math.e)
    assert p == pytest.approx(101325.0 * math.exp(-7200.0 / 7000.0))


# ---- Phase defaults
def test_phase_defaults():
    ph = a.Phase("p", "vertical", True, 10.0, n_steps=5)
    assert ph.events_start == () and ph.events_timed == ()
    assert ph.kick_angle is None and ph.align_window is None
    assert ph.pitch_nodes == () and ph.yaw_nodes == () and ph.continuous_start is False
