import dataclasses

import pytest

import auto_guess.main as a


@pytest.fixture
def prob():
    """Fresh example problem (AscentProblem keeps caches, so not shared)."""
    return a.example()


@pytest.fixture(scope="module")
def guess():
    """Example problem and its auto_guess design vector (expensive, shared per module)."""
    p = a.example()
    x = a.auto_guess(p, "pitch_over", "s1_gravity_turn", "s2_burn", 35.0, 0.98, verbose=False)
    return p, x


def rebuild(p, *, vehicle=None, phases=None, mission=None, **mission_changes):
    """New AscentProblem from `p` with parts replaced (runs validation again)."""
    mis = mission if mission is not None else p.mis
    if mission_changes:
        mis = dataclasses.replace(mis, **mission_changes)
    return a.AscentProblem(vehicle or p.veh, phases if phases is not None else list(p.phases), mis, p.atm)


def replace_phase(p, name, **changes):
    return [dataclasses.replace(ph, **changes) if ph.name == name else ph for ph in p.phases]


def prop_split_problem(p):
    """AGENTS.md PropSplit variant."""
    veh = a.Vehicle(
        stages=tuple(dataclasses.replace(st, m_dry=None, m_prop=None) for st in p.veh.stages),
        fairing_mass=p.veh.fairing_mass,
        sizing=a.PropSplit(72000.0, a.FreeVar(0.70, 0.92, 60 / 72), dry_fixed=(2500, 700), dry_per_prop=(0.05, 0.05)),
    )
    return rebuild(p, vehicle=veh, phases=replace_phase(p, "s2_burn", duration=a.FreeVar(100.0, 600.0, 280.0)))
