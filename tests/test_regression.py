"""Full optimisations against the AGENTS.md baselines (slow: run with `-m slow`)."""

import numpy as np
import pytest
from conftest import prop_split_problem, rebuild

import auto_guess.main as a

pytestmark = pytest.mark.slow


def solve(p, gamma_burnout=35.0):
    x0 = a.auto_guess(p, "pitch_over", "s1_gravity_turn", "s2_burn", gamma_burnout, 0.98, verbose=False)
    sol = p.solve(x0=x0, verbose=False)
    assert sol.success, sol.message
    assert max(abs(p.eq_constraints(sol.x))) < 1e-6
    assert min(p.ineq_constraints(sol.x)) > -1e-6
    return sol


def test_baseline(tmp_path):
    p = a.example()
    sol = solve(p)
    assert p.objective_value(sol.x) == pytest.approx(540.51, abs=0.1)
    res = a.report(p, sol.x, png=str(tmp_path / "o.png"), csv=str(tmp_path / "o.csv"))
    o = p.target_orbit(res)
    assert o["hp"] == pytest.approx(500e3, abs=1.0)
    assert o["ha"] == pytest.approx(500e3, abs=1.0)
    assert o["inc"] == pytest.approx(97.4, abs=1e-4)
    assert res["q_max"] == pytest.approx(27.86e3, abs=100)
    assert res["points"]["vertical_rise.end"]["t"] == pytest.approx(7.76, abs=0.01)
    assert res["points"]["s1_gravity_turn.end"]["q"] == pytest.approx(8.95, abs=0.1)
    assert res["points"]["s1_gravity_turn.end"]["mach"] == pytest.approx(9.02, abs=0.05)
    assert p.params(sol.x)["s2_burn.jettison_fairing.t"] == pytest.approx(6.92, abs=0.02)
    assert (tmp_path / "o.png").exists() and (tmp_path / "o_elements.png").exists()
    assert (tmp_path / "o.csv").read_text().splitlines()[0].endswith(",phase")
    # history: guess, feasibility result, one entry per SLSQP iteration ending at the solution
    h = sol.history
    assert [e["stage"] for e in h[:2]] == ["initial", "feas"]
    assert [e["it"] for e in h[2:]] == list(range(1, sol.nit + 1))
    assert np.array_equal(h[-1]["x"], sol.x)
    a.plot_history(p, h, png=str(tmp_path / "h.png"), attitude_png=str(tmp_path / "att.png"))
    assert (tmp_path / "h.png").exists() and (tmp_path / "att.png").exists()


@pytest.mark.parametrize(
    "objective, expected",
    [
        (a.Objective("prop_margin", scale=100, stage="S2"), 36.22),
        (a.Objective("point", 100, where="s2_burn.end", quantity="mass", sense="max"), 1936.22),
    ],
)
def test_fixed_payload_variants(objective, expected):
    p = rebuild(a.example(), payload=500.0, objective=objective)
    sol = solve(p)
    assert p.objective_value(sol.x) == pytest.approx(expected, abs=0.1)


def test_prop_split_variant():
    # Start-sensitive (see AGENTS.md, Known limitations): from gamma_burnout 28/35 deg SLSQP
    # stops in a spurious local optimum (~524 kg, f = 0.8375), below the baseline it contains.
    p = prop_split_problem(a.example())
    sol = solve(p, gamma_burnout=20.0)
    assert p.objective_value(sol.x) == pytest.approx(567.68, abs=0.1)
    assert p.params(sol.x)["sizing.s1_fraction"] == pytest.approx(0.820, abs=1e-3)
