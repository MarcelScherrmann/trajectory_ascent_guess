"""Optimizer-history plots: units by key, validation, output files (fast)."""

import dataclasses

import numpy as np
import pytest
from conftest import prop_split_problem

import auto_guess.main as a


@pytest.mark.parametrize("make", [a.example, lambda: prop_split_problem(a.example())])
def test_var_unit_covers_every_key(make):
    p = make()
    units = {k: a.var_unit(k) for k, _ in p.vars}
    assert units["azimuth"] == "deg"
    assert units["s2_burn.duration"] == "s"
    assert units["s2_burn.jettison_fairing.t"] == "s"
    assert units["s2_burn.pitch[0]"] == units["s2_burn.yaw[1]"] == "deg"
    if "sizing.s1_fraction" in units:
        assert units["sizing.s1_fraction"] == "-"
    if "payload" in units:
        assert units["payload"] == "kg"


@pytest.mark.parametrize("key", ["foo", "s2_burn.bar", "s2_burn.pitch", "s2_burn.ev.x.t"])
def test_var_unit_unknown_key_raises(key):
    with pytest.raises(ValueError, match="no unit known"):
        a.var_unit(key)


def _history(x, n_opt=2):
    rng = np.random.default_rng(0)
    h = [{"stage": "initial", "it": 0, "x": x}, {"stage": "feas", "it": 0, "x": x}]
    return h + [
        {"stage": "opt", "it": i, "x": np.clip(x + 0.005 * rng.standard_normal(x.size), 0, 1)}
        for i in range(1, n_opt + 1)
    ]


def test_plot_history_writes_both_figures(guess, tmp_path):
    p, x = guess
    a.plot_history(p, _history(x), png=str(tmp_path / "h.png"), attitude_png=str(tmp_path / "att.png"))
    assert (tmp_path / "h.png").stat().st_size > 0
    assert (tmp_path / "att.png").stat().st_size > 0


def test_plot_history_validation(guess, tmp_path):
    p, x = guess
    out = dict(png=str(tmp_path / "h.png"), attitude_png=str(tmp_path / "att.png"))
    with pytest.raises(ValueError, match="empty history"):
        a.plot_history(p, [], **out)
    with pytest.raises(ValueError, match="variables"):
        a.plot_history(p, [{"stage": "opt", "it": 1, "x": x[:-1]}], **out)
    with pytest.raises(ValueError, match="unknown history stage"):
        a.plot_history(p, [{"stage": "polish", "it": 1, "x": x}], **out)
    with pytest.raises(ValueError, match="zoom_point 'nowhere.start'"):
        a.plot_history(p, _history(x, 0), zoom_point="nowhere.start", **out)
    with pytest.raises(ValueError, match="zoom_after"):
        a.plot_history(p, _history(x, 0), zoom_after=-1.0, **out)


def test_plot_history_needs_zoom_point_without_gravity_turn(prob, tmp_path):
    # Validation requires a zero_aoa phase after an aligned hold, so rename it after
    # construction: only plot_history's own default-zoom check is under test.
    prob.phases = [
        dataclasses.replace(ph, guidance="custom") if ph.guidance == "zero_aoa" else ph for ph in prob.phases
    ]
    with pytest.raises(ValueError, match="no 'zero_aoa'"):
        a.plot_history(
            prob, _history(prob.x0(), 0), png=str(tmp_path / "h.png"), attitude_png=str(tmp_path / "att.png")
        )
