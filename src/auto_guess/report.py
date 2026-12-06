"""Result summary, trajectory CSV and plots."""

from __future__ import annotations

import math
import re

import numpy as np

from auto_guess.ascent_problem import AscentProblem


def report(prob: AscentProblem, x, png="ascent_opt.png", csv="ascent_opt_traj.csv"):
    res = prob.simulate(x, record=True)
    o = prob.target_orbit(res)
    tg = prob.mis.target
    print("\nOptimised parameters:")
    for k, v in res["params"].items():
        print(f"  {k:28s} {v:12.3f}")
    t_tg = res["points"][tg.where]["t"]
    print(
        f"\nAt {tg.where} (t = {t_tg:.1f} s): hp {o['hp'] / 1e3:.2f} km, ha {o['ha'] / 1e3:.2f} km,"
        f" i {o['inc']:.3f} deg, gamma {o['gamma']:.4f} deg"
        f"   [target {tg.perigee_alt / 1e3:.0f} x {tg.apogee_alt / 1e3:.0f} km, {tg.inclination} deg]"
    )
    if abs(res["t"] - t_tg) > 1e-9:
        oe = res["orbit"]
        print(
            f"At trajectory end (t = {res['t']:.1f} s): hp {oe['hp'] / 1e3:.2f} km, "
            f"ha {oe['ha'] / 1e3:.2f} km, i {oe['inc']:.3f} deg"
        )
    for st in res["stages"]:
        print(
            f"{st.name}: propellant {st.m_prop:9.1f} kg, dry {st.m_dry:8.1f} kg, "
            f"burn time {(st.m_prop - st.prop_reserve) / st.mdot:6.1f} s (usable)"
        )
    print(
        f"Objective: {prob.mis.objective.label()} = {prob.objective_value(x):.3f}   (payload {res['payload']:.3f} kg)"
    )
    print(
        f"max-Q {res['q_max'] / 1e3:.2f} kPa, prop margins above reserve: "
        + ", ".join(f"{st.name} {pm:.1f} kg" for st, pm in zip(prob.veh.stages, res["prop_margin"], strict=True))
    )

    log = res["log"]
    keys = [k for k in log[0] if k != "phase"]
    with open(csv, "w") as fh:
        fh.write(",".join(keys + ["phase"]) + "\n")
        for row in log:
            fh.write(",".join(f"{row[k]:.6g}" for k in keys) + f",{row['phase']}\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([r["t"] for r in log])

    def col(k):
        return np.array([r[k] for r in log])

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    ax[0, 0].plot(t, col("alt") / 1e3)
    ax[0, 0].set_ylabel("geodetic altitude [km]")
    ax[0, 1].plot(t, col("v_inertial"), label="inertial")
    ax[0, 1].plot(t, col("v_rel"), label="Earth-relative")
    ax[0, 1].set_ylabel("speed [m/s]")
    ax[0, 1].legend()
    ax[0, 2].plot(t, col("pitch"), label="pitch")
    ax[0, 2].set_ylabel("pitch [deg]")
    a2 = ax[0, 2].twinx()
    a2.plot(t, col("yaw"), color="C1", label="yaw")
    a2.set_ylabel("yaw / azimuth [deg]")
    ax[1, 0].plot(t, col("q") / 1e3)
    ax[1, 0].set_ylabel("dynamic pressure [kPa]")
    a3 = ax[1, 0].twinx()
    a3.plot(t, col("aoa"), color="C3", lw=1)
    a3.set_ylabel("total AoA [deg]", color="C3")
    if prob.mis.q_max is not None:
        ax[1, 0].axhline(prob.mis.q_max / 1e3, ls="--", color="grey")
    ax[1, 1].plot(t, col("mass") / 1e3)
    ax[1, 1].set_ylabel("mass [t]")
    ax[1, 2].plot(col("lon"), col("lat"))
    ax[1, 2].set_xlabel("lon [deg]")
    ax[1, 2].set_ylabel("lat [deg]")
    # phase boundaries
    names = [r["phase"] for r in log]
    for i in range(1, len(names)):
        if names[i] != names[i - 1]:
            for a in ax.flat[:5]:
                a.axvline(t[i], color="k", lw=0.5, alpha=0.3)
    for a in ax.flat[:5]:
        a.set_xlabel("t [s]")
        a.grid(alpha=0.3)
    ax[1, 2].grid(alpha=0.3)
    fig.suptitle(
        f"{prob.mis.objective.label()} = {prob.objective_value(x):.1f}, "
        f"payload {res['payload']:.1f} kg -> "
        f"{o['hp'] / 1e3:.0f} x {o['ha'] / 1e3:.0f} km, i = {o['inc']:.2f} deg"
    )
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plot_elements(log, png.replace(".png", "_elements.png"))
    return res


def plot_elements(log, png):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([r["t"] for r in log])

    def col(k):
        return np.array([r[k] for r in log])

    names = [r["phase"] for r in log]
    fig, ax = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    ax[0, 0].plot(t, col("oe_ha") / 1e3, label="apogee alt")
    ax[0, 0].plot(t, col("oe_hp") / 1e3, label="perigee alt")
    ax[0, 0].set_ylim(-6500, 1000)
    ax[0, 0].set_ylabel("altitude above RE [km]")
    ax[0, 0].legend()
    ax[0, 1].plot(t, col("oe_a") / 1e3)
    ax[0, 1].set_ylabel("semi-major axis [km]")
    ax[1, 0].plot(t, col("oe_e"))
    ax[1, 0].set_ylabel("eccentricity [-]")
    ax[1, 1].plot(t, col("oe_inc"))
    ax[1, 1].set_ylabel("inclination [deg]")
    raan = np.degrees(np.unwrap(np.radians(col("oe_raan"))))
    raan -= 360.0 * math.floor(raan[-1] / 360.0)  # final value in [0, 360)
    ax[2, 0].plot(t, raan)
    ax[2, 0].set_ylabel("RAAN [deg] (unwrapped)")
    ax[2, 1].plot(t, col("oe_argp"), label="arg. of perigee")
    ax[2, 1].plot(t, col("oe_nu"), label="true anomaly")
    ax[2, 1].set_ylabel("[deg]")
    ax[2, 1].legend()
    for i in range(1, len(names)):
        if names[i] != names[i - 1]:
            for a in ax.flat:
                a.axvline(t[i], color="k", lw=0.5, alpha=0.3)
    for a in ax.flat:
        a.grid(alpha=0.3)
    for a in ax[2]:
        a.set_xlabel("t [s]")
    fig.suptitle("Osculating orbital elements (ECI, two-body; RAAN w.r.t. ECI x = launch meridian at t=0)")
    fig.tight_layout()
    fig.savefig(png, dpi=120)


_NODE_KEY = re.compile(r"^(?P<phase>.+)\.(?P<axis>pitch|yaw)\[(?P<i>\d+)\]$")


def var_unit(key: str) -> str:
    """Physical unit of a design variable, from its key (see AGENTS.md, design-variable keys).
    Raises for an unknown key rather than guessing a unit."""
    if key == "payload":
        return "kg"
    if key == "azimuth":
        return "deg"
    if key == "sizing.s1_fraction":
        return "-"
    if _NODE_KEY.match(key):
        return "deg"
    _, _, rest = key.partition(".")
    if rest == "kick":
        return "deg"
    if rest == "duration" or (rest.endswith(".t") and rest.count(".") == 1):
        return "s"
    raise ValueError(f"var_unit: no unit known for design variable '{key}'")


def _history_positions(history):
    """x-axis position and tick label per history entry: SLSQP iterations at 1..nit, the
    feasibility-pass result (= SLSQP start) at 0, the initial guess at -1 (0 without a
    feasibility pass)."""
    has_feas = any(h["stage"] == "feas" for h in history)
    pos, lab = [], []
    for h in history:
        if h["stage"] == "opt":
            pos.append(h["it"])
            lab.append(str(h["it"]))
        elif h["stage"] == "feas":
            pos.append(0)
            lab.append("feas")
        elif h["stage"] == "initial":
            pos.append(-1 if has_feas else 0)
            lab.append("guess")
        else:
            raise ValueError(f"plot_history: unknown history stage '{h['stage']}'")
    return np.array(pos, dtype=float), lab


def _set_iteration_ticks(ax, pos, lab, axis="x"):
    # Label the guess/feasibility points by name; thinned integer ticks for SLSQP iterations.
    step = max(1, int(math.ceil(len(pos) / 12)))
    keep = [i for i in range(len(pos)) if not lab[i].isdigit() or i % step == 0 or i == len(pos) - 1]
    getattr(ax, f"set_{axis}ticks")(pos[keep])
    getattr(ax, f"set_{axis}ticklabels")([lab[i] for i in keep], fontsize=7, rotation=45 if axis == "x" else 0)


def plot_history(
    prob: AscentProblem,
    history,
    png="ascent_opt_history.png",
    attitude_png="ascent_opt_attitude_history.png",
    zoom_point: str | None = None,
    zoom_after: float = 5.0,
):
    """Optimizer history plots from `solve(...).history`.

    `png`: every design variable in physical units against iteration (one panel per
    scalar variable; pitch and yaw control points grouped per phase; bounds dashed), plus
    objective and constraint violation. `attitude_png`: commanded pitch and yaw over the
    whole trajectory for every iterate (overlay coloured by iteration, control-point nodes
    marked, final iterate bold), plus the same zoomed on T0 .. `zoom_point` + `zoom_after`
    seconds (latest over the iterates). `zoom_point` is a named point (`<phase>.start`,
    `<phase>.end`, `<phase>.<event>`); None means the start of the first `zero_aoa` phase
    (the gravity turn) and raises if there is none. Each iterate is re-simulated once
    (record=True)."""
    if not history:
        raise ValueError("plot_history: empty history")
    if zoom_point is None:
        gt = [ph.name for ph in prob.phases if ph.guidance == "zero_aoa"]
        if not gt:
            raise ValueError("plot_history: no 'zero_aoa' (gravity-turn) phase to zoom on - pass zoom_point")
        zoom_point = f"{gt[0]}.start"
    if not (np.isfinite(zoom_after) and zoom_after >= 0.0):
        raise ValueError(f"plot_history: zoom_after must be finite and >= 0, got {zoom_after}")
    keys = [k for k, _ in prob.vars]
    X = np.array([np.asarray(h["x"], dtype=float) for h in history])
    if X.ndim != 2 or X.shape[1] != len(keys):
        raise ValueError(f"plot_history: history vectors have shape {X.shape[1:]}, problem has {len(keys)} variables")
    units = {k: var_unit(k) for k in keys}
    P = np.array([prob.to_phys(x) for x in X])
    pos, lab = _history_positions(history)
    early = np.array([h["stage"] != "opt" for h in history])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---- design variables vs iteration
    groups = {}  # (phase, axis) -> [(i, column)]
    scalars = []
    for j, k in enumerate(keys):
        m = _NODE_KEY.match(k)
        if m:
            groups.setdefault((m["phase"], m["axis"]), []).append((int(m["i"]), j))
        else:
            scalars.append(j)
    n_pan = len(scalars) + len(groups) + 2
    ncol = min(4, n_pan)
    nrow = math.ceil(n_pan / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False)
    axs = axs.flat
    ia = 0

    def mark_early(ax, y, color):
        ax.plot(pos[early], y[early], "o", mfc="none", mec=color, ms=6, zorder=3)

    for j in scalars:
        ax = axs[ia]
        ia += 1
        lo, hi = prob.lo[j], prob.hi[j]
        ax.plot(pos, P[:, j], ".-", color="C0")
        mark_early(ax, P[:, j], "C0")
        ax.axhline(lo, ls="--", color="grey", lw=0.8)
        ax.axhline(hi, ls="--", color="grey", lw=0.8)
        vmin, vmax = P[:, j].min(), P[:, j].max()
        pad = 0.3 * max(vmax - vmin, 1e-3 * (hi - lo))
        # zoom on the data; a bound is pulled into view only when the variable comes near it
        ax.set_ylim(lo - pad if vmin - lo < 2 * pad else vmin - pad, hi + pad if hi - vmax < 2 * pad else vmax + pad)
        ax.set_title(keys[j], fontsize=9)
        ax.set_ylabel(f"[{units[keys[j]]}]")
    for (ph, axis), cols in groups.items():
        ax = axs[ia]
        ia += 1
        cmap = plt.get_cmap("plasma" if axis == "pitch" else "cividis")
        cols = sorted(cols)
        for n, (i, j) in enumerate(cols):
            c = cmap(0.1 + 0.8 * n / max(1, len(cols) - 1))
            ax.plot(pos, P[:, j], ".-", color=c, label=f"{axis}[{i}]")
            mark_early(ax, P[:, j], c)
        ax.set_title(f"{ph}: {axis} control points", fontsize=9, color="C3" if axis == "pitch" else "C2")
        ax.set_ylabel(f"{axis} [deg]")
        ax.legend(fontsize=7, ncol=2)
    obj = np.array([prob.objective_value(x) for x in X])
    ceq = np.array([np.max(np.abs(prob.eq_constraints(x)), initial=0.0) for x in X])
    cin = np.array([max(0.0, -np.min(prob.ineq_constraints(x), initial=np.inf)) for x in X])
    ax = axs[ia]
    ia += 1
    ax.plot(pos, obj, ".-", color="k")
    mark_early(ax, obj, "k")
    ax.set_title("objective", fontsize=9)
    ax.set_ylabel(prob.mis.objective.label())
    ax = axs[ia]
    ia += 1
    tiny = 1e-16  # log axis: exact zeros drawn at the floor
    ax.semilogy(pos, np.maximum(ceq, tiny), ".-", label=r"$|c_{eq}|_\infty$")
    ax.semilogy(pos, np.maximum(cin, tiny), ".-", label=r"max(0, $-\min c_{ineq}$)")
    ax.set_title("constraint violation (scaled)", fontsize=9)
    ax.legend(fontsize=7)
    for a in axs[:ia]:
        _set_iteration_ticks(a, pos, lab)
        a.set_xlabel("iteration")
        a.grid(alpha=0.3)
    for a in axs[ia:]:
        a.set_visible(False)
    fig.suptitle(
        f"Design variables over optimizer iterations ({len(history)} iterates; hollow = guess / feasibility pass)"
    )
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plt.close(fig)

    # ---- attitude profile per iterate
    runs = []
    for x in X:
        res = prob.simulate(x, record=True)
        t = np.array([r["t"] for r in res["log"]])
        pitch = np.array([r["pitch"] for r in res["log"]])
        yaw = np.array([r["yaw"] for r in res["log"]])
        # yaw is logged in [0, 360); unwrap (continuous across north) and shift by a multiple of
        # 360 deg onto the branch of the configured launch azimuth, where the yaw nodes live
        ok = np.isfinite(yaw)
        yaw[ok] = np.unwrap(yaw[ok], period=360.0)
        yaw[ok] -= 360.0 * np.round((np.median(yaw[ok]) - res["params"]["azimuth"]) / 360.0)
        nodes = []
        for ph in prob.phases:
            if ph.guidance != "control_points":
                continue
            t0, t1 = res["points"][f"{ph.name}.start"]["t"], res["points"][f"{ph.name}.end"]["t"]
            for axis, nn in (("pitch", len(ph.pitch_nodes)), ("yaw", len(ph.yaw_nodes))):
                # continuous_start: listed nodes are nodes 1..n, node 0 is the inherited attitude
                tau = np.linspace(0.0, 1.0, nn + 1)[1:] if ph.continuous_start else np.linspace(0.0, 1.0, nn)
                vals = [res["params"][f"{ph.name}.{axis}[{i}]"] for i in range(nn)]
                nodes.append((axis, t0 + tau * (t1 - t0), np.array(vals)))
        if zoom_point not in res["points"]:
            raise ValueError(f"plot_history: zoom_point '{zoom_point}' is not a named point of the trajectory")
        runs.append(dict(t=t, pitch=pitch, yaw=yaw, nodes=nodes, t_zoom=res["points"][zoom_point]["t"]))

    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(pos.min(), pos.max() if pos.max() > pos.min() else pos.min() + 1)
    # zoom window: T0 .. latest (zoom point + zoom_after) over all iterates
    t_zoom = max(r["t_zoom"] for r in runs) + zoom_after
    for col, axis in enumerate(("pitch", "yaw")):
        for row, zoomed in enumerate((False, True)):
            a = ax[row, col]
            for n, r in enumerate(runs):
                last = n == len(runs) - 1
                c = "k" if last else cmap(norm(pos[n]))
                a.plot(
                    r["t"],
                    r[axis],
                    ".-" if zoomed else "-",
                    ms=2,
                    color=c,
                    lw=2.0 if last else 0.8,
                    alpha=1.0 if last else 0.7,
                    zorder=3 if last else 2,
                )
                for ax_name, tn, vn in r["nodes"]:
                    if ax_name == axis:
                        a.plot(tn, vn, "o", ms=5 if last else 3, color=c, zorder=4 if last else 2)
            if zoomed:
                a.set_xlim(0.0, t_zoom)
                # y range from the samples inside the window (autoscale would use the whole flight)
                vals = np.concatenate([r[axis][r["t"] <= t_zoom] for r in runs])
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    pad = 0.05 * max(vals.max() - vals.min(), 0.1)
                    a.set_ylim(vals.min() - pad, vals.max() + pad)
                a.axvline(runs[-1]["t_zoom"], ls=":", color="k", lw=1.0, label=f"{zoom_point} (final)")
                a.legend(fontsize=7, loc="best")
                a.set_title(f"{axis}, zoom T0 .. {zoom_point} + {zoom_after:g} s", fontsize=10)
            else:
                a.set_title(f"{axis} profile per iterate (black = final, dots = control points)", fontsize=10)
            a.set_xlabel("t [s]")
            a.set_ylabel(f"commanded {axis} [deg]")
            a.grid(alpha=0.3)
            fig.colorbar(
                matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=a, label="iteration (-1 = guess, 0 = feas)"
            )
    fig.suptitle("Attitude profile evolution over optimizer iterations")
    fig.tight_layout()
    fig.savefig(attitude_png, dpi=120)
    plt.close(fig)
