"""Result summary, trajectory CSV and plots."""

from __future__ import annotations

import math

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
