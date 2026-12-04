"""Shipped example case (regression baseline)."""

from __future__ import annotations

from auto_guess.ascent_problem import AscentProblem
from auto_guess.atmosphere import Atmosphere
from auto_guess.drag_table import DragTable
from auto_guess.free_var import FreeVar
from auto_guess.helper import inertial_azimuth
from auto_guess.mission import Mission
from auto_guess.objective import Objective
from auto_guess.orbit_target import OrbitTarget
from auto_guess.phase import Phase
from auto_guess.phase_constraint import PhaseConstraint
from auto_guess.point_constraint import PointConstraint
from auto_guess.stage import Stage
from auto_guess.until import Until
from auto_guess.vehicle import Vehicle


def example():
    """Generic two-stage small launcher (illustrative numbers, not a real vehicle),
    Andoya to 500 km SSO, reusable-style S1 landing reserve."""
    # Illustrative C_D(M) of a slender launcher with ogive fairing, referenced to the
    # 2 m-diameter body cross-section (a_ref = 3.14 m^2): generic shape (subsonic ~0.3,
    # transonic peak at M ~1.1, Mach-independent plateau from M = 6), not data of a real
    # vehicle. Same table for both stages (single-diameter vehicle).
    cd = DragTable(
        mach=(0.0, 0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0),
        cd=(0.30, 0.28, 0.30, 0.38, 0.50, 0.55, 0.53, 0.45, 0.38, 0.30, 0.26, 0.24, 0.24),
    )
    s1 = Stage("S1", 5500, 60000, prop_reserve=3500, mdot=400, isp_sl=290, isp_vac=320, a_ref=3.14, cd=cd)
    s2 = Stage("S2", 1300, 12000, prop_reserve=100, mdot=40, isp_sl=300, isp_vac=345, a_ref=3.14, cd=cd)
    veh = Vehicle(stages=(s1, s2), fairing_mass=300)

    lat, inc = 69.29, 97.4
    Q_MECO_MAX = 10.0  # Pa
    az0 = inertial_azimuth(lat, inc, northbound=True)  # ~ -21 deg (NNW)

    phases = [
        # vertical until 150 m above the ellipsoid (tower clearance), not a fixed time
        Phase("vertical_rise", "vertical", True, Until("alt", 150.0, "rising", (1.0, 30.0)), n_steps=8),
        Phase(
            "pitch_over", "kick", True, 10.0, n_steps=10, kick_angle=FreeVar(0.5, 12.0, 4.0)
        ),  # guess set by auto_guess
        Phase("aoa_decay", "hold", True, "aligned", n_steps=20, align_window=(0.5, 60.0)),
        Phase("s1_gravity_turn", "zero_aoa", True, "burnout", n_steps=120),
        Phase("separation", "hold", False, 5.0, n_steps=5, events_start=("separate_stage",)),
        Phase(
            "s2_burn",
            "control_points",
            True,
            FreeVar(100.0, 320.0, 280.0),
            n_steps=150,
            events_timed=((FreeVar(5.0, 100.0, 20.0), "jettison_fairing"),),
            continuous_start=True,
            # node guesses are overwritten by auto_guess (linear tangent / constant yaw)
            pitch_nodes=tuple(FreeVar(-45.0, 70.0, 0.0) for _ in range(5)),
            yaw_nodes=tuple(FreeVar(az0 - 30, az0 + 30, az0) for _ in range(2)),
        ),
    ]
    mis = Mission(
        site_lat=lat,
        site_lon=16.02,
        site_alt=10.0,
        target=OrbitTarget(
            "s2_burn.end", perigee_alt=500e3, apogee_alt=500e3, inclination=inc, mode="perigee_injection"
        ),
        payload=FreeVar(0.0, 3000.0, 500.0),
        objective=Objective("payload", scale=3000.0),
        launch_azimuth=FreeVar(az0 - 20, az0 + 20, az0),
        q_max=45e3,
        point_constraints=(
            # dynamic pressure at S1 burnout (e.g. separation/recovery requirement)
            PointConstraint("s1_gravity_turn.end", "q", lower=None, upper=Q_MECO_MAX, scale=10.0),
        ),
        phase_constraints=(
            # free-molecular heat flux on the payload from fairing jettison onwards
            PhaseConstraint("s2_burn", "heat_flux", lower=None, upper=1135.0, scale=100.0, start_at="jettison_fairing"),
        ),
    )
    atm = Atmosphere(rho0=1.225, h_rho=7200.0, p0=101325.0, h_p=7000.0, gamma=1.4, r_gas=287.053)
    return AscentProblem(veh, phases, mis, atm)
