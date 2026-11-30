from __future__ import annotations

from dataclasses import dataclass

from auto_guess.free_var import FreeVar
from auto_guess.objective import Objective
from auto_guess.orbit_target import OrbitTarget
from auto_guess.phase_constraint import PhaseConstraint
from auto_guess.point_constraint import PointConstraint


@dataclass(frozen=True)
class Mission:
    site_lat: float  # deg geodetic
    site_lon: float  # deg
    site_alt: float  # m
    target: OrbitTarget
    payload: float | FreeVar  # kg; fixed value or optimisation variable
    objective: Objective
    launch_azimuth: FreeVar  # deg, used by 'kick'
    q_max: float | None  # Pa, path constraint (None = not applied)
    point_constraints: tuple[PointConstraint, ...]
    phase_constraints: tuple[PhaseConstraint, ...]
    # constraint scaling: one unit of scaled violation per ...
    scale_r: float = 1000.0  # m
    scale_v: float = 10.0  # m/s
    scale_ang: float = 0.1  # deg
    scale_q: float = 1000.0  # Pa
    scale_prop: float = 10.0  # kg
