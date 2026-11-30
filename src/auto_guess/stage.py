from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    name: str
    m_dry: float | None  # kg, incl. interstage etc. that leaves with the stage
    m_prop: float | None  # kg, loaded usable propellant
    #                       (both None when Vehicle.sizing defines them)
    prop_reserve: float  # kg, must stay unburnt (e.g. S1 landing propellant, S2 deorbit)
    mdot: float  # kg/s
    isp_sl: float  # s
    isp_vac: float  # s
    cd_a: float  # m^2, Cd*A_ref while this is the lowest attached stage
