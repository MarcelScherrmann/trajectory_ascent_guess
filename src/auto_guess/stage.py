from __future__ import annotations

from dataclasses import dataclass

from auto_guess.drag_table import DragTable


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
    a_ref: float  # m^2, drag reference area while this is the lowest attached stage
    cd: DragTable  # C_D(Mach) of the configuration while this is the lowest attached stage

    def __post_init__(self):
        if self.a_ref <= 0:
            raise ValueError(f"Stage {self.name}: a_ref must be positive, got {self.a_ref}")
        if not isinstance(self.cd, DragTable):
            raise ValueError(f"Stage {self.name}: cd must be a DragTable, got {type(self.cd).__name__}")
