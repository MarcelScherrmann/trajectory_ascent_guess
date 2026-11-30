from __future__ import annotations

from dataclasses import dataclass

from auto_guess.prop_split import PropSplit
from auto_guess.stage import Stage


@dataclass(frozen=True)
class Vehicle:
    stages: tuple[Stage, ...]
    fairing_mass: float  # kg
    sizing: PropSplit | None = None  # None: stage masses as given

    def __post_init__(self):
        if self.sizing is None:
            if any(st.m_dry is None or st.m_prop is None for st in self.stages):
                raise ValueError("Vehicle: stage m_dry / m_prop required without sizing")
        else:
            if len(self.stages) != 2:
                raise ValueError("PropSplit sizing is defined for two-stage vehicles")
            if any(st.m_dry is not None or st.m_prop is not None for st in self.stages):
                raise ValueError(
                    "Vehicle: with sizing, stage m_dry / m_prop must be None (they are computed from the split)"
                )
