from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Atmosphere:
    rho0: float  # kg/m^3
    h_rho: float  # m
    p0: float  # Pa
    h_p: float  # m

    def __call__(self, h: float) -> tuple[float, float]:
        h = max(h, 0.0)
        return self.rho0 * math.exp(-h / self.h_rho), self.p0 * math.exp(-h / self.h_p)
