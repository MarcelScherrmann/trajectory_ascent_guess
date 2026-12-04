from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Atmosphere:
    """Exponential density and pressure (placeholder for US76/NRLMSISE).

    Temperature follows from the ideal-gas law on the same model, T = p / (rho * r_gas),
    so the thermodynamic state is self-consistent; speed of sound a = sqrt(gamma * r_gas * T)
    (calorically perfect gas). With h_rho > h_p, T falls without bound with altitude
    (~194 K at 100 km, ~40 K at 500 km) - unphysical above ~80 km, where drag is negligible.
    Altitudes below 0 are evaluated at 0."""

    rho0: float  # kg/m^3
    h_rho: float  # m
    p0: float  # Pa
    h_p: float  # m
    gamma: float  # -, ratio of specific heats
    r_gas: float  # J/(kg K), specific gas constant

    def __post_init__(self):
        for f in ("rho0", "h_rho", "p0", "h_p", "r_gas"):
            if getattr(self, f) <= 0:
                raise ValueError(f"Atmosphere: {f} must be positive, got {getattr(self, f)}")
        if self.gamma <= 1.0:
            raise ValueError(f"Atmosphere: gamma must be > 1, got {self.gamma}")

    def __call__(self, h: float) -> tuple[float, float]:
        h = max(h, 0.0)
        return self.rho0 * math.exp(-h / self.h_rho), self.p0 * math.exp(-h / self.h_p)

    def temperature(self, h: float) -> float:
        """T = p / (rho R) [K], evaluated as one exponential (no underflow at high altitude)."""
        h = max(h, 0.0)
        return self.p0 / (self.rho0 * self.r_gas) * math.exp(h * (1.0 / self.h_rho - 1.0 / self.h_p))

    def speed_of_sound(self, h: float) -> float:
        """a = sqrt(gamma R T) [m/s]."""
        return math.sqrt(self.gamma * self.r_gas * self.temperature(h))
