from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from auto_guess.free_var import FreeVar
from auto_guess.stage import Stage


@dataclass(frozen=True)
class PropSplit:
    """Two-stage propellant split at fixed total propellant.
    m_prop_S1 = s1_fraction * total_prop, m_prop_S2 = (1 - s1_fraction) * total_prop,
    m_dry_i   = dry_fixed[i] + dry_per_prop[i] * m_prop_i   (tankage scales with load)."""

    total_prop: float  # kg
    s1_fraction: FreeVar  # -, S1 share of total propellant
    dry_fixed: tuple[float, float]  # kg, engines, avionics, interstage, ...
    dry_per_prop: tuple[float, float]  # kg dry per kg propellant (tanks, structure)

    def __post_init__(self):
        if not (0.0 < self.s1_fraction.lo and self.s1_fraction.hi < 1.0):
            raise ValueError("PropSplit: s1_fraction bounds must lie inside (0, 1)")
        if self.total_prop <= 0 or min(self.dry_fixed) < 0 or min(self.dry_per_prop) < 0:
            raise ValueError("PropSplit: masses / coefficients must be non-negative")

    def stages(self, base: tuple[Stage, ...], frac: float) -> tuple[Stage, ...]:
        props = (frac * self.total_prop, (1.0 - frac) * self.total_prop)
        return tuple(
            dataclasses.replace(st, m_prop=mp, m_dry=df + k * mp)
            for st, mp, df, k in zip(base, props, self.dry_fixed, self.dry_per_prop, strict=True)
        )
