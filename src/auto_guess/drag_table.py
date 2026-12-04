"""Drag coefficient look-up table C_D(M)."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.interpolate import PchipInterpolator


@dataclass(frozen=True)
class DragTable:
    """Zero-lift drag coefficient C_D (dimensionless) versus Mach number M (dimensionless),
    referenced to the owning Stage's `a_ref`.

    Interpolation: PCHIP (piecewise cubic Hermite, monotonicity-preserving, C^1): exact at
    the tabulated points, no overshoot around the transonic peak, smooth for the
    finite-difference gradients.
    Range policy:
      * M < 0 raises (Mach is a speed ratio). The table must start at M = 0, so there is
        no below-range case in flight.
      * M > mach[-1]: C_D = cd[-1] (hypersonic Mach independence). The table must end on
        a plateau (cd[-1] == cd[-2]); PCHIP then has zero end slope, so the constant
        continuation is C^1.
    """

    mach: tuple[float, ...]
    cd: tuple[float, ...]

    def __post_init__(self):
        m, c = tuple(float(v) for v in self.mach), tuple(float(v) for v in self.cd)
        if len(m) != len(c):
            raise ValueError(f"DragTable: {len(m)} Mach points but {len(c)} C_D values")
        if len(m) < 3:
            raise ValueError("DragTable: needs at least 3 points (start at M = 0, end on a plateau)")
        if m[0] != 0.0:
            raise ValueError(f"DragTable: first Mach point must be 0, got {m[0]}")
        if any(b <= a for a, b in pairwise(m)):
            raise ValueError(f"DragTable: Mach points must be strictly increasing, got {m}")
        if min(c) <= 0.0:
            raise ValueError(f"DragTable: C_D values must be positive, got {c}")
        if c[-1] != c[-2]:
            raise ValueError(
                f"DragTable: table must end on a plateau (last two C_D equal) for a C^1 constant "
                f"continuation above M = {m[-1]}; got {c[-2]}, {c[-1]}"
            )
        d = PchipInterpolator(np.array(m), np.array(c)).derivative()(np.array(m))
        object.__setattr__(self, "mach", m)
        object.__setattr__(self, "cd", c)
        object.__setattr__(self, "_slope", tuple(float(v) for v in d))

    def __call__(self, mach: float) -> float:
        """C_D at Mach `mach` (plain-float Hermite evaluation, hot loop)."""
        m, c = self.mach, self.cd
        if mach < 0.0:
            raise ValueError(f"DragTable: negative Mach number {mach}")
        if mach >= m[-1]:
            return c[-1]
        i = bisect_right(m, mach) - 1
        h = m[i + 1] - m[i]
        t = (mach - m[i]) / h
        t2, t3 = t * t, t * t * t
        return (
            (2 * t3 - 3 * t2 + 1) * c[i]
            + (t3 - 2 * t2 + t) * h * self._slope[i]
            + (-2 * t3 + 3 * t2) * c[i + 1]
            + (t3 - t2) * h * self._slope[i + 1]
        )
