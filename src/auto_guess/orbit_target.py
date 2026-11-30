from __future__ import annotations

import math
from dataclasses import dataclass

from auto_guess.helper import MU, RE


@dataclass(frozen=True)
class OrbitTarget:
    """Target orbit, enforced as equality constraints on the state at `where`."""

    where: str  # e.g. 's2_burn.end' (S2 burnout)
    perigee_alt: float  # m above RE
    apogee_alt: float  # m above RE
    inclination: float  # deg
    mode: str  # 'perigee_injection' | 'apsides'

    def __post_init__(self):
        if self.mode not in ("perigee_injection", "apsides"):
            raise ValueError(f"unknown OrbitTarget mode '{self.mode}'")
        if self.apogee_alt < self.perigee_alt:
            raise ValueError("OrbitTarget: apogee below perigee")
        if self.mode == "apsides" and self.apogee_alt - self.perigee_alt < 10e3:
            raise ValueError(
                "OrbitTarget: 'apsides' is degenerate for (near-)circular targets; use 'perigee_injection'"
            )

    def rp_ra_vp(self):
        rp, ra = RE + self.perigee_alt, RE + self.apogee_alt
        return rp, ra, math.sqrt(MU * (2.0 / rp - 2.0 / (rp + ra)))
