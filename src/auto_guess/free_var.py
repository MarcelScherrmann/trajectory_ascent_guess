from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FreeVar:
    """An optimisation variable: bounds and initial guess in physical units."""

    lo: float
    hi: float
    guess: float

    def __post_init__(self):
        if not (self.lo < self.hi and self.lo <= self.guess <= self.hi):
            raise ValueError(f"inconsistent FreeVar {self}")
