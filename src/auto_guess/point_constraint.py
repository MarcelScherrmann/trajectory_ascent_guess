from __future__ import annotations

from dataclasses import dataclass

from auto_guess.helper import QUANTITIES


@dataclass(frozen=True)
class PointConstraint:
    """lower <= quantity <= upper at a point: '<phase>.start', '<phase>.end' or
    '<phase>.<event>' (state at the event, before it is applied)."""

    where: str
    quantity: str
    lower: float | None
    upper: float | None
    scale: float  # one unit of scaled violation per `scale`

    def __post_init__(self):
        if self.quantity not in QUANTITIES:
            raise ValueError(f"unknown quantity '{self.quantity}'")
        if self.lower is None and self.upper is None:
            raise ValueError(f"PointConstraint at {self.where} has no bound")
