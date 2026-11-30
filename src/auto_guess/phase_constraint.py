from __future__ import annotations

from dataclasses import dataclass

from auto_guess.helper import QUANTITIES


@dataclass(frozen=True)
class PhaseConstraint:
    """lower <= quantity <= upper at every RK4 step point of `phase` (plus its end).
    With start_at=<event in that phase>, only from that event onwards."""

    phase: str
    quantity: str
    lower: float | None
    upper: float | None
    scale: float
    start_at: str | None

    def __post_init__(self):
        if self.quantity not in QUANTITIES:
            raise ValueError(f"unknown quantity '{self.quantity}'")
        if self.lower is None and self.upper is None:
            raise ValueError(f"PhaseConstraint on {self.phase} has no bound")
