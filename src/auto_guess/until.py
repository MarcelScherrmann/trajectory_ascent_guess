from __future__ import annotations

from dataclasses import dataclass

from auto_guess.helper import QUANTITIES


@dataclass(frozen=True)
class Until:
    """Phase ends when `quantity` crosses `value`. Root-solved on a fixed-step-count
    propagation, so the end time is a smooth function of the design variables."""

    quantity: str
    value: float
    crossing: str  # 'rising' | 'falling'
    window: tuple[float, float]  # s, search bracket for the phase duration

    def __post_init__(self):
        if self.quantity not in QUANTITIES or self.crossing not in ("rising", "falling"):
            raise ValueError(f"bad Until {self}")
        if not 0 < self.window[0] < self.window[1]:
            raise ValueError(f"bad Until window {self.window}")
