from __future__ import annotations

from dataclasses import dataclass

from auto_guess.helper import QUANTITIES


@dataclass(frozen=True)
class Objective:
    """What the optimiser maximises / minimises.
      kind='payload'      maximise payload (Mission.payload must be a FreeVar)
      kind='prop_margin'  maximise usable propellant left above reserve in stage `stage`
                          (that stage must not burn in a 'burnout' phase)
      kind='point'        `sense` ('max' | 'min') of `quantity` at point `where`
    `scale`: objective units per unit of scaled objective (choose ~ expected magnitude)."""

    kind: str
    scale: float
    stage: str | None = None  # 'prop_margin'
    where: str | None = None  # 'point'
    quantity: str | None = None  # 'point'
    sense: str | None = None  # 'point'

    def __post_init__(self):
        if self.kind not in ("payload", "prop_margin", "point"):
            raise ValueError(f"unknown Objective kind '{self.kind}'")
        if not self.scale > 0:
            raise ValueError("Objective scale must be > 0")
        need = {"payload": (), "prop_margin": ("stage",), "point": ("where", "quantity", "sense")}[self.kind]
        for f in ("stage", "where", "quantity", "sense"):
            if (getattr(self, f) is not None) != (f in need):
                raise ValueError(
                    f"Objective kind '{self.kind}': field '{f}' " + ("required" if f in need else "not allowed")
                )
        if self.kind == "point":
            if self.quantity not in QUANTITIES or self.sense not in ("max", "min"):
                raise ValueError(f"bad point Objective {self}")

    def label(self):
        return {
            "payload": "payload [kg]",
            "prop_margin": f"{self.stage} prop margin [kg]",
            "point": f"{self.sense} {self.quantity} @ {self.where}",
        }[self.kind]
