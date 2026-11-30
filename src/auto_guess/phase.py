from __future__ import annotations

from dataclasses import dataclass

from auto_guess.free_var import FreeVar
from auto_guess.until import Until


@dataclass(frozen=True)
class Phase:
    name: str
    guidance: str  # see module docstring
    burn: bool  # engine of lowest attached stage on/off
    duration: float | str | FreeVar | Until  # s | 'burnout' | 'aligned' | FreeVar | Until
    n_steps: int  # RK4 steps at nominal duration
    events_start: tuple[str, ...] = ()  # 'separate_stage' | 'jettison_fairing'
    events_timed: tuple[tuple[float | FreeVar, str], ...] = ()  # (t after phase start [s], event)
    kick_angle: FreeVar | None = None  # deg, 'kick' guidance only
    pitch_nodes: tuple[FreeVar, ...] = ()  # deg, 'control_points' only
    yaw_nodes: tuple[FreeVar, ...] = ()  # deg, 'control_points' only
    align_window: tuple[float, float] | None = None  # s, search bracket for 'aligned'
    continuous_start: bool = False  # 'control_points': node 0 = previous attitude
