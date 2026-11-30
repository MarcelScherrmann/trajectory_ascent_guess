#!/usr/bin/env python3
"""
ascent_opt.py - launch vehicle ascent optimisation by direct (single) shooting.

Objective (Mission.objective): maximise payload, maximise a stage's propellant margin at
a fixed payload, or maximise/minimise any quantity at a named point.
Vehicle sizing (Vehicle.sizing = PropSplit): optionally optimise the S1/S2 propellant split
at fixed total propellant, with dry mass = fixed + k * propellant per stage; engines
(mdot, Isp) unchanged, so burn times and T/W follow the split.

Model - every assumption is explicit; anything undefined raises instead of falling back:
  * 3-DOF point mass, integrated in ECI (ECI == ECEF at t = 0), rotating Earth.
  * WGS84 ellipsoid for launch site and geodetic altitude; J2 gravity.
  * Atmosphere: exponential density/pressure (swap `Atmosphere` for US76/NRLMSISE).
  * Thrust: constant mdot per stage, Isp blended linearly sea-level -> vacuum with p/p0.
  * Drag: Cd*A of the lowest attached stage, along -v_rel; no lift.
  * Guidance laws per phase:
      'vertical'        thrust along local geodetic up (ellipsoid normal)
      'kick'            pitch 90 -> 90-kick linearly in time, yaw = launch azimuth
      'hold'            hold the previous phase's final local pitch/yaw, powered or
                        unpowered (e.g. stage separation). With duration='aligned' it
                        lasts until the Earth-relative velocity has rotated onto the held
                        attitude (AoA = 0); that duration is solved, not optimised
      'zero_aoa'        thrust along Earth-relative velocity (gravity turn)
      'control_points'  pitch / yaw linearly interpolated between evenly spaced nodes;
                        continuous_start=True pins node 0 to the previous phase's final
                        attitude (pitch_nodes / yaw_nodes then define nodes 1..n)
      'none'            coast, no thrust
    Clean gravity turn = vertical -> kick -> hold -> zero_aoa: attitude is continuous and
    the zero-AoA phase starts with AoA exactly 0 in the pitch plane.
    Pitch = elevation of thrust above local geodetic horizontal,
    yaw   = azimuth from geodetic north, clockwise.  [deg]
    (Injection flight-path angle in the terminal constraint is geocentric/osculating.)
  * Constraints beyond the target orbit (all in Mission / Phase definitions):
      PointConstraint   bound any quantity at '<phase>.start', '<phase>.end' or at an
                        event '<phase>.<event>' (e.g. q at S1 burnout, heat flux at
                        fairing jettison)
      PhaseConstraint   bound a quantity at every integration step of a phase,
                        optionally only from an event inside it onwards (e.g. heat flux
                        after fairing jettison); one smooth inequality per step
      Until             phase ends when a quantity crosses a value (root-solved)
      FreeVar event time timed events (e.g. fairing jettison) can be optimised
    Quantities: t, alt, q, heat_flux (free-molecular 0.5*rho*v_rel^3), v_rel, v_inertial,
    gamma_rel, aoa, mass.
  * Target orbit: OrbitTarget, equality constraints at a named point (e.g. 's2_burn.end'
    = S2 burnout), so phases may follow it (coast, deorbit, ...). Two formulations:
      'perigee_injection'  r = r_p, v = v_p, gamma = 0, i  (required for circular targets)
      'apsides'            a, |h|, i; injection point free (elliptical targets only - for
                           e = 0 the |h| constraint is degenerate, dh/dgamma = 0)
    Orbit altitudes are referenced to the WGS84 equatorial radius.
  * Optimiser: SLSQP with finite-difference gradients. Fixed-step RK4 with step counts
    fixed per segment (from nominal durations) so the shooting map is smooth in the
    free phase durations. The 'aligned' hold duration is found by root-finding on a
    fixed-step-count propagation, so it is a smooth function of the design variables.
"""

from __future__ import annotations

import math
import dataclasses
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, least_squares, minimize

# --------------------------------------------------------------------------- constants
MU = 3.986004418e14  # m^3/s^2
RE = 6378137.0  # WGS84 a [m]
F_WGS = 1.0 / 298.257223563
E2 = F_WGS * (2.0 - F_WGS)
B_WGS = RE * (1.0 - F_WGS)
EP2 = E2 / (1.0 - E2)
J2 = 1.08262668e-3
OMEGA = 7.2921159e-5  # rad/s
G0 = 9.80665
D2R = math.pi / 180.0


# --------------------------------------------------------------------------- definitions
@dataclass(frozen=True)
class FreeVar:
    """An optimisation variable: bounds and initial guess in physical units."""

    lo: float
    hi: float
    guess: float

    def __post_init__(self):
        if not (self.lo < self.hi and self.lo <= self.guess <= self.hi):
            raise ValueError(f"inconsistent FreeVar {self}")


@dataclass(frozen=True)
class Stage:
    name: str
    m_dry: float | None  # kg, incl. interstage etc. that leaves with the stage
    m_prop: float | None  # kg, loaded usable propellant
    #                       (both None when Vehicle.sizing defines them)
    prop_reserve: float  # kg, must stay unburnt (e.g. S1 landing propellant, S2 deorbit)
    mdot: float  # kg/s
    isp_sl: float  # s
    isp_vac: float  # s
    cd_a: float  # m^2, Cd*A_ref while this is the lowest attached stage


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
            for st, mp, df, k in zip(base, props, self.dry_fixed, self.dry_per_prop)
        )


@dataclass(frozen=True)
class Vehicle:
    stages: tuple[Stage, ...]
    fairing_mass: float  # kg
    sizing: PropSplit | None = None  # None: stage masses as given

    def __post_init__(self):
        if self.sizing is None:
            if any(st.m_dry is None or st.m_prop is None for st in self.stages):
                raise ValueError("Vehicle: stage m_dry / m_prop required without sizing")
        else:
            if len(self.stages) != 2:
                raise ValueError("PropSplit sizing is defined for two-stage vehicles")
            if any(st.m_dry is not None or st.m_prop is not None for st in self.stages):
                raise ValueError(
                    "Vehicle: with sizing, stage m_dry / m_prop must be None (they are computed from the split)"
                )


QUANTITIES = ("t", "alt", "q", "heat_flux", "v_rel", "v_inertial", "gamma_rel", "aoa", "mass")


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


@dataclass(frozen=True)
class Atmosphere:
    rho0: float  # kg/m^3
    h_rho: float  # m
    p0: float  # Pa
    h_p: float  # m

    def __call__(self, h: float) -> tuple[float, float]:
        h = max(h, 0.0)
        return self.rho0 * math.exp(-h / self.h_rho), self.p0 * math.exp(-h / self.h_p)


@dataclass(frozen=True)
class Mission:
    site_lat: float  # deg geodetic
    site_lon: float  # deg
    site_alt: float  # m
    target: OrbitTarget
    payload: float | FreeVar  # kg; fixed value or optimisation variable
    objective: Objective
    launch_azimuth: FreeVar  # deg, used by 'kick'
    q_max: float | None  # Pa, path constraint (None = not applied)
    point_constraints: tuple[PointConstraint, ...]
    phase_constraints: tuple[PhaseConstraint, ...]
    # constraint scaling: one unit of scaled violation per ...
    scale_r: float = 1000.0  # m
    scale_v: float = 10.0  # m/s
    scale_ang: float = 0.1  # deg
    scale_q: float = 1000.0  # Pa
    scale_prop: float = 10.0  # kg


# --------------------------------------------------------------------------- geometry
def geodetic_to_ecef(lat_deg, lon_deg, h):
    lat, lon = lat_deg * D2R, lon_deg * D2R
    n = RE / math.sqrt(1.0 - E2 * math.sin(lat) ** 2)
    return np.array(
        [
            (n + h) * math.cos(lat) * math.cos(lon),
            (n + h) * math.cos(lat) * math.sin(lon),
            (n * (1.0 - E2) + h) * math.sin(lat),
        ]
    )


def geodetic_lat_alt(x, y, z):
    """Bowring's closed form (mm-level at LEO). Independent of Earth rotation."""
    p = math.hypot(x, y)
    th = math.atan2(z * RE, p * B_WGS)
    lat = math.atan2(z + EP2 * B_WGS * math.sin(th) ** 3, p - E2 * RE * math.cos(th) ** 3)
    s = math.sin(lat)
    h = p * math.cos(lat) + z * s - RE * math.sqrt(1.0 - E2 * s * s)
    return lat, h


def local_frame(r):
    """Geodetic (WGS84 ellipsoid-normal) up/east/north unit vectors in ECI.
    The ellipsoid normal is the plumb line of normal gravity (gravity + centrifugal),
    so 'vertical' thrust does not lean the Earth-relative velocity."""
    p = math.hypot(r[0], r[1])
    if p < 1.0:
        raise ValueError("local frame undefined on the polar axis")
    lat, _ = geodetic_lat_alt(r[0], r[1], r[2])
    cl, sl = math.cos(lat), math.sin(lat)
    clon, slon = r[0] / p, r[1] / p
    up = np.array([cl * clon, cl * slon, sl])
    east = np.array([-slon, clon, 0.0])
    north = np.array([-sl * clon, -sl * slon, cl])
    return up, east, north


def direction(r, pitch_deg, yaw_deg):
    up, east, north = local_frame(r)
    p, y = pitch_deg * D2R, yaw_deg * D2R
    return math.cos(p) * (math.cos(y) * north + math.sin(y) * east) + math.sin(p) * up


def inertial_azimuth(lat_deg, inc_deg, northbound=True):
    """Spherical non-rotating launch azimuth for an initial guess only."""
    s = math.cos(inc_deg * D2R) / math.cos(lat_deg * D2R)
    if abs(s) > 1.0:
        raise ValueError("inclination not reachable directly from this latitude")
    az = math.asin(s) / D2R
    return az if northbound else 180.0 - az


def orbit_state(r, v):
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v)
    inc = math.acos(h[2] / np.linalg.norm(h)) / D2R
    gamma = math.asin(np.dot(r, v) / (rn * vn)) / D2R
    energy = 0.5 * vn**2 - MU / rn
    a = -MU / (2.0 * energy)
    e = math.sqrt(max(0.0, 1.0 - np.dot(h, h) / (MU * a)))
    return dict(r=rn, v=vn, gamma=gamma, inc=inc, a=a, h=np.linalg.norm(h), ha=a * (1 + e) - RE, hp=a * (1 - e) - RE)


def kepler_elements(r, v):
    """Osculating classical elements from an ECI state (two-body, mu only).
    Angles in deg; RAAN/argp/true anomaly wrapped to [0, 360)."""
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    n = np.array([-h[1], h[0], 0.0])
    nn = np.linalg.norm(n)
    ev = ((vn * vn - MU / rn) * r - np.dot(r, v) * v) / MU
    e = np.linalg.norm(ev)
    a = 1.0 / (2.0 / rn - vn * vn / MU)
    inc = math.acos(np.clip(h[2] / hn, -1, 1)) / D2R
    raan = math.atan2(n[1], n[0]) / D2R % 360 if nn > 1e-9 else float("nan")
    if nn > 1e-9 and e > 1e-9:
        argp = math.acos(np.clip(np.dot(n, ev) / (nn * e), -1, 1)) / D2R
        argp = 360.0 - argp if ev[2] < 0 else argp
    else:
        argp = float("nan")
    if e > 1e-9:
        nu = math.acos(np.clip(np.dot(ev, r) / (e * rn), -1, 1)) / D2R
        nu = 360.0 - nu if np.dot(r, v) < 0 else nu
    else:
        nu = float("nan")
    rp = hn * hn / MU / (1.0 + e)
    ra = a * (1.0 + e) if e < 1.0 else float("inf")
    return dict(a=a, e=e, inc=inc, raan=raan, argp=argp, nu=nu, ha=ra - RE, hp=rp - RE)


# --------------------------------------------------------------------------- problem
class AscentProblem:
    def __init__(self, vehicle: Vehicle, phases: list[Phase], mission: Mission, atmosphere: Atmosphere):
        self.veh, self.phases, self.mis, self.atm = vehicle, phases, mission, atmosphere
        self._validate()
        # design vector layout
        self.vars: list[tuple[str, FreeVar]] = []
        if isinstance(mission.payload, FreeVar):
            self.vars.append(("payload", mission.payload))
        self.vars.append(("azimuth", mission.launch_azimuth))
        if vehicle.sizing is not None:
            self.vars.append(("sizing.s1_fraction", vehicle.sizing.s1_fraction))
        for ph in phases:
            if ph.kick_angle is not None:
                self.vars.append((f"{ph.name}.kick", ph.kick_angle))
            if isinstance(ph.duration, FreeVar):
                self.vars.append((f"{ph.name}.duration", ph.duration))
            self.vars += [(f"{ph.name}.{ev}.t", te) for te, ev in ph.events_timed if isinstance(te, FreeVar)]
            self.vars += [(f"{ph.name}.pitch[{i}]", fv) for i, fv in enumerate(ph.pitch_nodes)]
            self.vars += [(f"{ph.name}.yaw[{i}]", fv) for i, fv in enumerate(ph.yaw_nodes)]
        self.lo = np.array([fv.lo for _, fv in self.vars])
        self.hi = np.array([fv.hi for _, fv in self.vars])
        self._cache_x, self._cache_res = None, None
        self._align_cache: dict[str, float] = {}
        # stage masses at the nominal (guess) sizing: used for step allocation only
        self._stages_nom = self.stages_for(
            {"sizing.s1_fraction": vehicle.sizing.s1_fraction.guess} if vehicle.sizing is not None else {}
        )

    def stages_for(self, prm) -> tuple[Stage, ...]:
        """Stages with masses resolved for design parameters `prm`."""
        if self.veh.sizing is None:
            return self.veh.stages
        return self.veh.sizing.stages(self.veh.stages, prm["sizing.s1_fraction"])

    def _stage_at_phase_start(self):
        """Index of the lowest attached stage at the start of each phase (after its
        start events). Timed separations count for the following phases."""
        out, k = [], 0
        for ph in self.phases:
            k += sum(ev == "separate_stage" for ev in ph.events_start)
            out.append(k)
            k += sum(ev == "separate_stage" for _, ev in ph.events_timed)
        return out

    def _validate(self):
        known = {"vertical", "kick", "hold", "zero_aoa", "control_points", "none"}
        points = set()
        names = [ph.name for ph in self.phases]
        if len(set(names)) != len(names):
            raise ValueError("phase names must be unique")
        for ph in self.phases:
            evs = list(ph.events_start) + [ev for _, ev in ph.events_timed]
            if len(set(evs)) != len(evs):
                raise ValueError(f"{ph.name}: event names must be unique within a phase")
            points |= {f"{ph.name}.start", f"{ph.name}.end"} | {f"{ph.name}.{ev}" for ev in evs}
            if isinstance(ph.duration, Until) and ph.events_timed:
                raise ValueError(f"{ph.name}: no timed events in an 'Until' phase")
        by_name = {ph.name: ph for ph in self.phases}
        for pc in self.mis.phase_constraints:
            if pc.phase not in by_name:
                raise ValueError(f"PhaseConstraint: unknown phase '{pc.phase}'")
            ph = by_name[pc.phase]
            if pc.start_at is not None and pc.start_at not in [ev for _, ev in ph.events_timed]:
                raise ValueError(f"PhaseConstraint: '{pc.start_at}' is not a timed event of '{pc.phase}'")
            if pc.quantity == "aoa" and ph.guidance == "none":
                raise ValueError(f"PhaseConstraint: aoa undefined in coast phase '{pc.phase}'")
        self._sampled_phases = {pc.phase for pc in self.mis.phase_constraints}
        obj = self.mis.objective
        if obj.kind == "payload" and not isinstance(self.mis.payload, FreeVar):
            raise ValueError("Objective 'payload' needs Mission.payload as a FreeVar")
        if obj.kind == "point" and obj.where not in points:
            raise ValueError(f"Objective location '{obj.where}' not found; available: {sorted(points)}")
        if obj.kind == "prop_margin":
            names = [st.name for st in self.veh.stages]
            if obj.stage not in names:
                raise ValueError(f"Objective stage '{obj.stage}' not in {names}")
            k = names.index(obj.stage)
            for ph, sidx in zip(self.phases, self._stage_at_phase_start()):
                if ph.duration == "burnout" and sidx == k:
                    raise ValueError(
                        f"Objective: {obj.stage} burns to burnout in '{ph.name}', its propellant margin is fixed at 0"
                    )
        if self.mis.target.where not in points:
            raise ValueError(f"OrbitTarget location '{self.mis.target.where}' not found; available: {sorted(points)}")
        for pc in self.mis.point_constraints:
            if pc.where not in points:
                raise ValueError(f"PointConstraint location '{pc.where}' not found; available: {sorted(points)}")
        for i, ph in enumerate(self.phases):
            has_prev_att = any(q.guidance != "none" for q in self.phases[:i])
            if ph.guidance == "hold" and not has_prev_att:
                raise ValueError(f"{ph.name}: 'hold' needs an earlier phase with commanded attitude")
            if ph.continuous_start and (ph.guidance != "control_points" or not has_prev_att):
                raise ValueError(
                    f"{ph.name}: continuous_start needs 'control_points' after a phase with commanded attitude"
                )
            if ph.duration == "aligned" and ph.guidance != "hold":
                raise ValueError(f"{ph.name}: duration='aligned' requires 'hold' guidance")
            if ph.duration == "aligned":
                if not ph.burn:
                    raise ValueError(f"{ph.name}: 'aligned' hold must be powered")
                if ph.events_start or ph.events_timed:
                    raise ValueError(f"{ph.name}: no events allowed in a 'hold' phase")
                if ph.align_window is None or not 0 < ph.align_window[0] < ph.align_window[1]:
                    raise ValueError(f"{ph.name}: 'hold' needs align_window=(t_min, t_max) > 0")
                nxt = self.phases[i + 1] if i + 1 < len(self.phases) else None
                if nxt is None or nxt.guidance != "zero_aoa":
                    raise ValueError(f"{ph.name}: 'hold' must be followed by 'zero_aoa'")
            if ph.guidance not in known:
                raise ValueError(f"{ph.name}: unknown guidance '{ph.guidance}'")
            if ph.guidance == "kick" and ph.kick_angle is None:
                raise ValueError(f"{ph.name}: 'kick' needs kick_angle")
            if ph.guidance == "control_points" and not (ph.pitch_nodes and ph.yaw_nodes):
                raise ValueError(f"{ph.name}: 'control_points' needs pitch_nodes and yaw_nodes")
            if ph.guidance != "control_points" and (ph.pitch_nodes or ph.yaw_nodes):
                raise ValueError(f"{ph.name}: control nodes given but guidance is '{ph.guidance}'")
            if ph.burn and ph.guidance == "none":
                raise ValueError(f"{ph.name}: burning phase needs a guidance law")
            if not ph.burn and ph.guidance not in ("none", "hold"):
                raise ValueError(f"{ph.name}: coast phases take 'none' or 'hold' guidance")
            if ph.duration == "burnout" and not ph.burn:
                raise ValueError(f"{ph.name}: 'burnout' only valid for burning phases")

    # ---- scaling
    def to_phys(self, x):
        return self.lo + np.asarray(x) * (self.hi - self.lo)

    def x0(self):
        return np.array([(fv.guess - fv.lo) / (fv.hi - fv.lo) for _, fv in self.vars])

    def params(self, x):
        return {k: float(v) for (k, _), v in zip(self.vars, self.to_phys(x))}

    # ---- dynamics
    def _rhs(self, s, u, burn, stage: Stage):
        x, y, z = s[0], s[1], s[2]
        r2 = x * x + y * y + z * z
        rn = math.sqrt(r2)
        zr2 = z * z / r2
        k = 1.5 * J2 * MU * RE * RE / rn**5
        g_c = -MU / rn**3
        a = np.array(
            [g_c * x - k * x * (1 - 5 * zr2), g_c * y - k * y * (1 - 5 * zr2), g_c * z - k * z * (3 - 5 * zr2)]
        )
        _, h = geodetic_lat_alt(x, y, z)
        rho, p = self.atm(h)
        vrel = s[3:6] - np.array([-OMEGA * y, OMEGA * x, 0.0])
        vr = np.linalg.norm(vrel)
        m = s[6]
        a -= 0.5 * rho * vr * stage.cd_a / m * vrel
        dm = 0.0
        if burn:
            isp = stage.isp_vac + (stage.isp_sl - stage.isp_vac) * p / self.atm.p0
            a += stage.mdot * G0 * isp / m * u
            dm = -stage.mdot
        return np.concatenate((s[3:6], a, [dm])), 0.5 * rho * vr * vr

    def _guidance(self, ph: Phase, prm, T, hold=None):
        g = ph.guidance
        if g == "vertical":
            return lambda tau, s: local_frame(s[0:3])[0]
        if g == "kick":
            kick, az = prm[f"{ph.name}.kick"], prm["azimuth"]
            return lambda tau, s: direction(s[0:3], 90.0 - kick * tau, az)
        if g == "hold":
            p_hold, y_hold = hold
            return lambda tau, s: direction(s[0:3], p_hold, y_hold)
        if g == "zero_aoa":

            def f(tau, s):
                vrel = s[3:6] - np.array([-OMEGA * s[1], OMEGA * s[0], 0.0])
                n = np.linalg.norm(vrel)
                if n < 1.0:
                    raise ValueError(f"{ph.name}: zero-AoA undefined at |v_rel| < 1 m/s")
                return vrel / n

            return f
        if g == "control_points":
            pn = [prm[f"{ph.name}.pitch[{i}]"] for i in range(len(ph.pitch_nodes))]
            yn = [prm[f"{ph.name}.yaw[{i}]"] for i in range(len(ph.yaw_nodes))]
            if ph.continuous_start:
                pn, yn = [hold[0]] + pn, [hold[1]] + yn
            pn, yn = np.array(pn), np.array(yn)
            tp, ty = np.linspace(0, 1, len(pn)), np.linspace(0, 1, len(yn))
            return lambda tau, s: direction(s[0:3], np.interp(tau, tp, pn), np.interp(tau, ty, yn))
        return lambda tau, s: np.zeros(3)

    # ---- simulation
    def _quantities(self, t, s, u):
        r, v, m = s[0:3], s[3:6], s[6]
        _, h = geodetic_lat_alt(*r)
        rho, _ = self.atm(h)
        vrel = v - np.array([-OMEGA * r[1], OMEGA * r[0], 0.0])
        vr = np.linalg.norm(vrel)
        up = local_frame(r)[0]
        gamma = math.asin(np.clip(np.dot(vrel, up) / vr, -1, 1)) / D2R if vr > 1.0 else float("nan")
        aoa = (
            math.acos(np.clip(np.dot(u, vrel) / vr, -1, 1)) / D2R
            if vr > 1.0 and np.linalg.norm(u) > 0
            else float("nan")
        )
        return dict(
            t=t,
            alt=h,
            q=0.5 * rho * vr * vr,
            heat_flux=0.5 * rho * vr**3,
            v_rel=vr,
            v_inertial=np.linalg.norm(v),
            gamma_rel=gamma,
            aoa=aoa,
            mass=m,
            _r=r.copy(),
            _v=v.copy(),
        )

    def _solve_until(self, ph, s0, t0, st, prm, hold_att):
        cond: Until = ph.duration

        def g(T):
            guid = self._guidance(ph, prm, T, hold_att)
            s, *_ = self._propagate(s0, t0, T, ph.n_steps, guid, ph, st, t0, T, False)
            u = guid(1.0, s) if ph.guidance != "none" else np.zeros(3)
            val = self._quantities(t0 + T, s, u)[cond.quantity]
            if math.isnan(val):
                raise ValueError(f"{ph.name}: Until quantity '{cond.quantity}' undefined")
            return (val - cond.value) if cond.crossing == "rising" else (cond.value - val)

        return self._root_in_window(
            ph.name, g, cond.window, f"{cond.quantity} does not cross {cond.value} ({cond.crossing})"
        )

    def _root_in_window(self, key, g, window, what):
        """Root of g (negative -> positive) in window; warm-started bracket around the
        previous root (unique root -> same answer, fewer evaluations)."""
        lo, hi = window
        prev = self._align_cache.get(key)
        if prev is not None:
            a, b = max(lo, prev - 0.25), min(hi, prev + 0.25)
            if g(a) < 0.0 < g(b):
                T = brentq(g, a, b, xtol=1e-11, rtol=1e-14)
                self._align_cache[key] = T
                return T
        if not (g(lo) < 0.0 < g(hi)):
            raise ValueError(f"{key}: {what} within {window} s")
        T = brentq(g, lo, hi, xtol=1e-11, rtol=1e-14)
        self._align_cache[key] = T
        return T

    def _propagate(self, s, t, dur, n, guid, ph, st, t_ph0, T_ph, record, sample=False):
        """Fixed-step RK4 over `dur` with n steps. tau is normalised on the phase."""
        dt = dur / n
        q_max, rows, samples = 0.0, [], []

        def f(tt, ss):
            u = guid(min(max((tt - t_ph0) / T_ph, 0.0), 1.0), ss)
            return self._rhs(ss, u, ph.burn, st)

        for _ in range(n):
            k1, q = f(t, s)
            q_max = max(q_max, q)
            if record:
                rows.append(self._log_row(t, s, guid((t - t_ph0) / T_ph, s), q, ph.name, ph.burn))
            if sample:
                u = guid((t - t_ph0) / T_ph, s) if ph.guidance != "none" else np.zeros(3)
                samples.append(self._quantities(t, s, u))
            k2, _ = f(t + dt / 2, s + dt / 2 * k1)
            k3, _ = f(t + dt / 2, s + dt / 2 * k2)
            k4, _ = f(t + dt, s + dt * k3)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += dt
        return s, t, q_max, rows, samples

    def _solve_alignment(self, ph, s0, t0, st, hold_att):
        """Hold duration at which the Earth-relative flight-path angle has dropped to the
        held pitch (AoA = 0 in the pitch plane). Root of a fixed-n propagation -> smooth."""
        p_hold, _ = hold_att
        guid = self._guidance(ph, {}, 1.0, hold_att)

        def g(T):
            s, *_ = self._propagate(s0, t0, T, ph.n_steps, guid, ph, st, t0, T, False)
            vrel = s[3:6] - np.array([-OMEGA * s[1], OMEGA * s[0], 0.0])
            up = local_frame(s[0:3])[0]
            return math.asin(np.dot(vrel, up) / np.linalg.norm(vrel)) / D2R - p_hold

        return self._root_in_window(
            ph.name, lambda T: -g(T), ph.align_window, "velocity does not align with held attitude"
        )

    def simulate(self, x, record=False):
        prm = self.params(x)
        veh, mis = self.veh, self.mis
        stages = self.stages_for(prm)
        r0 = geodetic_to_ecef(mis.site_lat, mis.site_lon, mis.site_alt)
        v0 = np.cross([0.0, 0.0, OMEGA], r0)
        payload = prm["payload"] if isinstance(mis.payload, FreeVar) else float(mis.payload)
        m0 = sum(st.m_dry + st.m_prop for st in stages) + veh.fairing_mass + payload
        s = np.concatenate((r0, v0, [m0]))
        t, stack, fairing_on = 0.0, 0, True
        burn_used = [0.0] * len(stages)
        burn_used_nom = [0.0] * len(stages)  # nominal timeline, for step allocation only
        q_max = 0.0
        log = []

        def apply(ev):
            nonlocal s, stack, fairing_on
            if ev == "separate_stage":
                st = stages[stack]
                s = s.copy()
                s[6] -= st.m_dry + st.m_prop - st.mdot * burn_used[stack]
                stack += 1
                if stack >= len(stages):
                    raise ValueError("separated the last stage")
            elif ev == "jettison_fairing":
                if not fairing_on:
                    raise ValueError("fairing already jettisoned")
                s = s.copy()
                s[6] -= veh.fairing_mass
                fairing_on = False
            else:
                raise ValueError(f"unknown event '{ev}'")

        hold_att = None  # (pitch, yaw) [deg] commanded at the end of the last phase
        # that commanded an attitude
        points, phase_samples, att_in = {}, {}, {}
        for ph in self.phases:
            for ev in ph.events_start:
                points[f"{ph.name}.{ev}"] = self._quantities(t, s, np.zeros(3))
                apply(ev)
            st = stages[stack]
            if isinstance(ph.duration, FreeVar):
                T, T_nom = prm[f"{ph.name}.duration"], ph.duration.guess
            elif ph.duration == "burnout":
                T = (st.m_prop - st.prop_reserve) / st.mdot - burn_used[stack]
                if T <= 0:
                    raise ValueError(f"{ph.name}: no propellant left for burnout phase")
                sn = self._stages_nom[stack]  # fixed nominal -> fixed step counts
                T_nom = (sn.m_prop - sn.prop_reserve) / sn.mdot - burn_used_nom[stack]
            elif ph.duration == "aligned":
                T = self._solve_alignment(ph, s, t, st, hold_att)
                T_nom = T
            elif isinstance(ph.duration, Until):
                T = self._solve_until(ph, s, t, st, prm, hold_att)
                T_nom = T
            else:
                T = T_nom = float(ph.duration)
            att_in[ph.name] = hold_att
            guid = self._guidance(ph, prm, T, hold_att)
            u_of = (lambda tau, ss: guid(tau, ss)) if ph.guidance != "none" else (lambda tau, ss: np.zeros(3))
            points[f"{ph.name}.start"] = self._quantities(t, s, u_of(0.0, s))
            # segments split at timed events; step counts from nominal times (fixed)
            ev_list = [
                (
                    prm[f"{ph.name}.{ev}.t"] if isinstance(te, FreeVar) else float(te),
                    te.guess if isinstance(te, FreeVar) else float(te),
                    ev,
                )
                for te, ev in ph.events_timed
            ]
            ev_times = sorted(ev_list, key=lambda e: e[1])
            bounds = [0.0] + [te for te, _, _ in ev_times] + [T]
            bounds_nom = [0.0] + [tn for _, tn, _ in ev_times] + [T_nom]
            if any(b1 <= b0 for b0, b1 in zip(bounds, bounds[1:])) or any(
                b1 <= b0 for b0, b1 in zip(bounds_nom, bounds_nom[1:])
            ):
                raise ValueError(f"{ph.name}: timed events must lie strictly inside the phase")
            t_ph0 = t
            sample = ph.name in self._sampled_phases
            smp, passed = [], []  # samples tagged with events passed so far
            for iseg in range(len(bounds) - 1):
                if iseg > 0:
                    ev = ev_times[iseg - 1][2]
                    passed.append(ev)
                    points[f"{ph.name}.{ev}"] = self._quantities(t, s, u_of((t - t_ph0) / T, s))
                    apply(ev)
                    st = stages[stack]
                frac = (bounds_nom[iseg + 1] - bounds_nom[iseg]) / T_nom
                n = max(2, round(ph.n_steps * frac))
                s, t, qm, rows, sm = self._propagate(
                    s, t, bounds[iseg + 1] - bounds[iseg], n, guid, ph, st, t_ph0, T, record, sample
                )
                q_max = max(q_max, qm)
                log += rows
                smp += [(tuple(passed), qd) for qd in sm]
            points[f"{ph.name}.end"] = self._quantities(t, s, u_of(1.0, s))
            if sample:
                phase_samples[ph.name] = smp + [(tuple(passed), points[f"{ph.name}.end"])]
            if ph.burn:
                burn_used[stack] += T
                burn_used_nom[stack] += T_nom
            if ph.guidance != "none":
                u_end = guid(1.0, s)
                up, east, north = local_frame(s[0:3])
                hold_att = (
                    math.asin(np.clip(np.dot(u_end, up), -1, 1)) / D2R,
                    math.atan2(np.dot(u_end, east), np.dot(u_end, north)) / D2R,
                )
        if record:
            log.append(self._log_row(t, s, np.zeros(3), 0.0, "end", False))

        prop_margin = [(st.m_prop - st.prop_reserve) - st.mdot * bu for st, bu in zip(stages, burn_used)]
        return dict(
            t=t,
            state=s,
            orbit=orbit_state(s[0:3], s[3:6]),
            q_max=q_max,
            att_in=att_in,
            payload=payload,
            stages=stages,
            prop_margin=prop_margin,
            params=prm,
            log=log,
            points=points,
            phase_samples=phase_samples,
        )

    @staticmethod
    def _log_row(t, s, u, q, phase, burn):
        lat, h = geodetic_lat_alt(*s[0:3])
        th = -OMEGA * t
        xe = math.cos(th) * s[0] - math.sin(th) * s[1]
        ye = math.sin(th) * s[0] + math.cos(th) * s[1]
        vrel = s[3:6] - np.array([-OMEGA * s[1], OMEGA * s[0], 0.0])
        up_g = local_frame(s[0:3])[0]
        gamma_rel = (
            math.asin(np.clip(np.dot(vrel, up_g) / np.linalg.norm(vrel), -1, 1)) / D2R
            if np.linalg.norm(vrel) > 1.0
            else float("nan")
        )
        gamma_in = math.asin(np.clip(np.dot(s[3:6], up_g) / np.linalg.norm(s[3:6]), -1, 1)) / D2R
        pitch = yaw = aoa = float("nan")
        if np.linalg.norm(u) > 0 and np.linalg.norm(vrel) > 1.0:
            aoa = math.acos(np.clip(np.dot(u, vrel) / np.linalg.norm(vrel), -1, 1)) / D2R
        if np.linalg.norm(u) > 0:
            up, east, north = local_frame(s[0:3])
            pitch = math.asin(np.clip(np.dot(u, up), -1, 1)) / D2R
            if pitch < 89.9:  # azimuth undefined for thrust along local vertical
                yaw = math.atan2(np.dot(u, east), np.dot(u, north)) / D2R % 360
        return dict(
            t=t,
            alt=h,
            lat=lat / D2R,
            lon=math.atan2(ye, xe) / D2R,
            v_inertial=np.linalg.norm(s[3:6]),
            v_rel=np.linalg.norm(vrel),
            mass=s[6],
            q=q,
            pitch=pitch,
            yaw=yaw,
            aoa=aoa,
            gamma_rel=gamma_rel,
            gamma_inertial=gamma_in,
            **{f"oe_{k}": val for k, val in kepler_elements(s[0:3], s[3:6]).items()},
            phase=phase,
        )

    # ---- optimisation functions (one simulation per x, cached)
    def _sim(self, x):
        if self._cache_x is None or not np.array_equal(x, self._cache_x):
            self._cache_res = self.simulate(x)
            self._cache_x = np.array(x, copy=True)
        return self._cache_res

    def objective_value(self, x):
        """Objective in physical units (what is reported), before sign and scaling."""
        obj = self.mis.objective
        if obj.kind == "payload":
            return self.params(x)["payload"]
        res = self._sim(x)
        if obj.kind == "prop_margin":
            return res["prop_margin"][[st.name for st in self.veh.stages].index(obj.stage)]
        val = res["points"][obj.where][obj.quantity]
        if math.isnan(val):
            raise ValueError(f"objective {obj.quantity} undefined at {obj.where}")
        return val

    def objective(self, x):
        """Scaled, to be minimised."""
        obj = self.mis.objective
        sign = 1.0 if (obj.kind == "point" and obj.sense == "min") else -1.0
        return sign * self.objective_value(x) / obj.scale

    def target_orbit(self, res):
        """Osculating orbit at the OrbitTarget point of a simulation result."""
        qd = res["points"][self.mis.target.where]
        return orbit_state(qd["_r"], qd["_v"])

    def eq_constraints(self, x):
        o, m = self.target_orbit(self._sim(x)), self.mis
        tg = m.target
        rp, ra, vp = tg.rp_ra_vp()
        if tg.mode == "perigee_injection":
            return np.array(
                [
                    (o["r"] - rp) / m.scale_r,
                    (o["v"] - vp) / m.scale_v,
                    o["gamma"] / m.scale_ang,
                    (o["inc"] - tg.inclination) / m.scale_ang,
                ]
            )
        a_t = 0.5 * (rp + ra)
        h_t = rp * vp
        return np.array(
            [(o["a"] - a_t) / m.scale_r, (o["h"] - h_t) / (rp * m.scale_v), (o["inc"] - tg.inclination) / m.scale_ang]
        )

    def ineq_constraints(self, x):
        res, m = self._sim(x), self.mis
        c = [pm / m.scale_prop for pm in res["prop_margin"]]
        if m.q_max is not None:
            c.append((m.q_max - res["q_max"]) / m.scale_q)
        for pc in m.point_constraints:
            val = res["points"][pc.where][pc.quantity]
            if math.isnan(val):
                raise ValueError(f"{pc.quantity} undefined at {pc.where}")
            if pc.lower is not None:
                c.append((val - pc.lower) / pc.scale)
            if pc.upper is not None:
                c.append((pc.upper - val) / pc.scale)
        for pc in m.phase_constraints:
            vals = np.array(
                [
                    qd[pc.quantity]
                    for passed, qd in res["phase_samples"][pc.phase]
                    if pc.start_at is None or pc.start_at in passed
                ]
            )
            if np.any(np.isnan(vals)):
                raise ValueError(f"{pc.quantity} undefined during {pc.phase}")
            if pc.lower is not None:
                c.extend((vals - pc.lower) / pc.scale)
            if pc.upper is not None:
                c.extend((pc.upper - vals) / pc.scale)
        return np.array(c)

    def solve(self, maxiter=200, ftol=1e-6, verbose=True, feasibility_first=True, x0=None):
        """Two passes: (1) find any trajectory that meets all constraints (bounded least
        squares; with the payload objective the payload is frozen at its guess so the pass
        cannot trivially drop it); (2) optimise the objective from there. SLSQP started far
        from feasibility tends to stall with 'positive directional derivative'."""
        cons = [{"type": "eq", "fun": self.eq_constraints}, {"type": "ineq", "fun": self.ineq_constraints}]
        bounds = [(0.0, 1.0)] * len(self.vars)

        def make_cb(tag):
            it = [0]

            def cb(xk):
                it[0] += 1
                if verbose:
                    ceq = self.eq_constraints(xk)
                    print(
                        f"  [{tag}] it {it[0]:3d}  {self.mis.objective.label()} "
                        f"{self.objective_value(xk):10.3f}"
                        f"  |c_eq|_inf {np.max(np.abs(ceq)):9.3e}"
                        f"  min c_ineq {np.min(self.ineq_constraints(xk)):9.3e}"
                    )

            return cb

        x = self.x0() if x0 is None else np.array(x0, dtype=float)
        if feasibility_first:
            # bounded least squares on constraint residuals over the free indices
            keys = [k for k, _ in self.vars]
            frozen = {keys.index("payload")} if self.mis.objective.kind == "payload" else set()
            free = np.array([i for i in range(len(x)) if i not in frozen])

            def resid(z):
                xx = x.copy()
                xx[free] = z
                return np.concatenate((self.eq_constraints(xx), np.minimum(self.ineq_constraints(xx), 0.0)))

            r1 = least_squares(
                resid,
                x[free],
                bounds=(0.0, 1.0),
                diff_step=1e-7,
                xtol=1e-10,
                ftol=1e-10,
                gtol=1e-10,
                max_nfev=50 * len(x),
            )
            x = x.copy()
            x[free] = r1.x
            viol = np.max(np.abs(r1.fun))
            if verbose:
                print(f"  [feas] {r1.nfev} evals, max scaled violation {viol:.3e}")
            if viol > 1e-2:
                raise RuntimeError(
                    "feasibility pass failed (max scaled violation "
                    f"{viol:.3e}) - improve the initial guess or lower the "
                    "payload guess"
                )
        return minimize(
            self.objective,
            x,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options=dict(maxiter=maxiter, ftol=ftol, eps=1e-7),
            callback=make_cb("opt"),
        )


# --------------------------------------------------------------------------- initial guess
def linear_tangent(theta0_deg, thetaf_deg, tau):
    """Linear-tangent steering: tan(theta) linear in normalised time tau."""
    t0, tf = math.tan(theta0_deg * D2R), math.tan(thetaf_deg * D2R)
    return np.arctan(t0 * (1.0 - np.asarray(tau)) + tf * np.asarray(tau)) / D2R


def rotating_azimuth(lat_deg, inc_deg, v_orbit, branch_near_deg):
    """Launch azimuth corrected for Earth rotation; picks the inertial branch
    (northbound/southbound) closest to `branch_near_deg`."""
    cands = [inertial_azimuth(lat_deg, inc_deg, nb) for nb in (True, False)]
    wrap = lambda a: (a + 180.0) % 360.0 - 180.0
    az_i = min(cands, key=lambda a: abs(wrap(a - branch_near_deg)))
    v_eq = OMEGA * RE * math.cos(lat_deg * D2R)
    az = math.atan2(v_orbit * math.sin(az_i * D2R) - v_eq, v_orbit * math.cos(az_i * D2R))
    return wrap(az / D2R)


def auto_guess(
    prob: AscentProblem,
    kick_phase: str,
    s1_burnout_phase: str,
    s2_phase: str,
    gamma_burnout: float,
    s2_prop_fraction: float,
    verbose=True,
):
    """Physics-based initial guess (scaled design vector). Overwrites the guesses of
    launch azimuth, kick angle, S2 duration and S2 pitch / yaw nodes; payload and any
    other variable keep their configured guess.

      1. azimuth      rotating-Earth launch azimuth for the target inclination
      2. kick         root-solved so Earth-relative gamma at end of `s1_burnout_phase`
                      equals `gamma_burnout` [deg] (geodetic frame)
      3. S2 duration  `s2_prop_fraction` of the usable S2 propellant (above reserve)
      4. S2 pitch     linear-tangent from the S2 start attitude to theta_f, with theta_f
                      root-solved for zero flight-path angle at the OrbitTarget point
      5. S2 yaw       constant, root-solved for the target inclination (4 and 5 iterated)
    Anything that cannot be bracketed or ends up outside its bounds raises."""
    by_name = {ph.name: ph for ph in prob.phases}
    for n in (kick_phase, s1_burnout_phase, s2_phase):
        if n not in by_name:
            raise ValueError(f"auto_guess: unknown phase '{n}'")
    kph, s2 = by_name[kick_phase], by_name[s2_phase]
    if kph.guidance != "kick" or s2.guidance != "control_points":
        raise ValueError("auto_guess: kick_phase must be 'kick', s2_phase 'control_points'")
    if not isinstance(s2.duration, FreeVar):
        raise ValueError("auto_guess: s2_phase duration must be a FreeVar")
    if not 0.0 < s2_prop_fraction <= 1.0:
        raise ValueError("auto_guess: s2_prop_fraction must be in (0, 1]")

    keys = [k for k, _ in prob.vars]
    fvs = dict(prob.vars)
    x = prob.x0()

    def put(key, val):
        f = fvs[key]
        if not f.lo <= val <= f.hi:
            raise ValueError(f"auto_guess: {key} = {val:.3f} outside bounds [{f.lo}, {f.hi}]")
        x[keys.index(key)] = (val - f.lo) / (f.hi - f.lo)

    def bracket_root(fun, lo, hi, what):
        f_lo, f_hi = fun(lo), fun(hi)
        if f_lo * f_hi > 0:
            raise ValueError(f"auto_guess: cannot bracket {what} in [{lo}, {hi}] (residuals {f_lo:.3f}, {f_hi:.3f})")
        return brentq(fun, lo, hi, xtol=1e-6)

    mis = prob.mis
    tg = mis.target
    rp, ra, vp = tg.rp_ra_vp()

    # 1. azimuth
    az = rotating_azimuth(mis.site_lat, tg.inclination, vp, mis.launch_azimuth.guess)
    put("azimuth", az)

    # 3. S2 duration (stage index = separations before/at the S2 phase)
    n_sep = sum(
        ev == "separate_stage"
        for ph in prob.phases[: prob.phases.index(s2) + 1]
        for ev in list(ph.events_start) + [e for _, e in ph.events_timed]
    )
    st2 = prob.stages_for(prob.params(x))[n_sep]
    T2 = s2_prop_fraction * (st2.m_prop - st2.prop_reserve) / st2.mdot
    put(f"{s2.name}.duration", T2)

    # 2. kick for target burnout gamma (S2 part of the run is irrelevant here)
    kf = fvs[f"{kph.name}.kick"]

    def g_kick(k):
        put(f"{kph.name}.kick", k)
        return prob.simulate(x)["points"][f"{s1_burnout_phase}.end"]["gamma_rel"] - gamma_burnout

    kick = bracket_root(g_kick, kf.lo, kf.hi, "kick angle")
    put(f"{kph.name}.kick", kick)

    # 4./5. S2 pitch (linear tangent) and constant yaw
    n_tot = len(s2.pitch_nodes) + (1 if s2.continuous_start else 0)
    tau_p = np.linspace(0.0, 1.0, n_tot)[(1 if s2.continuous_start else 0) :]
    ny_tot = len(s2.yaw_nodes) + (1 if s2.continuous_start else 0)
    res0 = prob.simulate(x)
    theta0 = res0["att_in"][s2.name][0] if s2.continuous_start else res0["points"][f"{s2.name}.start"]["gamma_rel"]

    def set_pitch(thf):
        for i, v in enumerate(linear_tangent(theta0, thf, tau_p)):
            put(f"{s2.name}.pitch[{i}]", float(v))

    def set_yaw(y):
        for i in range(len(s2.yaw_nodes)):
            put(f"{s2.name}.yaw[{i}]", y)

    p_lo = max(f.lo for f in s2.pitch_nodes) + 1e-6
    p_hi = min(theta0, min(f.hi for f in s2.pitch_nodes)) - 1e-6
    y_lo = max(f.lo for f in s2.yaw_nodes) + 1e-6
    y_hi = min(f.hi for f in s2.yaw_nodes) - 1e-6
    yaw = res0["att_in"][s2.name][1] if s2.continuous_start else az
    yaw = min(max(yaw, y_lo), y_hi)
    set_yaw(yaw)
    for _ in range(3):

        def g_pitch(thf):
            set_pitch(thf)
            return prob.target_orbit(prob.simulate(x))["gamma"]

        thf = bracket_root(g_pitch, p_lo, p_hi, "S2 final pitch")
        set_pitch(thf)

        def g_yaw(y):
            set_yaw(y)
            return prob.target_orbit(prob.simulate(x))["inc"] - tg.inclination

        yaw = bracket_root(g_yaw, y_lo, y_hi, "S2 yaw")
        set_yaw(yaw)

    if verbose:
        o = prob.target_orbit(prob.simulate(x))
        print(
            f"auto_guess: azimuth {az:.3f} deg, kick {kick:.3f} deg "
            f"(gamma_bo {gamma_burnout} deg), S2 {T2:.1f} s, "
            f"theta {theta0:.2f} -> {thf:.2f} deg, yaw {yaw:.3f} deg"
        )
        print(
            f"            guess orbit: hp {o['hp'] / 1e3:.1f} km, ha {o['ha'] / 1e3:.1f} km, "
            f"i {o['inc']:.3f} deg, gamma {o['gamma']:.4f} deg"
        )
    return x


# --------------------------------------------------------------------------- example case
def example():
    """Generic two-stage small launcher (illustrative numbers, not a real vehicle),
    Andoya to 500 km SSO, reusable-style S1 landing reserve."""
    s1 = Stage("S1", m_dry=5500, m_prop=60000, prop_reserve=3500, mdot=400, isp_sl=290, isp_vac=320, cd_a=0.3 * 3.14)
    s2 = Stage("S2", m_dry=1300, m_prop=12000, prop_reserve=100, mdot=40, isp_sl=300, isp_vac=345, cd_a=0.3 * 3.14)
    veh = Vehicle(stages=(s1, s2), fairing_mass=300)

    lat, inc = 69.29, 97.4
    Q_MECO_MAX = 10.0  # Pa
    az0 = inertial_azimuth(lat, inc, northbound=True)  # ~ -21 deg (NNW)

    phases = [
        # vertical until 150 m above the ellipsoid (tower clearance), not a fixed time
        Phase("vertical_rise", "vertical", True, Until("alt", 150.0, "rising", (1.0, 30.0)), n_steps=8),
        Phase(
            "pitch_over", "kick", True, 10.0, n_steps=10, kick_angle=FreeVar(0.5, 12.0, 4.0)
        ),  # guess set by auto_guess
        Phase("aoa_decay", "hold", True, "aligned", n_steps=20, align_window=(0.5, 60.0)),
        Phase("s1_gravity_turn", "zero_aoa", True, "burnout", n_steps=120),
        Phase("separation", "hold", False, 5.0, n_steps=5, events_start=("separate_stage",)),
        Phase(
            "s2_burn",
            "control_points",
            True,
            FreeVar(100.0, 320.0, 280.0),
            n_steps=150,
            events_timed=((FreeVar(5.0, 100.0, 20.0), "jettison_fairing"),),
            continuous_start=True,
            # node guesses are overwritten by auto_guess (linear tangent / constant yaw)
            pitch_nodes=tuple(FreeVar(-45.0, 70.0, 0.0) for _ in range(5)),
            yaw_nodes=tuple(FreeVar(az0 - 30, az0 + 30, az0) for _ in range(2)),
        ),
    ]
    mis = Mission(
        site_lat=lat,
        site_lon=16.02,
        site_alt=10.0,
        target=OrbitTarget(
            "s2_burn.end", perigee_alt=500e3, apogee_alt=500e3, inclination=inc, mode="perigee_injection"
        ),
        payload=FreeVar(0.0, 3000.0, 500.0),
        objective=Objective("payload", scale=3000.0),
        launch_azimuth=FreeVar(az0 - 20, az0 + 20, az0),
        q_max=45e3,
        point_constraints=(
            # dynamic pressure at S1 burnout (e.g. separation/recovery requirement)
            PointConstraint("s1_gravity_turn.end", "q", lower=None, upper=Q_MECO_MAX, scale=10.0),
        ),
        phase_constraints=(
            # free-molecular heat flux on the payload from fairing jettison onwards
            PhaseConstraint("s2_burn", "heat_flux", lower=None, upper=1135.0, scale=100.0, start_at="jettison_fairing"),
        ),
    )
    atm = Atmosphere(rho0=1.225, h_rho=7200.0, p0=101325.0, h_p=7000.0)
    return AscentProblem(veh, phases, mis, atm)


def report(prob: AscentProblem, x, png="ascent_opt.png", csv="ascent_opt_traj.csv"):
    res = prob.simulate(x, record=True)
    o = prob.target_orbit(res)
    tg = prob.mis.target
    print("\nOptimised parameters:")
    for k, v in res["params"].items():
        print(f"  {k:28s} {v:12.3f}")
    t_tg = res["points"][tg.where]["t"]
    print(
        f"\nAt {tg.where} (t = {t_tg:.1f} s): hp {o['hp'] / 1e3:.2f} km, ha {o['ha'] / 1e3:.2f} km,"
        f" i {o['inc']:.3f} deg, gamma {o['gamma']:.4f} deg"
        f"   [target {tg.perigee_alt / 1e3:.0f} x {tg.apogee_alt / 1e3:.0f} km, {tg.inclination} deg]"
    )
    if abs(res["t"] - t_tg) > 1e-9:
        oe = res["orbit"]
        print(
            f"At trajectory end (t = {res['t']:.1f} s): hp {oe['hp'] / 1e3:.2f} km, "
            f"ha {oe['ha'] / 1e3:.2f} km, i {oe['inc']:.3f} deg"
        )
    for st in res["stages"]:
        print(
            f"{st.name}: propellant {st.m_prop:9.1f} kg, dry {st.m_dry:8.1f} kg, "
            f"burn time {(st.m_prop - st.prop_reserve) / st.mdot:6.1f} s (usable)"
        )
    print(
        f"Objective: {prob.mis.objective.label()} = {prob.objective_value(x):.3f}   (payload {res['payload']:.3f} kg)"
    )
    print(
        f"max-Q {res['q_max'] / 1e3:.2f} kPa, prop margins above reserve: "
        + ", ".join(f"{st.name} {pm:.1f} kg" for st, pm in zip(prob.veh.stages, res["prop_margin"]))
    )

    log = res["log"]
    keys = [k for k in log[0] if k != "phase"]
    with open(csv, "w") as fh:
        fh.write(",".join(keys + ["phase"]) + "\n")
        for row in log:
            fh.write(",".join(f"{row[k]:.6g}" for k in keys) + f",{row['phase']}\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([r["t"] for r in log])
    col = lambda k: np.array([r[k] for r in log])
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    ax[0, 0].plot(t, col("alt") / 1e3)
    ax[0, 0].set_ylabel("geodetic altitude [km]")
    ax[0, 1].plot(t, col("v_inertial"), label="inertial")
    ax[0, 1].plot(t, col("v_rel"), label="Earth-relative")
    ax[0, 1].set_ylabel("speed [m/s]")
    ax[0, 1].legend()
    ax[0, 2].plot(t, col("pitch"), label="pitch")
    ax[0, 2].set_ylabel("pitch [deg]")
    a2 = ax[0, 2].twinx()
    a2.plot(t, col("yaw"), color="C1", label="yaw")
    a2.set_ylabel("yaw / azimuth [deg]")
    ax[1, 0].plot(t, col("q") / 1e3)
    ax[1, 0].set_ylabel("dynamic pressure [kPa]")
    a3 = ax[1, 0].twinx()
    a3.plot(t, col("aoa"), color="C3", lw=1)
    a3.set_ylabel("total AoA [deg]", color="C3")
    if prob.mis.q_max is not None:
        ax[1, 0].axhline(prob.mis.q_max / 1e3, ls="--", color="grey")
    ax[1, 1].plot(t, col("mass") / 1e3)
    ax[1, 1].set_ylabel("mass [t]")
    ax[1, 2].plot(col("lon"), col("lat"))
    ax[1, 2].set_xlabel("lon [deg]")
    ax[1, 2].set_ylabel("lat [deg]")
    # phase boundaries
    names = [r["phase"] for r in log]
    for i in range(1, len(names)):
        if names[i] != names[i - 1]:
            for a in ax.flat[:5]:
                a.axvline(t[i], color="k", lw=0.5, alpha=0.3)
    for a in ax.flat[:5]:
        a.set_xlabel("t [s]")
        a.grid(alpha=0.3)
    ax[1, 2].grid(alpha=0.3)
    fig.suptitle(
        f"{prob.mis.objective.label()} = {prob.objective_value(x):.1f}, "
        f"payload {res['payload']:.1f} kg -> "
        f"{o['hp'] / 1e3:.0f} x {o['ha'] / 1e3:.0f} km, i = {o['inc']:.2f} deg"
    )
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plot_elements(log, png.replace(".png", "_elements.png"))
    return res


def plot_elements(log, png):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([r["t"] for r in log])
    col = lambda k: np.array([r[k] for r in log])
    names = [r["phase"] for r in log]
    fig, ax = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    ax[0, 0].plot(t, col("oe_ha") / 1e3, label="apogee alt")
    ax[0, 0].plot(t, col("oe_hp") / 1e3, label="perigee alt")
    ax[0, 0].set_ylim(-6500, 1000)
    ax[0, 0].set_ylabel("altitude above RE [km]")
    ax[0, 0].legend()
    ax[0, 1].plot(t, col("oe_a") / 1e3)
    ax[0, 1].set_ylabel("semi-major axis [km]")
    ax[1, 0].plot(t, col("oe_e"))
    ax[1, 0].set_ylabel("eccentricity [-]")
    ax[1, 1].plot(t, col("oe_inc"))
    ax[1, 1].set_ylabel("inclination [deg]")
    raan = np.degrees(np.unwrap(np.radians(col("oe_raan"))))
    raan -= 360.0 * math.floor(raan[-1] / 360.0)  # final value in [0, 360)
    ax[2, 0].plot(t, raan)
    ax[2, 0].set_ylabel("RAAN [deg] (unwrapped)")
    ax[2, 1].plot(t, col("oe_argp"), label="arg. of perigee")
    ax[2, 1].plot(t, col("oe_nu"), label="true anomaly")
    ax[2, 1].set_ylabel("[deg]")
    ax[2, 1].legend()
    for i in range(1, len(names)):
        if names[i] != names[i - 1]:
            for a in ax.flat:
                a.axvline(t[i], color="k", lw=0.5, alpha=0.3)
    for a in ax.flat:
        a.grid(alpha=0.3)
    for a in ax[2]:
        a.set_xlabel("t [s]")
    fig.suptitle("Osculating orbital elements (ECI, two-body; RAAN w.r.t. ECI x = launch meridian at t=0)")
    fig.tight_layout()
    fig.savefig(png, dpi=120)


if __name__ == "__main__":
    import time

    prob = example()
    print(f"{len(prob.vars)} design variables")
    t0 = time.time()
    x0 = auto_guess(
        prob,
        kick_phase="pitch_over",
        s1_burnout_phase="s1_gravity_turn",
        s2_phase="s2_burn",
        gamma_burnout=35.0,
        s2_prop_fraction=0.98,
    )
    print(f"auto_guess took {time.time() - t0:.1f} s")
    sol = prob.solve(x0=x0)
    print(f"\n{sol.message} ({sol.nit} iterations, {time.time() - t0:.0f} s)")
    report(prob, sol.x)
