from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from scipy.optimize import brentq, least_squares, minimize

from auto_guess.atmosphere import Atmosphere
from auto_guess.free_var import FreeVar
from auto_guess.helper import (
    D2R,
    G0,
    J2,
    MU,
    OMEGA,
    RE,
    direction,
    geodetic_lat_alt,
    geodetic_to_ecef,
    kepler_elements,
    local_frame,
    orbit_state,
)
from auto_guess.mission import Mission
from auto_guess.phase import Phase
from auto_guess.stage import Stage
from auto_guess.until import Until
from auto_guess.vehicle import Vehicle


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
            for ph, sidx in zip(self.phases, self._stage_at_phase_start(), strict=True):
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
        return {k: float(v) for (k, _), v in zip(self.vars, self.to_phys(x), strict=True)}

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
        a += self._drag_accel(h, rho, vrel, vr, m, stage)
        dm = 0.0
        if burn:
            isp = stage.isp_vac + (stage.isp_sl - stage.isp_vac) * p / self.atm.p0
            a += stage.mdot * G0 * isp / m * u
            dm = -stage.mdot
        return np.concatenate((s[3:6], a, [dm])), 0.5 * rho * vr * vr

    def _drag_accel(self, h, rho, vrel, vr, m, stage: Stage):
        """Drag acceleration D/m along -v_rel, D = 0.5 rho v_rel^2 C_D(M) A_ref,
        M = v_rel / a(h) (no wind: the air co-rotates with the Earth)."""
        cd = stage.cd(vr / self.atm.speed_of_sound(h))
        return -0.5 * rho * vr * cd * stage.a_ref / m * vrel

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
            mach=vr / self.atm.speed_of_sound(h),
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
            u_of = guid if ph.guidance != "none" else (lambda tau, ss: np.zeros(3))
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
            if any(b1 <= b0 for b0, b1 in pairwise(bounds)) or any(b1 <= b0 for b0, b1 in pairwise(bounds_nom)):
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

        prop_margin = [(st.m_prop - st.prop_reserve) - st.mdot * bu for st, bu in zip(stages, burn_used, strict=True)]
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

    def _log_row(self, t, s, u, q, phase, burn):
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
            mach=np.linalg.norm(vrel) / self.atm.speed_of_sound(h),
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
        from feasibility tends to stall with 'positive directional derivative'.

        The returned `OptimizeResult` carries `history`: the scaled design vector at the
        start (stage "initial"), after the feasibility pass ("feas") and at every SLSQP
        iteration ("opt", `it` = 1..nit), each as {"stage", "it", "x"}. Recording only copies
        `xk` (no extra simulations), so it cannot change the result; see `plot_history`."""
        cons = [{"type": "eq", "fun": self.eq_constraints}, {"type": "ineq", "fun": self.ineq_constraints}]
        bounds = [(0.0, 1.0)] * len(self.vars)

        history = []

        def make_cb(tag):
            it = [0]

            def cb(xk):
                it[0] += 1
                history.append({"stage": tag, "it": it[0], "x": np.array(xk, dtype=float)})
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
        history.append({"stage": "initial", "it": 0, "x": x.copy()})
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
            history.append({"stage": "feas", "it": 0, "x": x.copy()})
        sol = minimize(
            self.objective,
            x,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options=dict(maxiter=maxiter, ftol=ftol, eps=1e-7),
            callback=make_cb("opt"),
        )
        sol.history = history
        return sol
