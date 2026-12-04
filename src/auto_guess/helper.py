"""Shared constants, quantity names and geometry / orbit helper functions."""

from __future__ import annotations

import math

import numpy as np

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


QUANTITIES = ("t", "alt", "q", "heat_flux", "v_rel", "mach", "v_inertial", "gamma_rel", "aoa", "mass")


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


def linear_tangent(theta0_deg, thetaf_deg, tau):
    """Linear-tangent steering: tan(theta) linear in normalised time tau."""
    t0, tf = math.tan(theta0_deg * D2R), math.tan(thetaf_deg * D2R)
    return np.arctan(t0 * (1.0 - np.asarray(tau)) + tf * np.asarray(tau)) / D2R


def rotating_azimuth(lat_deg, inc_deg, v_orbit, branch_near_deg):
    """Launch azimuth corrected for Earth rotation; picks the inertial branch
    (northbound/southbound) closest to `branch_near_deg`."""
    cands = [inertial_azimuth(lat_deg, inc_deg, nb) for nb in (True, False)]

    def wrap(a):
        return (a + 180.0) % 360.0 - 180.0

    az_i = min(cands, key=lambda a: abs(wrap(a - branch_near_deg)))
    v_eq = OMEGA * RE * math.cos(lat_deg * D2R)
    az = math.atan2(v_orbit * math.sin(az_i * D2R) - v_eq, v_orbit * math.cos(az_i * D2R))
    return wrap(az / D2R)
