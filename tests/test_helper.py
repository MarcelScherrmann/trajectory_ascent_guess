import math

import numpy as np
import pytest

from auto_guess import helper as h


def test_constants():
    assert h.RE == 6378137.0
    assert h.B_WGS == pytest.approx(6356752.314245, abs=1e-5)
    assert h.E2 == pytest.approx(6.69437999014e-3, rel=1e-10)
    assert h.D2R == math.pi / 180.0


@pytest.mark.parametrize(
    "lat, lon, alt", [(0.0, 0.0, 0.0), (69.29, 16.02, 10.0), (-45.0, 170.0, 500e3), (89.0, -60.0, 1e3)]
)
def test_geodetic_roundtrip(lat, lon, alt):
    r = h.geodetic_to_ecef(lat, lon, alt)
    lat_r, alt_r = h.geodetic_lat_alt(*r)
    # Bowring closed form: mm-level at LEO altitudes
    assert lat_r / h.D2R == pytest.approx(lat, abs=1e-7)
    assert alt_r == pytest.approx(alt, abs=1e-2)
    assert math.atan2(r[1], r[0]) / h.D2R == pytest.approx(lon, abs=1e-10)


def test_geodetic_to_ecef_equator_and_pole():
    np.testing.assert_allclose(h.geodetic_to_ecef(0.0, 0.0, 0.0), [h.RE, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(h.geodetic_to_ecef(90.0, 0.0, 0.0), [0.0, 0.0, h.B_WGS], atol=1e-6)


def test_local_frame_orthonormal_and_normal_to_ellipsoid():
    r = h.geodetic_to_ecef(69.29, 16.02, 10.0)
    up, east, north = h.local_frame(r)
    m = np.array([up, east, north])
    np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.cross(east, north), up, atol=1e-12)  # right-handed
    # up is the geodetic normal: elevation of up = geodetic latitude
    assert math.asin(up[2]) / h.D2R == pytest.approx(69.29, abs=1e-8)


def test_local_frame_polar_axis_raises():
    with pytest.raises(ValueError, match="polar axis"):
        h.local_frame(np.array([0.0, 0.0, h.B_WGS]))


def test_direction():
    r = h.geodetic_to_ecef(30.0, 10.0, 0.0)
    up, east, north = h.local_frame(r)
    np.testing.assert_allclose(h.direction(r, 90.0, 0.0), up, atol=1e-12)
    np.testing.assert_allclose(h.direction(r, 0.0, 0.0), north, atol=1e-12)
    np.testing.assert_allclose(h.direction(r, 0.0, 90.0), east, atol=1e-12)
    assert np.linalg.norm(h.direction(r, 37.0, -123.0)) == pytest.approx(1.0)


def test_inertial_azimuth():
    assert h.inertial_azimuth(0.0, 0.0) == pytest.approx(90.0)
    assert h.inertial_azimuth(0.0, 90.0) == pytest.approx(0.0, abs=1e-12)
    az = h.inertial_azimuth(69.29, 97.4)
    assert az == pytest.approx(-21.3584618, abs=1e-6)
    assert h.inertial_azimuth(69.29, 97.4, northbound=False) == pytest.approx(180.0 - az)
    with pytest.raises(ValueError, match="not reachable"):
        h.inertial_azimuth(60.0, 20.0)


def circular_state(alt, inc_deg):
    rn = h.RE + alt
    v = math.sqrt(h.MU / rn)
    i = inc_deg * h.D2R
    return np.array([rn, 0.0, 0.0]), np.array([0.0, v * math.cos(i), v * math.sin(i)])


def test_orbit_state_circular():
    r, v = circular_state(500e3, 97.4)
    o = h.orbit_state(r, v)
    assert o["r"] == pytest.approx(h.RE + 500e3)
    assert o["gamma"] == pytest.approx(0.0, abs=1e-12)
    assert o["inc"] == pytest.approx(97.4)
    assert o["a"] == pytest.approx(h.RE + 500e3)
    # e = sqrt(1 - h^2/(mu a)) is ill-conditioned at e = 0 (sub-metre apsides noise)
    assert o["hp"] == pytest.approx(500e3, abs=1.0)
    assert o["ha"] == pytest.approx(500e3, abs=1.0)


def test_kepler_elements_elliptical():
    rp, ra = h.RE + 300e3, h.RE + 700e3
    vp = math.sqrt(h.MU * (2 / rp - 2 / (rp + ra)))
    r, v = np.array([rp, 0.0, 0.0]), np.array([0.0, vp * math.cos(0.5), vp * math.sin(0.5)])
    oe = h.kepler_elements(r, v)
    assert oe["a"] == pytest.approx(0.5 * (rp + ra))
    assert oe["e"] == pytest.approx((ra - rp) / (ra + rp))
    assert oe["inc"] == pytest.approx(0.5 / h.D2R)
    assert oe["raan"] == pytest.approx(0.0, abs=1e-9)
    assert oe["argp"] == pytest.approx(0.0, abs=1e-6)
    assert oe["nu"] == pytest.approx(0.0, abs=1e-6)
    assert oe["hp"] == pytest.approx(300e3, abs=1e-3)
    assert oe["ha"] == pytest.approx(700e3, abs=1e-3)


def test_kepler_elements_circular_undefined_angles():
    oe = h.kepler_elements(*circular_state(500e3, 97.4))
    assert oe["e"] == pytest.approx(0.0, abs=1e-12)
    assert math.isnan(oe["argp"]) and math.isnan(oe["nu"])


def test_linear_tangent():
    tau = np.linspace(0, 1, 5)
    th = h.linear_tangent(45.0, -20.0, tau)
    assert th[0] == pytest.approx(45.0)
    assert th[-1] == pytest.approx(-20.0)
    assert np.all(np.diff(th) < 0)
    np.testing.assert_allclose(np.tan(th * h.D2R), 1.0 * (1 - tau) + math.tan(-20 * h.D2R) * tau)


def test_rotating_azimuth():
    _, v = circular_state(500e3, 0.0)
    vo = np.linalg.norm(v)
    # equatorial eastward: unchanged direction
    assert h.rotating_azimuth(0.0, 0.0, vo, 90.0) == pytest.approx(90.0)
    # retrograde SSO from Andoya: rotation pushes the azimuth further west
    az = h.rotating_azimuth(69.29, 97.4, vo, -20.0)
    assert az < h.inertial_azimuth(69.29, 97.4)
    assert az == pytest.approx(-22.5022164, abs=1e-6)
    # branch selection
    assert abs(h.rotating_azimuth(69.29, 97.4, vo, 200.0)) > 90.0


def test_quantities():
    assert h.QUANTITIES == ("t", "alt", "q", "heat_flux", "v_rel", "mach", "v_inertial", "gamma_rel", "aoa", "mass")
