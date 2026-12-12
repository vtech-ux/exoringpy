"""Cross-validation against independent, published codes (skipped if they are not installed)."""

import math

import numpy as np
import pytest

import exoringpy as er
from exoringpy.geometry import Occulter, occulted_flux
from exoringpy.limb_darkening import LimbDarkening


def test_matches_batman_for_spherical_planet():
    batman = pytest.importorskip("batman")
    model = er.TransitModel(
        star=er.Star(coefficients=(0.4, 0.25)),
        planet=er.Planet(radius=0.1),
        orbit=er.Orbit(period=10, semi_major_axis=15, impact_parameter=0.3),
    )
    t = model.time_grid(500)
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a = 0.0, 10.0, 0.1, 15.0
    p.inc = math.degrees(math.acos(0.3 / 15.0))
    p.ecc, p.w, p.limb_dark, p.u = 0.0, 90.0, "quadratic", [0.4, 0.25]
    ref = batman.TransitModel(p, t).light_curve(p)
    assert np.max(np.abs(model.light_curve(t) - ref)) < 1e-7  # 0.1 ppm


@pytest.fixture
def pyppluss():
    np.NaN, np.Inf = np.nan, np.inf  # pyPplusS predates NumPy 2
    return pytest.importorskip("pyppluss.segment_models")


@pytest.mark.parametrize("seed", range(6))
def test_matches_pyppluss_for_ringed_planets(pyppluss, seed):
    rng = np.random.default_rng(seed)
    rp = rng.uniform(0.03, 0.15)
    rin = rng.uniform(1.05, 2.0)
    rout = rin + rng.uniform(0.2, 2.0)
    inc, rot = rng.uniform(0, 85), rng.uniform(-90, 90)
    op, b = rng.uniform(0.2, 1.0), rng.uniform(0, 0.9)
    x = np.linspace(-1.4 - rout * rp, 1.4 + rout * rp, 120)
    y = np.full_like(x, b)
    arr = lambda v: np.full(x.size, v)
    args = (arr(rp), arr(rin * rp), arr(rout * rp), x, y, math.radians(inc), math.radians(rot), op)
    occ = Occulter.from_bodies(er.Planet(rp), er.RingSystem(rin, rout, inc, rot, opacity=op))

    uniform = 1 - occulted_flux(occ, LimbDarkening("uniform", ()), x, y)
    assert np.max(np.abs(uniform - pyppluss.uniform_rings(*args))) < 1e-8

    quad = 1 - occulted_flux(occ, LimbDarkening("quadratic", (0.4, 0.25)), x, y)
    ref = pyppluss.LC_ringed(*args, 0.0, 0.4, "quadratic", 0.25, n_center=20, n_gress=20)
    assert np.max(np.abs(quad - ref)) < 5e-7  # 0.5 ppm; limited by pyPplusS's quadrature
