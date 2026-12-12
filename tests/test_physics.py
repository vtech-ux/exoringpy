"""Validation tests: each checks the code against an exact or independent answer."""

import math

import numpy as np
import pytest
from scipy import integrate

import exoringpy as er
from exoringpy.geometry import Occulter, Region, occulted_flux, occulted_flux_grid
from exoringpy.limb_darkening import LimbDarkening


def lens_area(r, d):
    """Exact overlap area of a circle (radius r, distance d) with the unit circle."""
    if d >= 1 + r:
        return 0.0
    if d <= 1 - r:
        return math.pi * r * r
    k0 = math.acos((r * r + d * d - 1) / (2 * r * d))
    k1 = math.acos((1 - r * r + d * d) / (2 * d))
    return r * r * k0 + k1 - 0.5 * math.sqrt(4 * d * d - (1 + d * d - r * r) ** 2)


# ----------------------------------------------------------------------------- limb darkening


@pytest.mark.parametrize(
    "law,coeffs",
    [("uniform", ()), ("linear", (0.6,)), ("quadratic", (0.4, 0.25)), ("square-root", (0.1, 0.6)),
     ("power2", (0.6, 0.6)), ("nonlinear", (0.5, -0.2, 0.6, -0.25))],
)
def test_cumulative_matches_numerical_integral(law, coeffs):
    ld = LimbDarkening(law, coeffs)
    for r in (0.3, 0.8, 0.999, 1.0):
        ref, _ = integrate.quad(lambda s: ld.intensity(s) * s, 0, r, limit=200)
        assert ld.cumulative(r) == pytest.approx(ref, rel=1e-9, abs=1e-12)


def test_limb_darkening_rejects_bad_input():
    with pytest.raises(ValueError):
        LimbDarkening("quadratic", (0.4,))
    with pytest.raises(ValueError):
        LimbDarkening("made-up", ())


# ----------------------------------------------------------------------------- shapes and areas


def test_union_area_matches_monte_carlo():
    region = Region([(1.0, 0.6), (1.6, 0.35)], angle=0.4)
    rng = np.random.default_rng(1)
    pts = rng.uniform(-1.7, 1.7, size=(400_000, 2))
    mc = region.contains(pts[:, 0], pts[:, 1]).mean() * 3.4**2
    assert region.area == pytest.approx(mc, rel=5e-3)


def test_polygon_area_equals_exact_area():
    region = Region([(1.0, 0.9), (2.3, 0.4)], angle=1.0)
    poly = region.polygon(256)
    x, y = poly[:, 0], poly[:, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    assert area == pytest.approx(region.area, rel=1e-12)


def test_face_on_ring_area():
    planet = er.Planet(radius=0.1)
    rings = er.RingSystem(inner_radius=1.5, outer_radius=2.5, inclination=0, opacity=1.0)
    occ = Occulter.from_bodies(planet, rings)
    expected = math.pi * 0.1**2 * (1 + 2.5**2 - 1.5**2)
    assert occ.effective_area == pytest.approx(expected, rel=1e-12)


def test_ring_area_scales_with_cos_inclination():
    # Inner radius 2.2 keeps the projected hole (minor axis 2.2*cos60 = 1.1 Rp) wider than the
    # planet, so no ring is hidden behind it and the area must scale exactly as cos(inclination).
    planet = er.Planet(radius=0.1)
    face_on = Occulter.from_bodies(planet, er.RingSystem(2.2, 3.0, inclination=0, opacity=1)).ring_area
    tilted = Occulter.from_bodies(planet, er.RingSystem(2.2, 3.0, inclination=60, opacity=1)).ring_area
    assert tilted == pytest.approx(face_on * 0.5, rel=1e-12)


def test_planet_hides_part_of_a_steeply_tilted_ring():
    planet = er.Planet(radius=0.1)
    face_on = Occulter.from_bodies(planet, er.RingSystem(1.5, 2.5, inclination=0, opacity=1)).ring_area
    tilted = Occulter.from_bodies(planet, er.RingSystem(1.5, 2.5, inclination=60, opacity=1)).ring_area
    assert tilted < face_on * 0.5


# ----------------------------------------------------------------------------- blocked flux


def test_uniform_star_spherical_planet_is_exact():
    occ = Occulter.from_bodies(er.Planet(radius=0.12))
    ld = LimbDarkening("uniform", ())
    d = np.linspace(0, 1.15, 70)
    got = occulted_flux(occ, ld, d, np.zeros_like(d))
    expected = np.array([lens_area(0.12, di) / math.pi for di in d])
    assert np.max(np.abs(got - expected)) < 1e-9


@pytest.mark.parametrize("d", [0.0, 0.45, 0.8, 1.0, 1.06])
def test_limb_darkened_spherical_planet_matches_2d_integral(d):
    rp = 0.1
    ld = LimbDarkening("quadratic", (0.4, 0.25))
    occ = Occulter.from_bodies(er.Planet(radius=rp))

    def integrand(rho, phi):
        return ld.intensity(math.hypot(d + rho * math.cos(phi), rho * math.sin(phi))) * rho

    # Split the angular range where the planet edge crosses the limb so quad converges cleanly.
    ref, _ = integrate.dblquad(integrand, 0, 2 * math.pi, 0, rp, epsabs=1e-13, epsrel=1e-10)
    got = occulted_flux(occ, ld, [d], [0.0])[0]
    assert got == pytest.approx(ref / ld.total_flux, abs=1e-8)


def test_boundary_method_agrees_with_pixel_grid_for_rings():
    ld = LimbDarkening("quadratic", (0.4, 0.25))
    occ = Occulter.from_bodies(er.Planet(0.08, oblateness=0.1), er.RingSystem(1.3, 2.3, 65, 30, opacity=0.6))
    x = np.linspace(-1.25, 1.25, 7)
    y = np.full_like(x, 0.35)
    fast = occulted_flux(occ, ld, x, y)
    slow = occulted_flux_grid(occ, ld, x, y, resolution=1200)
    assert np.max(np.abs(fast - slow)) < 1e-6  # grid error ~ 1/resolution
    assert np.max(fast) > 5e-3


def test_vertex_convergence():
    ld = LimbDarkening("quadratic", (0.4, 0.25))
    occ = Occulter.from_bodies(er.Planet(0.08), er.RingSystem(1.2, 2.5, 80, 20, opacity=1))
    x = np.linspace(-1.3, 1.3, 15)
    y = np.full_like(x, 0.5)
    ref = occulted_flux(occ, ld, x, y, n_vertices=8192)
    assert np.max(np.abs(occulted_flux(occ, ld, x, y, n_vertices=512) - ref)) < 1e-9


# ----------------------------------------------------------------------------- light curves


def base_model(**ring_kw):
    rings = er.RingSystem(**{"inner_radius": 1.3, "outer_radius": 2.4, "inclination": 70, "opacity": 0.8, **ring_kw})
    return er.TransitModel(
        star=er.Star(coefficients=(0.4, 0.25)),
        planet=er.Planet(radius=0.08),
        orbit=er.Orbit(period=100, semi_major_axis=80, impact_parameter=0.4),
        rings=rings,
    )


def test_flux_is_one_out_of_transit_and_never_above_one():
    model = base_model()
    t = model.time_grid(400, padding=0.5)
    flux = model.light_curve(t)
    assert np.all(flux <= 1.0 + 1e-15)
    assert flux[0] == 1.0 and flux[-1] == 1.0
    assert model.light_curve(np.array([model.orbit.t0 + 50]))[0] == 1.0  # behind the star


def test_rings_deepen_and_widen_the_transit():
    model = base_model()
    t = model.time_grid(800)
    ringed = model.light_curve(t)
    plain = model.without_rings().light_curve(t)
    assert ringed.min() < plain.min()
    assert np.sum(ringed < 1) > np.sum(plain < 1)


def test_symmetric_when_ring_aligned_with_motion():
    model = base_model(position_angle=0)
    dt = np.linspace(0, 0.4, 50)
    early = model.light_curve(model.orbit.t0 - dt)
    late = model.light_curve(model.orbit.t0 + dt)
    assert np.max(np.abs(early - late)) < 1e-12


def test_tilted_ring_with_impact_parameter_is_asymmetric():
    model = base_model(position_angle=35)
    dt = np.linspace(0, 0.4, 50)
    asym = model.light_curve(model.orbit.t0 - dt) - model.light_curve(model.orbit.t0 + dt)
    assert np.max(np.abs(asym)) > 1e-4


def test_tilted_ring_is_symmetric_for_central_transit():
    # A centrally symmetric ellipse crossing the star's centre gives a time-symmetric light curve.
    model = base_model(position_angle=35)
    from dataclasses import replace

    model = replace(model, orbit=replace(model.orbit, impact_parameter=0.0))
    dt = np.linspace(0, 0.4, 50)
    assert np.max(np.abs(model.light_curve(model.orbit.t0 - dt) - model.light_curve(model.orbit.t0 + dt))) < 1e-9


def test_edge_on_rings_block_nothing():
    model = base_model(inclination=90)
    t = model.time_grid(300)
    assert np.allclose(model.light_curve(t), model.without_rings().light_curve(t), atol=1e-14)


def test_optical_depth_uses_slant_path():
    rings = er.RingSystem(inclination=60, optical_depth=0.5)
    assert rings.effective_opacity == pytest.approx(1 - math.exp(-1.0))


def test_forward_scattering_brightens_just_outside_transit():
    model = base_model(opacity=0.3, scattering_albedo=0.5, phase_function="diffraction", particle_radius=30)
    start, end = model.transit_window(padding=0.0)
    just_before = np.array([start - 0.02])
    assert model.light_curve(just_before)[0] > 1.0
    no_scatter = base_model(opacity=0.3)
    assert no_scatter.light_curve(just_before)[0] == 1.0


def test_supersampling_smooths_ingress():
    model = base_model()
    from dataclasses import replace

    long = replace(model, supersample=15, exposure_time=0.0204)
    t = model.time_grid(300)
    assert not np.allclose(model.light_curve(t), long.light_curve(t))
    # Averaging conserves the integrated dip to first order.
    assert np.trapezoid(1 - long.light_curve(t), t) == pytest.approx(np.trapezoid(1 - model.light_curve(t), t), rel=1e-3)


# ----------------------------------------------------------------------------- orientation


def test_obliquity_conversion():
    inc, pa = er.projected_ring_angles(obliquity=0, azimuth=0, orbit_inclination=90)
    assert inc == pytest.approx(90) and pa == pytest.approx(0)
    inc, pa = er.projected_ring_angles(obliquity=26.7, azimuth=0, orbit_inclination=90)
    assert inc == pytest.approx(90 - 26.7) and pa == pytest.approx(0, abs=1e-9)
    inc, pa = er.projected_ring_angles(obliquity=26.7, azimuth=90, orbit_inclination=90)
    assert inc == pytest.approx(90) and abs(pa) == pytest.approx(26.7)


# ----------------------------------------------------------------------------- fitting


def test_fit_recovers_injected_ring_parameters():
    truth = base_model(position_angle=25)
    t = truth.time_grid(300)
    rng = np.random.default_rng(42)
    sigma = 100e-6
    data = truth.light_curve(t) + rng.normal(0, sigma, t.size)

    start = er.set_params(truth, {"rp": 0.075, "ring_pa": 10, "ring_opacity": 0.6, "t0": 0.01})
    result = er.fit(start, t, data, sigma, free=["rp", "t0", "ring_pa", "ring_opacity"])
    vals = dict(zip(result.names, result.values))
    errs = dict(zip(result.names, result.errors))
    assert abs(vals["rp"] - 0.08) < 5 * errs["rp"] + 1e-4
    assert abs(vals["ring_pa"] - 25) < 5 * errs["ring_pa"] + 1.0
    assert result.reduced_chi2 < 1.3


def test_bic_prefers_rings_when_they_are_present():
    truth = base_model(position_angle=25)
    t = truth.time_grid(300)
    rng = np.random.default_rng(7)
    sigma = 100e-6
    data = truth.light_curve(t) + rng.normal(0, sigma, t.size)

    ringed = er.fit(truth, t, data, sigma, free=["rp", "b", "t0", "ring_pa", "ring_opacity"])
    plain = er.fit(truth.without_rings(), t, data, sigma, free=["rp", "b", "t0", "a"])
    assert plain.bic - ringed.bic > 10
    assert "rings" in er.compare(plain, ringed)


# ----------------------------------------------------------------------------- edge cases


@pytest.mark.parametrize(
    "planet,rings",
    [
        (er.Planet(0.05), er.RingSystem(1.5, 40, 50, 20, opacity=0.5)),  # rings wider than the star
        (er.Planet(0.08), er.RingSystem(0.5, 2.0, 40, 10, opacity=0.7)),  # ring reaches inside the planet
        (er.Planet(0.1, 0.45), er.RingSystem(1.1, 1.6, 30, -60, opacity=0.9)),  # very oblate
        (er.Planet(0.5), er.RingSystem(1.1, 1.5, 70, 30, opacity=0.5)),  # huge planet
    ],
)
def test_extreme_configurations_match_pixel_grid(planet, rings):
    ld = LimbDarkening("nonlinear", (0.5, -0.2, 0.6, -0.25))
    occ = Occulter.from_bodies(planet, rings)
    x = np.linspace(-(1 + occ.extent), 1 + occ.extent, 9)
    y = np.full_like(x, -0.6)
    fast = occulted_flux(occ, ld, x, y)
    slow = occulted_flux_grid(occ, ld, x, y, resolution=1000)
    assert np.all((fast >= 0) & (fast <= 1))
    assert np.max(np.abs(fast - slow)) < 2e-4 * max(fast.max(), 1e-3)


def test_mirror_symmetry():
    from dataclasses import replace

    m = base_model(position_angle=30)
    mirrored = replace(m, orbit=replace(m.orbit, impact_parameter=-0.4), rings=replace(m.rings, position_angle=-30))
    t = m.time_grid(100)
    assert np.max(np.abs(m.light_curve(t) - mirrored.light_curve(t))) < 1e-12


def test_scalar_and_shaped_inputs():
    m = base_model()
    assert np.ndim(m.light_curve(0.0)) == 0
    assert m.light_curve(np.zeros((3, 4))).shape == (3, 4)
