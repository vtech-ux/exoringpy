import math

import numpy as np
import pytest

import exoringpy as er
from exoringpy import bayes


def test_kipping_round_trip_and_physical_region():
    for u1, u2 in [(0.4, 0.25), (0.1, 0.6), (0.8, -0.1)]:
        q1, q2 = bayes.quadratic_to_kipping(u1, u2)
        assert bayes.kipping_to_quadratic(q1, q2) == pytest.approx((u1, u2))
    rng = np.random.default_rng(0)
    for q1, q2 in rng.uniform(0, 1, (200, 2)):
        ld = er.LimbDarkening("quadratic", bayes.kipping_to_quadratic(q1, q2))
        assert ld.is_physical()


def test_priors():
    assert bayes.Uniform(0, 2).logpdf(1) == pytest.approx(-math.log(2))
    assert bayes.Uniform(0, 2).logpdf(3) == -math.inf
    assert bayes.Normal(0, 1).logpdf(0) == pytest.approx(-0.5 * math.log(2 * math.pi))
    assert bayes.LogUniform(1, math.e).logpdf(2) == pytest.approx(-math.log(2))


def test_mcmc_recovers_planet_radius():
    truth = er.TransitModel(planet=er.Planet(0.1), orbit=er.Orbit(10, 15, 0.3), n_vertices=128)
    t = truth.time_grid(120)
    sigma = 300e-6
    data = truth.light_curve(t) + np.random.default_rng(1).normal(0, sigma, t.size)
    post = bayes.Posterior(truth, t, data, sigma, {"rp": bayes.Uniform(0.05, 0.15), "t0": bayes.Uniform(-0.05, 0.05)})
    res = post.sample(n_walkers=8, n_steps=400, scatter=1e-3)
    lo, med, hi = res.percentiles()["rp"]
    assert lo - 3 * (hi - lo) < 0.1 < hi + 3 * (hi - lo)
    assert 0.1 < res.acceptance < 0.9
    assert np.isfinite(res.bic)


def test_prior_ppf_inverts_to_bounds():
    assert bayes.Uniform(2, 4).ppf(0.5) == 3
    assert bayes.LogUniform(1, 100).ppf(0.5) == pytest.approx(10)
    assert bayes.Normal(0, 1, -1, 1).ppf(0.5) == pytest.approx(0, abs=1e-12)
    assert -1 <= bayes.Normal(0, 1, -1, 1).ppf(0.999) <= 1


def test_r_in_frac_always_valid():
    model = er.TransitModel(planet=er.Planet(0.05), rings=er.RingSystem(1.5, 2.5), n_vertices=64)
    post = bayes.Posterior(model, [0.0], [1.0], 1e-3, {"r_out": bayes.Uniform(1.05, 4), "r_in_frac": bayes.Uniform(0, 0.99)})
    for u in np.random.default_rng(0).uniform(0, 1, (50, 2)):
        m = post.build(post.prior_transform(u))
        assert 1.0 <= m.rings.inner_radius < m.rings.outer_radius


def test_nested_sampling_evidence_prefers_true_model():
    pytest.importorskip("dynesty")
    truth = er.TransitModel(planet=er.Planet(0.1), orbit=er.Orbit(10, 15, 0.3), n_vertices=64)
    t = truth.time_grid(80)
    sigma = 300e-6
    data = truth.light_curve(t) + np.random.default_rng(2).normal(0, sigma, t.size)
    right = bayes.Posterior(truth, t, data, sigma, {"rp": bayes.Uniform(0.05, 0.15)}).nested(n_live=50)
    flat = er.set_params(truth, {"rp": 1e-4})  # "no transit" model, effectively
    wrong = bayes.Posterior(flat, t, data, sigma, {"t0": bayes.Uniform(-0.01, 0.01)}).nested(n_live=50)
    assert right.log_z - wrong.log_z > 10
    assert "model A" in bayes.bayes_factor_verdict(right.log_z, wrong.log_z)
