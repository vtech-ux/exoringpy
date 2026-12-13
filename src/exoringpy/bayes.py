"""Bayesian inference: priors, a log-posterior for transit models, and an emcee wrapper.

Example::

    from exoringpy import bayes

    priors = {
        "rp": bayes.Uniform(0.01, 0.2),
        "b": bayes.Uniform(0.0, 1.0),
        "t0": bayes.Uniform(-0.05, 0.05),
        "q1": bayes.Uniform(0, 1), "q2": bayes.Uniform(0, 1),   # limb darkening (Kipping 2013)
    }
    post = bayes.Posterior(model, time, flux, flux_err, priors)
    result = post.sample(n_walkers=32, n_steps=3000)
    print(result.summary())

Parameter names follow :mod:`exoringpy.fitting` (dotted paths or aliases).  Extra names:

* ``q1``, ``q2``: the Kipping (2013) re-parametrisation of quadratic limb darkening.  Uniform
  priors on [0, 1] sample exactly the physically allowed (u1, u2) region.
* ``r_in_frac``: the ring's inner edge as a fraction of the way from the planet's surface to the
  outer edge, ``r_in = 1 + r_in_frac * (r_out - 1)``.  Unlike sampling r_in directly, every value
  in [0, 1) is a valid geometry.

:meth:`Posterior.sample` runs MCMC (emcee); :meth:`Posterior.nested` runs nested sampling
(dynesty), which also returns the Bayesian evidence for model comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from .fitting import get_param, resolve, set_params
from .lightcurve import TransitModel


# --------------------------------------------------------------------------------------- priors


@dataclass(frozen=True)
class Uniform:
    """Flat prior on [low, high]."""

    low: float
    high: float

    def logpdf(self, x: float) -> float:
        return -math.log(self.high - self.low) if self.low <= x <= self.high else -math.inf

    def sample(self, rng, n):
        return rng.uniform(self.low, self.high, n)

    def ppf(self, u: float) -> float:
        """Inverse CDF: maps u in [0, 1] onto the prior (used by nested sampling)."""
        return self.low + u * (self.high - self.low)


@dataclass(frozen=True)
class Normal:
    """Gaussian prior, optionally truncated to [low, high]."""

    mean: float
    sd: float
    low: float = -math.inf
    high: float = math.inf

    def logpdf(self, x: float) -> float:
        if not self.low <= x <= self.high:
            return -math.inf
        return -0.5 * ((x - self.mean) / self.sd) ** 2 - math.log(self.sd * math.sqrt(2 * math.pi))

    def sample(self, rng, n):
        return np.clip(rng.normal(self.mean, self.sd, n), self.low, self.high)

    def ppf(self, u: float) -> float:
        from scipy.stats import truncnorm

        a, b = (self.low - self.mean) / self.sd, (self.high - self.mean) / self.sd
        return float(truncnorm.ppf(u, a, b, loc=self.mean, scale=self.sd))


@dataclass(frozen=True)
class LogUniform:
    """Prior flat in log(x) on [low, high] (scale-invariant)."""

    low: float
    high: float

    def logpdf(self, x: float) -> float:
        if not self.low <= x <= self.high:
            return -math.inf
        return -math.log(x) - math.log(math.log(self.high / self.low))

    def sample(self, rng, n):
        return np.exp(rng.uniform(math.log(self.low), math.log(self.high), n))

    def ppf(self, u: float) -> float:
        return math.exp(math.log(self.low) + u * math.log(self.high / self.low))


def kipping_to_quadratic(q1: float, q2: float):
    """Kipping (2013) (q1, q2) in [0,1]^2 -> quadratic coefficients (u1, u2)."""
    s = math.sqrt(q1)
    return 2.0 * s * q2, s * (1.0 - 2.0 * q2)


def quadratic_to_kipping(u1: float, u2: float):
    q1 = (u1 + u2) ** 2
    q2 = u1 / (2.0 * (u1 + u2)) if u1 + u2 != 0 else 0.5
    return q1, q2


# --------------------------------------------------------------------------------------- posterior


class Posterior:
    """log P(theta | data) for a transit model with Gaussian, independent noise.

    Instances are picklable, so they work with ``multiprocessing`` pools.
    """

    def __init__(self, model: TransitModel, time, flux, flux_err, priors: Mapping[str, object]):
        self.model = model
        self.time = np.asarray(time, dtype=float)
        self.flux = np.asarray(flux, dtype=float)
        self.flux_err = np.broadcast_to(np.asarray(flux_err, dtype=float), self.flux.shape).copy()
        self.names = tuple(priors.keys())
        self.priors = dict(priors)
        self._norm = -0.5 * np.sum(np.log(2 * np.pi * self.flux_err**2))

    @property
    def ndim(self) -> int:
        return len(self.names)

    def build(self, theta) -> TransitModel:
        values = dict(zip(self.names, (float(v) for v in theta)))
        if "q1" in values or "q2" in values:
            q1 = values.pop("q1")
            q2 = values.pop("q2")
            values["star.coefficients.0"], values["star.coefficients.1"] = kipping_to_quadratic(q1, q2)
        if "r_in_frac" in values:
            frac = values.pop("r_in_frac")
            r_out = values.get("r_out", values.get("rings.outer_radius", self.model.rings.outer_radius))
            values["rings.inner_radius"] = 1.0 + frac * (r_out - 1.0)
        return set_params(self.model, values)

    def prior_transform(self, u):
        """Map a point of the unit cube onto the priors (for nested sampling)."""
        return np.array([self.priors[n].ppf(float(ui)) for n, ui in zip(self.names, u)])

    def _finite_log_likelihood(self, theta) -> float:
        ll = self.log_likelihood(theta)
        return ll if np.isfinite(ll) else -1e300

    def nested(self, n_live: int = 400, pool=None, queue_size: int = 1, dlogz: float = 0.1,
               sample: str = "rwalk", seed: int = 0, print_progress: bool = False) -> "NestedResult":
        """Nested sampling with dynesty.  Returns posterior samples and the log-evidence ln Z."""
        import dynesty

        sampler = dynesty.NestedSampler(
            self._finite_log_likelihood, self.prior_transform, self.ndim, nlive=n_live, sample=sample,
            pool=pool, queue_size=queue_size, rstate=np.random.default_rng(seed),
        )
        sampler.run_nested(dlogz=dlogz, print_progress=print_progress)
        res = sampler.results
        weights = np.exp(res.logwt - res.logz[-1])
        equal = dynesty.utils.resample_equal(res.samples, weights / weights.sum(), rstate=np.random.default_rng(seed))
        return NestedResult(
            names=self.names, samples=equal, log_z=float(res.logz[-1]), log_z_err=float(res.logzerr[-1]),
            max_log_like=float(np.max(res.logl)), best=res.samples[int(np.argmax(res.logl))],
            n_calls=int(np.sum(res.ncall)), n_points=self.flux.size,
        )

    def log_prior(self, theta) -> float:
        total = 0.0
        for name, x in zip(self.names, theta):
            total += self.priors[name].logpdf(float(x))
            if total == -math.inf:
                return total
        return total

    def log_likelihood(self, theta) -> float:
        try:
            model = self.build(theta)
        except ValueError:
            return -math.inf
        resid = (self.flux - model.light_curve(self.time)) / self.flux_err
        return float(self._norm - 0.5 * np.dot(resid, resid))

    def __call__(self, theta):
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf, -np.inf
        ll = self.log_likelihood(theta)
        return lp + ll, ll

    def initial_value(self, name: str) -> float:
        if name == "r_in_frac":
            r = self.model.rings
            return (r.inner_radius - 1.0) / (r.outer_radius - 1.0)
        if name == "q1":
            return quadratic_to_kipping(*self.model.star.coefficients[:2])[0]
        if name == "q2":
            return quadratic_to_kipping(*self.model.star.coefficients[:2])[1]
        return float(get_param(self.model, name))

    def sample(
        self,
        n_walkers: int = 32,
        n_steps: int = 3000,
        start: Optional[Sequence[float]] = None,
        scatter: float = 1e-3,
        pool=None,
        seed: int = 0,
        progress: bool = False,
    ) -> "MCMCResult":
        """Run emcee from a tight ball around ``start`` (default: the model's current values)."""
        import emcee

        rng = np.random.default_rng(seed)
        start = np.asarray(start, dtype=float) if start is not None else None
        if start is not None and start.ndim == 2:
            p0 = list(start[:n_walkers])  # one starting point per walker (e.g. nested-sampling draws)
        else:
            x0 = start if start is not None else np.array([self.initial_value(n) for n in self.names])
            widths = np.array([_prior_width(self.priors[n]) for n in self.names])
            p0 = []
            while len(p0) < n_walkers:
                trial = x0 + scatter * widths * rng.standard_normal(self.ndim)
                if np.isfinite(self(trial)[0]):
                    p0.append(trial)
        sampler = emcee.EnsembleSampler(n_walkers, self.ndim, self, pool=pool, blobs_dtype=float)
        sampler.run_mcmc(np.array(p0), n_steps, progress=progress)
        return MCMCResult(
            names=self.names,
            chain=sampler.get_chain(),
            log_prob=sampler.get_log_prob(),
            log_like=sampler.get_blobs(),
            n_points=self.flux.size,
            acceptance=float(np.mean(sampler.acceptance_fraction)),
        )


def _prior_width(prior) -> float:
    if isinstance(prior, Normal):
        return prior.sd
    width = prior.high - prior.low
    return width if np.isfinite(width) else 1.0


# --------------------------------------------------------------------------------------- results


@dataclass
class NestedResult:
    """Output of :meth:`Posterior.nested`: equally weighted samples and the evidence."""

    names: tuple
    samples: np.ndarray
    log_z: float
    log_z_err: float
    max_log_like: float
    best: np.ndarray
    n_calls: int
    n_points: int

    @property
    def bic(self) -> float:
        return -2.0 * self.max_log_like + len(self.names) * math.log(self.n_points)

    def save(self, path):
        np.savez_compressed(path, names=np.array(self.names), samples=self.samples, log_z=self.log_z,
                            log_z_err=self.log_z_err, max_log_like=self.max_log_like, best=self.best,
                            n_calls=self.n_calls, n_points=self.n_points)

    @classmethod
    def load(cls, path) -> "NestedResult":
        d = np.load(path)
        return cls(tuple(str(n) for n in d["names"]), d["samples"], float(d["log_z"]), float(d["log_z_err"]),
                   float(d["max_log_like"]), d["best"], int(d["n_calls"]), int(d["n_points"]))


def bayes_factor_verdict(log_z_a: float, log_z_b: float) -> str:
    """Interpret ln(Z_a / Z_b) on the Kass & Raftery (1995) scale."""
    ln_k = log_z_a - log_z_b
    two_ln_k = 2 * ln_k
    for limit, words in ((10, "very strong"), (6, "strong"), (2, "positive")):
        if two_ln_k > limit:
            return f"ln K = {ln_k:+.2f}: {words} evidence for model A"
        if two_ln_k < -limit:
            return f"ln K = {ln_k:+.2f}: {words} evidence for model B"
    return f"ln K = {ln_k:+.2f}: not worth more than a bare mention"


@dataclass
class MCMCResult:
    """Chains and summaries from :meth:`Posterior.sample`."""

    names: tuple
    chain: np.ndarray  # (n_steps, n_walkers, n_dim)
    log_prob: np.ndarray  # (n_steps, n_walkers)
    log_like: np.ndarray  # (n_steps, n_walkers)
    n_points: int
    acceptance: float

    def samples(self, burn: Optional[int] = None, thin: int = 1) -> np.ndarray:
        """Flattened posterior samples after discarding ``burn`` steps (default: first half)."""
        burn = self.chain.shape[0] // 2 if burn is None else burn
        return self.chain[burn::thin].reshape(-1, self.chain.shape[-1])

    def autocorr_time(self) -> np.ndarray:
        import emcee

        return emcee.autocorr.integrated_time(self.chain, quiet=True)

    @property
    def max_log_like(self) -> float:
        return float(np.nanmax(self.log_like))

    @property
    def best(self) -> np.ndarray:
        """Parameters at the highest posterior probability found."""
        i, j = np.unravel_index(np.nanargmax(self.log_prob), self.log_prob.shape)
        return self.chain[i, j]

    @property
    def bic(self) -> float:
        return -2.0 * self.max_log_like + len(self.names) * math.log(self.n_points)

    def percentiles(self, burn: Optional[int] = None) -> Dict[str, tuple]:
        s = self.samples(burn)
        return {n: tuple(np.percentile(s[:, k], [16, 50, 84])) for k, n in enumerate(self.names)}

    def summary(self, burn: Optional[int] = None) -> str:
        lines = [f"{'parameter':<14}{'median':>12}{'-1sigma':>11}{'+1sigma':>11}"]
        for n, (lo, med, hi) in self.percentiles(burn).items():
            lines.append(f"{n:<14}{med:>12.5g}{med - lo:>11.3g}{hi - med:>11.3g}")
        lines.append(f"max log-likelihood = {self.max_log_like:.2f}, BIC = {self.bic:.2f}, "
                     f"mean acceptance = {self.acceptance:.2f}")
        return "\n".join(lines)

    def save(self, path):
        np.savez_compressed(path, names=np.array(self.names), chain=self.chain, log_prob=self.log_prob,
                            log_like=self.log_like, n_points=self.n_points, acceptance=self.acceptance)

    @classmethod
    def load(cls, path) -> "MCMCResult":
        d = np.load(path, allow_pickle=False)
        return cls(tuple(str(n) for n in d["names"]), d["chain"], d["log_prob"], d["log_like"],
                   int(d["n_points"]), float(d["acceptance"]))
