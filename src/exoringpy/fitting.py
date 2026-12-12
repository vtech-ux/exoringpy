"""Fit transit models to observed light curves and compare ringed vs. ring-free hypotheses.

Parameters are addressed by dotted paths into a :class:`~exoringpy.lightcurve.TransitModel`, e.g.
``"planet.radius"``, ``"orbit.t0"``, ``"rings.inclination"`` or ``"star.coefficients.0"``.  Short
aliases are provided for the common ones (see :data:`ALIASES`).

Model comparison uses the Bayesian Information Criterion, BIC = chi^2 + k ln(n).  A ring model is
favoured "strongly" when it lowers the BIC by more than about 10 relative to a plain planet
(Kass & Raftery 1995).  Ring fits are often degenerate (ring tilt, size and opacity trade off
against each other and against limb darkening), so always inspect the residuals and uncertainties.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from .lightcurve import TransitModel
from .models import RingSystem

#: Short names for frequently fitted parameters.
ALIASES = {
    "rp": "planet.radius",
    "oblateness": "planet.oblateness",
    "a": "orbit.semi_major_axis",
    "b": "orbit.impact_parameter",
    "t0": "orbit.t0",
    "period": "orbit.period",
    "u1": "star.coefficients.0",
    "u2": "star.coefficients.1",
    "r_in": "rings.inner_radius",
    "r_out": "rings.outer_radius",
    "ring_inc": "rings.inclination",
    "ring_pa": "rings.position_angle",
    "ring_opacity": "rings.opacity",
    "ring_tau": "rings.optical_depth",
}

#: Physically sensible default bounds used when a free parameter is given without bounds.
DEFAULT_BOUNDS = {
    "planet.radius": (1e-4, 0.5),
    "planet.oblateness": (0.0, 0.5),
    "orbit.semi_major_axis": (1.5, 1e4),
    "orbit.impact_parameter": (0.0, 1.5),
    "star.coefficients.0": (-1.0, 2.0),
    "star.coefficients.1": (-1.0, 2.0),
    "rings.inner_radius": (1.0, 10.0),
    "rings.outer_radius": (1.01, 50.0),
    "rings.inclination": (0.0, 89.9),
    "rings.position_angle": (-90.0, 90.0),
    "rings.opacity": (0.0, 1.0),
    "rings.optical_depth": (0.0, 20.0),
}


def resolve(name: str) -> str:
    return ALIASES.get(name, name)


def get_param(model, path: str):
    """Read a dotted-path parameter from a (nested) dataclass model."""
    obj = model
    for part in resolve(path).split("."):
        obj = obj[int(part)] if isinstance(obj, tuple) else getattr(obj, part)
    return obj


def _set(obj, parts, value):
    head, rest = parts[0], parts[1:]
    if isinstance(obj, tuple):
        i = int(head)
        new = _set(obj[i], rest, value) if rest else value
        return obj[:i] + (new,) + obj[i + 1 :]
    if obj is None:
        raise ValueError(f"Cannot set {head!r}: the parent component is None (e.g. no rings)")
    current = getattr(obj, head)
    new = _set(current, rest, value) if rest else value
    return replace(obj, **{head: new})


def set_params(model, values: Mapping[str, float]):
    """Return a copy of ``model`` with the given dotted-path parameters replaced."""
    # Apply ring radii together so intermediate states never violate inner < outer.
    for path, value in values.items():
        parts = resolve(path).split(".")
        if parts[0] == "rings" and parts[1] in ("inner_radius", "outer_radius") and model.rings is not None:
            continue
        model = _set(model, parts, float(value))
    radii = {resolve(p).split(".")[1]: float(v) for p, v in values.items() if resolve(p) in ("rings.inner_radius", "rings.outer_radius")}
    if radii:
        model = replace(model, rings=replace(model.rings, **radii))
    return model


@dataclass
class FitResult:
    """Outcome of :func:`fit`."""

    model: TransitModel
    names: Tuple[str, ...]
    values: np.ndarray
    errors: np.ndarray
    chi2: float
    n_points: int
    success: bool
    message: str

    @property
    def k(self) -> int:
        return len(self.names)

    @property
    def dof(self) -> int:
        return self.n_points - self.k

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / max(self.dof, 1)

    @property
    def bic(self) -> float:
        return self.chi2 + self.k * math.log(self.n_points)

    @property
    def aic(self) -> float:
        return self.chi2 + 2 * self.k

    @property
    def params(self) -> Dict[str, Tuple[float, float]]:
        return {n: (float(v), float(e)) for n, v, e in zip(self.names, self.values, self.errors)}

    def summary(self) -> str:
        lines = [f"{'parameter':<24}{'value':>14}{'1-sigma':>14}"]
        for n, v, e in zip(self.names, self.values, self.errors):
            lines.append(f"{n:<24}{v:>14.6g}{e:>14.3g}")
        lines.append(f"chi2 = {self.chi2:.2f} for {self.dof} dof (reduced {self.reduced_chi2:.3f})")
        lines.append(f"BIC = {self.bic:.2f}   AIC = {self.aic:.2f}")
        return "\n".join(lines)


def estimate_noise(flux) -> float:
    """Robust per-point noise from point-to-point scatter (insensitive to the slow transit dip)."""
    diffs = np.diff(np.asarray(flux, dtype=float))
    return float(1.4826 * np.median(np.abs(diffs - np.median(diffs))) / math.sqrt(2.0))


def fit(
    model: TransitModel,
    time,
    flux,
    flux_err=None,
    free: Iterable[str] | Mapping[str, Tuple[float, float]] = ("rp", "b", "t0"),
    max_nfev: int = 2000,
) -> FitResult:
    """Least-squares fit of ``model`` to data.

    Parameters
    ----------
    model:
        Starting configuration.  Every parameter not listed in ``free`` stays fixed at its value.
    time, flux, flux_err:
        The data.  ``flux`` should be normalised to 1 out of transit.  If ``flux_err`` is omitted
        it is estimated once from the point-to-point scatter (:func:`estimate_noise`), so that
        different models fitted to the same data stay comparable.
    free:
        Names (or aliases) of parameters to fit, optionally as a mapping to ``(low, high)`` bounds.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if isinstance(free, Mapping):
        bounds = {resolve(k): v for k, v in free.items()}
        names = tuple(free.keys())
    else:
        names = tuple(free)
        bounds = {}
    paths = [resolve(n) for n in names]
    lo = np.array([bounds.get(p, DEFAULT_BOUNDS.get(p, (-np.inf, np.inf)))[0] for p in paths], dtype=float)
    hi = np.array([bounds.get(p, DEFAULT_BOUNDS.get(p, (-np.inf, np.inf)))[1] for p in paths], dtype=float)
    if "orbit.t0" in paths and not np.isfinite(lo[paths.index("orbit.t0")]):
        span = 0.5 * (time.max() - time.min())
        t0 = get_param(model, "orbit.t0")
        lo[paths.index("orbit.t0")], hi[paths.index("orbit.t0")] = t0 - span, t0 + span
    x0 = np.clip(np.array([get_param(model, p) for p in paths], dtype=float), lo, hi)

    if flux_err is None:
        flux_err = estimate_noise(flux)
    sigma = np.broadcast_to(np.asarray(flux_err, dtype=float), flux.shape)
    weight = 1.0 / sigma

    def build(x):
        return set_params(model, dict(zip(paths, x)))

    def residuals(x):
        try:
            m = build(x)
        except ValueError:
            return np.full(flux.size, 1e3)  # invalid geometry (e.g. inner > outer ring radius)
        return (flux - m.light_curve(time)) * weight

    scale = np.where(np.isfinite(hi - lo), (hi - lo) * 0.05, np.maximum(np.abs(x0), 1e-3))
    res = least_squares(residuals, x0, bounds=(lo, hi), x_scale=scale, diff_step=1e-6, max_nfev=max_nfev)

    resid, jac = res.fun, res.jac
    chi2 = float(np.sum(resid**2))
    try:
        cov = np.linalg.pinv(jac.T @ jac)
        errors = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        errors = np.full(len(paths), np.nan)

    return FitResult(
        model=build(res.x),
        names=names,
        values=res.x,
        errors=errors,
        chi2=chi2,
        n_points=flux.size,
        success=bool(res.success),
        message=str(res.message),
    )


def compare(ringless: FitResult, ringed: FitResult) -> str:
    """Plain-language verdict on whether rings are statistically preferred (by BIC)."""
    delta = ringless.bic - ringed.bic
    if delta > 10:
        verdict = "very strong evidence for rings"
    elif delta > 6:
        verdict = "strong evidence for rings"
    elif delta > 2:
        verdict = "positive evidence for rings"
    elif delta > -2:
        verdict = "no meaningful preference"
    else:
        verdict = "the ring-free model is preferred"
    return (
        f"BIC (no rings) = {ringless.bic:.1f}, BIC (rings) = {ringed.bic:.1f}, "
        f"delta BIC = {delta:+.1f}: {verdict}."
    )
