"""Stellar limb-darkening laws.

Every supported law is rewritten as a short power series in mu = cos(angle from disk centre)::

    I(mu) / I(1) = sum_k  a_k * mu ** p_k

That form makes the radial cumulative integral analytic, which the geometry engine relies on::

    G(r) = integral_0^r I(r') r' dr' = sum_k a_k * (1 - mu(r) ** (p_k + 2)) / (p_k + 2)

with ``mu(r) = sqrt(1 - r**2)``.  The total stellar flux (in units where the stellar radius is 1)
is ``2 * pi * G(1)``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

#: Number of coefficients each law expects.
LAW_COEFFICIENTS = {
    "uniform": 0,
    "linear": 1,
    "quadratic": 2,
    "square-root": 2,
    "power2": 2,
    "nonlinear": 4,
}


def power_series(law: str, coefficients: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(a, p)`` such that ``I(mu) = sum(a * mu**p)`` for the named law.

    Laws (``u``/``c`` are the coefficients, in the order given):

    * ``uniform``      I = 1
    * ``linear``       I = 1 - u (1 - mu)
    * ``quadratic``    I = 1 - u1 (1 - mu) - u2 (1 - mu)^2
    * ``square-root``  I = 1 - c (1 - mu) - d (1 - sqrt(mu))
    * ``power2``       I = 1 - c (1 - mu^alpha)            (coefficients: c, alpha)
    * ``nonlinear``    I = 1 - sum_{k=1..4} c_k (1 - mu^(k/2))   (Claret 2000)
    """
    law = law.lower()
    if law not in LAW_COEFFICIENTS:
        raise ValueError(f"Unknown limb-darkening law {law!r}; choose from {sorted(LAW_COEFFICIENTS)}")
    c = [float(v) for v in coefficients]
    if len(c) != LAW_COEFFICIENTS[law]:
        raise ValueError(f"The {law!r} law needs {LAW_COEFFICIENTS[law]} coefficient(s), got {len(c)}")

    if law == "uniform":
        terms = [(1.0, 0.0)]
    elif law == "linear":
        (u,) = c
        terms = [(1.0 - u, 0.0), (u, 1.0)]
    elif law == "quadratic":
        u1, u2 = c
        terms = [(1.0 - u1 - u2, 0.0), (u1 + 2.0 * u2, 1.0), (-u2, 2.0)]
    elif law == "square-root":
        cc, d = c
        terms = [(1.0 - cc - d, 0.0), (cc, 1.0), (d, 0.5)]
    elif law == "power2":
        cc, alpha = c
        if alpha <= -2:
            raise ValueError("power2 exponent alpha must be > -2")
        terms = [(1.0 - cc, 0.0), (cc, alpha)]
    else:  # nonlinear
        terms = [(1.0 - sum(c), 0.0)] + [(ck, k / 2.0) for k, ck in enumerate(c, start=1)]

    a = np.array([t[0] for t in terms], dtype=float)
    p = np.array([t[1] for t in terms], dtype=float)
    return a, p


class LimbDarkening:
    """Evaluate a limb-darkening law and its analytic radial integrals."""

    def __init__(self, law: str = "quadratic", coefficients: Sequence[float] = (0.4, 0.25)):
        self.law = law.lower()
        self.coefficients = tuple(float(v) for v in coefficients)
        self._a, self._p = power_series(self.law, self.coefficients)
        self.total_flux = 2.0 * np.pi * float(self.cumulative(1.0))

    def __repr__(self) -> str:
        return f"LimbDarkening({self.law!r}, {self.coefficients})"

    @staticmethod
    def _mu(r):
        r = np.asarray(r, dtype=float)
        return np.sqrt(np.clip(1.0 - r * r, 0.0, None))

    def intensity(self, r):
        """Normalised intensity I(r)/I(centre); zero off the stellar disk (r > 1)."""
        r = np.asarray(r, dtype=float)
        mu = self._mu(r)
        out = np.zeros_like(mu)
        for a, p in zip(self._a, self._p):
            out = out + a * mu ** p
        return np.where(r <= 1.0, out, 0.0)

    def cumulative(self, r):
        """G(r) = integral_0^min(r,1) I(r') r' dr'.  Constant (= G(1)) for r >= 1."""
        r = np.asarray(r, dtype=float)
        return self.cumulative_r2(r * r)

    def cumulative_r2(self, r2):
        """G as a function of r**2 (saves a square root in the hot loop of the geometry engine)."""
        mu2 = np.clip(1.0 - np.asarray(r2, dtype=float), 0.0, None)
        mu = None
        out = np.zeros_like(mu2)
        for a, p in zip(self._a, self._p):
            # mu**(p+2) = mu2 * mu**p, with fast paths for the common exponents.
            if p == 0.0:
                term = mu2
            elif p == 2.0:
                term = mu2 * mu2
            else:
                if mu is None:
                    mu = np.sqrt(mu2)
                if p == 1.0:
                    term = mu2 * mu
                elif p == 0.5:
                    term = mu2 * np.sqrt(mu)
                elif p == 1.5:
                    term = mu2 * mu * np.sqrt(mu)
                else:
                    term = mu2 * mu**p
            out += a * (1.0 - term) / (p + 2.0)
        return out

    def is_physical(self, n: int = 512) -> bool:
        """True if the intensity is non-negative and non-increasing toward the limb."""
        r = np.linspace(0.0, 1.0, n)
        i = self.intensity(r)
        return bool(np.all(i >= -1e-12) and np.all(np.diff(i) <= 1e-12))
