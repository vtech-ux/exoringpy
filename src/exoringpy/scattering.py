"""Forward scattering of starlight by ring particles.

Ring particles scatter a little starlight toward the observer when the planet is nearly in line
with the star.  Because the scattering phase function of dust peaks sharply in the forward
direction, this adds a small brightening that extends beyond the transit edges, producing faint
"horns" just before ingress and after egress (Barnes & Fortney 2004).

Single-scattering estimate used here (lengths in stellar radii)::

    dF / F_star = albedo * (1 - T) * A_ring * <P> / (4 pi D^2)

* ``A_ring``  projected ring area, ``1 - T`` the fraction of light the ring intercepts,
* ``D``       star-planet distance,
* ``<P>``     the phase function averaged over the limb-darkened stellar disk *as seen from the
  ring*.  The star subtends an angular radius asin(1/D) there, which is often much wider than the
  diffraction spike of large grains, so treating the star as a point source would wildly
  overestimate the peak.  P is normalised so its integral over 4 pi steradians is 4 pi.

``opacity`` describes the ring's geometric shadow.  For large grains, an equal amount of light is
diffracted into a narrow forward cone; ``scattering_albedo`` is the fraction of the intercepted
light redirected that way (about 0.5 for pure diffraction).  Multiple scattering and shadowing of
the ring by the planet are neglected - both are small for the dilute rings where this matters.
"""

from __future__ import annotations

import numpy as np
from scipy.special import j1


def henyey_greenstein(theta, g: float):
    """Henyey-Greenstein phase function, normalised to 4 pi over the sphere."""
    cos_t = np.cos(theta)
    return (1.0 - g * g) / (1.0 + g * g - 2.0 * g * cos_t) ** 1.5


def diffraction(theta, size_parameter: float):
    """Fraunhofer diffraction (Airy pattern) of a large sphere, normalised to 4 pi.

    ``size_parameter`` is x = 2 pi s / lambda for particle radius s.  The forward peak equals x**2
    and has angular width ~ 1/x, so larger grains give a taller, narrower spike.
    """
    u = size_parameter * np.sin(np.asarray(theta, dtype=float))
    small = np.abs(u) < 1e-8
    u_safe = np.where(small, 1.0, u)
    airy = np.where(small, 1.0, (2.0 * j1(u_safe) / u_safe) ** 2)
    return size_parameter**2 * airy


def _size_parameter(rings) -> float:
    return 2.0 * np.pi * rings.particle_radius / rings.wavelength


def phase_function(theta, rings):
    """Evaluate the ring's phase function at scattering angle(s) ``theta`` (radians)."""
    if rings.phase_function == "diffraction":
        return diffraction(theta, _size_parameter(rings))
    return henyey_greenstein(theta, rings.asymmetry)


def disk_averaged_phase(theta0, alpha, rings, ld):
    """Phase function averaged over a limb-darkened stellar disk of angular radius ``alpha``.

    ``theta0`` is the scattering angle for light from the star's centre.  Uses Gauss-Legendre
    quadrature in disk radius and the trapezoid rule in azimuth, refined to resolve the phase
    function's forward peak.
    """
    theta0 = np.atleast_1d(np.asarray(theta0, dtype=float))
    alpha = np.broadcast_to(np.asarray(alpha, dtype=float), theta0.shape)
    width = 1.0 / _size_parameter(rings) if rings.phase_function == "diffraction" else max(1.0 - rings.asymmetry, 0.02)
    resolve = float(np.max(alpha)) / width
    n_r = int(np.clip(4 * resolve, 24, 400))
    n_phi = int(np.clip(8 * resolve, 48, 800))

    g, w = np.polynomial.legendre.leggauss(n_r)
    r = 0.5 * (g + 1.0)  # normalised disk radius in [0, 1]
    w_r = 0.5 * w * ld.intensity(r) * r
    phi = (np.arange(n_phi) + 0.5) * np.pi / n_phi  # symmetric about the scattering plane
    w_r = w_r / w_r.sum()

    out = np.empty(theta0.shape)
    step = max(1, 2_000_000 // (n_r * n_phi))
    for s in range(0, theta0.size, step):
        t0 = theta0[s : s + step, None, None]
        rho = np.arcsin(np.clip(r[None, :, None] * np.sin(alpha[s : s + step, None, None]), 0, 1))
        cos_t = np.cos(t0) * np.cos(rho) - np.sin(t0) * np.sin(rho) * np.cos(phi[None, None, :])
        p = phase_function(np.arccos(np.clip(cos_t, -1.0, 1.0)), rings)
        out[s : s + step] = np.einsum("tij,i->t", p, w_r) / n_phi
    return out


def scattered_flux(x, y, z, rings, ring_area: float, ring_opacity: float, ld):
    """Fractional flux added by forward scattering, for planet positions (x, y, z)."""
    shape = np.shape(x)
    if rings is None or rings.scattering_albedo == 0 or ring_area == 0 or ring_opacity == 0:
        return np.zeros(shape)
    x, y, z = (np.asarray(v, dtype=float).ravel() for v in (x, y, z))
    dist = np.sqrt(x * x + y * y + z * z)
    theta0 = np.arccos(np.clip(z / dist, -1.0, 1.0))
    alpha = np.arcsin(np.clip(1.0 / dist, 0.0, 1.0))

    phase = phase_function(theta0, rings)  # point-source value, fine far from the star
    near = theta0 < 10.0 * alpha + 10.0 / _size_parameter(rings)
    if near.any():
        phase[near] = disk_averaged_phase(theta0[near], alpha[near], rings, ld)
    flux = rings.scattering_albedo * ring_opacity * ring_area * phase / (4.0 * np.pi * dist**2)
    return flux.reshape(shape)
