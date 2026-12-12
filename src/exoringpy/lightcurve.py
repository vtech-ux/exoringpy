"""High-level transit model: put a star, planet, rings and orbit together and get a light curve."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .geometry import Occulter, occulted_flux, occulted_flux_grid
from .models import Orbit, Planet, RingSystem, Star
from .scattering import scattered_flux


@dataclass(frozen=True)
class TransitModel:
    """A complete ringed-planet transit configuration.

    Parameters
    ----------
    star, planet, orbit, rings:
        The physical components.  ``rings=None`` gives an ordinary (optionally oblate) planet.
    method:
        ``"boundary"`` (default; fast and accurate Green's-theorem integral) or ``"grid"``
        (brute-force pixel sum, for validation).
    n_vertices:
        Polygon vertices per ellipse for the boundary method.  512 gives errors well below 1 ppm
        for typical configurations.
    grid_resolution:
        Pixels per side for the grid method.
    supersample, exposure_time:
        Average each data point over ``supersample`` sub-exposures spread across
        ``exposure_time`` days.  Needed for long-cadence data such as Kepler's 29.4-minute frames.
    """

    star: Star = field(default_factory=Star)
    planet: Planet = field(default_factory=Planet)
    orbit: Orbit = field(default_factory=Orbit)
    rings: Optional[RingSystem] = None
    method: str = "boundary"
    n_vertices: int = 512
    grid_resolution: int = 400
    supersample: int = 1
    exposure_time: float = 0.0

    def __post_init__(self):
        if self.method not in ("boundary", "grid"):
            raise ValueError("method must be 'boundary' or 'grid'")
        if self.supersample < 1:
            raise ValueError("supersample must be >= 1")

    # ------------------------------------------------------------------ building blocks

    @property
    def occulter(self) -> Occulter:
        return Occulter.from_bodies(self.planet, self.rings)

    def without_rings(self) -> "TransitModel":
        """The same system with the rings removed (for comparisons)."""
        return replace(self, rings=None)

    # ------------------------------------------------------------------ flux

    def blocked_fraction(self, x, y, occulter: Optional[Occulter] = None) -> np.ndarray:
        """Fraction of starlight blocked with the planet centred at sky position (x, y)."""
        occ = occulter or self.occulter
        ld = self.star.ld
        if self.method == "grid":
            return occulted_flux_grid(occ, ld, x, y, self.grid_resolution)
        return occulted_flux(occ, ld, x, y, self.n_vertices)

    def flux_at_positions(self, x, y, z=None) -> np.ndarray:
        """Normalised flux for planet sky positions; points with z < 0 (behind the star) give 1."""
        occ = self.occulter
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        in_front = np.ones(np.broadcast(x, y).shape, dtype=bool) if z is None else np.asarray(z) > 0
        blocked = np.where(in_front, self.blocked_fraction(x, y, occ), 0.0)
        flux = 1.0 - blocked
        if z is not None:
            flux = flux + scattered_flux(x, y, z, self.rings, occ.ring_area, occ.shapes.ring_opacity, self.star.ld)
        return flux

    def light_curve(self, time) -> np.ndarray:
        """Normalised stellar flux (1 = out of transit) at each time (days)."""
        time = np.asarray(time, dtype=float)
        if self.supersample > 1 and self.exposure_time > 0:
            offsets = (np.arange(self.supersample) + 0.5) / self.supersample - 0.5
            t = time[..., None] + offsets * self.exposure_time
            return self.flux_at_positions(*self.orbit.position(t)).mean(axis=-1)
        return self.flux_at_positions(*self.orbit.position(time))

    # ------------------------------------------------------------------ convenience

    @property
    def sky_extent(self) -> float:
        """Largest sky radius of planet + rings, in stellar radii."""
        return self.occulter.extent

    def transit_window(self, padding: float = 0.25) -> tuple[float, float]:
        """(start, end) times bracketing the full transit including the rings, plus padding."""
        half = 0.5 * self.orbit.transit_duration(self.sky_extent)
        if half == 0:
            raise ValueError("This configuration does not transit")
        pad = padding * 2 * half
        return self.orbit.t0 - half - pad, self.orbit.t0 + half + pad

    def time_grid(self, n: int = 1000, padding: float = 0.25) -> np.ndarray:
        """Evenly spaced times covering the transit (handy for plotting)."""
        start, end = self.transit_window(padding)
        return np.linspace(start, end, n)

    def depth(self) -> float:
        """Maximum fractional dimming over the transit."""
        return float(1.0 - self.light_curve(self.time_grid(2001, padding=0.0)).min())


def light_curve(time, star: Star, planet: Planet, orbit: Orbit, rings: Optional[RingSystem] = None, **kwargs):
    """Functional shortcut: ``TransitModel(star, planet, orbit, rings, **kwargs).light_curve(time)``."""
    return TransitModel(star=star, planet=planet, orbit=orbit, rings=rings, **kwargs).light_curve(time)
