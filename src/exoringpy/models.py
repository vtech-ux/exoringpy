"""Physical entities: the star, the planet, its ring system and the orbit.

Unit conventions used throughout ExoRingPy
-------------------------------------------
* Sky-plane lengths (planet radius, orbital distance, impact parameter) are in **stellar radii**.
* Ring radii are in **planet equatorial radii** (Saturn's main rings span roughly 1.11-2.27).
* Angles are in **degrees** in the public API.
* Times and periods are in **days**.

The observer looks down the +z axis.  At mid-transit the planet moves in the +x direction and sits
at height ``y = impact_parameter`` above the stellar equator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from .limb_darkening import LimbDarkening


@dataclass(frozen=True)
class Star:
    """The host star.

    Parameters
    ----------
    radius:
        Stellar radius in solar radii.  Only used to convert results into physical units (for
        example in plot labels); the transit itself is computed in units of the stellar radius.
    limb_darkening:
        Name of the limb-darkening law (see :mod:`exoringpy.limb_darkening`).
    coefficients:
        Coefficients for that law.  The default is a typical Sun-like quadratic law.
    """

    radius: float = 1.0
    limb_darkening: str = "quadratic"
    coefficients: Tuple[float, ...] = (0.4, 0.25)

    def __post_init__(self):
        object.__setattr__(self, "coefficients", tuple(float(c) for c in self.coefficients))
        if self.radius <= 0:
            raise ValueError("Star radius must be positive")
        LimbDarkening(self.limb_darkening, self.coefficients)  # validates the law

    @property
    def ld(self) -> LimbDarkening:
        return LimbDarkening(self.limb_darkening, self.coefficients)


@dataclass(frozen=True)
class Planet:
    """The planet body.

    Parameters
    ----------
    radius:
        Equatorial radius in stellar radii (Rp / R*).
    oblateness:
        Flattening f = 1 - R_polar / R_equatorial.  Saturn is about 0.098.  The planet's equator is
        assumed to lie in the ring plane, so its projected shape uses the ring orientation.
    """

    radius: float = 0.1
    oblateness: float = 0.0

    def __post_init__(self):
        if self.radius <= 0:
            raise ValueError("Planet radius must be positive")
        if not 0.0 <= self.oblateness < 1.0:
            raise ValueError("Oblateness must be in [0, 1)")


@dataclass(frozen=True)
class RingSystem:
    """A flat, circular ring system in the planet's equatorial plane.

    Parameters
    ----------
    inner_radius, outer_radius:
        Ring edges in planet equatorial radii.  ``inner_radius`` may be 1 (rings touching the
        planet) or larger; ``outer_radius`` must exceed it.
    inclination:
        Tilt of the ring plane as seen by the observer, in degrees: 0 = face-on (a full circle),
        90 = edge-on (an infinitely thin line that blocks nothing).
    position_angle:
        Rotation of the projected ring's long axis on the sky, in degrees, measured counter-
        clockwise from the planet's direction of motion.  Non-zero values combined with a
        non-zero impact parameter make the light curve asymmetric.
    opacity:
        Fraction of starlight the projected ring blocks (0-1).  Ignored if ``optical_depth`` is set.
    optical_depth:
        Normal optical depth tau of the ring.  The line of sight crosses the ring obliquely, so the
        blocked fraction is ``1 - exp(-tau / cos(inclination))``.
    scattering_albedo:
        Single-scattering albedo of ring particles.  0 (the default) turns forward scattering off.
    phase_function:
        ``"henyey-greenstein"`` (uses ``asymmetry``) or ``"diffraction"`` (uses
        ``particle_radius`` and ``wavelength``, both in microns).
    """

    inner_radius: float = 1.2
    outer_radius: float = 2.2
    inclination: float = 70.0
    position_angle: float = 0.0
    opacity: Optional[float] = None
    optical_depth: Optional[float] = None
    scattering_albedo: float = 0.0
    phase_function: str = "henyey-greenstein"
    asymmetry: float = 0.9
    particle_radius: float = 10.0
    wavelength: float = 0.6

    def __post_init__(self):
        if self.inner_radius < 0 or self.outer_radius <= self.inner_radius:
            raise ValueError("Need 0 <= inner_radius < outer_radius")
        if not 0.0 <= self.inclination <= 90.0:
            raise ValueError("Ring inclination must be between 0 (face-on) and 90 (edge-on) degrees")
        if self.opacity is not None and not 0.0 <= self.opacity <= 1.0:
            raise ValueError("Ring opacity must be between 0 and 1")
        if self.optical_depth is not None and self.optical_depth < 0:
            raise ValueError("Optical depth must be non-negative")
        if not 0.0 <= self.scattering_albedo <= 1.0:
            raise ValueError("Scattering albedo must be between 0 and 1")
        if self.phase_function not in ("henyey-greenstein", "diffraction"):
            raise ValueError("phase_function must be 'henyey-greenstein' or 'diffraction'")
        if not -1.0 < self.asymmetry < 1.0:
            raise ValueError("Henyey-Greenstein asymmetry must be in (-1, 1)")

    @property
    def effective_opacity(self) -> float:
        """Fraction of light blocked along the (slanted) line of sight through the ring."""
        if self.optical_depth is not None:
            cos_i = math.cos(math.radians(self.inclination))
            if cos_i < 1e-9:
                return 1.0
            return 1.0 - math.exp(-self.optical_depth / cos_i)
        return 1.0 if self.opacity is None else float(self.opacity)

    @classmethod
    def from_obliquity(
        cls,
        obliquity: float,
        azimuth: float,
        orbit_inclination: float = 90.0,
        **kwargs,
    ) -> "RingSystem":
        """Build rings from their 3-D orientation instead of their projected appearance.

        Parameters
        ----------
        obliquity:
            Angle between the ring-plane normal (the planet's spin axis) and the orbit normal, in
            degrees.  Saturn's is about 26.7.
        azimuth:
            Direction the spin axis leans, in degrees, measured around the orbit normal.  0 means
            the axis tips toward the observer at mid-transit; 90 means it tips along the direction
            of orbital motion.
        orbit_inclination:
            Orbital inclination in degrees (90 = edge-on orbit).
        kwargs:
            Any other :class:`RingSystem` field (radii, opacity, ...).
        """
        inclination, position_angle = projected_ring_angles(obliquity, azimuth, orbit_inclination)
        return cls(inclination=inclination, position_angle=position_angle, **kwargs)


def projected_ring_angles(obliquity: float, azimuth: float, orbit_inclination: float = 90.0):
    """Convert a 3-D spin orientation into the projected (inclination, position_angle) on the sky.

    Frame: observer along +z, planet moving along +x at mid-transit.  The orbit normal is
    ``n_orb = (0, -cos i, sin i)`` rotated so that ``i = 90`` gives an edge-on orbit
    (normal in the sky plane, pointing along -y).
    """
    i = math.radians(orbit_inclination)
    eps = math.radians(obliquity)
    psi = math.radians(azimuth)

    n_orb = np.array([0.0, -math.sin(i), math.cos(i)])
    x_hat = np.array([1.0, 0.0, 0.0])  # direction of motion at mid-transit (in the orbit plane)
    to_obs = np.cross(n_orb, x_hat)  # in the orbit plane, perpendicular to motion
    if to_obs[2] < 0:
        to_obs = -to_obs  # make it point toward the observer
    n_ring = math.cos(eps) * n_orb + math.sin(eps) * (math.cos(psi) * to_obs + math.sin(psi) * x_hat)

    inclination = math.degrees(math.acos(min(1.0, abs(n_ring[2]))))
    # The projected long axis is perpendicular to the sky projection of the ring normal.
    nx, ny = n_ring[0], n_ring[1]
    if math.hypot(nx, ny) < 1e-12:
        position_angle = 0.0  # face-on: the angle is undefined, pick 0
    else:
        position_angle = math.degrees(math.atan2(nx, -ny))
    position_angle = (position_angle + 90.0) % 180.0 - 90.0  # an ellipse repeats every 180 deg
    return inclination, position_angle


@dataclass(frozen=True)
class Orbit:
    """A circular orbit.

    Parameters
    ----------
    period:
        Orbital period in days.
    semi_major_axis:
        Orbital radius in stellar radii (a / R*).
    impact_parameter:
        Sky-projected distance from the stellar centre at mid-transit, in stellar radii.
    t0:
        Time of mid-transit in days.
    """

    period: float = 10.0
    semi_major_axis: float = 20.0
    impact_parameter: float = 0.0
    t0: float = 0.0

    def __post_init__(self):
        if self.period <= 0 or self.semi_major_axis <= 0:
            raise ValueError("Period and semi-major axis must be positive")
        if abs(self.impact_parameter) >= self.semi_major_axis:
            raise ValueError("Impact parameter must be smaller than the semi-major axis")

    @classmethod
    def from_inclination(cls, period, semi_major_axis, inclination, t0=0.0) -> "Orbit":
        """Build an orbit from its inclination in degrees (90 = edge-on)."""
        b = semi_major_axis * math.cos(math.radians(inclination))
        return cls(period=period, semi_major_axis=semi_major_axis, impact_parameter=b, t0=t0)

    @property
    def inclination(self) -> float:
        return math.degrees(math.acos(self.impact_parameter / self.semi_major_axis))

    def position(self, time):
        """Sky position ``(x, y, z)`` in stellar radii at the given time(s); z > 0 is toward us."""
        phase = 2.0 * np.pi * (np.asarray(time, dtype=float) - self.t0) / self.period
        a = self.semi_major_axis
        cos_i = self.impact_parameter / a
        sin_i = math.sqrt(1.0 - cos_i * cos_i)
        x = a * np.sin(phase)
        y = a * np.cos(phase) * cos_i
        z = a * np.cos(phase) * sin_i
        return x, y, z

    def transit_duration(self, extent: float = 0.0) -> float:
        """Total duration (days) for which a body of sky radius ``extent`` overlaps the star."""
        a, b = self.semi_major_axis, self.impact_parameter
        reach = 1.0 + extent
        if abs(b) >= reach:
            return 0.0
        sin_i = math.sqrt(1.0 - (b / a) ** 2)
        arg = math.sqrt(reach**2 - b**2) / (a * sin_i)
        return self.period / math.pi * math.asin(min(1.0, arg))
