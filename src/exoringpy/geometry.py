"""The geometry engine: projected shapes and how much starlight they block.

How the blocked flux is computed
--------------------------------
A ringed planet seen on the sky is a set of concentric, co-aligned ellipses (planet body, ring
outer edge, ring inner edge).  Its *opacity map* is::

    opacity(x) = 1_P(x) + o * [1_(O u P)(x) - 1_(I u P)(x)]

where P is the planet, O and I are the outer and inner ring ellipses, and o is the ring opacity.
(The planet blocks everything; the ring blocks a fraction o wherever the planet does not.)  Each
union of two concentric ellipses is star-shaped about the planet centre, so the blocked flux is a
weighted sum of three integrals of the stellar intensity over simple star-shaped regions.

Each region is approximated by a polygon with many vertices, rescaled so its area equals the exact
analytic area of the region.  The intensity integral over a polygon is then turned into a boundary
integral with Green's theorem.  For a radially symmetric intensity I(r) about the star centre::

    integral_region I dA = sum_over_edges  cross(p1, d) * integral_0^1 H(|p1 + s d|) ds,
    H(r) = G(min(r, 1)) / r**2,   G(r) = integral_0^r I(r') r' dr'   (analytic, see limb_darkening)

The parts of an edge outside the star contribute exactly G(1) times the polar angle they sweep;
the parts inside are integrated with Gauss-Legendre quadrature.  This is fully vectorised over time
steps and costs O(n_vertices) per time step instead of O(n_pixels).

:func:`occulted_flux_grid` is an independent brute-force pixel method, kept for validation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .limb_darkening import LimbDarkening
from .models import Planet, RingSystem


# --------------------------------------------------------------------------------------------------
# Projected shapes
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectedShapes:
    """Semi-axes (stellar radii) of the sky-projected planet and ring edges.

    All ellipses share a centre and have their long axes along ``angle`` (radians, CCW from +x).
    """

    planet: Tuple[float, float]
    ring_outer: Optional[Tuple[float, float]]
    ring_inner: Optional[Tuple[float, float]]
    angle: float
    ring_opacity: float


def project(planet: Planet, rings: Optional[RingSystem] = None) -> ProjectedShapes:
    """Project the 3-D planet and its tilted rings onto the sky plane.

    A circle of radius R tilted by inclination ``i`` away from face-on projects to an ellipse with
    semi-axes ``(R, R cos i)``.  An oblate planet (equatorial radius Re, polar radius Rpol) whose
    equator lies in the ring plane projects to ``(Re, sqrt(Re^2 cos^2 i + Rpol^2 sin^2 i))``.
    """
    re = planet.radius
    rpol = re * (1.0 - planet.oblateness)
    if rings is None:
        # No rings: the spin axis orientation is unknown, so show the planet's full flattening
        # (equator-on view), aligned with the direction of motion.
        return ProjectedShapes((re, rpol), None, None, 0.0, 0.0)

    inc = math.radians(rings.inclination)
    cos_i, sin_i = math.cos(inc), math.sin(inc)
    planet_axes = (re, math.sqrt((re * cos_i) ** 2 + (rpol * sin_i) ** 2))
    outer = (rings.outer_radius * re, rings.outer_radius * re * cos_i)
    inner = (rings.inner_radius * re, rings.inner_radius * re * cos_i) if rings.inner_radius > 0 else None
    return ProjectedShapes(
        planet=planet_axes,
        ring_outer=outer,
        ring_inner=inner,
        angle=math.radians(rings.position_angle),
        ring_opacity=rings.effective_opacity,
    )


def ellipse_points(a: float, b: float, n: int) -> np.ndarray:
    """``n`` points on an ellipse, evenly spaced in the parametric angle (counter-clockwise)."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([a * np.cos(t), b * np.sin(t)])


def _sector_area(a: float, b: float, phi: float) -> float:
    """Area of an ellipse swept from polar angle 0 to ``phi`` (0 <= phi <= pi/2)."""
    return 0.5 * a * b * math.atan2(a * math.sin(phi), b * math.cos(phi))


def _ellipse_intersection(e1, e2):
    """First-quadrant intersection (x, y) of two concentric, co-aligned ellipses, or None."""
    (a1, b1), (a2, b2) = e1, e2
    det = 1.0 / (a1 * a1 * b2 * b2) - 1.0 / (b1 * b1 * a2 * a2)
    if abs(det) < 1e-300:
        return None
    X = (1.0 / (b2 * b2) - 1.0 / (b1 * b1)) / det
    Y = (1.0 / (a1 * a1) - 1.0 / (a2 * a2)) / det
    if X <= 0 or Y <= 0:
        return None
    return math.sqrt(X), math.sqrt(Y)


class Region:
    """Union of one or two concentric, co-aligned ellipses, rotated by ``angle`` on the sky."""

    def __init__(self, ellipses: Sequence[Tuple[float, float]], angle: float = 0.0):
        ellipses = [(float(a), float(b)) for a, b in ellipses if a > 0 and b > 0]
        if not 1 <= len(ellipses) <= 2:
            raise ValueError("A region is the union of one or two non-degenerate ellipses")
        self.ellipses = ellipses
        self.angle = float(angle)
        self._cos, self._sin = math.cos(self.angle), math.sin(self.angle)

    @property
    def extent(self) -> float:
        """Radius of the smallest circle about the centre that contains the region."""
        return max(max(a, b) for a, b in self.ellipses)

    @property
    def area(self) -> float:
        """Exact area of the region."""
        if len(self.ellipses) == 1:
            a, b = self.ellipses[0]
            return math.pi * a * b
        e1, e2 = self.ellipses
        hit = _ellipse_intersection(e1, e2)
        if hit is None:  # one ellipse contains the other
            return max(math.pi * a * b for a, b in self.ellipses)
        phi = math.atan2(hit[1], hit[0])
        wide = max(self.ellipses, key=lambda e: e[0])  # dominates near the long axis
        tall = max(self.ellipses, key=lambda e: e[1])  # dominates near the short axis
        quadrant = _sector_area(*wide, phi) + (0.25 * math.pi * tall[0] * tall[1] - _sector_area(*tall, phi))
        return 4.0 * quadrant

    def _local_polygon(self, n: int) -> np.ndarray:
        if len(self.ellipses) == 1:
            return ellipse_points(*self.ellipses[0], n)
        (a1, b1), (a2, b2) = self.ellipses
        p1 = ellipse_points(a1, b1, n)
        p2 = ellipse_points(a2, b2, n)
        keep1 = (p1[:, 0] / a2) ** 2 + (p1[:, 1] / b2) ** 2 >= 1.0
        keep2 = (p2[:, 0] / a1) ** 2 + (p2[:, 1] / b1) ** 2 > 1.0
        pts = [p1[keep1], p2[keep2]]
        hit = _ellipse_intersection(self.ellipses[0], self.ellipses[1])
        if hit is not None:
            x, y = hit
            pts.append(np.array([[x, y], [-x, y], [-x, -y], [x, -y]]))
        pts = np.concatenate(pts)
        # Both ellipses contain the centre, so the union is star-shaped: sort by polar angle.
        order = np.argsort(np.arctan2(pts[:, 1], pts[:, 0]))
        pts = pts[order]
        step = np.hypot(*(np.roll(pts, -1, axis=0) - pts).T)
        return pts[step > 1e-14 * self.extent]

    def polygon(self, n: int = 512) -> np.ndarray:
        """Counter-clockwise polygon (rotated onto the sky) whose area equals the exact area."""
        local = self._local_polygon(n)
        x, y = local[:, 0], local[:, 1]
        poly_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        local = local * math.sqrt(self.area / poly_area)
        rot = np.array([[self._cos, -self._sin], [self._sin, self._cos]])
        return local @ rot.T

    def contains(self, x, y) -> np.ndarray:
        """Boolean mask: which planet-frame sky points (x, y) fall inside the region."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        u = x * self._cos + y * self._sin
        v = -x * self._sin + y * self._cos
        inside = np.zeros(np.broadcast(u, v).shape, dtype=bool)
        for a, b in self.ellipses:
            inside |= (u / a) ** 2 + (v / b) ** 2 <= 1.0
        return inside


class Occulter:
    """A weighted sum of regions describing everything that blocks starlight."""

    def __init__(self, terms: List[Tuple[float, Region]], shapes: ProjectedShapes):
        self.terms = [(w, r) for w, r in terms if w != 0.0]
        self.shapes = shapes

    @classmethod
    def from_bodies(cls, planet: Planet, rings: Optional[RingSystem] = None) -> "Occulter":
        shapes = project(planet, rings)
        planet_region = Region([shapes.planet], shapes.angle)
        terms = [(1.0, planet_region)]
        o = shapes.ring_opacity
        if rings is not None and o > 0 and shapes.ring_outer[1] > 1e-12:
            terms.append((o, Region([shapes.planet, shapes.ring_outer], shapes.angle)))
            if shapes.ring_inner is not None and shapes.ring_inner[1] > 1e-12:
                terms.append((-o, Region([shapes.planet, shapes.ring_inner], shapes.angle)))
            else:
                terms.append((-o, planet_region))
        return cls(terms, shapes)

    @property
    def extent(self) -> float:
        return max(r.extent for _, r in self.terms)

    @property
    def ring_area(self) -> float:
        """Projected ring area not hidden by the planet (stellar radii squared)."""
        o = self.shapes.ring_opacity
        if o == 0 or len(self.terms) < 2:
            return 0.0
        return sum(w * r.area for w, r in self.terms[1:]) / o

    @property
    def effective_area(self) -> float:
        """Opacity-weighted projected area: the transit depth for a uniform star, times pi."""
        return sum(w * r.area for w, r in self.terms)

    def opacity_map(self, x, y) -> np.ndarray:
        """Fraction of light blocked at planet-frame sky points (x, y)."""
        out = 0.0
        for w, region in self.terms:
            out = out + w * region.contains(x, y)
        return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------------------------------
# Blocked flux: Green's-theorem boundary integral (default method)
# --------------------------------------------------------------------------------------------------


def _H(ld: LimbDarkening, r2):
    """H(r) = G(r) / r^2, with its finite limit 1/2 at r = 0."""
    safe = r2 > 1e-24
    r2s = np.where(safe, r2, 1.0)
    return np.where(safe, ld.cumulative_r2(r2s) / r2s, 0.5)


def _polygon_intensity_integral(vertices, cx, cy, ld: LimbDarkening, nodes, weights, inside: bool = False):
    """Integral of I(r) over a polygon translated to each centre (cx[k], cy[k]).  Shape (T,).

    ``inside=True`` promises that the whole polygon lies on the stellar disk for every centre,
    which skips the limb-crossing geometry (the common case, and about twice as fast).
    """
    d = np.roll(vertices, -1, axis=0) - vertices  # (N, 2) edge vectors, same for every time
    A = np.sum(d * d, axis=1)  # |d|^2
    p1x = vertices[None, :, 0] + cx[:, None]  # (T, N)
    p1y = vertices[None, :, 1] + cy[:, None]
    e = p1x * d[:, 0] + p1y * d[:, 1]  # p1 . d
    P = p1x * p1x + p1y * p1y  # |p1|^2
    c = p1x * d[:, 1] - p1y * d[:, 0]  # cross(p1, d)

    if inside:
        inner = np.zeros_like(P)
        for x_g, w_g in zip(nodes, weights):
            inner += w_g * _H(ld, P + x_g * (2.0 * e + x_g * A))
        return (c * inner).sum(axis=1)

    # Where does each edge cross the stellar limb (|p1 + s d| = 1)?
    disc = e * e - A * (P - 1.0)
    hit = disc > 0
    sq = np.sqrt(np.where(hit, disc, 0.0))
    t1 = np.where(hit, np.clip((-e - sq) / A, 0.0, 1.0), 0.0)
    t2 = np.where(hit, np.clip((-e + sq) / A, 0.0, 1.0), 0.0)

    # Outside the star: exact, G(1) times the polar angle swept.
    g_limb = float(ld.cumulative(1.0))
    swept = np.arctan2(t1 * c, P + t1 * e) + np.arctan2((1.0 - t2) * c, P + (1.0 + t2) * e + t2 * A)
    total = g_limb * swept

    # Inside the star: Gauss-Legendre quadrature of H(r) = G(r)/r^2 on s in [t1, t2].
    span = t2 - t1
    inner = np.zeros_like(P)
    for x_g, w_g in zip(nodes, weights):
        s = t1 + span * x_g
        inner += w_g * _H(ld, np.minimum(P + s * (2.0 * e + s * A), 1.0))
    total += c * span * inner
    return total.sum(axis=1)


def occulted_flux(
    occulter: Occulter,
    ld: LimbDarkening,
    x,
    y,
    n_vertices: int = 512,
    n_gauss: int = 3,
    chunk: int = 200_000,
) -> np.ndarray:
    """Fraction of total stellar flux blocked when the occulter is centred at sky position (x, y).

    ``x`` and ``y`` are arrays of positions in stellar radii.  Returns an array of the same shape.
    """
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    shape = x.shape  # preserved on output, including 0-d for scalar input
    x, y = x.ravel(), y.ravel()
    out = np.zeros(x.size)

    overlap = np.hypot(x, y) < 1.0 + occulter.extent
    if not overlap.any():
        return out.reshape(shape)

    g, w = np.polynomial.legendre.leggauss(n_gauss)
    nodes, weights = 0.5 * (g + 1.0), 0.5 * w
    polygons = [(wt, region.polygon(n_vertices)) for wt, region in occulter.terms]

    dist = np.hypot(x, y)
    for wt, poly in polygons:
        reach = float(np.max(np.hypot(poly[:, 0], poly[:, 1])))
        step = max(1, chunk // len(poly))
        on_disk = dist + reach < 1.0 - 1e-9  # polygon entirely on the star: no limb crossings
        for inside, mask in ((True, on_disk), (False, overlap & ~on_disk)):
            idx = np.flatnonzero(mask)
            for start in range(0, idx.size, step):
                sel = idx[start : start + step]
                out[sel] += wt * _polygon_intensity_integral(poly, x[sel], y[sel], ld, nodes, weights, inside)

    out /= ld.total_flux
    return out.reshape(shape)


# --------------------------------------------------------------------------------------------------
# Blocked flux: brute-force pixel grid (independent cross-check)
# --------------------------------------------------------------------------------------------------


def occulted_flux_grid(occulter: Occulter, ld: LimbDarkening, x, y, resolution: int = 400) -> np.ndarray:
    """Same quantity as :func:`occulted_flux`, by summing intensity over a pixel grid.

    The grid covers the occulter's bounding square with ``resolution`` pixels per side, so the
    error falls roughly as 1/resolution.  Slow and approximate - use it to validate, not to fit.
    """
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    shape = x.shape
    R = occulter.extent
    h = 2.0 * R / resolution
    centres = -R + h * (np.arange(resolution) + 0.5)
    gx, gy = np.meshgrid(centres, centres)
    wmap = occulter.opacity_map(gx, gy)
    keep = wmap > 0
    gx, gy, wmap = gx[keep], gy[keep], wmap[keep]

    out = np.zeros(x.size)
    for k, (xc, yc) in enumerate(zip(x.ravel(), y.ravel())):
        if math.hypot(xc, yc) >= 1.0 + R:
            continue
        out[k] = np.sum(wmap * ld.intensity(np.hypot(gx + xc, gy + yc))) * h * h
    return (out / ld.total_flux).reshape(shape)
