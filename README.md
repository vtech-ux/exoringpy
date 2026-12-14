# ExoRingPy

**Model the transit light curves of ringed and oblate exoplanets in Python.**

📖 **Documentation, tutorials and gallery: [exoringpy.vercel.app](https://exoringpy.vercel.app)**

When a spherical planet crosses its star, the light curve is a symmetric U-shaped dip. A planet
with Saturn-like rings blocks more light, starts dimming earlier, ends later, and, when the rings
are tilted on the sky and the planet crosses off-centre, produces an *asymmetric* dip with
distinctive kinks at ingress and egress. ExoRingPy computes these light curves for any star,
planet, ring system and orbit, fits them to data, and tells you whether rings are statistically
preferred over a plain planet.

![Split-screen transit animation](https://raw.githubusercontent.com/vtech-ux/exoringpy/main/docs/images/transit.gif)

## Features

- **Rings with any 3-D orientation**: projected tilt and sky angle, or obliquity and azimuth
  converted for you.
- **Partially transparent rings**: set the opacity directly, or a normal optical depth with the
  slant-path correction.
- **Oblate planets**, with or without rings.
- **Limb darkening**: uniform, linear, quadratic, square-root, power-2 and Claret 4-parameter
  laws.
- **Forward scattering** by ring dust (Henyey-Greenstein or diffraction phase functions, averaged
  over the stellar disk), which produces the faint bright "horns" just outside the transit.
- **Long-cadence supersampling** for Kepler, K2 and TESS data.
- **Fitting and model comparison**: least squares with uncertainties, plus BIC/AIC for "rings vs.
  no rings".
- **Plots**: a split-screen sky view and light curve, ringed-vs-plain comparisons, and
  animations.
- **Validated** against exact and independent numerical results (see [Validation](#validation)).

## Installation

```bash
pip install exoringpy
```

Requires Python 3.9+; NumPy, SciPy and Matplotlib are installed automatically. Optional extras:

```bash
pip install "exoringpy[bayes]"   # emcee + dynesty, for MCMC and nested sampling
pip install "exoringpy[data]"    # lightkurve, for Kepler/K2/TESS data
```

**Contributing:** clone the repository, then `pip install -e ".[test,bayes]"` and run `pytest`.

## Quick start

```python
import exoringpy as er
from exoringpy import plotting

model = er.TransitModel(
    star=er.Star(limb_darkening="quadratic", coefficients=(0.4, 0.25)),
    planet=er.Planet(radius=0.08, oblateness=0.06),           # Rp / R*
    orbit=er.Orbit(period=120, semi_major_axis=90, impact_parameter=0.35),
    rings=er.RingSystem(inner_radius=1.2, outer_radius=2.3,   # in planet radii
                        inclination=70, position_angle=30,    # degrees
                        opacity=0.8),
)

time = model.time_grid(1500)          # days, covering the whole transit
flux = model.light_curve(time)        # normalised flux, 1 = out of transit

fig = plotting.plot_transit(model, t_now=-0.12)          # sky view + light curve
fig, axes = plotting.plot_comparison(model)              # rings vs. no rings
plotting.animate_transit(model, filename="transit.gif")  # split-screen animation
```

![Ringed vs. plain planet](https://raw.githubusercontent.com/vtech-ux/exoringpy/main/docs/images/ringed_vs_plain.png)

### Fitting data and testing for rings

```python
ringed = er.fit(model, time, data, flux_err,
                free=["rp", "b", "t0", "ring_pa", "ring_opacity"])
plain = er.fit(model.without_rings(), time, data, flux_err,
               free=["rp", "b", "t0", "a"])
print(ringed.summary())
print(er.compare(plain, ringed))   # e.g. "delta BIC = +45.2: very strong evidence for rings."
```

Parameters are named by dotted paths (`"rings.inclination"`, `"star.coefficients.0"`) or by short
aliases: `rp`, `b`, `a`, `t0`, `period`, `u1`, `u2`, `oblateness`, `r_in`, `r_out`, `ring_inc`,
`ring_pa`, `ring_opacity`, `ring_tau`.

## Conventions

| Quantity | Unit / meaning |
|---|---|
| Planet radius, orbital distance, impact parameter | stellar radii |
| Ring radii | planet equatorial radii (Saturn's main rings: about 1.11 to 2.27) |
| `inclination` (rings) | 0 = face-on, 90 = edge-on (an edge-on ring blocks nothing) |
| `position_angle` (rings) | sky rotation of the ring's long axis, counter-clockwise from the direction of motion |
| Time, period | days |

`RingSystem.from_obliquity(obliquity, azimuth, orbit_inclination)` builds rings from the
planet's spin-axis tilt instead.

## How it works

**1. Projection.** A circular ring of radius *R* tilted by inclination *i* appears as an ellipse
with semi-axes (*R*, *R* cos *i*). An oblate planet whose equator lies in the ring plane appears
as an ellipse with semi-axes (*R*eq, √(*R*eq² cos² *i* + *R*pol² sin² *i*)). Everything is then
rotated by the position angle.

**2. Opacity map.** With planet *P*, outer ring ellipse *O*, inner edge *I* and ring opacity *o*,
the fraction of light blocked at each point on the sky is

  opacity = 1<sub>P</sub> + *o* · (1<sub>O∪P</sub> − 1<sub>I∪P</sub>)

so the planet blocks everything, and the ring blocks a fraction *o* wherever the planet isn't
already in the way. Each union of two concentric ellipses is star-shaped, and its exact area is
computed analytically from elliptical sectors.

**3. Blocked starlight via Green's theorem.** Each region is approximated by a 512-vertex polygon,
rescaled to its exact area. For a star whose brightness *I*(*r*) depends only on the distance
from its centre, the integral of *I* over the polygon becomes a 1-D integral around its boundary:

  ∬ *I* dA = Σ<sub>edges</sub> (**p**₁ × **d**) ∫₀¹ *G*(*r*)/*r*² ds,  *G*(*r*) = ∫₀<sup>*r*</sup> *I*(*r*′) *r*′ d*r*′

Every supported limb-darkening law is a short power series in μ = √(1 − *r*²), so *G* is
analytic. Edge pieces outside the star contribute exactly *G*(1) times the angle they sweep;
pieces inside are integrated with Gauss-Legendre quadrature. This costs O(vertices) per time step
and is vectorised across time, typically about 0.1 ms per time step.

**4. Forward scattering.** Single scattering with phase function *P*, averaged over the
limb-darkened stellar disk as seen from the ring:
ΔF/F = ϖ · *o* · A<sub>ring</sub> · ⟨*P*⟩ / (4π *D*²).

## Validation

All of these run as part of the test suite (`pytest`), which has 45 tests.

| Check | Result |
|---|---|
| Spherical planet vs. [batman](https://github.com/lkreidberg/batman) | max difference 0.0064 ppm (0.00005% of depth) |
| Ringed planet vs. [pyPplusS](https://github.com/EdanRein/pyPplusS), 40 random systems, uniform star | max difference 0.0018 ppm |
| Same, limb-darkened star, pyPplusS at high precision | max difference 0.13 ppm (0.00017% of depth); ExoRingPy 3.5× faster |
| Uniform star, spherical planet vs. exact circle-overlap formula | max error 9 × 10⁻¹¹ |
| Quadratic limb darkening, spherical planet vs. adaptive 2-D numerical integration | agreement to ≲ 10⁻⁸ (usually 10⁻¹⁴) |
| Ringed, oblate planet vs. independent brute-force pixel grid | converges to 0.08 ppm at 1600² pixels |
| Polygon resolution: 512 vs. 8192 vertices | < 10⁻⁹ |
| Exact ring areas (face-on; cos *i* scaling); union areas vs. Monte Carlo | exact / 0.5% (MC noise) |
| Symmetry: ring aligned with motion, or central transit → symmetric light curve | 10⁻¹² |
| Tilted ring + non-zero impact parameter → asymmetric light curve | confirmed |
| Fit recovers injected ring parameters; BIC prefers rings when present | confirmed |
| Extremes: rings wider than the star, rings inside the planet, very oblate, near edge-on | match the pixel grid |
| Real data: K2 transit of HIP 41378 f | reduced χ² = 1.17; rings not required (ΔBIC = −14.6) |

batman (written in C) is far faster for spherical planets; ExoRingPy is for the cases it can't
model. Rerun the comparisons with `pip install batman-package pyppluss` and
`python examples/benchmark.py`.

## Examples

| Script | What it does |
|---|---|
| `examples/quickstart.py` | Builds a ringed planet and saves the figures and animation above |
| `examples/injection_recovery.py` | Detection experiment: how often rings are detected at each noise level |
| `examples/forward_scattering.py` | The scattering "horns" around the transit |
| `examples/benchmark.py` | Accuracy and speed against exact references, the pixel grid and batman |
| `examples/fit_real_data.py` | Fits the K2 transit of HIP 41378 f with and without rings (needs lightkurve) |

![Forward scattering horns](https://raw.githubusercontent.com/vtech-ux/exoringpy/main/docs/images/forward_scattering.png)

## Limitations

- Circular orbits only. The ring orientation is fixed during the transit (no precession).
- Rings are flat, circular and have a uniform optical depth. Gaps (like the Cassini division) can
  be approximated by fitting separate models, but aren't built in yet.
- Forward scattering is single-scattering and ignores the planet's shadow on the rings.
- Ring fits are degenerate: tilt, size, opacity, limb darkening and impact parameter trade off.
  A good fit is not proof of rings. Report uncertainties and try several starting points.

## Related work

- Barnes & Fortney 2004, *ApJ* 616, 1193: transit signatures of ringed planets, including forward scattering.
- Ohta, Taruya & Suto 2009, *ApJ* 690, 1: analytic ring-transit light curves.
- Zuluaga et al. 2015, *ApJL* 803, L14: the photo-ring effect and detecting rings from apparent density.
- Rein & Ofir 2019, *MNRAS* 490, 1111: pyPplusS, a polygon-based ring and oblate planet transit code.
- Akinsanmi et al. 2020, *A&A* 635, L8: HIP 41378 f and the ring hypothesis.
- Kreidberg 2015, *PASP* 127, 1161: batman, the standard spherical-planet transit code.


