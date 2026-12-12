"""
Benchmarks against batman and pyPplusS
======================================

Light curves from ExoRingPy, compared live against two established codes:

* `batman <https://github.com/lkreidberg/batman>`_ for a spherical planet;
* `pyPplusS <https://github.com/EdanRein/pyPplusS>`_ for a ringed planet with a limb-darkened star.

The lower panels show the differences in parts per million.
"""

import math
import warnings

import matplotlib.pyplot as plt
import numpy as np

import exoringpy as er
from exoringpy import plotting
from exoringpy.geometry import Occulter, occulted_flux
from exoringpy.limb_darkening import LimbDarkening

warnings.filterwarnings("ignore")
import batman  # noqa: E402

np.NaN, np.Inf = np.nan, np.inf  # pyPplusS predates NumPy 2
from pyppluss.segment_models import LC_ringed  # noqa: E402

# Spherical planet vs batman
model = er.TransitModel(star=er.Star(coefficients=(0.4, 0.25)), planet=er.Planet(radius=0.1),
                        orbit=er.Orbit(period=10, semi_major_axis=15, impact_parameter=0.3))
t = model.time_grid(1000)
p = batman.TransitParams()
p.t0, p.per, p.rp, p.a, p.inc = 0.0, 10.0, 0.1, 15.0, math.degrees(math.acos(0.3 / 15))
p.ecc, p.w, p.limb_dark, p.u = 0.0, 90.0, "quadratic", [0.4, 0.25]
ref_b = batman.TransitModel(p, t).light_curve(p)
ours_b = model.light_curve(t)

# Ringed planet vs pyPplusS (high-precision quadrature)
rp, rin, rout, inc, rot, op, b = 0.1, 1.3, 2.4, 60.0, 35.0, 0.7, 0.4
x = np.linspace(-1.4 - rout * rp, 1.4 + rout * rp, 400)
y = np.full_like(x, b)
occ = Occulter.from_bodies(er.Planet(rp), er.RingSystem(rin, rout, inc, rot, opacity=op))
ours_r = 1 - occulted_flux(occ, LimbDarkening("quadratic", (0.4, 0.25)), x, y)
arr = lambda v: np.full(x.size, v)
ref_r = LC_ringed(arr(rp), arr(rin * rp), arr(rout * rp), x, y, math.radians(inc), math.radians(rot), op,
                  0.0, 0.4, "quadratic", 0.25, n_center=20, n_gress=20)

fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex="col", gridspec_kw={"height_ratios": [2, 1]})
for col, (xv, ours, ref, name, xlabel) in enumerate([
    (t * 24, ours_b, ref_b, "batman", "Time from mid-transit (hours)"),
    (x, ours_r, ref_r, "pyPplusS", "Planet position (stellar radii)"),
]):
    axes[0, col].plot(xv, ref, color=plotting.PLAIN, linewidth=4, alpha=0.6, label=name)
    axes[0, col].plot(xv, ours, color=plotting.RINGED, linewidth=1.5, label="ExoRingPy")
    axes[0, col].legend(frameon=False, fontsize=9)
    axes[0, col].set_ylabel("Relative flux")
    axes[1, col].plot(xv, (ours - ref) * 1e6, color=plotting.RINGED, linewidth=1.5)
    axes[1, col].set_ylabel("ExoRingPy − " + name + "\n(ppm)")
    axes[1, col].set_xlabel(xlabel)
    for ax in axes[:, col]:
        plotting._style_axes(ax)
    print(f"{name}: max |difference| = {np.abs(ours - ref).max() * 1e6:.4f} ppm")
axes[0, 0].set_title("Spherical planet", loc="left", fontsize=10)
axes[0, 1].set_title("Ringed planet, limb-darkened star", loc="left", fontsize=10)
plt.tight_layout()
plt.show()
