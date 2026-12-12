"""
Limb darkening and ring opacity
===============================

Two realistic effects change a transit's *shape*:

* **Limb darkening**: stars are brighter at the centre than at the edge, which rounds the bottom
  of the dip.
* **Ring opacity**: rings are clouds of ice and dust, not solid sheets, so some starlight passes
  through.
"""

# %%
# Limb-darkening laws
# -------------------
# ExoRingPy supports six standard laws. Here is how each makes the stellar disk fade toward the
# limb.

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

import exoringpy as er
from exoringpy import plotting

laws = {
    "uniform": (),
    "linear": (0.6,),
    "quadratic": (0.4, 0.25),
    "nonlinear": (0.5, -0.2, 0.6, -0.25),
}
r = np.linspace(0, 1, 300)
fig, ax = plt.subplots(figsize=(7, 3.5))
colors = ["#666666", "#f47230", "#257de0", "#00b894"]
for (law, coeffs), color in zip(laws.items(), colors):
    ax.plot(r, er.LimbDarkening(law, coeffs).intensity(r), color=color, linewidth=2, label=law)
ax.set_xlabel("Distance from the star's centre (stellar radii)")
ax.set_ylabel("Brightness")
ax.legend(frameon=False, fontsize=9)
plotting._style_axes(ax)
plt.show()

# %%
# Limb darkening changes the transit shape
# ----------------------------------------
# A uniform star gives a flat-bottomed dip. Real stars give a rounded one.

model = er.TransitModel(
    planet=er.Planet(radius=0.08),
    orbit=er.Orbit(period=120, semi_major_axis=90, impact_parameter=0.2),
    rings=er.RingSystem(1.2, 2.3, inclination=70, position_angle=30, opacity=0.8),
)
time = model.time_grid(800)
fig, ax = plt.subplots(figsize=(8, 4))
for (law, coeffs), color in zip(laws.items(), colors):
    m = replace(model, star=er.Star(limb_darkening=law, coefficients=coeffs))
    ax.plot(time * 24, m.light_curve(time), color=color, linewidth=2, label=law)
ax.set_xlabel("Time from mid-transit (hours)")
ax.set_ylabel("Relative flux")
ax.legend(frameon=False, fontsize=9)
plotting._style_axes(ax)
plt.show()

# %%
# Ring opacity and optical depth
# ------------------------------
# You can give the blocked fraction directly (``opacity``) or give the ring's *normal optical
# depth* (``optical_depth``, :math:`\tau`). Light crosses a tilted ring on a slant, so the blocked
# fraction is :math:`1 - e^{-\tau/\cos i}`. A thin ring seen at a steep angle can look nearly
# opaque.

for inc in (0, 60, 80):
    rings = er.RingSystem(inclination=inc, optical_depth=0.3)
    print(f"tau = 0.3, inclination {inc:2d}°: blocks {rings.effective_opacity:.1%} of the light behind it")

fig, ax = plt.subplots(figsize=(8, 4))
for tau, color in zip([0.05, 0.2, 0.5, 2.0], ["#9dc8f7", "#519ced", "#1b64be", "#0e3d7e"]):
    m = replace(model, rings=replace(model.rings, opacity=None, optical_depth=tau))
    ax.plot(time * 24, m.light_curve(time), color=color, linewidth=2, label=f"τ = {tau}")
ax.plot(time * 24, model.without_rings().light_curve(time), color="#f47230", linewidth=2, label="no rings")
ax.set_xlabel("Time from mid-transit (hours)")
ax.set_ylabel("Relative flux")
ax.legend(frameon=False, fontsize=9)
plotting._style_axes(ax)
plt.show()
