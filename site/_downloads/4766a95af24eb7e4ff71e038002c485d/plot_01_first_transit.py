"""
Your first ringed transit
=========================

In this tutorial you build a star, a planet, a ring system and an orbit, compute the transit light
curve, and see exactly what the rings change.

ExoRingPy measures sky lengths in **stellar radii**, ring sizes in **planet radii**, angles in
**degrees** and time in **days**.
"""

# %%
# Build the system
# ----------------
# A :class:`~exoringpy.TransitModel` bundles four components. Here the planet is 8% of the star's
# radius. Its rings run from 1.2 to 2.3 planet radii, like Saturn's main rings. They are tilted
# 70 degrees from face-on and rotated 30 degrees on the sky.

import matplotlib.pyplot as plt
import numpy as np

import exoringpy as er
from exoringpy import plotting

model = er.TransitModel(
    star=er.Star(limb_darkening="quadratic", coefficients=(0.4, 0.25)),
    planet=er.Planet(radius=0.08),
    orbit=er.Orbit(period=120, semi_major_axis=90, impact_parameter=0.35),
    rings=er.RingSystem(inner_radius=1.2, outer_radius=2.3, inclination=70, position_angle=30, opacity=0.8),
)

# %%
# Compute the light curve
# -----------------------
# :meth:`~exoringpy.TransitModel.time_grid` gives evenly spaced times covering the whole transit.
# :meth:`~exoringpy.TransitModel.light_curve` returns the star's brightness, normalised so that
# 1 means "nothing blocked".

time = model.time_grid(1000)
flux = model.light_curve(time)
print(f"Deepest point: {1 - flux.min():.4%} of the starlight is blocked")

# %%
# See it
# ------
# :func:`~exoringpy.plotting.plot_transit` draws the sky (top) at a chosen moment and the light
# curve (bottom). The orange curve is the *same planet without rings*, for comparison.

fig = plotting.plot_transit(model, t_now=-0.12)
plt.show()

# %%
# What the rings add
# ------------------
# Subtracting the ring-free light curve isolates the rings' signal. Notice it is **not
# symmetric**: the tilted rings enter and leave the star at different rates. A spherical planet can
# never do that.

fig, axes = plotting.plot_comparison(model)
plt.show()

# %%
# Measure the asymmetry
# ---------------------
# Compare the flux at equal times before and after mid-transit. For a sphere this difference is
# exactly zero.

dt = np.linspace(0, 0.25, 200)
asymmetry = model.light_curve(-dt) - model.light_curve(dt)
plain_asymmetry = model.without_rings().light_curve(-dt) - model.without_rings().light_curve(dt)
print(f"Largest before/after difference with rings:    {np.abs(asymmetry).max() * 1e6:.0f} ppm")
print(f"Largest before/after difference without rings: {np.abs(plain_asymmetry).max() * 1e6:.0f} ppm")

# %%
# Next, :doc:`plot_02_ring_geometry` explores how ring orientation shapes the light curve.
