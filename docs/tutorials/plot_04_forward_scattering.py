"""
Forward scattering: bright "horns"
==================================

Dust grains scatter light mostly *forward*, like headlights in fog. When a dusty ring is nearly in
line with its star, some starlight is bent toward us. The star appears very slightly **brighter**
just before the transit begins and just after it ends. These are the "horns" predicted by Barnes &
Fortney (2004).
"""

# %%
# Two phase functions
# -------------------
# The *phase function* says how much light goes in each direction. ExoRingPy offers
# Henyey-Greenstein (a smooth forward lobe) and diffraction (the sharp Airy spike of large grains).

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

import exoringpy as er
from exoringpy import plotting
from exoringpy.scattering import diffraction, henyey_greenstein

theta = np.radians(np.linspace(0, 10, 500))
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.semilogy(np.degrees(theta), henyey_greenstein(theta, 0.9), color="#f47230", linewidth=2, label="Henyey-Greenstein, g = 0.9")
ax.semilogy(np.degrees(theta), diffraction(theta, 2 * np.pi * 10 / 0.6), color="#257de0", linewidth=2, label="Diffraction, 10 µm grains")
ax.set_xlabel("Scattering angle (degrees)")
ax.set_ylabel("Phase function")
ax.legend(frameon=False, fontsize=9)
plotting._style_axes(ax)
plt.show()

# %%
# The horns in a light curve
# --------------------------
# Here is a dusty ring with 30 µm grains and a scattering albedo of 0.5. The y-axis is zoomed in so
# the transit itself runs off the bottom.

rings = er.RingSystem(inner_radius=1.3, outer_radius=3.0, inclination=60, opacity=0.4,
                      scattering_albedo=0.5, phase_function="diffraction", particle_radius=30)
dusty = er.TransitModel(planet=er.Planet(radius=0.1),
                        orbit=er.Orbit(period=60, semi_major_axis=40, impact_parameter=0.2), rings=rings)
dark = replace(dusty, rings=replace(rings, scattering_albedo=0.0))

t = dusty.time_grid(1500, padding=1.0)
bright = (dusty.light_curve(t) - 1) * 1e6
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t * 24, (dark.light_curve(t) - 1) * 1e6, color="#f47230", linewidth=2, label="Non-scattering ring")
ax.plot(t * 24, bright, color="#257de0", linewidth=2, label="Dusty ring")
ax.set_ylim(-0.6 * bright.max(), 1.2 * bright.max())
ax.set_xlabel("Time from mid-transit (hours)")
ax.set_ylabel("Flux change (ppm)")
ax.legend(frameon=False, fontsize=9, loc="lower right")
plotting._style_axes(ax)
plt.show()
print(f"Peak brightening: {bright.max():.0f} ppm")

# %%
# Bigger grains, sharper horns
# ----------------------------
# Larger grains concentrate scattered light into a narrower spike. Notice that ExoRingPy averages
# the spike over the star's disk *as seen from the ring*. Treating the star as a point would
# overestimate the effect by orders of magnitude.

fig, ax = plt.subplots(figsize=(8, 4))
for size, color in zip([3, 10, 30, 100], ["#9dc8f7", "#519ced", "#1b64be", "#0e3d7e"]):
    m = replace(dusty, rings=replace(rings, particle_radius=size))
    ax.plot(t * 24, (m.light_curve(t) - 1) * 1e6, color=color, linewidth=2, label=f"{size} µm")
ax.set_ylim(-50, None)
ax.set_xlabel("Time from mid-transit (hours)")
ax.set_ylabel("Flux change (ppm)")
ax.legend(title="Grain radius", frameon=False, fontsize=9)
plotting._style_axes(ax)
plt.show()
