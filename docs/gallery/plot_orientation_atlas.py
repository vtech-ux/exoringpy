"""
Orientation atlas
=================

How ring inclination (rows) and position angle (columns) change both the silhouette and the
light curve. Each panel's inset curve shows the transit, in blue, against the same planet without
rings, in orange.
"""

from dataclasses import replace

import matplotlib.pyplot as plt

import exoringpy as er
from exoringpy import plotting

base = er.TransitModel(
    planet=er.Planet(radius=0.1),
    orbit=er.Orbit(period=120, semi_major_axis=90, impact_parameter=0.4),
    rings=er.RingSystem(inner_radius=1.3, outer_radius=2.4, opacity=0.8),
)
inclinations = [20, 60, 80]
angles = [0, 30, 60]
time = base.time_grid(400)
plain = base.without_rings().light_curve(time)

fig, axes = plt.subplots(len(inclinations), len(angles), figsize=(10, 7.5))
for i, inc in enumerate(inclinations):
    for j, pa in enumerate(angles):
        ax = axes[i, j]
        m = replace(base, rings=replace(base.rings, inclination=inc, position_angle=pa))
        plotting.draw_sky(m, 0.0, 0.4, ax=ax, star_resolution=200, xlim=(-1.1, 1.1))
        inset = ax.inset_axes([0.05, 0.03, 0.9, 0.3])
        inset.plot(time, plain, color=plotting.PLAIN, linewidth=1.2)
        inset.plot(time, m.light_curve(time), color=plotting.RINGED, linewidth=1.5)
        inset.set_axis_off()
        ax.set_title(f"inclination {inc}°, angle {pa}°", fontsize=9)
plt.tight_layout()
plt.show()
