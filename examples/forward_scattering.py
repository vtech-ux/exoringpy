"""Forward scattering: dusty rings brighten the star slightly just outside the transit.

Compares a dusty ring (strongly forward-scattering grains) with an identical non-scattering ring.
Run:  python examples/forward_scattering.py
"""

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import exoringpy as er
from exoringpy import plotting

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

rings = er.RingSystem(
    inner_radius=1.3, outer_radius=3.0, inclination=60, opacity=0.4,
    scattering_albedo=0.5, phase_function="diffraction", particle_radius=30.0, wavelength=0.6,
)
dusty = er.TransitModel(
    planet=er.Planet(radius=0.1),
    orbit=er.Orbit(period=60, semi_major_axis=40, impact_parameter=0.2),
    rings=rings,
)
dark = replace(dusty, rings=replace(rings, scattering_albedo=0.0))

t = dusty.time_grid(2000, padding=1.0)
hours = (t - dusty.orbit.t0) * 24
fig, ax = plt.subplots(figsize=(8, 4))
bright = (dusty.light_curve(t) - 1) * 1e6
ax.plot(hours, (dark.light_curve(t) - 1) * 1e6, color=plotting.PLAIN, linewidth=2, label="Non-scattering ring")
ax.plot(hours, bright, color=plotting.RINGED, linewidth=2, label="Dusty, forward-scattering ring")
ax.set_ylim(-0.6 * bright.max(), 1.2 * bright.max())  # the transit dips run off the bottom
ax.set_xlabel("Time from mid-transit (hours)")
ax.set_ylabel("Flux change (ppm)")
ax.set_title("Zoom on the transit edges: scattering adds bright 'horns'", loc="left", fontsize=11, color=plotting.TEXT)
ax.legend(frameon=False, fontsize=9, loc="lower right")
plotting._style_axes(ax)
fig.tight_layout()
fig.savefig(OUT / "forward_scattering.png", dpi=150)
print(f"Peak brightening just outside transit: {bright.max():.1f} ppm.  Saved {OUT / 'forward_scattering.png'}")
