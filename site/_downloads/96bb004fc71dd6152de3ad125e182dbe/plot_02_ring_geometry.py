"""
Ring orientation in 3-D
=======================

Rings rarely face us head-on. Two angles describe how they look on the sky:

* **inclination**: tilt away from face-on (0 = a full circle, 90 = edge-on, an invisible line);
* **position angle**: rotation of the ring's long axis, measured from the planet's direction of
  motion.

Physically, these come from the planet's **spin obliquity** (the tilt of its axis relative to its
orbit) and the **azimuth** that axis points toward. This tutorial shows both descriptions.
"""

# %%
# Inclination controls how much ring we see
# -----------------------------------------
# The projected ring area shrinks as cos(inclination), so the extra depth fades as the rings turn
# edge-on.

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

import exoringpy as er
from exoringpy import plotting

base = er.TransitModel(
    planet=er.Planet(radius=0.08),
    orbit=er.Orbit(period=120, semi_major_axis=90, impact_parameter=0.35),
    rings=er.RingSystem(inner_radius=1.2, outer_radius=2.3, inclination=0, position_angle=30, opacity=0.8),
)
time = base.time_grid(800)
hours = time * 24

fig, ax = plt.subplots(figsize=(8, 4))
shades = ["#0e3d7e", "#1b64be", "#338ced", "#6aabf1", "#9dc8f7"]  # one hue, dark = face-on
for inc, color in zip([0, 45, 70, 85, 90], shades):
    m = replace(base, rings=replace(base.rings, inclination=inc))
    ax.plot(hours, m.light_curve(time), color=color, linewidth=2, label=f"{inc}°")
ax.set_xlabel("Time from mid-transit (hours)")
ax.set_ylabel("Relative flux")
ax.legend(title="Ring inclination", frameon=False, fontsize=9)
plotting._style_axes(ax)
plt.show()

# %%
# Position angle controls the asymmetry
# -------------------------------------
# When the planet crosses off-centre (non-zero impact parameter), rings rotated on the sky enter
# and leave the stellar disk differently. Plotting *flux(before) − flux(after)* shows the
# asymmetry directly. It vanishes for 0° and 90°, where the ring is mirror-symmetric about the
# path, and peaks in between.

dt = np.linspace(0, time.max(), 400)
fig, ax = plt.subplots(figsize=(8, 4))
for pa, color in zip([0, 15, 30, 45, 90], shades):
    m = replace(base, rings=replace(base.rings, inclination=70, position_angle=pa))
    ax.plot(dt * 24, (m.light_curve(-dt) - m.light_curve(dt)) * 1e6, color=color, linewidth=2, label=f"{pa}°")
ax.axhline(0, color="#666666", linewidth=0.8)
ax.set_xlabel("Hours from mid-transit")
ax.set_ylabel("Flux before − after (ppm)")
ax.legend(title="Position angle", frameon=False, fontsize=9)
plotting._style_axes(ax)
plt.show()

# %%
# A key physical fact
# -------------------
# If the planet crosses the star's centre (impact parameter 0), the light curve is symmetric *for
# any ring orientation*. An ellipse looks identical after a 180° rotation, and the star is round.
# Asymmetry therefore needs both tilted rings **and** an off-centre path.

central = replace(base, orbit=replace(base.orbit, impact_parameter=0.0),
                  rings=replace(base.rings, inclination=70, position_angle=30))
print("Max asymmetry for a central transit:", np.abs(central.light_curve(-dt) - central.light_curve(dt)).max())

# %%
# From spin obliquity to sky angles
# ---------------------------------
# :meth:`~exoringpy.RingSystem.from_obliquity` builds rings from their 3-D orientation. Saturn's
# obliquity is about 26.7°. The azimuth sets which way its axis leans at the moment of transit.

fig, axes = plt.subplots(1, 4, figsize=(11, 3.4))
for ax, azimuth in zip(axes, [0, 30, 60, 90]):
    rings = er.RingSystem.from_obliquity(26.7, azimuth, orbit_inclination=90,
                                         inner_radius=1.2, outer_radius=2.3, opacity=0.8)
    m = replace(base, rings=rings)
    plotting.draw_sky(m, -0.55, 0.35, ax=ax, xlim=(-0.95, -0.15))
    ax.set_ylim(-0.05, 0.75)  # zoom onto the planet
    ax.set_title(f"azimuth {azimuth}°\ninc {rings.inclination:.0f}°, PA {rings.position_angle:.0f}°", fontsize=9)
plt.tight_layout()
plt.show()
