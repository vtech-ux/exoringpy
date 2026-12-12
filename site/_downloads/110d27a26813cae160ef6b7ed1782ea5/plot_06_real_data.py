"""
Real data: HIP 41378 f from K2
==============================

HIP 41378 f orbits its star every 542 days. Its transit implies a planet nearly the size of
Jupiter, but its mass is only about 12 Earth masses, giving a density like cotton candy.
Akinsanmi et al. (2020) proposed an alternative: a smaller, normal planet with large, opaque rings.

Here we download its 2015 transit from NASA's K2 mission and ask whether the data prefer rings.

.. note::
   This tutorial needs ``lightkurve`` (``pip install lightkurve``) and an internet connection.
"""

# %%
# Download and clean the light curve
# ----------------------------------
# We use the EVEREST reduction of K2 Campaign 5. We remove slow stellar and instrumental trends
# while masking the transit itself, so the transit isn't flattened away.

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import lightkurve as lk

import exoringpy as er
from exoringpy import plotting

T0 = 2353.91  # mid-transit, BKJD = BJD - 2454833 (Vanderburg et al. 2016)
search = lk.search_lightcurve("HIP 41378", mission="K2", campaign=5, author="EVEREST")
lc = search[0].download().remove_nans().normalize()
window = (lc.time.value > T0 - 1.5) & (lc.time.value < T0 + 1.5)
lc = lc.flatten(window_length=301, mask=np.abs(lc.time.value - T0) < 0.7)[window]
t, f = lc.time.value, lc.flux.value
oot = np.abs(t - T0) > 0.5
sigma = 1.4826 * np.median(np.abs(f[oot] - np.median(f[oot])))
print(f"{t.size} points; per-point noise ≈ {sigma * 1e6:.0f} ppm")

# %%
# Fit a plain planet
# ------------------
# K2 summed light over 29.4-minute exposures, so the model is averaged the same way
# (``supersample``). After a first fit we clip 5σ outliers and fit again.

base = er.TransitModel(
    star=er.Star(radius=1.3, coefficients=(0.35, 0.25)),
    planet=er.Planet(radius=0.065),
    orbit=er.Orbit(period=542.08, semi_major_axis=230, impact_parameter=0.2, t0=T0),
    supersample=15, exposure_time=29.4 / 60 / 24,
)
plain = er.fit(base, t, f, sigma, free=["rp", "b", "t0", "a"])
keep = np.abs(f - plain.model.light_curve(t)) < 5 * sigma
t, f = t[keep], f[keep]
plain = er.fit(plain.model, t, f, sigma, free=["rp", "b", "t0", "a"])
print(plain.summary())

# %%
# Fit a ringed planet
# -------------------
# Start from a planet 60% as large, surrounded by opaque rings, and let the ring size and
# orientation float.

start = replace(plain.model, planet=replace(plain.model.planet, radius=plain.model.planet.radius * 0.6),
                rings=er.RingSystem(inner_radius=1.1, outer_radius=2.5, inclination=75, position_angle=10, opacity=1.0))
ringed = er.fit(start, t, f, sigma, free={
    "rp": (0.01, 0.15), "b": (0, 1), "t0": (T0 - 0.2, T0 + 0.2), "a": (50, 600),
    "r_out": (1.3, 6), "ring_inc": (0, 89), "ring_pa": (-90, 90)})
print(ringed.summary())
print(er.compare(plain, ringed))

# %%
# Compare the fits
# ----------------

tm = np.linspace(t.min(), t.max(), 1500)
fig, ax = plt.subplots(figsize=(8, 4))
ax.errorbar((t - T0) * 24, f, yerr=sigma, fmt="o", ms=2.5, color="#666666", alpha=0.5, elinewidth=0.6, label="K2 data")
ax.plot((tm - T0) * 24, plain.model.light_curve(tm), color="#f47230", linewidth=2, label="Plain planet")
ax.plot((tm - T0) * 24, ringed.model.light_curve(tm), color="#257de0", linewidth=2, linestyle="--", label="Ringed planet")
ax.set_xlabel("Time from mid-transit (hours)")
ax.set_ylabel("Relative flux")
ax.legend(frameon=False, fontsize=9)
plotting._style_axes(ax)
plt.show()

# %%
# What this tells us
# ------------------
# Both models fit the K2 transit almost equally well: their χ² values differ by less than one. The
# ringed fit found a planet about half the size surrounded by a nearly face-on ring, which is
# exactly the degeneracy that makes super-puffs ambiguous. Because the rings add parameters
# without improving the fit, the BIC favours the simpler, ring-free planet. **K2's precision
# cannot distinguish the two hypotheses for this transit.** That agrees with the published
# analysis, and it is why higher-precision observations matter.
