"""
Fitting data and testing for rings
==================================

The scientific question is rarely "what does a ringed planet look like?" It is usually
"**do these data require rings?**" This tutorial simulates an observation, fits a ringed and a
ring-free model, and compares them with the Bayesian Information Criterion (BIC).
"""

# %%
# Simulate an observation
# -----------------------
# We create a ringed planet, sample it like a telescope would, and add 150 ppm of random noise.

import matplotlib.pyplot as plt
import numpy as np

import exoringpy as er
from exoringpy import plotting

truth = er.TransitModel(
    planet=er.Planet(radius=0.08),
    orbit=er.Orbit(period=120, semi_major_axis=90, impact_parameter=0.35),
    rings=er.RingSystem(inner_radius=1.2, outer_radius=2.3, inclination=70, position_angle=30, opacity=0.8),
)
rng = np.random.default_rng(1)
time = truth.time_grid(300)
sigma = 150e-6
data = truth.light_curve(time) + rng.normal(0, sigma, time.size)

# %%
# Fit both hypotheses
# -------------------
# :func:`~exoringpy.fit` adjusts the parameters you name in ``free`` and keeps the rest fixed.
# Short aliases like ``"rp"`` (planet radius) and ``"ring_pa"`` (ring position angle) save typing.
# The ring-free model gets its own freedom, including the orbital distance ``"a"``, which controls
# the transit duration.

start = er.set_params(truth, {"rp": 0.07, "ring_pa": 10, "ring_opacity": 0.5})
ringed = er.fit(start, time, data, sigma, free=["rp", "b", "t0", "ring_pa", "ring_opacity"])
plain = er.fit(truth.without_rings(), time, data, sigma, free=["rp", "b", "t0", "a"])

print("Ringed model\n" + ringed.summary())
print("\nRing-free model\n" + plain.summary())

# %%
# Which model wins?
# -----------------
# BIC = χ² + k ln(n) rewards a good fit but charges for every extra parameter. A drop of more than
# 10 is conventionally "very strong" evidence.

print(er.compare(plain, ringed))

# %%
# Look at the residuals
# ---------------------
# Statistics should always be backed by a picture. The ring-free model can't reproduce the
# asymmetric ingress and egress, leaving structure in its residuals.

fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
axes[0].errorbar(time * 24, data, yerr=sigma, fmt="o", ms=2.5, color="#666666", alpha=0.5, elinewidth=0.6, label="Simulated data")
axes[0].plot(time * 24, plain.model.light_curve(time), color="#f47230", linewidth=2, label="Best ring-free fit")
axes[0].plot(time * 24, ringed.model.light_curve(time), color="#257de0", linewidth=2, label="Best ringed fit")
axes[0].set_ylabel("Relative flux")
axes[0].legend(frameon=False, fontsize=9)
axes[1].plot(time * 24, (data - plain.model.light_curve(time)) * 1e6, "o", ms=2.5, color="#f47230", alpha=0.7)
axes[1].plot(time * 24, (data - ringed.model.light_curve(time)) * 1e6, "o", ms=2.5, color="#257de0", alpha=0.7)
axes[1].axhline(0, color="#666666", linewidth=0.8)
axes[1].set_ylabel("Residual (ppm)")
axes[1].set_xlabel("Time from mid-transit (hours)")
for ax in axes:
    plotting._style_axes(ax)
plt.tight_layout()
plt.show()

# %%
# A word of caution
# -----------------
# Ring parameters are **degenerate**: a larger, more transparent ring can look like a smaller,
# darker one, and limb darkening can mimic ring effects. Fix what you can (for example limb
# darkening from stellar models), try several starting points, and treat a single best fit with
# care. For full posterior distributions, use ExoRingPy inside an MCMC sampler such as ``emcee``.
