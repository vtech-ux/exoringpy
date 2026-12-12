"""
Ring detection threshold
========================

An injection-recovery experiment: simulate noisy observations of a ringed planet at several noise
levels, fit ringed and ring-free models to each, and record how often the BIC *strongly*
favours rings (ΔBIC > 10). The result is a detection threshold for this kind of planet.

All points here are simulated observations.
"""

import matplotlib.pyplot as plt
import numpy as np

import exoringpy as er
from exoringpy import plotting

truth = er.TransitModel(
    planet=er.Planet(radius=0.08),
    orbit=er.Orbit(period=120, semi_major_axis=90, impact_parameter=0.35),
    rings=er.RingSystem(inner_radius=1.2, outer_radius=2.3, inclination=70, position_angle=30, opacity=0.8),
)
time = truth.time_grid(250)
clean = truth.light_curve(time)
rng = np.random.default_rng(2026)

noise_ppm = [100, 300, 500, 700, 1000, 2000]
trials = 8
rate = []
for sigma_ppm in noise_ppm:
    sigma = sigma_ppm * 1e-6
    hits = 0
    for _ in range(trials):
        data = clean + rng.normal(0, sigma, time.size)
        ringed = er.fit(truth, time, data, sigma, free=["rp", "b", "t0", "ring_pa", "ring_opacity"])
        plain = er.fit(truth.without_rings(), time, data, sigma, free=["rp", "b", "t0", "a"])
        hits += (plain.bic - ringed.bic) > 10
    rate.append(100 * hits / trials)
    print(f"{sigma_ppm:5d} ppm noise: rings strongly detected in {hits}/{trials} simulated observations")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(noise_ppm, rate, "o-", color=plotting.RINGED, linewidth=2, markersize=8)
ax.set_xlabel("Photometric noise per point (ppm)")
ax.set_ylabel("Strong ring detections (%)")
ax.set_title("Simulated observations, 8 per noise level", loc="left", fontsize=10, color=plotting.TEXT_2)
ax.set_ylim(-5, 105)
plotting._style_axes(ax)
plt.tight_layout()
plt.show()
