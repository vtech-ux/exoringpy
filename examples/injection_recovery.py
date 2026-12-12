"""Injection-recovery experiment: how much noise can we tolerate and still detect rings?

For each noise level we simulate many noisy observations of a ringed planet, fit both a ringed and
a ring-free model, and record how often the BIC strongly favours rings (delta BIC > 10).  This is
the kind of controlled experiment that turns a software project into a science project: it gives a
quantitative detection threshold.

Run:  python examples/injection_recovery.py   (takes a few minutes)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import exoringpy as er
from exoringpy import plotting

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

truth = er.TransitModel(
    star=er.Star(coefficients=(0.4, 0.25)),
    planet=er.Planet(radius=0.08),
    orbit=er.Orbit(period=120, semi_major_axis=90, impact_parameter=0.35),
    rings=er.RingSystem(inner_radius=1.2, outer_radius=2.3, inclination=70, position_angle=30, opacity=0.8),
)
time = truth.time_grid(250)
clean = truth.light_curve(time)

noise_ppm = [100, 300, 600, 1000, 1500, 2500]
trials = 12
rng = np.random.default_rng(2026)
detection_rate = []

for sigma_ppm in noise_ppm:
    sigma = sigma_ppm * 1e-6
    detected = 0
    for _ in range(trials):
        data = clean + rng.normal(0, sigma, time.size)
        ringed = er.fit(truth, time, data, sigma, free=["rp", "b", "t0", "ring_pa", "ring_opacity"])
        plain = er.fit(truth.without_rings(), time, data, sigma, free=["rp", "b", "t0", "a"])
        detected += (plain.bic - ringed.bic) > 10
    detection_rate.append(detected / trials)
    print(f"noise {sigma_ppm:5d} ppm: rings detected in {detected}/{trials} trials")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(noise_ppm, np.array(detection_rate) * 100, "o-", color=plotting.RINGED, linewidth=2, markersize=8)
ax.set_xlabel("Photometric noise per point (ppm)")
ax.set_ylabel("Trials with strong ring\ndetection (%)")
ax.set_ylim(-5, 105)
plotting._style_axes(ax)
fig.tight_layout()
fig.savefig(OUT / "injection_recovery.png", dpi=150)
print(f"Saved {OUT / 'injection_recovery.png'}")
