"""Fit a real transit: does a ring explain it better than a plain planet?

Target: HIP 41378 f, a long-period (542-day) planet with an unusually low apparent density.  Akinsanmi
et al. (2020) showed its transit could alternatively be explained by a smaller planet with
opaque, tilted rings.  Its 2015 K2 transit (Campaign 5) is used here.

Requires:  pip install lightkurve   (downloads data from the MAST archive)
Run:       python examples/fit_real_data.py

Important caveats for interpretation:
* Ring fits are degenerate: ring size, tilt and opacity trade off against each other, against
  limb darkening and against the impact parameter.  Fix what you can (e.g. limb darkening from
  stellar models) and report uncertainties honestly.
* K2 photometry has a long cadence (29.4 min); the model is supersampled to match.
* Detrending choices change the answer.  Try several window lengths and report the spread.
"""

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import exoringpy as er
from exoringpy import plotting

try:
    import lightkurve as lk
except ImportError as exc:
    raise SystemExit("This example needs lightkurve:  pip install lightkurve") from exc

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

# Published ephemeris (Vanderburg et al. 2016; approximate, refined by the fit).
# Times in BKJD = BJD - 2454833.
T0_GUESS = 2353.91  # BKJD (BJD ~2457186.91), K2 Campaign 5 transit of planet f
PERIOD = 542.08

search = lk.search_lightcurve("HIP 41378", mission="K2", campaign=5, author="EVEREST")
if len(search) == 0:
    search = lk.search_lightcurve("HIP 41378", mission="K2", campaign=5)
lc = search[0].download().remove_nans().normalize()

window = (lc.time.value > T0_GUESS - 1.5) & (lc.time.value < T0_GUESS + 1.5)
transit_mask = np.abs(lc.time.value - T0_GUESS) < 0.7
lc = lc.flatten(window_length=301, mask=transit_mask)[window].remove_outliers(sigma_upper=4, sigma_lower=10)
t, f = lc.time.value, lc.flux.value
out_of_transit = np.abs(t - T0_GUESS) > 0.5
sigma = 1.4826 * np.median(np.abs(f[out_of_transit] - np.median(f[out_of_transit])))  # robust std
print(f"{t.size} points, noise ~ {sigma * 1e6:.0f} ppm")

star = er.Star(radius=1.3, limb_darkening="quadratic", coefficients=(0.35, 0.25))
base = er.TransitModel(
    star=star,
    planet=er.Planet(radius=0.065),
    orbit=er.Orbit(period=PERIOD, semi_major_axis=230, impact_parameter=0.2, t0=T0_GUESS),
    supersample=15,
    exposure_time=29.4 / 60 / 24,
)
plain = er.fit(base, t, f, sigma, free=["rp", "b", "t0", "a"])

# Clip outliers (cosmic rays, thruster firings) against the first fit, then refit.
keep = np.abs(f - plain.model.light_curve(t)) < 5 * sigma
print(f"Clipped {np.sum(~keep)} outliers at 5 sigma")
t, f = t[keep], f[keep]
plain = er.fit(plain.model, t, f, sigma, free=["rp", "b", "t0", "a"])
print("\nNo rings:\n" + plain.summary())

ringed_start = replace(
    plain.model,
    planet=replace(plain.model.planet, radius=plain.model.planet.radius * 0.6),
    rings=er.RingSystem(inner_radius=1.1, outer_radius=2.5, inclination=75, position_angle=10, opacity=1.0),
)
ringed = er.fit(
    ringed_start, t, f, sigma,
    free={"rp": (0.01, 0.15), "b": (0, 1), "t0": (T0_GUESS - 0.2, T0_GUESS + 0.2), "a": (50, 600),
          "r_out": (1.3, 6), "ring_inc": (0, 89), "ring_pa": (-90, 90)},
)
print("\nWith rings:\n" + ringed.summary())
print("\n" + er.compare(plain, ringed))

fig, ax = plt.subplots(figsize=(8, 4))
tm = np.linspace(t.min(), t.max(), 1500)
plotting.plot_light_curve(tm, plain.model.light_curve(tm), ax=ax, color=plotting.PLAIN, label="No rings", t0=ringed.model.orbit.t0)
plotting.plot_light_curve(tm, ringed.model.light_curve(tm), ax=ax, color=plotting.RINGED, label="Ringed", t0=ringed.model.orbit.t0)
ax.errorbar((t - ringed.model.orbit.t0) * 24, f, yerr=sigma, fmt="o", ms=2.5, color=plotting.TEXT_2, alpha=0.5,
            elinewidth=0.6, zorder=1, label="K2 data")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "hip41378f_fit.png", dpi=150)
print(f"Saved {OUT / 'hip41378f_fit.png'}")
