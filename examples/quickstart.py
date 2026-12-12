"""Quick start: build a ringed planet, plot its transit, and save an animation.

Run from the repository root:  python examples/quickstart.py
Figures are written to docs/images/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import exoringpy as er
from exoringpy import plotting

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

# A Saturn-like planet: rings from 1.2 to 2.3 planet radii, tilted 70 degrees from face-on
# and rotated 30 degrees on the sky, crossing the star off-centre (b = 0.35).
model = er.TransitModel(
    star=er.Star(limb_darkening="quadratic", coefficients=(0.4, 0.25)),
    planet=er.Planet(radius=0.08, oblateness=0.06),
    orbit=er.Orbit(period=120, semi_major_axis=90, impact_parameter=0.35),
    rings=er.RingSystem(inner_radius=1.2, outer_radius=2.3, inclination=70, position_angle=30, opacity=0.8),
)

time = model.time_grid(1500)
flux = model.light_curve(time)
print(f"Transit depth with rings:    {1 - flux.min():.5f}")
print(f"Transit depth without rings: {model.without_rings().depth():.5f}")

fig = plotting.plot_transit(model, t_now=model.orbit.t0 - 0.12)
fig.savefig(OUT / "transit_snapshot.png", dpi=150)
plt.close(fig)

fig, _ = plotting.plot_comparison(model)
fig.savefig(OUT / "ringed_vs_plain.png", dpi=150)
plt.close(fig)

plotting.animate_transit(model, n_frames=90, filename=str(OUT / "transit.gif"), fps=15)
print(f"Saved figures to {OUT}")
