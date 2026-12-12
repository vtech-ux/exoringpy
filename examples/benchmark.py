"""Accuracy and speed benchmark against established codes.

1. Spherical planet vs. batman (Kreidberg 2015), the standard transit code.
2. Ringed planet vs. pyPplusS (Rein & Ofir 2019), an independent ring-transit code, over many
   random ring configurations, for a uniform and a limb-darkened star.
3. Ringed planet vs. ExoRingPy's own brute-force pixel grid.

Optional dependencies:  pip install batman-package pyppluss
Run:  python examples/benchmark.py        (writes docs/benchmark_results.json)
"""

import json
import math
import time as timer
import warnings
from pathlib import Path

import numpy as np

import exoringpy as er
from exoringpy.geometry import Occulter, occulted_flux, occulted_flux_grid
from exoringpy.limb_darkening import LimbDarkening

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "docs" / "benchmark_results.json"
results = {}
U1, U2 = 0.4, 0.25


def timed(fn, repeat=5):
    best = float("inf")
    for _ in range(repeat):
        start = timer.perf_counter()
        value = fn()
        best = min(best, timer.perf_counter() - start)
    return value, best


# ------------------------------------------------------------------ 1. batman
model = er.TransitModel(
    star=er.Star(coefficients=(U1, U2)),
    planet=er.Planet(radius=0.1),
    orbit=er.Orbit(period=10, semi_major_axis=15, impact_parameter=0.3),
)
t = model.time_grid(2000)
flux, ours = timed(lambda: model.light_curve(t))
print(f"[batman] ExoRingPy, spherical planet, {t.size} points: {ours * 1e3:.1f} ms")
try:
    import batman

    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a = 0.0, 10.0, 0.1, 15.0
    p.inc = math.degrees(math.acos(0.3 / 15.0))
    p.ecc, p.w, p.limb_dark, p.u = 0.0, 90.0, "quadratic", [U1, U2]
    bm = batman.TransitModel(p, t)
    ref, theirs = timed(lambda: bm.light_curve(p))
    diff = float(np.max(np.abs(flux - ref)))
    depth = float(1 - ref.min())
    print(f"[batman] batman: {theirs * 1e3:.2f} ms; max |difference| = {diff * 1e6:.4f} ppm "
          f"= {diff / depth * 100:.6f}% of the depth")
    results["batman"] = {"max_diff_ppm": diff * 1e6, "max_diff_percent_of_depth": diff / depth * 100,
                         "time_exoringpy_ms": ours * 1e3, "time_batman_ms": theirs * 1e3, "n_points": int(t.size)}
except ImportError:
    print("[batman] not installed - skipped (pip install batman-package)")

# ------------------------------------------------------------------ 2. pyPplusS
try:
    np.NaN, np.Inf = np.nan, np.inf  # pyPplusS predates NumPy 2 and uses removed aliases
    from pyppluss.segment_models import LC_ringed, uniform_rings

    rng = np.random.default_rng(3)
    n_systems = 40
    worst = {"uniform": 0.0, "quad_default": 0.0, "quad_precise": 0.0}
    worst_rel = {"quad_default": 0.0, "quad_precise": 0.0}
    t_ours = t_theirs = 0.0
    for _ in range(n_systems):
        rp = rng.uniform(0.03, 0.15)
        rin = rng.uniform(1.05, 2.0)
        rout = rin + rng.uniform(0.2, 2.0)
        inc, rot = rng.uniform(0, 85), rng.uniform(-90, 90)
        op, b = rng.uniform(0.2, 1.0), rng.uniform(0, 0.9)
        x = np.linspace(-1.4 - rout * rp, 1.4 + rout * rp, 300)
        y = np.full_like(x, b)
        arr = lambda v: np.full(x.size, v)
        occ = Occulter.from_bodies(er.Planet(rp), er.RingSystem(rin, rout, inc, rot, opacity=op))
        args = (arr(rp), arr(rin * rp), arr(rout * rp), x, y, math.radians(inc), math.radians(rot), op)

        ours_u = 1 - occulted_flux(occ, LimbDarkening("uniform", ()), x, y)
        worst["uniform"] = max(worst["uniform"], float(np.max(np.abs(ours_u - uniform_rings(*args)))))

        ld = LimbDarkening("quadratic", (U1, U2))
        ours_q, dt = timed(lambda: 1 - occulted_flux(occ, ld, x, y), repeat=1)
        t_ours += dt
        depth = 1 - ours_q.min()
        # pyPplusS takes quadratic coefficients in its c2 and c4 slots, flagged by a string c3.
        default, dt = timed(lambda: LC_ringed(*args, 0.0, U1, "quadratic", U2), repeat=1)
        t_theirs += dt
        precise = LC_ringed(*args, 0.0, U1, "quadratic", U2, n_center=20, n_gress=20)
        for key, ref in (("quad_default", default), ("quad_precise", precise)):
            d = float(np.max(np.abs(ours_q - ref)))
            worst[key] = max(worst[key], d)
            worst_rel[key] = max(worst_rel[key], d / depth)

    print(f"[pyPplusS] {n_systems} random ringed systems x 300 positions")
    print(f"  uniform star:              worst |diff| = {worst['uniform'] * 1e6:.4f} ppm")
    print(f"  quadratic LD, default:     worst |diff| = {worst['quad_default'] * 1e6:.3f} ppm "
          f"({worst_rel['quad_default'] * 100:.4f}% of depth)")
    print(f"  quadratic LD, order 20:    worst |diff| = {worst['quad_precise'] * 1e6:.3f} ppm "
          f"({worst_rel['quad_precise'] * 100:.5f}% of depth)")
    print(f"  time (limb-darkened, all systems): ExoRingPy {t_ours:.2f} s, pyPplusS default {t_theirs:.2f} s")
    results["pyppluss"] = {
        "n_systems": n_systems,
        "uniform_max_diff_ppm": worst["uniform"] * 1e6,
        "quadratic_default_max_diff_ppm": worst["quad_default"] * 1e6,
        "quadratic_default_max_diff_percent": worst_rel["quad_default"] * 100,
        "quadratic_precise_max_diff_ppm": worst["quad_precise"] * 1e6,
        "quadratic_precise_max_diff_percent": worst_rel["quad_precise"] * 100,
        "time_exoringpy_s": t_ours,
        "time_pyppluss_s": t_theirs,
    }
except ImportError:
    print("[pyPplusS] not installed - skipped (pip install pyppluss)")

# ------------------------------------------------------------------ 3. pixel grid
print("[grid] ringed planet: boundary method vs brute-force pixel grid")
ld = LimbDarkening("quadratic", (U1, U2))
occ = Occulter.from_bodies(er.Planet(0.08), er.RingSystem(1.2, 2.3, 70, 30, opacity=0.8))
x = np.linspace(-1.3, 1.3, 25)
y = np.full_like(x, 0.35)
fast, fast_t = timed(lambda: occulted_flux(occ, ld, x, y))
grid_rows = []
for res in (200, 400, 800, 1600):
    slow, slow_t = timed(lambda: occulted_flux_grid(occ, ld, x, y, res), repeat=1)
    d = float(np.max(np.abs(fast - slow)))
    grid_rows.append({"resolution": res, "max_diff_ppm": d * 1e6, "time_ms": slow_t * 1e3})
    print(f"  {res:5d}^2 px: {d * 1e6:8.3f} ppm  (grid {slow_t * 1e3:7.1f} ms vs boundary {fast_t * 1e3:5.1f} ms)")
results["grid"] = {"rows": grid_rows, "boundary_time_ms": fast_t * 1e3}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(results, indent=2))
print(f"Wrote {OUT}")
