"""ExoRingPy: model the transit light curves of ringed and oblate exoplanets.

Quick start::

    import numpy as np
    import exoringpy as er

    model = er.TransitModel(
        star=er.Star(limb_darkening="quadratic", coefficients=(0.4, 0.25)),
        planet=er.Planet(radius=0.08),
        orbit=er.Orbit(period=300, semi_major_axis=200, impact_parameter=0.3),
        rings=er.RingSystem(inner_radius=1.2, outer_radius=2.3, inclination=70,
                            position_angle=25, opacity=0.8),
    )
    time = model.time_grid(1000)
    flux = model.light_curve(time)
"""

from . import bayes
from .fitting import FitResult, compare, estimate_noise, fit, get_param, set_params
from .geometry import Occulter, Region, occulted_flux, occulted_flux_grid, project
from .lightcurve import TransitModel, light_curve
from .limb_darkening import LimbDarkening
from .models import Orbit, Planet, RingSystem, Star, projected_ring_angles

__version__ = "0.1.0"

__all__ = [
    "Star",
    "Planet",
    "RingSystem",
    "Orbit",
    "TransitModel",
    "light_curve",
    "LimbDarkening",
    "Occulter",
    "Region",
    "project",
    "occulted_flux",
    "occulted_flux_grid",
    "projected_ring_angles",
    "fit",
    "compare",
    "estimate_noise",
    "FitResult",
    "get_param",
    "set_params",
    "__version__",
]
