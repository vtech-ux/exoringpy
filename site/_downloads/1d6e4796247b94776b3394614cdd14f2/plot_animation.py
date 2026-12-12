"""
Animated transit
================

A split-screen animation: the ringed planet crosses the limb-darkened star (top) while its light
curve is traced out (bottom). Use the controls to step through it frame by frame.
"""

import exoringpy as er
from exoringpy import plotting

model = er.TransitModel(
    planet=er.Planet(radius=0.08, oblateness=0.06),
    orbit=er.Orbit(period=120, semi_major_axis=90, impact_parameter=0.35),
    rings=er.RingSystem(inner_radius=1.2, outer_radius=2.3, inclination=70, position_angle=30, opacity=0.8),
)
anim = plotting.animate_transit(model, n_frames=60, fps=12)
