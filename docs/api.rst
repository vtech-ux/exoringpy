API reference
=============

.. currentmodule:: exoringpy

Building a system
-----------------

.. autosummary::
   :nosignatures:

   Star
   Planet
   RingSystem
   Orbit
   TransitModel
   light_curve
   projected_ring_angles

Fitting
-------

.. autosummary::
   :nosignatures:

   fit
   compare
   FitResult
   estimate_noise
   get_param
   set_params

Modules
-------

.. automodule:: exoringpy.models
   :members:

.. automodule:: exoringpy.lightcurve
   :members:

.. automodule:: exoringpy.geometry
   :members: project, Region, Occulter, occulted_flux, occulted_flux_grid, ProjectedShapes

.. automodule:: exoringpy.limb_darkening
   :members:

.. automodule:: exoringpy.scattering
   :members:

.. automodule:: exoringpy.fitting
   :members:

.. automodule:: exoringpy.bayes
   :members: Uniform, Normal, LogUniform, Posterior, MCMCResult, NestedResult, bayes_factor_verdict, kipping_to_quadratic, quadratic_to_kipping

.. automodule:: exoringpy.plotting
   :members:
