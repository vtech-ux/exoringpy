How it works
============

This page explains the model from the sky picture to the final number. All lengths are in units of
the stellar radius, so the star is the unit disk centred at the origin.

1. Where is the planet?
-----------------------

For a circular orbit with period :math:`P`, orbital radius :math:`a` and impact parameter
:math:`b = a\cos i`, the planet's position at time :math:`t` is

.. math::

   x = a\sin\phi,\qquad y = b\cos\phi,\qquad z = a\sin i\,\cos\phi,\qquad
   \phi = \frac{2\pi (t - t_0)}{P}.

The observer looks along :math:`+z`. The planet can only block light when :math:`z > 0`.

2. What does it look like on the sky?
-------------------------------------

A circular ring of radius :math:`R` whose plane is tilted by inclination :math:`\theta` away from
face-on appears as an ellipse with semi-axes :math:`(R,\ R\cos\theta)`. An oblate planet with
equatorial radius :math:`R_\text{eq}` and polar radius :math:`R_\text{pol}`, sharing the ring
plane, appears as an ellipse with semi-axes

.. math::

   \left(R_\text{eq},\ \sqrt{R_\text{eq}^2\cos^2\theta + R_\text{pol}^2\sin^2\theta}\right).

Everything is rotated on the sky by the position angle :math:`\psi`. If you know the planet's
spin obliquity :math:`\varepsilon` and its azimuth instead,
:func:`~exoringpy.projected_ring_angles` converts them to :math:`(\theta, \psi)`.

3. How much light does it block at each point?
----------------------------------------------

Let :math:`P` be the planet, :math:`O` the outer ring ellipse, :math:`I` the inner ring ellipse,
and :math:`o` the fraction of light the ring blocks. The opacity map on the sky is

.. math::

   \tau(\mathbf{x}) = \mathbb{1}_P + o\left(\mathbb{1}_{O\cup P} - \mathbb{1}_{I\cup P}\right).

The planet blocks everything, and the ring blocks a fraction :math:`o` wherever the planet isn't
already in the way. If the ring is described by its normal optical depth :math:`\tau_\perp`, the
slanted line of sight gives :math:`o = 1 - e^{-\tau_\perp / \cos\theta}`.

The union of two concentric ellipses is *star-shaped* about the centre, and its exact area follows
from elliptical sector areas, :math:`A(\phi) = \tfrac12 ab\arctan\!\left(\tfrac{a}{b}\tan\phi\right)`.

4. Adding up the starlight: Green's theorem
-------------------------------------------

The star is brighter at its centre than at its edge (limb darkening). Every supported law can be
written as a power series in :math:`\mu = \sqrt{1-r^2}`:

.. math::

   I(r) = \sum_k a_k \mu^{p_k}
   \quad\Longrightarrow\quad
   G(r) \equiv \int_0^r I(r')\,r'\,dr' = \sum_k a_k\,\frac{1 - \mu^{p_k+2}}{p_k+2},

so :math:`G` is known exactly. Each region from step 3 is approximated by a polygon with 512
vertices, rescaled so its area is exact. Green's theorem then turns the 2-D integral of the
intensity over the polygon into a 1-D integral around its edges:

.. math::

   \iint_\text{polygon} I\,dA
   = \sum_\text{edges} (\mathbf{p}_1 \times \mathbf{d}) \int_0^1 \frac{G\big(\min(r,1)\big)}{r^2}\,ds,
   \qquad r = |\mathbf{p}_1 + s\,\mathbf{d}|.

Where an edge lies outside the star the integrand is :math:`G(1)/r^2`, whose integral is exactly
:math:`G(1)` times the polar angle the edge sweeps. Where it lies inside, three-point
Gauss-Legendre quadrature is accurate to better than :math:`10^{-9}`. The cost is proportional
to the number of vertices, not to the number of pixels, and the calculation runs vectorised over
all time steps at once.

The normalised flux is then

.. math::

   F(t) = 1 - \frac{\sum_j w_j \iint_{R_j} I\,dA}{2\pi G(1)} + \Delta F_\text{scatter}(t),

with :math:`(w_j, R_j)` the weighted regions from step 3.

5. Forward scattering
---------------------

Ring dust scatters starlight forward. For single scattering with albedo :math:`\varpi` and phase
function :math:`P(\Theta)` (normalised to :math:`4\pi`),

.. math::

   \frac{\Delta F}{F_\star} = \varpi\, o\, A_\text{ring}\,\frac{\langle P\rangle}{4\pi D^2},

where :math:`D` is the star-planet distance. The average :math:`\langle P\rangle` is taken over
the limb-darkened stellar disk *as seen from the ring*. This matters: the diffraction spike of large
grains, :math:`P(0) = x^2` with :math:`x = 2\pi s/\lambda`, is often far narrower than the star,
and treating the star as a point would overestimate the signal by orders of magnitude.

6. Fitting and model comparison
-------------------------------

:func:`~exoringpy.fit` minimises :math:`\chi^2` with bounded least squares and estimates
uncertainties from the Jacobian. Ringed and ring-free hypotheses are compared with the Bayesian
Information Criterion, :math:`\text{BIC} = \chi^2 + k\ln n`. It penalises the extra ring
parameters, so a ring model must improve the fit enough to earn them.
