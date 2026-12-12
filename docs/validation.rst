Validation
==========

A model is only useful if it is right. ExoRingPy is checked in four independent ways, and the
checks run automatically in the test suite (``pytest``, 45 tests) and in
``examples/benchmark.py``.

Against exact results
---------------------

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Check
     - Result
   * - Uniform star, spherical planet vs. the exact circle-overlap formula
     - max error :math:`9\times10^{-11}`
   * - Limb-darkened star vs. adaptive 2-D numerical integration
     - agreement to :math:`\lesssim 10^{-8}`
   * - Ring areas: face-on formula, :math:`\cos\theta` scaling, Monte Carlo unions
     - exact / within Monte Carlo noise
   * - Edge-on rings block nothing; aligned rings or central transits give symmetric curves
     - exact to :math:`10^{-12}`
   * - Mirror symmetry :math:`(b,\psi)\to(-b,-\psi)`
     - exact to :math:`10^{-16}`

Against batman (spherical planets)
----------------------------------

`batman <https://github.com/lkreidberg/batman>`_ (Kreidberg 2015) is the standard analytic transit
code. For a spherical planet with quadratic limb darkening (2000 points), the largest difference
is **0.0064 ppm**, which is **0.00005 %** of the transit depth.

batman, written in C, is much faster for spherical planets (0.15 ms vs. about 230 ms for 2000
points). ExoRingPy is not meant to replace it for spheres. Its job is the cases batman cannot
model.

Against pyPplusS (ringed planets)
---------------------------------

`pyPplusS <https://github.com/EdanRein/pyPplusS>`_ (Rein & Ofir 2019) is an independent,
peer-reviewed code for ringed planets. We compared the two over **40 random ring systems**
(random size, tilt, rotation, opacity and impact parameter; 300 positions each):

.. list-table::
   :header-rows: 1

   * - Star
     - Worst difference
     - As % of transit depth
   * - Uniform
     - 0.0018 ppm
     - :math:`<10^{-5}` %
   * - Quadratic limb darkening, pyPplusS default precision
     - 7.9 ppm
     - 0.025 %
   * - Quadratic limb darkening, pyPplusS high precision
     - **0.13 ppm**
     - **0.00017 %**

The difference shrinks sixty-fold when pyPplusS's quadrature order is raised, so the residual at
default settings comes from pyPplusS's integration rather than from ExoRingPy. On the same
limb-darkened systems ExoRingPy ran **3.5 times faster** (3.0 s vs. 10.5 s).

Against a brute-force pixel grid
--------------------------------

An entirely separate method sums the stellar intensity over a pixel grid. As the grid is refined
it converges on the boundary-integral result: 5.2 ppm at 200² pixels, 0.37 ppm at 800², 0.075 ppm
at 1600². Extreme cases also agree within the grid's own resolution: rings wider than the star,
rings reaching inside the planet, very oblate planets, nearly edge-on rings and a planet half the
star's size.

Against real data
-----------------

The K2 transit of HIP 41378 f is fit to a reduced :math:`\chi^2` of 1.17 (see the
:doc:`real-data tutorial <auto_tutorials/plot_06_real_data>`).
