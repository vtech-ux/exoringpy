:html_theme.sidebar_secondary.remove:

ExoRingPy
=========

.. raw:: html

   <div class="hero">
     <div>
       <p class="tagline">Simulate, visualize and fit the transits of <b>ringed and oblate exoplanets</b>,
       the asymmetric light curves that spherical-planet tools leave out.</p>
       <div class="buttons">
         <a class="primary" href="auto_tutorials/index.html">Start the tutorials</a>
         <a class="secondary" href="mission.html">Our mission</a>
         <a class="secondary" href="https://github.com/vtech-ux/exoringpy">GitHub</a>
       </div>
       <pre><code>pip install git+https://github.com/vtech-ux/exoringpy</code></pre>
     </div>
     <div><img src="_static/transit.gif" alt="A ringed planet crossing a limb-darkened star while its light curve is traced out"></div>
   </div>

When a spherical planet crosses its star it carves a symmetric, U-shaped dip into the star's
light. A planet with rings blocks more light, starts dimming earlier, finishes later and, when the
rings are tilted, leaves a lopsided dip with tell-tale kinks. ExoRingPy turns any star, planet, ring
system and orbit into that light curve, then helps you decide whether real data contain rings.

.. code-block:: python

   import exoringpy as er

   model = er.TransitModel(
       planet=er.Planet(radius=0.08),
       orbit=er.Orbit(period=120, semi_major_axis=90, impact_parameter=0.35),
       rings=er.RingSystem(inner_radius=1.2, outer_radius=2.3,
                           inclination=70, position_angle=30, opacity=0.8),
   )
   flux = model.light_curve(model.time_grid(1000))

.. raw:: html

   <div class="stat-row">
     <div><b>0.00005%</b><span>agreement with batman for spherical planets</span></div>
     <div><b>0.13 ppm</b><span>worst-case agreement with pyPplusS over 40 random ring systems</span></div>
     <div><b>3.5&times;</b><span>faster than pyPplusS on limb-darkened ringed transits</span></div>
     <div><b>45</b><span>automated physics and validation tests</span></div>
   </div>

   <div class="cards">
     <a class="card" href="auto_tutorials/index.html"><strong>Tutorials</strong>
       <span>Step-by-step lessons, from your first ringed transit to fitting real telescope data.</span></a>
     <a class="card" href="auto_gallery/index.html"><strong>Gallery</strong>
       <span>Animations, orientation atlases, detection limits and benchmarks, each with full code.</span></a>
     <a class="card" href="science.html"><strong>How it works</strong>
       <span>The geometry and the Green's-theorem integral that power the model.</span></a>
     <a class="card" href="validation.html"><strong>Validation</strong>
       <span>How ExoRingPy is checked against exact results and established codes.</span></a>
     <a class="card" href="api.html"><strong>API reference</strong>
       <span>Every class and function, documented.</span></a>
     <a class="card" href="install.html"><strong>Install</strong>
       <span>Get running in one command.</span></a>
   </div>

What it models
--------------

* **Ring geometry in 3-D**: tilt, sky rotation, or spin obliquity and azimuth.
* **Ring opacity**: direct, or from optical depth with the slanted line of sight.
* **Oblate planets**, alone or with rings.
* **Limb-darkened stars**: six standard laws.
* **Forward scattering** by ring dust, the faint bright "horns" around the transit.
* **Long exposures**, for Kepler, K2 and TESS cadences.
* **Fitting and model comparison**, to test whether rings are statistically required.

.. toctree::
   :hidden:
   :maxdepth: 2

   mission
   install
   auto_tutorials/index
   auto_gallery/index
   science
   validation
   api
