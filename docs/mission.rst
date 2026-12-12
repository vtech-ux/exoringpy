Mission
=======

**Make the search for ringed exoplanets open, reproducible and accessible to anyone with Python.**

Why rings
---------

Saturn's rings are the most recognizable feature in our solar system. Yet among the more than
five thousand known exoplanets, not one ring system has been confirmed. That isn't because rings
are rare. Uranus, Neptune and Jupiter all have them. It's because they are hard to see. A ring
system changes a transit light curve by a few hundred parts per million, in ways that can mimic a
larger planet, a different orbit or a different star.

Some of the strangest planets we know might be explained by rings. "Super-puffs" such as
HIP 41378 f appear to have the density of cotton candy. A smaller, ordinary planet surrounded by
wide rings would block the same light. Telling those two pictures apart is a precise, testable
question, and it needs precise, testable tools.

The gap
-------

The workhorse transit codes, such as `batman <https://github.com/lkreidberg/batman>`_, are built
for spherical planets because they must process enormous surveys quickly. Specialized ring models
exist in the research literature, but they are often hard to install, sparsely documented, or
limited to particular geometries. A student, a hobbyist or a researcher trying a quick ring
hypothesis faces a steep climb.

What ExoRingPy does
-------------------

* **Models the physics that matters**: tilted and rotated rings in 3-D, partially transparent
  ring material, oblate planets, limb-darkened stars and forward scattering by ring dust.
* **Proves its accuracy openly**: every result is checked against exact formulas, an independent
  brute-force method, and established codes (batman and pyPplusS). The tests ship with the code,
  so anyone can rerun them.
* **Connects to real data**: fit Kepler, K2 and TESS light curves and ask, with standard
  statistics, whether rings are actually required.
* **Teaches as it goes**: tutorials in the style of the scientific Python community walk from a
  first light curve to fitting real telescope observations.

Principles
----------

Open source
   MIT-licensed. Use it, modify it, build on it.

Honest about limits
   A good ring fit is not proof of rings. Ring parameters are degenerate, and the documentation
   says so wherever it matters.

Built on prior work
   ExoRingPy stands on decades of research, including Barnes & Fortney (2004), Ohta, Taruya &
   Suto (2009), Zuluaga et al. (2015), Rein & Ofir (2019) and Akinsanmi et al. (2020). Our
   contribution is an accessible, validated, well-documented tool that brings those ideas together.

Get involved
------------

Found a bug, have a target in mind, or want to add a feature? Open an issue or pull request on
`GitHub <https://github.com/vtech-ux/exoringpy>`_.
