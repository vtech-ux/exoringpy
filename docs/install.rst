Installation
============

ExoRingPy needs Python 3.9 or newer, with NumPy, SciPy and Matplotlib (installed automatically).

From PyPI
---------

.. code-block:: bash

   pip install exoringpy
   pip install "exoringpy[bayes]"   # adds emcee and dynesty for MCMC / nested sampling
   pip install "exoringpy[data]"    # adds lightkurve for Kepler, K2 and TESS data

From a local copy (for development)
-----------------------------------

.. code-block:: bash

   git clone https://github.com/vtech-ux/exoringpy
   cd exoringpy
   pip install -e ".[test]"
   pytest

Optional extras
---------------

.. list-table::
   :header-rows: 1

   * - Package
     - Used for
   * - ``lightkurve``
     - Downloading Kepler, K2 and TESS light curves (``pip install -e ".[data]"``)
   * - ``batman-package``, ``pyppluss``
     - Running the cross-validation benchmarks
   * - Pillow / ffmpeg
     - Saving animations as GIF / MP4

Check it works
--------------

.. code-block:: python

   >>> import exoringpy as er
   >>> model = er.TransitModel(rings=er.RingSystem())
   >>> round(float(model.light_curve(0.0)), 5)
   0.97865
