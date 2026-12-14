Installation
============

ExoRingPy is on `PyPI <https://pypi.org/project/exoringpy/>`_. Install it with pip:

.. code-block:: bash

   pip install exoringpy

It needs Python 3.9 or newer. NumPy, SciPy and Matplotlib are installed automatically.

Optional extras
---------------

Add extra features by naming them in brackets:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Command
     - Adds
   * - ``pip install "exoringpy[bayes]"``
     - ``emcee`` and ``dynesty``, for MCMC and nested sampling (:mod:`exoringpy.bayes`)
   * - ``pip install "exoringpy[data]"``
     - ``lightkurve``, for downloading Kepler, K2 and TESS light curves
   * - ``pip install "exoringpy[bayes,data]"``
     - Both of the above

Saving animations as GIFs uses Pillow, which comes with Matplotlib; MP4 files also need
`ffmpeg <https://ffmpeg.org/>`_.

Check it works
--------------

.. code-block:: python

   >>> import exoringpy as er
   >>> model = er.TransitModel(rings=er.RingSystem())
   >>> round(float(model.light_curve(0.0)), 5)
   0.97865

Upgrading
---------

.. code-block:: bash

   pip install --upgrade exoringpy

For contributors
----------------

To work on ExoRingPy itself, clone the repository and install it in editable mode with the test
dependencies:

.. code-block:: bash

   git clone https://github.com/vtech-ux/exoringpy
   cd exoringpy
   pip install -e ".[test,bayes]"
   pytest

The cross-validation tests and benchmarks also use ``batman-package`` and ``pyppluss``
(``pip install batman-package pyppluss``); those tests are skipped if they're not installed.
