Installation
============

Requirements
------------

- Python 3.11 or newer
- `NumPy <https://numpy.org>`_ 2.0.2 or newer
- `pandas <https://pandas.pydata.org>`_ 2.2.2 or newer
- `scipy <https://scipy.org>`_ 1.13.0 or newer

From PyPI
---------

.. code-block:: bash

   pip install fips

Optional extras
~~~~~~~~~~~~~~~

.. code-block:: bash

   # Plotting (plot_comparison, plot_taylor_diagram): matplotlib
   pip install "fips[viz]"

   # Vector.to_xarray: xarray
   pip install "fips[xarray]"

   # Posterior.to_inference_data: ArviZ (Python 3.12+)
   pip install "fips[arviz]"

Development Installation
------------------------

.. code-block:: bash

   git clone https://github.com/jmineau/fips.git
   cd fips
   uv sync                    # fips, its extras, and the dev tools
   uv run pre-commit install
   uv run just quality-check

See ``CONTRIBUTING.md`` for the full workflow.
