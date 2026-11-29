Installation
============

Requirements
------------

- Python 3.11 or newer
- `NumPy <https://numpy.org>`_
- `pandas <https://pandas.pydata.org>`_
- `scipy <https://scipy.org>`_

From PyPI
---------

.. code-block:: bash

   pip install fips

Optional extras
~~~~~~~~~~~~~~~

.. code-block:: bash

   # Plotting (plot_comparison): matplotlib
   pip install "fips[viz]"

   # Vector.to_xarray: xarray
   pip install "fips[xarray]"

   # Posterior.to_inference_data: ArviZ 1.1 (Python 3.12+)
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
