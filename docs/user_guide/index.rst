User Guide
==========

The guide follows the order of an inversion: build the problem, solve it,
read the answer. Most problems need only the first two pages. The rest are for
problems the linear Gaussian model does not fit, and for checking the
inversion itself. :doc:`/getting_started/first_problem` solves one problem
from start to finish, and :doc:`/getting_started/terminology` defines the
words.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - If you want to
     - Read
   * - put your data, your forward operator and your covariances into a
       problem
     - :doc:`problem`
   * - read the estimate, its uncertainty, aggregates, and the diagnostics
     - :doc:`posterior`
   * - understand an error fips raised, and what to do next
     - :doc:`errors`
   * - pick a method for a problem that is not linear, has bounds, or is too
       large to factor
     - :doc:`methods`
   * - keep part of the state at or above zero
     - :doc:`bounds`, :doc:`positive`
   * - solve with a forward model that is not linear, and its Jacobian
     - :doc:`nonlinear`
   * - solve with a model that can only be run
     - :doc:`ensemble`
   * - solve a problem too large to factor, or with an adjoint model
     - :doc:`variational`
   * - choose the covariance hyperparameters from the data
     - :doc:`hyperparameters`
   * - solve on a grid of hyperparameters, and see how much the answer moves
     - :ref:`hyperparameters-grid`
   * - carry the uncertainty of those hyperparameters into the answer
     - :doc:`hierarchical`
   * - check the draws of a nonlinear, bounded or hierarchical solve
     - :doc:`diagnostics`
   * - test an inversion on data whose answer you know
     - :doc:`synthetic`
   * - see whole problems worked from start to finish
     - :doc:`examples/index`

.. toctree::
   :maxdepth: 1
   :caption: Every problem

   problem
   posterior
   errors

.. toctree::
   :maxdepth: 1
   :caption: Beyond the linear Gaussian problem

   methods
   bounds
   positive
   nonlinear
   ensemble
   variational

.. toctree::
   :maxdepth: 1
   :caption: Checking and tuning an inversion

   diagnostics
   hyperparameters
   hierarchical
   synthetic

.. toctree::
   :maxdepth: 1

   examples/index
