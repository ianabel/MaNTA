The Python interface
====================

The ``_manta`` target builds the ``manta`` package -- a pybind11 extension,
``_manta<suffix>.so``, wrapped by a thin Python layer -- into the build
directory, at ``build/python/manta/`` (:ref:`build-tree-package`). It does two
separate jobs: it drives the solver from Python, and it lets a transport system
be *written* in Python.

.. code-block:: sh

   cmake --build build --target _manta
   export PYTHONPATH=$PWD/build/python   # use the build's package in place, or
   pip install .                         # install it; then `import manta` works anywhere
   python -c "import manta; print(manta.__doc__)"

A case and its driver can live in your own repository rather than in this tree;
see :doc:`out_of_tree`.

Module contents
---------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Name
     - What it is
   * - ``manta.run(path)``
     - Run a TOML config file, exactly as the ``MaNTA`` binary would.
   * - ``manta.Runner``
     - The configure/run/inspect interface. See below.
   * - ``manta.TransportSystem``
     - Base class to subclass when writing physics in Python.
   * - ``manta.AdjointProblem``
     - Base class for an objective and its parameter derivatives.
   * - ``manta.registerPhysicsCase(name, factory)``
     - Register a Python case under a name the TOML interface can use.
   * - ``manta.physics_cases()``
     - Every case name ``manta.Runner(name)`` will accept, ascending.
   * - ``manta.load_physics_plugin(path)``
     - Load a C++ case built outside this tree, so that ``Runner(name)`` can
       reach it. The dict equivalent of the ``PhysicsPlugins`` config key.
   * - ``manta.getNodes(...)``
     - The ``k+1`` basis nodes of every cell, for a given grid and polynomial
       degree.
   * - ``manta.getPhysicsNodes(..., superconvergent=False)``
     - The positions at which fluxes and sources are evaluated: the basis
       nodes, or the ``k+2`` star nodes per cell with ``Superconvergent =
       true``. A spatial adjoint parameter takes one value at each.
   * - ``manta.getPhysicsWeights(..., superconvergent=False)``
     - One quadrature weight per point ``getPhysicsNodes`` returns, so that
       ``weights @ g`` is the objective MaNTA reports for ``g`` sampled there.

``Runner``
----------

.. code-block:: python

   import manta

   problem = MyTransportSystem()           # subclass of manta.TransportSystem
   runner = manta.Runner(problem)
   runner.configure({
       "PolynomialDegree": 3,
       "GridSize": 30,
       "LowerBoundary": 0.0,
       "UpperBoundary": 1.0,
       "delta_t": 0.1,
       "OutputFilename": "run1",
   })
   runner.run(1.0)                          # integrate to t = 1
   u = runner.getSolution(0, None)          # variable 0, at the basis nodes

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Method
     - Does
   * - ``configure(dict)``
     - Builds a **fresh** solver and applies the settings. The keys are the ones
       a config file uses — both read one schema; see :ref:`config-divergences`
       for the few deliberate exceptions.
   * - ``run(tFinal)``
     - Integrates to ``tFinal``.
   * - ``run()``
     - Integrates to the configuration's ``t_final``; an error if it had none.
   * - ``run_ss()``
     - Solves for the steady state with ``SteadyStateSolver`` (pseudo-transient
       continuation by default), stopping on ``SteadyStateTest``.
   * - ``getSolution(var, points)``
     - Variable ``var`` at the positions ``points``, or at the basis nodes if
       ``points`` is ``None``. Both arguments are required.
   * - ``getDerivative(var, points)``
     - The same for its gradient unknown :math:`q`.
   * - ``getPostprocessedSolution(var, points)``
     - The same, with :math:`u^\star` in place of :math:`u`.
   * - ``G()``
     - The objective value, without gradients: under ``Superconvergent`` the
       :math:`u^\star`-based one, which is what ``getAdjointGradients()``
       differentiates and ``objectiveEstimate()`` reports and bounds.
   * - ``getAdjointGradients()``
     - :math:`\mathrm{d}G/\mathrm{d}p`.
   * - ``solve_adjoint(g=None)``
     - Solves the adjoint at the current state from the last Jacobian build,
       without calling the physics. See :ref:`adjoint-on-demand`.
   * - ``adjoint_state(g)``, ``objective_gradient(g)``, ``objective_sensitivity(g)``
     - The adjoint state :math:`z`, the right-hand side
       :math:`\partial G/\partial y`, and :math:`\partial G/\partial \Gamma`
       for the flux and the sources, as nodal arrays.
   * - ``objectiveEstimate()``
     - What the last steady solve estimated: ``value``, ``corrected`` and
       ``uncertainty`` per objective, and with ``EstimateDiscretisationError``
       ``discretisation``, ``discretisation_per_cell``, ``x_faces`` and
       ``continuum``. See :ref:`discretisation-estimate`.
   * - ``physics_case``
     - The registered C++ case name this ``Runner`` was built from, or ``""``
       when it was handed a transport system object.

``configure`` building a fresh solver each time is load-bearing rather than
incidental: it is what makes ``Runner`` the only route that supports repeated
configure/run cycles in one process. An optimisation driver that loops over
``configure`` → ``run`` → ``getAdjointGradients`` is on the supported path.

.. note::

   ``G()`` returns the objective without the gradient, but the saving is in the
   *run*, not in ``G`` itself. With ``solveAdjoint = True`` the gradients are
   already computed by the time ``run`` returns, and ``getAdjointGradients`` only
   reads them back. To actually skip the adjoint solve, configure with
   ``solveAdjoint = False``; ``G`` then builds an adjoint problem on demand purely
   to evaluate the objective.

.. _running-cpp-cases:

Running a C++ case from Python
------------------------------

A physics case written in C++ is driven the same way, **named** rather than
constructed:

.. code-block:: python

   import manta

   runner = manta.Runner("LinearDiffusion")     # as TransportSystem = "..." would
   runner.configure({
       "Polynomial_degree": 3,
       "Grid_size": 30,
       "Lower_boundary": -1.0,
       "Upper_boundary": 1.0,
       "delta_t": 0.1,
       "OutputFilename": "run1",

       "DiffusionProblem": {                    # the case's own table
           "Kappa": 1.0,
           "Centre": 0.0,
           "SourceStrength": 3.5,
           "InitialWidth": 0.1,
       },
   })
   runner.run(1.0)

``manta.physics_cases()`` lists the names this build accepts. An unknown one is
refused by the constructor, with that list in the message, rather than at the
first ``configure``.

The name goes to the ``Runner`` rather than into the dict because
``TransportSystem`` is still an error there, as it always has been: the physics
case is chosen when the ``Runner`` is built, and a key that looked like it chose
one and did not is exactly what the configuration schema exists to prevent.

**Why the case is not handed in as an object.** A C++ case's constructor takes
the ``Grid``, and building the grid is one of the things ``configure`` does — so
there is no point at which a caller could construct the case *and* be sure it
had the mesh the run will use. Keeping the name and instantiating inside
``configure`` also means a **fresh case per** ``configure``, which is what makes
a parameter sweep work: a C++ case reads its table in its constructor, so

.. code-block:: python

   runner = manta.Runner("LinearDiffusion")
   for kappa in (0.5, 1.0, 2.0, 4.0):
       runner.configure({..., "DiffusionProblem": {"Kappa": kappa}})
       runner.run(1.0)

really does run four different problems. Instantiating once would have pinned
the first ``Kappa`` and repeated it silently.

The case's own table
~~~~~~~~~~~~~~~~~~~~

A ``.conf`` file puts the solver's keys in ``[configuration]`` and the case's own
keys in a sibling table, and the case is handed the *whole* parsed file — which
is why it says ``config.at("DiffusionProblem")``. The dict is turned back into
that shape: **any entry whose value is a dict, under a name the configuration
schema does not know, is a physics table**; everything else becomes
``[configuration]``. So a case reads the same table whichever surface drove it,
and one that reaches into ``[configuration]`` still finds it there.

That is the one place this surface is looser than the schema otherwise is, and
it is the same latitude the TOML surface already has — the unknown-key sweep
there sees ``[configuration]`` and nothing else, so a case's table is read by the
case and validated against nothing. The narrowing keeps the rest strict:

* a misspelled *solver* key is still an unknown key, with a suggestion, because
  it is not a dict;
* a schema key given a dict — ``{"Grid_size": {...}}`` — is still that key with
  the wrong type, because the name is known.

A case that dislikes its table raises from its own constructor, which reaches
Python as the ``RuntimeError`` any other configuration failure does.

Cases built out of tree
~~~~~~~~~~~~~~~~~~~~~~~

``manta.load_physics_plugin(path)`` loads a case compiled as a shared object,
which then registers itself and becomes available to ``Runner(name)``. It is the
dict equivalent of the ``PhysicsPlugins`` config key and uses the same
``RTLD_NOW | RTLD_GLOBAL``, deliberately: a plugin must behave the same however
it was loaded. Both traps in :doc:`out_of_tree` apply unchanged — compile with
the flags ``pkg-config --cflags manta`` reports, and do **not** link the plugin
against ``-lmanta``.

A field
~~~~~~~

A run with a magnetic field — a registered field or equilibrium model named in
the dict, or a ``manta.EquilibriumModel`` written in Python and handed over with
``Runner.set_equilibrium_model`` — and a case reading its geometry through
``state.geom`` are described in :ref:`field-from-python`.

Writing physics in Python
-------------------------

Subclass ``manta.TransportSystem`` and override the hooks you need — the same
names as the C++ interface described in :doc:`physics_interface`:

.. code-block:: python

   import manta
   import numpy as np

   class Diffusion(manta.TransportSystem):
       variables = [manta.Field("n", "density", "m^-3")]

       def __init__(self, kappa):
           super().__init__()          # reads the class attributes above
           self.kappa = kappa

       def LowerBoundary(self, i, t): return 0.0
       def UpperBoundary(self, i, t): return 0.0

       def SigmaFn(self, i, state, x, t):
           return self.kappa * state.q[i]

       def Sources(self, i, state, x, t):
           return 0.0

       def dSigmaFn_dq(self, i, state, x, t):
           return np.full(self.nVars, self.kappa)

       # dSigmaFn_du and the three dSources_* hooks are identically zero here,
       # so they are simply left out.

       def InitialValue(self, i, x):     return np.sin(np.pi * x)
       def InitialDerivative(self, i, x): return np.pi * np.cos(np.pi * x)

Declaring the case as data replaces assigning ``self.nVars`` and
``self.isUpperDirichlet`` after construction. Those could not be validated --
the object already existed by the time they were set -- and the boundary flags
were read uninitialised if a case forgot them. ``nVars``, ``nScalars`` and
``nAux`` are read-only properties derived from the declaration.

``manta.Field(name, description, units, lower=..., upper=...)`` takes
``manta.Dirichlet`` (the default), ``manta.Neumann``, or
``manta.Mixed(a=, b=, d=)`` per end -- see
:ref:`mixed boundary conditions <mixed-boundaries>`;
``manta.Scalar(name, ..., differential=True)`` marks a scalar whose constraint
involves the time derivative; ``manta.Aux(name, ...)`` declares an auxiliary
variable. A case whose shape depends on its configuration cannot write that at
class scope and passes a spec instead:

.. code-block:: python

   manta.TransportSystem.__init__(self, manta.numbered_spec(nVars, nAux=1))

``SigmaFn`` and ``Sources`` are required, as are ``InitialValue`` and
``InitialDerivative``, and so are ``LowerBoundary`` and ``UpperBoundary`` —
this said "only ``SigmaFn`` and ``Sources``" until a case that took it literally was tried. A case that omits the boundary hooks has
nowhere to get its boundary values from and is rejected when the solver first
asks for one, naming the hook it wants. (The base-class defaults exist for two
narrower situations: a restart, which recovers the values from the stored
profile, and ``AutodiffTransportSystem``, which reads them from its own
``uL``/``uR`` config keys.)

``aFn(i, x)`` is optional and different in kind from those: it is the
coefficient :math:`a_i(x)` on :math:`\partial_t u_i`, and the base returns
``1.0``, so a case that says nothing gets
:math:`\partial_t u - \partial_x \hat\sigma = S`. Return something else to weight
the time derivative — a cylindrical or toroidal volume element, say, where the
conserved quantity is :math:`\int a_i u_i \, \mathrm{d}x` rather than
:math:`\int u_i \, \mathrm{d}x`. It is integrated against the basis rather than
sampled, so a position-dependent :math:`a_i` is exact to the quadrature and not
to :math:`O(h^2)`.

**The derivative hooks are optional**: an absent one means that block is
identically zero, which is what the framework's zeroed output buffer already
provides. Before this, the simplest possible case had to write four functions
returning ``np.zeros(nVars)`` before it would run.

The subclass is inspected **once**, when it is first used. It can supply the
physics three ways, and mix the first two freely:

* **pointwise**, one point per call, through the hooks above;
* **one hook at a time over the whole batch**, through the batched form of a
  hook, which stands in for the pointwise ones it covers;
* **all at once**, through ``ComputePhysics`` and ``ComputePhysicsDerivatives``
  together -- the *vectorised* path, which supersedes every hook.

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - Batched hook
     - Stands in for
     - Returns
   * - ``SigmaFn_v``
     - ``SigmaFn``
     - one value per point
   * - ``Sources_v``
     - ``Sources``
     - one value per point
   * - ``AuxG_v``
     - ``AuxG``
     - one value per point
   * - ``dSigma``
     - ``dSigmaFn_du``, ``dSigmaFn_dq``, ``dSigma_dPhi``
     - a GlobalState dict
   * - ``dSources``
     - ``dSources_du``, ``dSources_dq``, ``dSources_dsigma``, ``dSources_dPhi``
     - a GlobalState dict
   * - ``AuxGPrime_v``
     - ``AuxGPrime``
     - a GlobalState dict

Each takes ``(i, states, x, t)``, ``states`` being the GlobalState dict below
and ``x`` the points. A derivative hook's dict carries every key, each slice
shaped like the states' (``(nPoints, nVars)``, ``(nPoints, nAux)``); a slice
with no entries may be left empty, and a slice of any other shape is refused by
name. ``SigmaFn`` and ``Sources`` -- and, with ``nAux > 0``, ``AuxGPrime``,
``dSources_dPhi`` and ``dSigma_dPhi`` -- are required in one form or the other
unless the case is vectorised; a missing one is reported with both of its
names, at first use. ``nScalars > 0`` adds its own hooks, in every form.

State and GlobalState
---------------------

A pointwise ``State`` is an object with named fields:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Field
     - Meaning
   * - ``s.u``
     - the variables
   * - ``s.q``
     - :math:`\partial_x u`
   * - ``s.sigma``
     - the **stored** flux, :math:`-\hat\sigma`
   * - ``s.sigmaHat``
     - the **physical** flux, what ``SigmaFn`` returned (read-only)
   * - ``s.phi``
     - the auxiliary variables
   * - ``s.scalars``
     - the global scalars
   * - ``s.udot``
     - :math:`\partial_t u`, for ``Sources`` only: zero unless some variable is
       declared with ``source_reads_time_derivatives=True``
   * - ``s.geom``
     - the geometry of an attached field or equilibrium model
       (:doc:`field_coupling`)

Each is indexable by position or by the name the case declared, and converts to
a numpy array:

.. code-block:: python

   def SigmaFn(self, i, s, x, t):
       return self.kappa * s.q["density"]     # or s.q[0]

This replaced a dict of five 1-D arrays keyed ``"Variable"``, ``"Derivative"``,
``"Flux"``, ``"Aux"``, ``"Scalars"``, so the idiom was
``state["Derivative"][0]``. That named storage rather than meaning, gave no hint
that ``"Flux"`` held the *negated* flux, turned a mistyped key into a KeyError
deep inside the first residual evaluation, and copied all five vectors on every
call — once per point, per hook.

.. warning::

   A ``State`` is a **view of solver memory**, valid only inside the call it was
   passed to. To keep values past the hook's return, copy them:
   ``np.array(s.u, copy=True)``. Keeping the view itself, or a ``np.asarray``
   view of one of its fields, reads freed memory.

   There is deliberately no way to construct one from Python.

``GlobalState`` — the batched form — is still a dict of ``(nPoints, nVars)``
arrays keyed the old way, with ``"VariableDot"`` and ``"Geometry"`` beside the
original five. That is what the vectorised and JAX paths actually
want, and the keys stay because a 2-D array of every point is a different
object from a view of one point.

.. warning::

   The ``GlobalState`` caster **transposes in both directions** — C++ stores
   ``(nVars, nPoints)`` and Python sees ``(nPoints, nVars)``. A round-trip
   therefore cannot detect a missing transpose; to check orientation, look at the
   array shape from inside a batched call.

Type stubs
----------

The package ships ``py.typed`` and two stub files, so an editor completes
``manta.`` and a type checker can see the hook signatures:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Origin
   * - ``manta/_manta.pyi``
     - **Generated** from the built extension by the ``stubs`` target. Do not
       edit -- ``stubs-check`` fails if it no longer matches what the module
       exposes, and CI runs that.
   * - ``manta/__init__.pyi``
     - Hand-written, for the Python layer stubgen cannot see: the class-level
       spec attributes and the hook signatures a case implements.

The point of the second file is that a physics case with a wrong hook signature
becomes a type error rather than a ``RuntimeError`` on the first residual
evaluation:

.. code-block:: sh

   mypy --check-untyped-defs mycase.py

``--check-untyped-defs`` is not optional here. A physics case is ordinary
unannotated Python, and mypy skips unannotated definitions without it -- which
would make the hook declarations decorative. ``mypy.ini`` in the repository has
it on and is a reasonable starting point for your own.

.. note::

   A wrong hook signature is reported **twice**: once against
   ``manta.TransportSystem``, which is the message to read, and once against
   ``manta._manta.TransportSystem``, whose signature is the C++ one and carries
   out-parameters you never write. The duplicate is unavoidable while both
   classes are in the MRO.

Scalar hooks
------------

A subclass that declares scalars implements:

.. code-block:: python

   InitialScalarValue(s)                                    -> float
   InitialScalarDerivative(s, states, states_dot, weights)  -> float
   ScalarG(s, states, states_dot, abscissae, weights, phi_boundary, t) -> float
   ScalarGPrime(states, states_dot, abscissae, weights, phi_boundary, t)
       -> (list of nScalars GlobalState dicts,   # d G_s / d state
           list of nScalars GlobalState dicts)   # d G_s / d state_dot
   dSources_dScalars(s, state, x, t)  -> vector of length nScalars

``ScalarG``, ``ScalarGPrime`` and ``dSources_dScalars`` take the same arguments as
the C++ hooks, in the same order; the last two return what C++ fills by reference.
They used to differ, because the C++ side took ``DGSoln``, a ``std::function``
test function and an ``Interval``, none of which have a Python representation --
so the trampoline was a translation layer between two interfaces that had to be
kept in step by hand. The C++ side has adopted this one.

``weights`` is one quadrature weight per node -- length ``nCells * (k+1)`` -- so
an integral over the domain is simply ``weights @ u``, and the derivative of
that integral with respect to node ``j`` is ``weights[j]``. ``phi_boundary`` is
``(k+1, 2)``, the basis functions of the first and last cells evaluated at the
two ends of the domain; because the nodes are strictly interior, this is the
only way to express a constraint on a boundary point value. ``abscissae`` gives
each node's position.

Whether a scalar is differential is part of the declaration --
``manta.Scalar("mu", differential=True)`` -- rather than an
``isScalarDifferential`` hook. ``InitialScalarDerivative`` is consulted only for
scalars declared that way.

Note that ``dSources_dScalars`` is indexed by **scalar**, not by variable.

A batched case can hand the solver the same derivative without it: in the
source dicts ``ComputePhysicsDerivatives`` returns, a ``"Scalars"`` entry of
shape ``(nPoints, nScalars)`` is :math:`\partial S_i/\partial\mu` at every
point, and the solver builds the source–scalar coupling from that. A 1-D
``"Scalars"`` -- what every derivative dict carried before -- means "not
supplied", and ``dSources_dScalars`` is then asked point by point. A ``manta.jax``
``VectorizedTransportSystem`` supplies it with nothing to write: ``jax.vmap`` of
``grad(source)`` is already per point in the unmapped scalars.
A case that implements ``ComputePhysics`` and ``ComputePhysicsDerivatives``
therefore need not define ``dSources_dScalars`` at all. Should such a case
leave the block empty, the solver stops at the first Jacobian build, saying
that it must return the block or define the method. This holds at every
coupling tier: with a field or equilibrium model the source–scalar coupling
is read from the same block.

With a field or equilibrium model attached, ``states`` carries the geometry at
the nodes (``"Geometry"``, ``(nPoints, nGeometry)``) in
``InitialScalarDerivative``, ``ScalarG`` and ``ScalarGPrime``, ``state.geom``
in ``dSources_dScalars`` has it at the point, and each ``d G_s / d state`` dict may carry a ``"Geometry"``
entry of the same shape: :math:`\partial G_s/\partial g`, the scalar rows'
coupling to the field. A dict without one reports none. A ``manta.jax``
``scalar`` that reads ``states.Geometry`` has it in its gradient already.

JAX
---

``manta.jax`` wraps the dict interface in
`equinox <https://github.com/patrick-kidger/equinox>`_ modules, so a physics
case can be written as JAX functions and have its derivatives supplied by
``jax.grad`` rather than by hand. The adapters ``MaNTA_Decorator`` and
``Physics_Decorator`` handle the conversion. A ``VectorizedTransportSystem`` is a
*vectorised* subclass in the sense above: it overrides ``ComputePhysics`` and
``ComputePhysicsDerivatives`` and is called once per batch. A
``JAXTransportSystem`` is pointwise.

It is the only part of the package that needs JAX, so it is an optional extra
rather than a dependency — ``import manta`` stays numpy-only::

   pip install manta[jax]

``manta.jax.JAXTransportSystem`` is the pointwise base class and
``manta.jax.VectorizedTransportSystem`` the batched one;
``manta.jax.JAXAdjointProblem`` supplies the objective and its parameter
derivatives.

A case writes its physics as pure functions of the parameters,
``sigma(index, state, x, t, params)``, ``source(...)`` and ``aux(...)``, and the
base classes derive every state derivative from them; ``JAXAdjointProblem``
derives the parameter ones.

A ``VectorizedTransportSystem`` case should rather write all of it as one
vector at a point:

.. code-block:: python

   def physics(self, state, x, t, params):
       ...                                  # each shared quantity once
       return jnp.concatenate([fluxes, sources, aux])   # 2 nVars + nAux values

The values are then one compiled program and the derivatives one reverse-mode
Jacobian of the whole vector, which also supplies the time-derivative block and
the scalar coupling; ``sigma``, ``source`` and ``aux`` by index are the vector's
components. Channel by channel, each hook the solver calls is compiled
separately, and a case that writes its channels as a ``lax.switch`` traces every
branch in each, which for a large case is most of its compile time and memory.

The initial hooks, ``InitialValue`` and ``InitialAuxValue``, are jitted for the
case: the solver calls them at every point, and run eagerly a ``lax.scan`` or
``fori_loop`` in them compiles on every call. A case that needs them eager sets
``jit_initial_hooks = False``. ``manta.jax.enable_compilation_cache()`` keeps the
compiled programs on disk between runs, which saves a rerun's compile.

A ``VectorizedTransportSystem`` compiles each program once per run, and together:

* **One batch shape.** A compiled program is good for one number of points. The
  solver evaluates mostly at the physics nodes, and the batches of another size
  -- the faces of ``TauKappa = "Face"``, the enriched nodes of the discretisation
  estimate -- are evaluated in calls of the physics nodes' size, padded with
  copies of their last point. A batch visited on *every residual* keeps its own
  size, since the padding would cost more than the compile it saves, and so does
  every batch of a case with spatial parameters. ``one_batch_shape = False`` on
  the class turns it off.
* **Compiled ahead.** At the first evaluation of a run the values, the derivatives
  and the scalar constraints are compiled side by side, and the time is printed
  when it passes a second. ``compile_ahead = False`` leaves each to the call that
  first needs it. The adjoint problem's programs are not among them.

Neither applies to a case that overrides ``ComputePhysics`` or
``ComputePhysicsDerivatives``. In a time march the calls that build the initial
condition come before there is a ``du/dt``; a case that declares
``source_reads_time_derivatives`` reads zero there, as the pointwise state does.

The programs take ``self.params`` as an argument, so a driver may replace it
between runs. New array values reuse the compiled programs; a changed Python
number or flag is a constant of the program and compiles it again.

Global scalar constraints are the same:

.. code-block:: python

   def scalar(self, index, states, states_dot, integrator, t, params):
       u = states.Variable[:, 0]
       mu = states.Scalars[0]
       return mu - integrator(u)          # G_0 = mu - int u dx

``states`` is the state on the basis nodes, ``integrator`` the quadrature over
them, and the return is :math:`G_s` for scalar ``index``. From it come
``ScalarG``, ``ScalarGPrime`` and the adjoint's ``dScalarG_dp``;
``dSources_dScalars`` comes from ``source``, and the adjoint's
:math:`\partial G/\partial\mu` from the objective. A case that writes
``ScalarG`` and ``ScalarGPrime`` itself goes on working — its own methods are
used — but its adjoint then has no ``params`` to differentiate, and asks for
``scalar`` or a hand-written ``dScalarG_dp`` rather than assume the constraints
ignore the parameters. Constraints that share work can be written together,
``scalars(states, states_dot, integrator, t, params)`` returning all
``nScalars`` values: ``ScalarG`` is then one evaluation for every scalar and
``ScalarGPrime`` one Jacobian, and ``scalar`` is derived from it.

Worked examples are in ``python-examples/jax-diffusion``,
``python-examples/jax-linear-diffusion`` and
``python-examples/jax-nonlinear-adjoint``.

An ``XLA_FFI`` build additionally exposes the solver itself as a JAX foreign
function, so a whole MaNTA run can sit inside a JAX computation. That path needs
jaxlib headers at build time, and is reached through ``manta.jax.FFIRunner``.
That one name is imported on demand rather than with the rest of the layer,
because the bindings it registers exist only in such a build; on any other it
raises an ``ImportError`` naming the flag, leaving the rest of ``manta.jax``
usable. ``python-examples/adjoints/jvp.py`` is the worked example.
