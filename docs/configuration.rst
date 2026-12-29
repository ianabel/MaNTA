Configuration
=============

There are two ways to configure a run:

* a **TOML file** given to the ``MaNTA`` binary, described here and read by
  ``runManta`` in ``MaNTA.cpp``;
* a **Python dict** passed to ``Runner.configure``, read by ``PyRunner.cpp``.

They are the **same set of keys**, declared once in ``ConfigSchema.cpp`` and read
by both through ``loadSolverConfig``. A key has the same name, the same type and
the same default whichever way it arrives. The few places the two surfaces still
differ are deliberate, and are listed in :ref:`config-divergences` below.

``build/MaNTA --list-options`` prints the current schema — every key, its type, its
default and a line of description — straight from the table this page is written
from.

A minimal file
--------------

.. code-block:: toml

   [configuration]

   TransportSystem = "LinearDiffusion"

   PolynomialDegree = 3
   GridSize = 30
   LowerBoundary = -1.0
   UpperBoundary =  1.0

   t_final = 1.0
   delta_t = 0.1

   RelativeTolerance = 1.0e-3
   AbsoluteTolerance = 1.0e-3

   [DiffusionProblem]

   Kappa = 1.0
   SourceStrength = 3.5

``[configuration]`` is required and holds everything below. A physics case reads
its own parameters from its own table beside it — the name of that table is the
case's business, not the solver's.

.. note::

   **An unknown key in** ``[configuration]`` **is an error**, and the message
   names the nearest key in the schema::

      ERROR: Unknown configuration key 'Superconvergnet'. Did you mean 'Superconvergent'?

   That sweep covers ``[configuration]`` only. A physics case's own table is the
   case's business and is not checked against anything.

   A missing required key is an error too, and every one missing is reported in
   the same message rather than one per run.

Problem definition
------------------

.. list-table::
   :header-rows: 1
   :widths: 26 12 62

   * - Key
     - Default
     - Meaning
   * - ``TransportSystem``
     - *required, file only*
     - Name of the physics case to instantiate, as registered by
       ``REGISTER_PHYSICS_IMPL``. An unrecognised name is an error. A ``Runner``
       is built with the case instead, as an object or a registered name, so
       passing this key to ``configure`` is an error rather than being ignored.
   * - ``PhysicsPlugins``
     - ``[]``, *file only*
     - Shared objects to ``dlopen`` before instantiating, for cases built
       outside this tree. See :doc:`out_of_tree`.
   * - ``PythonModule``
     - ``""``
     - Module the ``manta`` command imports before the run, for the physics
       cases it registers. The solver itself does not read it. See
       :doc:`out_of_tree`.
   * - ``PythonModuleFile``, ``PythonModuleName``
     - ``""``
     - The same by file: a ``.py`` path, resolved beside the config file, and the
       name to import it under, which defaults to the file's stem.
   * - ``PolynomialDegree``
     - *required*
     - The degree :math:`k` of the per-cell polynomial basis; each field carries
       :math:`k+1` coefficients per cell. ``Superconvergent`` requires
       :math:`k \ge 1`.
   * - ``GridSize``
     - *required*
     - Number of cells. Required unless ``GridPoints`` is given or the run is a
       restart; see :ref:`restarting` for what giving it on a restart does.
   * - ``LowerBoundary``, ``UpperBoundary``
     - *required*
     - The ends of the domain. Required unless ``GridPoints`` is given or the
       run is a restart, both of which supply the cell boundaries themselves.
   * - ``GridPoints``
     - ``[]``
     - Explicit cell boundaries, as an array. Supersedes ``LowerBoundary``,
       ``UpperBoundary`` and ``GridSize``.
   * - ``zeroFlux``
     - ``false``
     - What a **Neumann** boundary condition constrains: with this off the case's
       boundary value is imposed on the gradient :math:`q` (zero-gradient), with
       it on it is imposed on the flux :math:`\sigma` (zero-flux). Dirichlet
       boundaries are unaffected either way. It is a *global* flag, and it is now
       implemented as one: a Neumann end is assembled as a
       :ref:`mixed condition <mixed-boundaries>` with :math:`d = 1` when it is set
       and :math:`b = 1` when it is not, so the per-variable, per-end version of
       the same choice is available to a case through its own spec.
   * - ``AdaptEquilibrium``
     - ``false``
     - Offer the equilibrium model a safe point to move its own mesh at,
       through ``EquilibriumModel::Adapt``. The safe points are an accepted
       step at an output time and the start of a resumed steady slice; the
       model is never asked from inside a residual, a Jacobian build,
       ``IDACalcIC`` or KINSOL, so a residual and the Jacobian that linearises
       it always come from one mesh. When a model does move its mesh, the
       solver adopts the equilibrium it returns at the same state, drops
       everything built on the one it replaced, and — in a time march —
       reinitialises IDA, so the run's reported step and Jacobian counts rise.
       Off by default and never inferred from the model: a model whose own
       configuration is not adaptive is entitled to refuse when asked. Refused
       without an ``EquilibriumModel``; a ``FieldModel`` has no ``Adapt``, its
       unknowns being in the solution vector. See :ref:`native-equilibrium`.
   * - ``EquilibriumModel``
     - ``""``
     - Name of a registered equilibrium model to take the geometry from, as
       registered by ``REGISTER_EQUILIBRIUM_MODEL_IMPL`` or
       ``manta.registerEquilibriumModel``, in place of a
       ``FieldModel``: the two are refused together. It has no unknowns, so
       ``FieldCoupling`` is ``consistent`` or ``reduced`` for it, ``coupled``
       being refused, and ``auto`` chooses as :ref:`native-coupling-mode`
       describes. An unrecognised name is an error listing what *is*
       registered; ``ThetaPinchPressureBalance`` is the one in this tree. See
       :ref:`native-equilibrium`, and :ref:`field-from-python` for the dict.
   * - ``FieldCoupling``
     - ``"auto"``
     - How the ``FieldModel`` is attached. ``coupled`` puts its unknowns in the
       DAE and its derivatives in the Jacobian, and is refused for a case
       declaring no geometry derivatives. ``consistent`` runs it as a black
       box: solved to convergence at each transport state the physics is
       evaluated at, held as a cache rather than as unknowns, with no Jacobian
       coupling and no adjoint (a run asking for one is refused); a model whose
       field has a differential DOF cannot run that way. ``reduced`` runs it the
       same way and puts its response to the transport state into the Jacobian,
       so Newton converges as it does coupled, with no unknowns added, and
       solves an adjoint through its transposed response; it is refused for a
       case declaring no geometry derivatives and a field with dynamics (see
       :ref:`field-tier-1`). ``auto``
       never picks it: with the model's own unknowns to hand, ``coupled`` is the
       same Jacobian without the equilibrium solves. ``auto`` chooses from
       what the case and the model supply and what the run needs — see
       :ref:`field-coupling-mode`; for an ``EquilibriumModel``, see
       :ref:`native-coupling-mode`. Anything but ``auto`` is refused without a
       ``FieldModel`` or an ``EquilibriumModel``.
   * - ``FieldModel``
     - ``""``
     - Name of a registered magnetic-field model to couple to, as registered by
       ``REGISTER_FIELD_MODEL_IMPL``. Absent — the default — means no coupling,
       and an uncoupled run's ``.nc`` is bit-for-bit what it was before the
       feature existed. Its ``.restart.nc`` is not, by exactly one scalar:
       ``RestartData/nField`` is written on every run, and reads back as ``0``.
       An unrecognised name is an error listing what *is* registered;
       ``ThetaPinchEquilibrium`` is the one in this tree. A
       ``Runner.configure`` dict names one the same way, with the model's
       table nested under its name. See :doc:`field_coupling`.
   * - ``GradedGridBoundary``
     - ``false``
     - Grade the grid *geometrically* towards the ends of the domain instead of
       spacing cells uniformly. See :ref:`graded-meshes` — on a problem whose
       solution is singular at an end this is worth orders of magnitude at an
       unchanged cell count. Replaces ``High_Grid_Boundary``, which spaced the same
       boundary layers by a cosine rule; that spelling still works and warns, but
       **the mesh it builds has changed**.
   * - ``GradingRatio``
     - ``0.3``
     - Width ratio between neighbouring cells in a graded layer, strictly between
       0 and 1. Smaller grades harder.
   * - ``GradingCells``
     - ``0``
     - Cells in *each* graded layer; at least 2, and few enough to leave one cell
       outside them. ``0`` means a third of ``GridSize`` per layer for ``"Both"``,
       half for a single end, and never fewer than 2. It is worked out for each
       mesh built, so each ``GridLadder`` rung gets its own; a nonzero value is
       the same on every rung.
   * - ``GradingEnd``
     - ``"Both"``
     - Which end ``GradedGridBoundary`` refines into: ``"Both"``, ``"Lower"`` or
       ``"Upper"``.
   * - ``LowerBoundaryFraction``, ``UpperBoundaryFraction``
     - ``0.2``
     - The fraction of the domain at each end that is refined. Only the one
       belonging to a graded end is read, so the other may be left alone.
       ``MeshAdaptation`` reads one only when it is given, and otherwise grades
       within its sampling mesh's end cell.

.. _graded-meshes:

Grading the mesh towards the ends
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``GradedGridBoundary`` puts ``GradingCells`` cells over the layer of width
``LowerBoundaryFraction × (UpperBoundary − LowerBoundary)`` against each graded
end, each ``GradingRatio`` times the width of its inward neighbour, and spaces the
remaining cells uniformly over what is left. ``GradingEnd`` chooses which ends
get a layer; the default is both.

.. warning::

   The default, ``GradingEnd = "Both"``, is what ``High_Grid_Boundary`` meant and
   is not tuned to any particular problem — it is a boundary-layer mesh, not an
   optimised one. On Shestakov's problem, where the feature is at the lower end
   alone, the defaults at ``GridSize = 10`` give a **worse** answer than a uniform
   mesh (1.65e-02 against 4.91e-03) for two reasons worth knowing: half the graded
   cells are spent at the regular upper end, and the four remaining bulk cells no
   longer put a boundary on the source kink at :math:`x = 0.1`. Cell alignment with
   a kink is worth a factor of 4–7 on its own.

   So grading is a tool to aim, not a switch to flip. Name the end, and choose
   ``LowerBoundaryFraction`` so a cell boundary lands on any interior feature.

Grading one end, which is the configuration the measurements below were taken on:

.. code-block:: toml

   [configuration]
   GridSize = 10
   GradedGridBoundary = true
   GradingEnd = "Lower"
   GradingCells = 9              # nine cells inside the layer, one outside
   GradingRatio = 0.3
   LowerBoundaryFraction = 0.1   # the layer is the lower 10% of the domain

On ``[0, 1]`` that gives cell boundaries at 0, 6.56e-06, 2.19e-05, 7.29e-05,
2.43e-04, 8.10e-04, 2.70e-03, 9.00e-03, 0.03, 0.1, 1 — ten cells, the narrowest
against the axis and 137000 times narrower than the widest.

**The cell touching a graded end is the whole point, and its width is**

.. math::

   h_0 = \mathtt{fraction} \times (\mathtt{Upper} - \mathtt{Lower})
         \times \mathtt{GradingRatio}^{\,\mathtt{GradingCells} - 1}

Note this is *not* a pure geometric progression. That closing cell runs all the
way to the end, so it is :math:`1/(1-r)` wider than continuing the progression
would give; the first width ratio inside the layer is :math:`(1-r)/r` and every
later one is :math:`1/r`. That is what makes :math:`h_0` the clean expression
above, and it is what
``a_graded_mesh_puts_the_layer_cells_in_a_geometric_progression`` pins.

**Why bother.** On Shestakov's problem — an ``x^{4/3}`` singularity at the axis —
the error was measured to be :math:`0.0487\,h_0` and to depend on **nothing else**,
not even on the cell count, over a 4600× range of :math:`h_0` and across both
uniform and graded meshes. At a fixed 10 cells and ``PolynomialDegree = 5``, i.e.
an unchanged 60 degrees of freedom, that takes the relative error from 4.91e-03 to
3.29e-07: a factor of **14900**, for 1.5× the physics evaluations. For comparison,
*quadrupling* the budget to 40 uniform cells buys 4.0×. Redistributing cells is
worth far more here than adding them. ``MESH-REFINEMENT.md`` has the measurements.

.. note::

   **This replaced** ``High_Grid_Boundary``, which put a cosine-spaced layer
   against each end. That spelling is a deprecated alias of
   ``GradedGridBoundary`` and still loads, keeping its layer widths and its
   one-third-of-the-cells-per-layer split — but the cells *inside* each layer are
   now spaced geometrically, so **a file that used it will produce a different
   answer than it did before**. The run says so at ``WARNING``. Give
   ``GridPoints`` to reproduce a specific old mesh exactly.

Three things to expect:

* **A polynomial degree of about 4 or more is a prerequisite.** At ``k = 2`` the
  law above breaks once :math:`h_0` is small — an 11× reduction bought 1.19× —
  because the cells that are *not* the innermost stop resolving the singularity
  well enough to stay negligible.
* **A time-marching run's ceiling is the time integrator, not the
  discretisation.** From about :math:`h_0 / \mathrm{span} = 10^{-5}` IDA's
  corrector can fail at ``|h| = MinStepSize``, and lowering ``MinStepSize`` to
  ``1e-12`` buys about a decade. Past roughly :math:`10^{-6}` no setting gets
  through. Below about
  :math:`3 \times 10^{-8}`, ``IDACalcIC`` cannot build a consistent initial
  condition at all. A ``Newton`` or ``PseudoTransient`` steady solve does not
  have this limit: it has been run to :math:`10^{-15}`, given a steady test tight
  enough to resolve the error (:ref:`adaptivity-h0` has the measurements). A
  warning is logged past :math:`10^{-6}`, because the failure that follows points
  at IDA rather than at the mesh.
* **Grading into the upper end is slightly less exact than into the lower**, and
  irreducibly so: the boundary next to ``UpperBoundary`` is a number near it, so
  the narrowest cell's *width* is a difference of nearly equal numbers and carries
  a relative error of about :math:`\varepsilon / h_0`. It is 3e-11 at the grading
  above and only matters at far harder ones.

Time integration
----------------

.. list-table::
   :header-rows: 1
   :widths: 26 12 62

   * - Key
     - Default
     - Meaning
   * - ``t_final``
     - *required in a file*
     - Time to integrate to. Optional in a dict, where ``Runner.run(tFinal)``
       supplies it; ``Runner.run()`` with no argument uses this key and raises
       if it was not given.
   * - ``t_initial``
     - ``0.0``
     - Time the run starts at. ``tZero`` is a deprecated spelling of this and
       still works, with a warning.
   * - ``delta_t``
     - *required*
     - **The output interval, not the timestep.** The loop advances ``tout`` by
       ``delta_t`` and asks IDA for the solution there; IDA chooses its own
       internal steps and takes as many as it needs. ``delta_t`` also seeds the
       initial step guess for ``IDACalcIC``.
   * - ``RelativeTolerance``
     - ``1e-3``
     - IDA's relative tolerance. ``Relative_tolerance`` is a deprecated
       spelling of this and still works, with a warning.
   * - ``AbsoluteTolerance``
     - ``1e-3``
     - The absolute tolerance: either a single value or an array with one
       entry per variable; any other length is refused. It is the floor of
       IDA's error weights, and so of the ``"NewtonStep"`` steady test, which
       is made in them (see :ref:`steady-state-test`).
       ``Absolute_tolerance`` is a deprecated
       spelling of this and still works, with a warning.
   * - ``ErrorWeights``
     - ``"AlgebraicMax"``
     - How that absolute tolerance is applied to each class of unknown in IDA's
       error weights: ``AlgebraicMax`` (``sigma``, ``q`` and the auxiliary
       variables floored at ``RelativeTolerance`` times their largest
       magnitude on the grid), ``Pointwise``, ``AllMax``, ``Derivative``,
       ``DerivativeLocal``, ``Hybrid`` or ``HybridLocal``. See
       :ref:`error-weights`.
   * - ``MinStepSize``
     - ``1e-7``
     - Steps smaller than this end the run.
   * - ``initialTimestep``
     - ``0.0``
     - First step to attempt. Zero lets IDA pick one.
   * - ``AggressiveTimesteps``
     - ``false``
     - Let IDA grow the step by up to 10× rather than 2× between steps. Useful
       when the transient is not the interesting part, at the cost of making IDA
       more likely to overshoot and retry. ``aggressiveTimesteps`` is a
       deprecated spelling of this and still works, with a warning.
   * - ``ForceConsistentIC``
     - ``false``
     - Run ``IDACalcIC`` on a run that would otherwise skip it. A steady solve
       skips it because it discards the answer; a restart skips it because it
       resumes from a state already on the constraint manifold. **A cold
       time-marching run always runs it and this cannot turn that off** — if you
       do not care about the transient, use ``SteadyStateSolver =
       PseudoTransient`` or ``Newton`` rather than an uncorrected time march. The
       key is therefore one-directional: it only ever adds the call back. The
       case that needs it is a restart onto a *different* discretisation, which
       is projected rather than copied and so is not a consistent state. See
       :ref:`warm-starts`.
   * - ``SteadyStateSolve``
     - ``false``
     - Stop at a steady state rather than at ``t_final``, using the default
       tolerance. Note that ``SteadyStateSolver``
       alone does **not** do this — it names the method, which is only consulted
       once termination is armed.
   * - ``SteadyStateTolerance``
     - *unset*
     - The same, naming the tolerance. It is the key's **presence** that arms
       termination, not its value, on both surfaces; giving it alongside
       ``SteadyStateSolve`` simply sets the tolerance. ``Runner.run_ss()`` arms it
       whether or not either key was given, and falls back to ``1e-3``.

       What its value is compared against depends on ``SteadyStateTest``, and
       on nothing else: under ``"Residual"`` it bounds a mesh-independent
       weighted norm of the steady residual, whichever ``SteadyStateSolver``
       reaches the state — ``TimeMarch`` makes the same test at each output
       time; see :ref:`steady-merit-function`. The default test,
       ``"NewtonStep"``, does not read it: it converges to
       ``RelativeTolerance`` and ``AbsoluteTolerance`` — see
       :ref:`steady-state-test`.
   * - ``SuppressAlgebraicError``
     - on with a field, off otherwise
     - Leave ``sigma``, ``q``, ``lambda`` and the auxiliary variables out of
       IDA's local error test (``IDASetSuppressAlg``). Absent, it is on for a run
       with a ``FieldModel`` or an ``EquilibriumModel`` and off for any other.
       See :ref:`suppress-algebraic-error`.
   * - ``BoundCheck``
     - ``"Nodal"``
     - Where a variable declared ``Positive`` or ``NonNegative`` is checked
       against its bound: ``"Nodal"``, at the values the physics reads, or
       ``"WholeCell"``, also over the whole of each cell's interpolant of them.
       See :ref:`bounded-variables`.
   * - ``tau``
     - ``1.0``
     - The HDG stabilisation parameter: constant across the domain, or under
       ``tauScaling = "Diffusive"`` a dimensionless multiplier on
       :math:`\kappa/h`.
   * - ``tauScaling``
     - ``"Constant"``
     - ``"Constant"`` or ``"Diffusive"``. See :ref:`tau-scaling`.
   * - ``tauUpdate``
     - ``"Residual"``
     - Under ``"Diffusive"``, when :math:`\tau` is re-evaluated: ``"Residual"``,
       ``"ContinuationStep"`` or ``"JacobianBuild"`` (the last two for steady
       solves only). See :ref:`tau-scaling`.
   * - ``tauFloor``
     - ``1e-3``
     - Under ``"Diffusive"``, the floor on :math:`\kappa/h` as a fraction of its
       largest value on the grid. Must be positive.
   * - ``TauKappa``
     - ``"Nodal"``
     - Under ``"Diffusive"``, where :math:`\kappa` at a face comes from:
       ``"Nodal"``, the cell's :math:`\partial\hat\sigma/\partial q` at the
       nodes the physics is already evaluated at, extrapolated to the face; or
       ``"Face"``, evaluated at the face from the trace. See :ref:`tau-scaling`.

Steady solves
-------------

Read once a steady solve is armed, by ``SteadyStateSolve``,
``SteadyStateTolerance`` or ``Runner.run_ss()``. :ref:`steady-state-solver`
describes the methods, and :ref:`steady-state-test` the test that ends them.

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - Key
     - Default
     - Meaning
   * - ``SteadyStateSolver``
     - ``"PseudoTransient"``
     - How the steady state is reached: ``"PseudoTransient"``, ``"TimeMarch"``
       (integrate to it) or ``"Newton"`` (pseudo-transient with an infinite first
       step).
   * - ``SteadyStateTest``
     - ``"NewtonStep"``
     - What ends the solve: ``"NewtonStep"``, ``"Residual"``, ``"Objective"`` or
       ``"FluxBalance"``. The last two are refused under ``"TimeMarch"``.
       ``"Objective"`` needs ``solveAdjoint``, and is the default under
       ``AdaptationTarget = "Objective"``. ``"FluxBalance"`` needs
       ``FluxBalanceTolerance``: see :ref:`flux-balance`.
   * - ``SteadyStateStepTolerance``
     - ``0.33``
     - The ``"NewtonStep"`` test's threshold, in units of the run's error
       weights. Must be positive.
   * - ``PseudoTransientInitialStep``
     - ``0.0``
     - First pseudo-time step. ``0`` means ``initialTimestep``, or ``delta_t``
       if that is zero too.
   * - ``PseudoTransientMaxStep``
     - ``0.0``
     - Cap on the pseudo-time step; ``0`` means uncapped.
   * - ``PseudoTransientSERRate``
     - ``1.0``
     - Exponent on the residual ratio by which the pseudo-time step grows. Must
       not be negative.
   * - ``PseudoTransientSERFloor``
     - ``2.0``
     - Least the pseudo-time step may grow on a step that reduced the residual.
       Must not be below 1, which means no floor.
   * - ``MaxContinuationSteps``
     - ``200``
     - Continuation steps one steady solve may take before it stops. Minimum 1.
   * - ``MaxRejectedSteps``
     - ``100``
     - Rejected continuation steps a solve may take before it stops and returns
       its last accepted state, with outcome ``OutOfSteps``.
   * - ``NewtonMaxIterations``
     - ``20``
     - Newton iterations one inner solve may take. Under ``"NewtonStep"`` it caps
       the undamped solves only, a damped step being one iteration. Minimum 1.
   * - ``NewtonJacobianReuse``
     - ``1``
     - Newton iterations that may share one Jacobian factorisation. 1 is full
       Newton. See :ref:`jacobian-reuse-measurement`.
   * - ``NewtonStepTolerance``
     - ``0.0``
     - KINSOL's scaled-step stopping test; ``0`` leaves KINSOL's own default. Not
       read under ``"NewtonStep"``.
   * - ``NewtonScaling``
     - ``"Unit"``
     - KINSOL's scaling vectors: ``"Unit"`` or ``"ErrorWeights"``. Not read under
       ``"NewtonStep"``.
   * - ``BoundStepFraction``
     - ``0.9``
     - Under ``"NewtonStep"``, the largest fraction of the distance to a
       variable's bound that one Newton correction may cover. In (0, 1]; 1 turns
       the rule off. See :ref:`bounded-variables`.
   * - ``EstimateObjectiveOnFinish``
     - ``true``
     - With ``solveAdjoint``, estimate each objective and its remaining error at
       the end of each steady solve, or of a ``"TimeMarch"`` run that stops on
       its steady test. One residual, one Jacobian build and one solve.
   * - ``SteadyStateMeasureCorrection``
     - ``false``
     - Under ``"Residual"``, also measure the undamped Newton correction at the
       end of each solve, for comparing the two tests.
   * - ``SteadyStateDiagnostics``
     - ``false``
     - Report the total work a steady solve did.
   * - ``SteadyStateStepDiagnostics``
     - ``false``
     - Report each continuation step as it returns.
   * - ``DegreeLadder``
     - ``[]``
     - Intermediate polynomial degrees to solve at before ``PolynomialDegree``,
       each rung warm-starting the next. See :doc:`running`.
   * - ``GridLadder``
     - ``[]``
     - Intermediate cell counts to go with ``DegreeLadder``: the same length if
       both are given, and either may be given alone.
   * - ``GridLadderRescaling``
     - ``"None"``
     - How a ``GridLadder`` rescales a mesh given as boundaries, by
       ``GridPoints`` or a restart file. ``"None"`` refuses the ladder;
       ``"Map"`` samples the boundaries as a map from a uniform mesh.

Output
------

.. list-table::
   :header-rows: 1
   :widths: 26 12 62

   * - Key
     - Default
     - Meaning
   * - ``OutputFilename``
     - the config file's stem
     - Base name for every file the run writes. A dict has no file to take a
       name from, so this key is **required** by ``Runner.configure``.
   * - ``OutputPoints``
     - ``301``
     - Number of **spatial** points at which the solution is sampled for output.
       Independent of ``GridSize``: the solution is a polynomial per cell, so it
       can be sampled as finely as you like.
   * - ``WriteOutput``
     - ``true``
     - Write ``<stem>.nc`` and ``<stem>.restart.nc``. Turn it off for a run whose
       result is read out of the process rather than off disk — an optimisation
       sweep evaluating an objective, say.
   * - ``WriteGeometry``
     - ``true``
     - With a field or equilibrium model attached, write its geometry slots
       into that output (see :ref:`coupled-output`). Off, the model's group
       keeps the field's unknowns and its label, and the model is asked for no
       geometry on the model's behalf. It does **not** make the output grid a
       place geometry is never evaluated: a case's own ``writeDiagnostics``
       reads geometry wherever it likes, including there, through the pointwise
       provider it is handed. What makes the output grid a point set a geometry
       source must be ready for is ``WriteOutput``, and the geometry plan says
       so (see :ref:`geometry-plans`).
   * - ``GeometryOutputSlots``
     - the model's own choice
     - Which of the model's geometry slots the output carries, by name. Absent,
       each slot's own ``output`` flag decides, which is the model's answer to
       what is worth reading. An array names exactly those slots, whatever the
       model's flags say; an empty array writes none. **A slot left out is not
       asked for**: the chosen slots are what reaches
       ``EquilibriumModel::OutputGeometry``, so a model that pays to extract a
       line per slot per output point pays only for the ones that are written.
       A name no slot has is refused before the first step, with the nearest
       slot suggested.
   * - ``InitialGeometryIterations``
     - ``0``
     - How many Picard passes MaNTA may take at :math:`t_0` to make the initial
       state and the model's geometry consistent
       (see :ref:`initial-state-geometry`). Only a case that declares
       ``SystemSpec::initialStateReadsGeometry`` takes any; zero, the default,
       forms the state once on the initial equilibrium and lets the solver reach
       consistency from there. **A steady solve takes none whatever this says**,
       because it converges to the consistent state regardless, so starting
       inconsistent costs Newton iterations and never correctness. Each pass is
       a full equilibrium solve, and the loop stops early on convergence or when
       it stops contracting, with a warning. Every run of such a case prints one
       line measuring the gap the passes would be closing, which is the evidence
       for whether to pay for any.
   * - ``WriteDatFile``
     - ``false``
     - Also write the plain-text gnuplot output ``<stem>.dat``.
   * - ``WriteDebugDatFiles``
     - ``false``
     - Also write ``<stem>.dydt.dat`` and ``<stem>.res.dat``. Additionally
       requires a ``PHYSICS_DEBUG`` build (``cmake --preset debug``, or
       ``-DMANTA_PHYSICS_DEBUG=ON``).

``<stem>`` throughout is ``OutputFilename``. The two ``.dat`` options are
deliberately **not** nested under ``WriteOutput``: they are opt-in already, so a
config that asks only for ``WriteDatFile`` gets what it asked for.

Output lands in the **current working directory** whatever directory
``OutputFilename`` names — only the file-name part of it is used, so
``OutputFilename = "runs/case7"`` writes ``./case7.nc``. See :doc:`running`.

.. _restarting:

Restarting
----------

.. list-table::
   :header-rows: 1
   :widths: 26 20 54

   * - Key
     - Default
     - Meaning
   * - ``restart``
     - ``false``
     - Resume from a restart file instead of building an initial condition.
   * - ``RestartFile``
     - ``<stem>.restart.nc``
     - Which file to resume from. Unlike the output names, a path given here is
       used as it stands. With a geometry model attached, its own restart data
       is looked for beside **this** file, at the same name with ``.nc``
       replaced by ``.<model name>.nc`` (see :ref:`model-restart`).

.. note::

   On a restart the mesh is the restart file's unless the configuration gives
   a cell count:

   * **Neither** ``GridSize`` **nor** ``GridPoints``: the file's mesh, cell for
     cell, whatever its spacing. This is the way to resume on a mesh no
     configuration rule produces — one ``MeshAdaptation`` graded, say. Giving
     ``LowerBoundary``, ``UpperBoundary`` or ``GradedGridBoundary`` without a
     cell count is refused, since it would otherwise be ignored.
   * ``GridSize``: that many cells, uniform or graded as the grading keys say,
     over the file's domain unless ``LowerBoundary`` or ``UpperBoundary`` moves
     an end.
   * ``GridPoints``: exactly those boundaries.

   A mesh equal to the file's resumes on the copy path, bit for bit. A
   different one is projected onto, with a warning naming both meshes —
   including whether each is uniform, since a uniform remesh of a graded file
   has the same count and domain.

   ``PolynomialDegree`` is honoured, and is required here as on any run. The
   degree the file was written at resumes by copy; a different value resumes at
   that degree, projecting the stored state across the change and logging a
   warning. See
   :doc:`running` for what refining and coarsening each cost.

Adjoints and superconvergence
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 26 12 62

   * - Key
     - Default
     - Meaning
   * - ``solveAdjoint``
     - ``false``
     - Build the adjoint problem from the physics case and solve for
       :math:`\mathrm{d}G/\mathrm{d}p` after the forward integration. See
       :doc:`adjoints`.
   * - ``WriteAdjoints``
     - ``false``
     - Write :math:`G`, :math:`\mathrm{d}G/\mathrm{d}p` and each objective's
       adjoint state into the netCDF output at the end of the run. Requires
       ``solveAdjoint``; written only with ``WriteOutput``. See :doc:`adjoints`.
   * - ``EstimateDiscretisationError``
     - ``false``
     - With the objective estimate at the end of each steady solve, also estimate
       each objective's discretisation error and its per-cell contributions, on
       a discretisation two degrees richer over the same mesh. One physics and one
       derivative evaluation at the enriched nodes per estimate. Requires
       ``solveAdjoint`` and ``EstimateObjectiveOnFinish``, and is refused under a
       time march. See :ref:`discretisation-estimate`.
   * - ``Superconvergent``
     - ``false``
     - Switch the residual and Jacobian to the superconvergent interpolatory
       scheme. Requires :math:`k \ge 1`. See :doc:`superconvergence`. ``DegreeAdaptation`` turns this
       on; setting it to ``false`` alongside that is refused rather than
       overridden, so leave it out if you want the default.
   * - ``SteadyStateSolve``
     - ``false``
     - Run to a steady state with the default tolerance. ``SteadyStateTolerance``
       does the same and names the tolerance; either arms it, and giving both
       uses the tolerance. Without one of them a run time-marches, whatever
       ``SteadyStateSolver`` says.
   * - ``DegreeAdaptation``
     - ``false``
     - Choose the global polynomial degree by solving, estimating the error from
       :math:`u^* - u_h`, and re-solving at a higher degree. Steady solves only.
       See :ref:`degree-adaptation`.
   * - ``DegreeTolerance``
     - ``1e-6``
     - Target for ``DegreeAdaptation`` under the solution target: the estimated
       :math:`L^2` error relative to the solution's own :math:`L^2` norm, worst
       variable, floored by ``AbsoluteTolerance``. Refused under
       ``AdaptationTarget = "Objective"``, whose target is ``ObjectiveTolerance``.
   * - ``MaxPolynomialDegree``
     - ``10``
     - Ceiling on the degree ``DegreeAdaptation`` may reach. Reaching it warns
       and returns the best result available rather than failing.
   * - ``MaxDegreeIncrement``
     - ``3``
     - Most degrees a single step may add. Giorgiani's rule can ask for a large
       jump from a coarse first solve; capping it keeps the loop taking steps it
       can report on. Minimum 1 — zero would leave it re-solving a degree it is
       not allowed to raise.
   * - ``DegreeAdaptationBase``
     - ``10``
     - How much error one extra degree is assumed to buy, in
       :math:`\Delta k = \lceil \log_b(E/\epsilon) \rceil`. Between 10 and 100;
       larger is more aggressive and so asks for fewer degrees. 10 is the
       cheapest measured for either target; see :ref:`adaptivity-objective`.
   * - ``AdaptationTarget``
     - ``"Solution"``
     - What ``DegreeAdaptation`` and ``MeshAdaptation`` adapt to. ``"Solution"``:
       the degree to ``DegreeTolerance`` on :math:`u^* - u_h`. ``"Objective"``:
       the degree until every objective's estimated discretisation error is
       within the discretisation share of ``ObjectiveTolerance``, and the mesh
       graded, where the modal decay says, only if the sample does not meet that
       already. ``"Objective"``
       needs ``solveAdjoint``, turns ``EstimateDiscretisationError`` on, and makes
       ``"Objective"`` the default ``SteadyStateTest``. Refused without one of the
       two drivers. See :ref:`adaptivity-objective`.
   * - ``MeshAdaptation``
     - ``false``
     - Solve on the configured mesh, decide from the per-cell modal decay whether
       an end of the domain wants grading, regrade if so, then adapt the degree.
       Steady solves only; needs ``PolynomialDegree`` of at least 3, and implies
       ``DegreeAdaptation``. See :ref:`adaptivity-driver`.
   * - ``MeshAdaptationThreshold``
     - ``2.0``
     - How much rougher than the interior an end must look before it is graded,
       as a ratio of decay rates. Must exceed 1.
   * - ``MeshAdaptationNeighbourMargin``
     - ``0.2``
     - How much rougher than its wider neighbour an already graded end must look
       before it is graded further: neighbour / end above 1 + this. Must be
       positive.
   * - ``MeshAdaptationAttempts``
     - ``4``
     - Graded meshes that may be tried before staying on the ungraded one.
       Minimum 1.
   * - ``RebuildPhysicsOnRegrid``
     - ``false``
     - Let an adaptation driver destroy the physics case and build a new instance
       from the registry for each new mesh or degree, when the case does not
       declare that it follows a new evaluation plan in place. For cases written
       before evaluation plans; a Python case object handed to ``Runner`` cannot
       be rebuilt and is refused. See :ref:`evaluation-plans`.
   * - ``PhysicsParallelism``
     - ``1``
     - How many points the physics evaluates at once, so that a batch of M points
       takes ceil(M / N) rounds. The adaptation controllers fill each level they
       choose to the largest that costs no more rounds, and a configured level
       that leaves rounds part empty is warned about. 1 changes nothing. See
       :ref:`adaptivity-parallelism`.
   * - ``MaxPhysicsBatch``
     - ``0``
     - Most points the physics is asked for in one batched call that recurs —
       per residual, per Jacobian build, per continuation step. The adaptation
       controllers never choose or fill a level past it, and a configured level
       past it is refused before its first evaluation. 0 sets no cap. See
       :ref:`adaptivity-batch-cap`.

.. _flux-balance-config:

The flux balance
----------------

See :ref:`flux-balance` for what it measures and how far to trust it.

.. list-table::
   :header-rows: 1
   :widths: 26 12 62

   * - Key
     - Default
     - Meaning
   * - ``FluxBalanceTolerance``
     - none
     - Read by ``SteadyStateTest = "FluxBalance"``, which needs it, and refused
       under any other test. The largest relative difference allowed, at any cell
       face, between the flux that balances the source and the flux the case
       gives: a number for every variable, or an array with one each.
   * - ``FluxBalanceFloor``
     - ``0.1``
     - The least flux the difference is taken relative to, as a fraction of the
       variable's largest needed flux over the faces. In :math:`(0, 1]`.
   * - ``MeasureFluxBalance``
     - ``false``
     - Measure the balance at the end of each steady solve, whichever test ended
       it, and report it. One flux evaluation on both faces of every cell.

.. _objective-tolerance-config:

Stopping on an objective
------------------------

Read under ``SteadyStateTest = "Objective"`` and ``AdaptationTarget =
"Objective"``, both of which need ``solveAdjoint``: the objectives are the ones
the case's adjoint problem defines. The steady test spends the algebraic share
and the adaptation target the discretisation share. Under neither the three keys
are refused, since they would change nothing. See :ref:`objective-steady-test`
for the test and :ref:`adaptivity-objective` for the adaptation.

.. list-table::
   :header-rows: 1
   :widths: 26 12 62

   * - Key
     - Default
     - Meaning
   * - ``ObjectiveTolerance``
     - ``1e-3``
     - The accuracy asked of each objective :math:`G`, relative to :math:`|G|`:
       a number for every objective, or an array with one per objective. An
       array's length must be the adjoint problem's number of objectives, which
       is checked when the solve starts.
   * - ``ObjectiveAbsoluteTolerance``
     - ``0.0``
     - The floor under it, in the objective's own units, for an objective near
       zero: the tolerance is :math:`\max(\epsilon\,|G|, \epsilon_\mathrm{abs})`.
       A number or an array, as above. With no floor, an objective that is zero
       at the answer asks for an accuracy no solve resolves, and the solve ends
       ``Stalled``.
   * - ``ObjectiveBudget``
     - ``[0.5, 0.5]``
     - How the tolerance is divided between the discretisation error and the
       algebraic error, as ``[discretisation, algebraic]``: non-negative,
       summing to 1. The steady test spends the algebraic share; the
       discretisation share bounds the error of the discrete fixed point against
       the continuum, which ``EstimateDiscretisationError`` estimates and
       ``AdaptationTarget = "Objective"`` adapts to. Each needs its own share to
       be positive.

.. warning::

   **Only the named objectives are controlled.** The solve stops when they are
   converged, and anything else the run reports — the profiles themselves, a
   flux, a second quantity read off the answer — may be less converged than
   ``SteadyStateTest = "NewtonStep"`` would leave it. Name every output that
   matters as an objective.

Coupling to a magnetic-field model
----------------------------------

These five are read whether or not a model is attached, and do nothing at all
without one — ``FieldModel``, under *Problem definition* above, is what turns
the coupling on.

.. list-table::
   :header-rows: 1
   :widths: 30 12 58

   * - Key
     - Default
     - Meaning
   * - ``FieldSolve``
     - ``"iterative"``
     - How the coupled Jacobian is solved. ``iterative`` is block Gauss–Seidel
       between the transport and field blocks with Irons–Tuck acceleration, at
       one transport solve per sweep. ``krylov`` is GMRES on the transport
       increment with the field eliminated, also at one transport solve per
       iteration, stopping on the same test. ``exact`` forms the Schur
       complement onto the field block, at :math:`\texttt{nField}+1` transport
       solves per Jacobian solve. Under ``FieldCoupling = "reduced"`` the same
       three solve the reduced Jacobian, ``iterative`` going on to ``krylov`` at
       its cap and ``exact`` assembling the reduced system, one transport solve
       per geometry value at every physics node -- see :ref:`field-tier-1`.
   * - ``FieldSolveTolerance``
     - ``1e-4``
     - Where the forward sweep stops: once one sweep changes the whole Newton
       increment -- transport and field -- by less than this in the run's
       error-weighted RMS norm, the norm IDA's own tests are in, where its
       Newton iteration stops at 0.33; or by less than a millionth of the
       increment when that is larger, which only ``IDACalcIC``'s first step
       reaches. Measured in IDA's terms because IDA is
       what reads the answer: see :ref:`field-solve` for what a 2-norm test, a
       looser bound and a relative one each cost. Reaching the cap escalates to the exact solve rather than
       returning an under-converged answer.
   * - ``FieldSolveAdjointTolerance``
     - ``1e-8``
     - Where the adjoint sweep stops: a relative *backward error*. The field row
       of the transposed system holds identically at every iterate, so the
       residual of the pair returned is exactly :math:`A_2^{T}\,\delta z_\psi`,
       and the sweep stops once that is below this times the norm of the
       right-hand side. Reaching the cap escalates to the exact solve.
   * - ``FieldSolveMaxSweeps``
     - ``20``
     - Sweep cap for the forward solve, and the Krylov dimension of
       ``krylov`` (restarted up to four times). Reaching it escalates -- to the
       exact solve, or under ``FieldCoupling = "reduced"`` to ``krylov`` -- and
       never returns an under-converged answer.
   * - ``FieldSolveMaxAdjointSweeps``
     - ``100``
     - The same cap for the adjoint solve. Separate, and larger, because the
       adjoint always runs at :math:`c_j = 0` where the coupling is stiffest.

.. important::

   **``FieldSolve = exact`` is a verification tool, not a slow mode.** It is what
   makes the coupled system checkable by finite-differencing the residual and
   requiring :math:`J\,\delta y = g`, and it is the oracle the iterative path is
   measured against.

   And the choice between them is a **cost** choice, never an accuracy one: the
   sweep escalates to the exact solve in both directions rather than guessing, so
   ``iterative`` can be slower than ``exact`` and can never be less accurate. On
   every fixture in this tree it *is* slower — see :doc:`field_coupling` for the
   break-even and the measured numbers.

.. The label is `config-divergences` for historical reasons: it named a section
   listing how the two readers disagreed, and docs/python.rst links to it.

.. _config-divergences:

One schema, two surfaces
------------------------

Both readers work from the same table. It is declared once, in
``ConfigSchema.cpp``, and read by ``loadSolverConfig`` (``SolverConfig.cpp``)
through a ``ConfigSource`` — ``TomlConfigSource`` for a file,
``DictConfigSource`` for a dict — after which one function,
``applySolverConfig``, applies the result to the solver. So a key has the same
name, the same type and the same default whichever surface it arrives on, and
an option cannot exist on one and not the other.

Deprecated spellings
~~~~~~~~~~~~~~~~~~~~

Two keys used to have a different name on each side, which is the sort of thing
one table prevents and two tables did not. Both old spellings still work, and
warn::

   WARNING: Configuration key 'tZero' is deprecated; use 't_initial'. Both are accepted for now.

.. list-table::
   :header-rows: 1
   :widths: 34 34 32

   * - Canonical
     - Deprecated
     - Which reader wanted it
   * - ``t_initial``
     - ``tZero``
     - ``Runner.configure``
   * - ``AggressiveTimesteps``
     - ``aggressiveTimesteps``
     - ``Runner.configure``

The keys that were renamed on both surfaces keep their old spellings in the same
way: ``Polynomial_degree``, ``Grid_size``, ``Grid_points``, ``Lower_boundary``,
``Upper_boundary``, ``Lower_Boundary_Fraction``, ``Upper_Boundary_Fraction``,
``High_Grid_Boundary`` (now ``GradedGridBoundary``), ``Relative_tolerance`` and
``Absolute_tolerance``.

Giving a key under both spellings at once is an error rather than a silent
preference for one of them.

What is still asymmetric
~~~~~~~~~~~~~~~~~~~~~~~~

Three things, all deliberate:

* ``TransportSystem`` and ``PhysicsPlugins`` select the physics case. A
  ``Runner`` is built with the case instead, so passing either to ``configure``
  is an **error naming the reason**, rather than being accepted and ignored.
* ``t_final`` is required in a config file, which has nothing else to supply the
  end time with. It is optional in a dict: ``Runner.run(tFinal)`` overrides it,
  and ``Runner.run()`` with no argument uses it — a driver legitimately runs one
  configuration to many end times.
* ``OutputFilename`` falls back to the config file's stem when it is read from a
  file, and is required in a dict, where there is no file to take a name from.

The three ``PythonModule`` keys are a fourth, smaller case: they are read by the
``manta`` command rather than by the solver, and are in the schema so that a
config file carrying them is not rejected. See :doc:`out_of_tree`.

How a bad configuration is reported
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A configuration error is an exception, not a return code:

* ``manta.run("myrun.conf")`` raises ``ValueError``;
* ``Runner.configure`` raises ``RuntimeError``, which is what it has always
  raised — a driver already catching it goes on working;
* the ``MaNTA`` binary catches the same exception, prints one line to standard
  error and exits 1.

Conditions that are not about the configuration's *contents* keep reporting as
they did. ``runManta`` — the binary, and ``manta.run`` — logs an error and
returns 1 for a config file that does not exist, a plugin that will not load, a
``TransportSystem``, ``FieldModel`` or ``EquilibriumModel`` that cannot be built,
or a restart file that will not open; that number is the
binary's exit status and ``manta.run``'s return value. ``Runner.configure``,
which has no exit status to hand back, raises ``RuntimeError`` for the restart
file too.

Finally, ``build/MaNTA --list-options`` prints the schema as it actually stands —
every key, its type, its default and a line of description. Prefer it to this
page when the two disagree, and fix the page.
