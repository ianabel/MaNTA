Running MaNTA, and its output
=============================

.. code-block:: sh

   build/MaNTA myproblem.conf

Output file names
-----------------

Output names default to the **stem of the configuration file**, and
``OutputFilename`` overrides that on both surfaces.

.. warning::

   Whichever name is used, the files land in the **current working directory**:
   any directory part is dropped. ``build/MaNTA runs/case7.conf`` writes
   ``./case7.nc``, not ``runs/case7.nc``, and setting
   ``OutputFilename = "out/case7"`` still writes ``./case7.nc``. Two drivers
   running in different directories under the same base name will overwrite each
   other.

A run writes:

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - File
     - When
     - Contents
   * - ``<stem>.nc``
     - ``WriteOutput``
     - The solution at every output time. See the layout below.
   * - ``<stem>.restart.nc``
     - ``WriteOutput``
     - The final state, in enough detail to resume from.
   * - ``<stem>.restart.<model>.nc``
     - ``WriteOutput``, and an ``EquilibriumModel`` that writes one
     - The equilibrium model's own restart data; see :doc:`field_coupling`.
   * - ``<stem>.dat``
     - ``WriteDatFile``
     - Plain-text columns for gnuplot.
   * - ``<stem>.dydt.dat``, ``<stem>.res.dat``
     - ``WriteDebugDatFiles`` **and** a ``PHYSICS_DEBUG`` build
     - The time derivative and the residual, for debugging.

The netCDF layout
-----------------

At the top level are the output times ``t``, the output positions ``x`` and the
scalar ``nVariables``; a ``Grid`` group holds ``CellBoundaries`` and ``PolyOrder``.

Then, **one group per variable**, named by the physics case's
``getVariableName``, each containing four fields sampled at ``OutputPoints``
positions for every output time:

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Field
     - Meaning
   * - ``u``
     - The variable itself.
   * - ``q``
     - Its derivative :math:`\partial_x u`.
   * - ``sigma``
     - The flux. Remember this is :math:`-\hat\sigma`; see
       :ref:`the sign convention <sign-convention>`.
   * - ``u_star``
     - The postprocessed solution in :math:`P_{k+1}`. Present whenever
       :math:`k \ge 1`, whether or not ``Superconvergent`` is set. See
       :doc:`superconvergence`.

Auxiliary variables are top-level variables over time and position, named by
``getAuxVarName``. Global scalars are written as time series, named by
``getScalarName``. A physics case can add
whatever else it likes through the ``initialiseDiagnostics`` and
``writeDiagnostics`` hooks, which is how derived quantities end up in the same
file.

A case that declares **outputs** gets one further group, ``Outputs`` by default
and renamed by ``SystemSpec::outputGroup``. A declared *profile* is a spatial
variable there, sampled at the same ``OutputPoints`` positions as ``u`` at
every output time; a declared *total* is a time series on ``t`` alone, one
number per slice, written beside them. They are computed from the written state
and are not in ``<stem>.restart.nc``, which carries the state they are derived
from; a restarted run recomputes them. :doc:`physics_interface` has what a case
writes.

.. _coupled-output:

What a coupled run adds
~~~~~~~~~~~~~~~~~~~~~~~

With a :doc:`field model or an equilibrium model <field_coupling>` attached, both
``<stem>.nc`` and ``<stem>.restart.nc`` gain **one further group**, named by the
model's spec (``FieldModelSpec::name``, defaulting to ``Field``), carrying:

* one **time series per field unknown**, named, described and given units by the
  spec's ``dofs`` — :math:`\psi` has no :math:`x` dependence, so it is written
  the way a global scalar is. An equilibrium model has no unknowns, and so none
  of these;
* one **spatial variable per geometry slot written**, sampled at the same
  ``OutputPoints`` positions as ``u`` at every output time — these *are*
  functions of :math:`x`, so they are written the way ``u`` is. Which of the
  spec's ``geometry`` slots are written is the model's own choice unless
  ``GeometryOutputSlots`` names them, and ``WriteGeometry = false`` writes none;
* a group attribute ``label``, the spec's name for the spatial coordinate its
  geometry is expressed against. MaNTA does not interpret it; recording it is
  what lets a reader know what the run's :math:`x` meant.

A model that declares ``writesOutput`` writes whatever else it wants into that
same group — dimensions of its own, variables on them, attributes — through its
three output hooks (:ref:`model-own-output`). Those writes go into
``<stem>.nc`` only: a restart file carries what reconstructs MaNTA's state and
nothing derived. A name colliding with a slot, a field unknown, the run's
``t`` or ``x``, or the group's ``description`` or ``label`` is refused when the
file is opened, naming both sides.

The restart file additionally records ``RestartData/nField``, which is how many
of the trailing entries of ``Y`` are :math:`\psi`. It is written on every run,
so an uncoupled file says ``nField = 0`` rather than leaving a reader to
distinguish "no field model" from "written before the field block existed"; a
file predating this is read back as zero, which is the truth about it. Resuming
a coupled run needs both the file and a config naming a ``FieldModel`` that
declares the same number of unknowns, and a mismatch is reported by name rather
than as an ``nVars``/``nAux``/``nScalars`` disagreement.

Everything above is gated on ``WriteOutput``, like the rest of the netCDF and
restart output. A run with no model attached writes exactly what it wrote before
the feature existed — byte for byte, apart from that one ``nField = 0`` in the
restart file.

With ``WriteAdjoints`` set as well as ``solveAdjoint``, the file also carries
the scalars ``ng``, ``np`` and ``np_boundary``, one ``G<i>`` value per
objective, the groups ``G<i>_p`` and ``G<i>_boundary`` holding the gradient with
respect to each named parameter, and each objective's adjoint state beside the
solution; :ref:`adjoint-on-demand` and the section after it give the layout.
Without it the gradients are available through ``Runner.getAdjointGradients``.

Reading the output
------------------

Any netCDF reader will do. From Python:

.. code-block:: python

   from netCDF4 import Dataset

   nc = Dataset("case7.nc")
   u = nc.groups["Density"].variables["u"][:]      # (time, position)
   x = nc.variables["x"][:]                        # those positions

``Tools/`` contains a plotting script that reads these files directly.

Restarting
----------

A run leaves a ``<stem>.restart.nc`` unless ``WriteOutput`` is false. To resume,
point a config file at it:

.. code-block:: toml

   [configuration]
   restart = true
   RestartFile = "case7.restart.nc"
   t_initial = 0.5
   t_final = 1.0

The grid comes from the restart file unless the configuration gives ``GridSize``
or ``GridPoints``, which remesh; see below.

**The boundary data is the case's own wherever the case has some.** A case that
overrides ``LowerBoundary`` / ``UpperBoundary``, or fills ``uL`` / ``uR`` as an
``AutodiffTransportSystem`` does from its ``[AutodiffTransportSystem]`` keys,
resumes with exactly that. Only a case with none is given data recovered from
the file: a Dirichlet end's datum from the trace, which the run wrote as
:math:`g_D(t)` exactly; a Neumann end's from :math:`q_h` at the face; a mixed
end's by evaluating its row on the stored profile. The last two are only as
good as the discretisation at that face, since HDG imposes those conditions
weakly -- on ``ADTest``'s zero-flux axis :math:`q_h(0)` is 2.7e-4 -- so a case
whose boundary values matter at that accuracy should state them.

``PolynomialDegree`` is **not** ignored. It defaults to the degree the file was
written at, and setting it to something else resumes the run at that degree
instead, projecting the stored state onto the new space:

.. code-block:: toml

   [configuration]
   restart = true
   RestartFile = "case7.restart.nc"   # written at PolynomialDegree = 2
   PolynomialDegree = 3              # resume at 3

Refining loses nothing — a degree-*k* element polynomial lies inside the
degree-(*k*\ +1) space, so the projection reproduces it exactly. Coarsening
discards what the lower space cannot hold, and nothing else: projections onto
nested spaces compose, so a state taken from *k* down to *k*\ −1 lands precisely
where a cold run at *k*\ −1 would. Both are pinned to round-off by
``a_restart_at_a_higher_degree_reproduces_the_state_exactly`` and its sibling.
Equal degrees take a straight copy, bit for bit, as they always have.

A degree change is logged at ``WARNING``, in both directions — the key is
required of every config, so a mismatch is as likely to be a config copied from
elsewhere as a deliberate request.

The **field model is not ignored either**: it is named by the config as usual,
and its declared ``nFieldDOF`` is checked against the ``nField`` the file
records before anything is read into it. Resuming a coupled run therefore needs
the same ``FieldModel`` line the original run had.

**A restart may change the mesh as well as the degree.** ``GridSize`` and
``GridPoints`` are honoured on a restart the way ``PolynomialDegree`` is: an
identical mesh keeps the copy path and is bit for bit unchanged, while a
different one is projected onto — the stored element polynomials are evaluated
at the new cell nodes — with a warning naming both meshes. An end of the domain
the configuration does not give is the file's. Give neither key and the run
resumes on the file's mesh as it stands, graded or not (see
:ref:`restarting`). The trace is rebuilt when the cells move, since ``lambda``
lives on faces, where a change of degree alone leaves it transferable verbatim.

.. note::

   ``DegreeLadder`` and ``GridLadder`` express that directly, so it need not be
   driven by hand::

      PolynomialDegree = 5
      GridSize         = 10
      DegreeLadder     = [1, 2]
      GridLadder       = [2, 4]

   solves at 2 cells and :math:`k = 1`, then 4 and :math:`k = 2`, then the
   configured 10 and :math:`k = 5`, each rung warm-starting the next. **The last
   rung is always the configured resolution**, so a ladder is a route and not a
   change of destination: remove the keys and the answer is the same, which is
   what makes it safe to try on a problem you already have an answer for. Either
   list alone holds the other quantity at its configured value, so a pure
   :math:`h`- or :math:`k`-ladder needs only one of them; given both, they must
   be the same length.

   A rung at the configured cell count — every rung of a pure ``DegreeLadder``
   — solves on the configured mesh itself, so a :math:`k`-ladder works on any
   mesh: ``GridPoints``, graded, or a restart file's. A rung at another count
   is built by ``GridSize``'s rule at that count, graded the same way under
   ``GradedGridBoundary`` with its own default ``GradingCells``.

   ``GridPoints`` and a restart file's mesh are one mesh at one count and no
   rule for any other, so ``GridLadder`` is refused with either unless
   ``GridLadderRescaling = "Map"`` asks for the map rule. That reads the
   :math:`N` boundaries as a piecewise-linear map :math:`x(\xi)` with
   :math:`x(i/N) = x_i` and samples it at :math:`\xi = j/M` for an
   :math:`M`-cell rung. When :math:`M` divides :math:`N` the rung is every
   :math:`(N/M)`-th boundary exactly, so it is nested in the final mesh and the
   warm start passes up without projection error. Otherwise the rung keeps the
   cell density and moves every interior boundary — including one placed on a
   coefficient jump or a source edge, which then sits inside a cell on that
   rung. That is why it is opt-in: a list of boundaries does not say which it
   was placed for. The last rung is the configured mesh either way, so a poor
   rung costs Newton iterations and never accuracy; prefer rung counts that
   divide the final one. A ladder needs a steady solve, is refused alongside
   ``DegreeAdaptation`` — both choose the sequence of discretisations — and is
   refused inside a sliced steady solve, since each rung replaces the solver.

   **Do not loosen the early rungs.** Solving each rung only to its own
   discretisation error is the classical nested-iteration advice and it is wrong
   here, measured: on the Jardin benchmark a ramp from :math:`10^{-2}` costs
   twice what converging every rung costs, because a *fully* converged coarse
   rung is what lets every rung above it exit at zero Newton iterations through
   the already-converged test. On Shestakov it is a wash either way. The coarse
   rungs of a good ladder are cheap — two cells at :math:`k = 1` is a few per
   cent of the budget — so there is very little there to save, and the saving
   they buy above them is large.

   That makes a *ladder* expressible in configuration: solve coarse, restart
   finer, solve again. On a nonlinear problem started far from its answer this
   is worth between 1.5x and 7x in transport-model calls, and on a linear one it
   is a loss, since Newton is exact in one step from any guess and every rung is
   overhead. ``PERFORMANCE.md`` has the measurements and the trap — a rung costs
   a full solve whatever it achieves, so few large jumps beat many small ones.

A restart written by a steady solve carries ``dYdt = 0``, which is the defining
property of the state it holds. It used to carry the ``t_initial`` derivative
instead — ``solveSteadyState`` damps through a scratch vector and never wrote
back to the one the restart file is built from — so a resumed run started from a
solution and a time derivative that did not belong together.

.. warning::

   **On a restart,** ``delta_t`` **is IDA's first step.** It is a guess, not the
   step the previous run left off with -- the file records none -- and a
   first-order step at a cadence chosen for output usually fails the error test
   a few times before IDA has cut it to size. That is cheap: a copied restart
   resumes the file's own ``y'``, which is consistent for every component, so
   the error estimate falls like :math:`h^2`, a factor of 16 per cut. Even so, a
   ``delta_t`` approaching the whole remaining integration is a misjudgement
   worth avoiding, and ``initialTimestep`` overrides it.

   This warning used to have a second half, about ``t_initial == delta_t``
   failing with ``IDA_ILL_INPUT`` (-22) and ``tout1 too close to t0``. That was
   a MaNTA bug — ``IDACalcIC`` was handed the *interval* where SUNDIALS wants
   the first output *time* — and it is fixed; the two agree only at
   ``t0 = 0``, which is where every fixture in the tree starts, so no cold run
   ever noticed.

.. warning::

   A restart at the file's own degree resumes from the stored state **without
   running** ``IDACalcIC``, on the grounds that the run which wrote it had
   already converged it. If the resumed problem is not the problem that run was
   solving, that is false, and the symptom is ``IDA_ERR_FAIL`` on the first
   step with a ``dsm`` that does not fall as ``h`` does. Changing the case's
   parameters or boundary data across a restart does that.
   ``ForceConsistentIC = true`` runs ``IDACalcIC`` anyway. Every
   regression config's half-time round trip completes at ten and at a hundred
   times tighter than its own tolerances, with ``SuppressAlgebraicError``
   either way, as do the coupled theta pinch's at every ``FieldCoupling``.

   :ref:`suppress-algebraic-error` costs fidelity on a restart without a
   field: the resumed run starts from the file's ``sigma`` and ``q``, and with
   them out of the error test they are less accurate there.

.. _coupled-field-sweeps:

What a coupled run reports
--------------------------

A run with ``FieldModel`` set and ``FieldSolve = iterative`` — the default —
prints one extra line beside the step and Jacobian counts at the end::

   Coupled field sweeps                  :1043 over 342 solves (0 exact fallbacks)

The ratio is what to read. A sweep is one transport solve; the exact Schur
complement is :math:`\texttt{nField}+1` of them. So the iterative path is
*cheaper* only when the mean sweep count is below :math:`\texttt{nField}+1`.
Whether it is depends on the coupling: the theta pinch runs about 3.7 sweeps per
Jacobian solve at every resolution, so iterative wins from
:math:`\texttt{nField} = 12` up, while the small manufactured fixtures run 2.0
to 2.8 against an :math:`\texttt{nField}+1` of 2 to 6 and lose — see
:doc:`field_coupling` for the numbers.

.. important::

   **A nonzero fallback count is a cost report, not an error.** A sweep that
   exhausts ``FieldSolveMaxSweeps`` escalates to the exact Schur solve, so the
   answers are correct; the run is simply paying for both, at
   :math:`\texttt{nField}+1` transport solves on top of the sweeps it already
   spent. The run says so:

   .. code-block:: text

      WARNING: 17 of 342 coupled Jacobian solves exhausted FieldSolveMaxSweeps = 20
      and fell back to the exact Schur solve, at 6 transport solves each. The answers
      are correct; the run is paying for both. Raise FieldSolveMaxSweeps, or set
      FieldSolve = exact and skip the sweeps.

   Nothing latches that decision, so a genuinely divergent coupling pays both on
   *every* Jacobian solve for the whole run. If the count is a large fraction of
   the solve count, ``FieldSolve = exact`` is the cheaper answer.

The escalation runs in **both** directions, forward and adjoint, which is what
makes ``FieldSolve`` a cost choice and never an accuracy one. The adjoint has its
own cap, ``FieldSolveMaxAdjointSweeps``, defaulting to 100 against the forward
20: the transposed iteration has the same spectrum — it *is* the transpose — but
always runs at :math:`c_j = 0`, where the spectral radius is largest, so it is
strictly the harder direction, and inheriting the forward cap would
under-serve it.

.. note::

   The counts are per run. ``initialize`` zeroes them, alongside the field
   model's own ``resetForRun``, so a second run on a reused solver reports its
   own numbers rather than a cumulative total.

Two failures worth being able to read
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``initialize`` refuses a **field DOF declared differential whose residual row
carries no time derivative**, naming the DOF. Left to IDA that is an
``IDA_LINESEARCH_FAIL`` (-13): ``IDA_YA_YDP_INIT`` holds every differential
*value* fixed, so a row that reaches no unknown it may move is irreducible and
the backtracking loop runs to exhaustion — a message about the linesearch for a
defect in the declaration.

A field model that **cannot evaluate at the state it is handed** should throw
from ``FieldResidual``. That is caught and reported to IDA as a *recoverable*
error, so the step is retried with a smaller ``h`` rather than the run failing.

.. _warm-starts:

Warm starts and ``IDACalcIC``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A restart resumes from a state the previous run had already driven onto the
constraint manifold, so ``IDACalcIC`` — whose job is to put it there — often has
little to do. **It cannot find that out cheaply.** Its convergence test is on the
Newton *step* rather than on the residual: ``IDANewtonIC`` calls the linear solve
and only then tests :math:`\|J^{-1}F\|` against ``epsNewt``
(``ida_ic.c:404-417``), ``IDAnlsIC`` calls the Jacobian setup unconditionally
before that (``ida_ic.c:345``), and the outer loop repeats the whole thing on
success to refresh the error weights (``ida_ic.c:232``). Handed a state it had
itself just converged to, it still costs **two residual evaluations, two Jacobian
builds and two Jacobian solves**, with zero Newton iterations — measured on four
fixtures. For MaNTA a build is ``updateMatricesForJacSolve()``: assemble and
factorise every per-cell :math:`M_X`.

**So a restart skips it by default**, and integrates from the state the file
carried. ``initialize()`` still evaluates the residual once — no Jacobian work —
and takes its WRMS norm with the solver's own error weights, on every
time-marching run whether or not the skip applies; that number is logged at
``INFO`` and readable from C++ through ``getInitialResidualNorm()``, so a caller
can see afterwards how consistent the state they resumed from actually was.
Measured on an already consistent warm start, skipping saves exactly
``IDACalcIC``'s floor and nothing more: two residual evaluations and two Jacobian
builds — 2 of 89 and 2 of 21 on ``AuxVarTest`` at rtol 1e-6.

.. important::

   **Only a restart that was *copied*.** Resuming at a different polynomial degree
   or on a different mesh projects instead: ``setInitialConditions`` transfers
   :math:`u`, :math:`q`, the auxiliary variables and the scalars, then rebuilds
   :math:`\sigma` and, if the mesh changed, the trace.
   What that hands IDA is a guess like any other, and skipping ``IDACalcIC`` there
   is a broken run rather than a saving — the ``AuxVarTest`` regression case
   resuming at a lower degree fails with ``IDA_ERR_FAIL`` when it is skipped and
   completes when it runs. The default is conditional on the transfer having been
   a copy, so this needs no configuration; ``ForceConsistentIC`` is there for the
   cases nobody has measured yet.

**A cold time-marching run always runs it, and there is no option to turn that
off.** Its guess is not a consistent state, ``IDA_ERR_FAIL`` on the first step is
what starting from one looks like, and a local error estimate that will not shrink
with :math:`h` is not something a key should let you opt into. A caller who does
not care about the transient wants ``SteadyStateSolver = PseudoTransient`` or
``Newton``.

``ForceConsistentIC`` is therefore one-directional: it adds ``IDACalcIC`` back to
a steady solve or a restart, and cannot remove it from the run that needs it.

.. warning::

   **The decision is made from what the run is, not from a residual threshold,
   and that is a measurement.** It replaced ``ConsistentICTolerance``, which
   skipped when the initial weighted
   residual fell below a number the caller supplied. That number turned out not
   to be calibratable. What ``IDACalcIC`` tests is
   :math:`\|J^{-1}F\|_{\mathrm{wrms}}`, a *correction to* :math:`y`; what that
   key tested is :math:`\|F\|_{\mathrm{wrms}}`. The two differ by the per-row
   amplification :math:`s_i = \|J^{-1}e_i\|_{\mathrm{wrms}}`, and that is not
   close to proportional to the error weights the norm applies. Measured as
   :math:`s_i/\mathrm{ewt}_i` across ``LinearDiffusion``, ``MatTest`` and
   ``AuxVarTest``:

   .. list-table::
      :header-rows: 1

      * - block
        - ``s/ewt``
        - reading
      * - ``sigma``, ``q``
        - 0.6 – 10
        - about right, and uniform, so harmless
      * - ``u``
        - 2.3e-4 – 2.0
        - over-weighted by up to ~4000x
      * - ``lambda``, Dirichlet ends
        - exactly 0
        - largest weight in the vector, on rows ``residual`` never writes
      * - ``aux``
        - 0.9 – 39
        - under-weighted by up to ~10x *relative to* ``sigma``

   The ``u`` rows are the differential ones, whose residual IDA absorbs into
   :math:`u'`. The Dirichlet trace rows are imposed inside the linear solve, so
   :math:`J^{-1}e_i` is identically zero there and they can only dilute the mean.
   The ``aux`` spread is the one that bites, because it is an error *relative* to
   the block a corrected state's residual lands in.

   **What that costs on the tree as it stands is calibration.** Over six
   ``AuxVarTest`` warm-start states — three tolerances, corrected and not — the
   amplification :math:`\|J^{-1}F\|/\|F\|` runs from **15 to 187**, for one
   problem at one discretisation. A threshold on :math:`\|F\|` therefore means
   something different at each of them.

   **Until recently it was worse than uncalibrated — it was inverted**, and that
   is how the underlying defect was found. Before ``AuxVarTest``'s missing
   ``dSigma_dPhi`` block was declared, a warm start there measured:

   .. list-table::
      :header-rows: 1

      * - measure
        - uncorrected
        - corrected
        - verdict
      * - :math:`\|F\|` — what the old key tested
        - 1.6e-4
        - 3.8e-4
        - uncorrected 2.4x *better*
      * - :math:`\|J^{-1}F\|` — what CalcIC tests
        - 2.0e-2
        - 3.1e-3
        - uncorrected 6.3x *worse*

   The run agreed with the second: skipping failed with ``IDA_CONV_FAIL``,
   correcting worked. Under ``SUNLOGGER_INFO_FILENAME`` the failing Newton's
   correction plateaued at 1.98e-2 as :math:`h` fell — which *is*
   :math:`\|J^{-1}F\|` — while :math:`\|F\|` could not see it. Note that
   :math:`\|J^{-1}F\|` predicted the failure using the *defective* :math:`J`,
   which is the point of the quantity: it measures the Newton the solver will
   actually run, not the one it ought to.

   That particular failure is gone — with the block declared, every restart round
   trip in the suite completes with the skip armed, and on the current tree the
   two norms order those states alike. Read it as removing the counter-example
   rather than as licensing a default: the threshold is unconstrained from below
   rather than shown safe, and the proxy still varies by an order of magnitude
   within one problem. Hence no threshold at all: whether a run is a steady solve
   or a copied restart is something the solver knows exactly, where the residual
   norm only guesses.

   For scale, on ``TestDiffusion`` round trips a cold start's residual measures
   0.30 at ``AbsoluteTolerance = 1e-3`` and 417 at ``1e-8``, while a warm start
   lands between 7.7e-4 and 1.9e-2.

**What makes a warm start consistent at all is that the trace is now kept.**
``setInitialConditions`` used to finish every restart with ``EvaluateLambda()``,
which sets :math:`\lambda` to :math:`\{\{u\}\}` — the average of the two cell
traces, not the HDG trace equation
:math:`C_\sigma \sigma + C_q q + G_c u + H\lambda = L(t)` that :math:`\lambda`
actually solves. On a restart that discarded a converged trace and replaced it
with something that solves nothing: measured on a ``TestDiffusion`` round trip at
``AbsoluteTolerance = 1e-8``, that one call took the weighted residual from
2.6e-3 to 556. It is why a restart used to need about ten times as many residual
evaluations inside ``IDACalcIC`` as a cold start; on ``AuxVarTest``'s round trip
keeping the trace takes the resumed run from 1139 residual evaluations to 1033.

The trace is kept whenever the mesh matches, a change of degree included, since
it has one value per face and no degree of its own. Only a restart onto a
different mesh builds one. ``ApplyDirichletBCs`` deliberately still runs *above*
``EvaluateLambda`` rather than below it, even though that means the boundary data
it writes is overwritten again on that path: moving it below breaks the
``AuxVarTest`` round trip on its own, and the only difference is whether a
Dirichlet end's trace holds the boundary datum or :math:`u`'s trace there — a
node whose row and column are identically zero, so it is IDA's error test that
notices rather than the residual.

.. _steady-state-solver:

Reaching a steady state
-----------------------

When only the final state matters, ``SteadyStateSolve = true`` asks for a steady
solve and ``SteadyStateSolver`` chooses how to reach one. Naming a
``SteadyStateTolerance`` asks for the same thing and sets the tolerance with it;
either arms it, and giving both uses the tolerance.

.. warning::

   ``SteadyStateSolver`` alone does **not** arm a steady solve. It names the
   *method*, and the method is only consulted once termination is armed — so a
   config setting ``SteadyStateSolver = "Newton"`` and nothing else time-marches,
   which is not what it looks like. That is why ``SteadyStateSolve`` exists:
   arming used to be a side effect of choosing a tolerance, so asking for a
   steady solve meant having an opinion about how tight it should be.

Steady-state termination is also armed by ``run_ss()``, which supplies its own
fallback tolerance, and is ignored by a plain ``run(tFinal)``, where the
transient *is* the answer.

``PseudoTransient`` (the default)
   Pseudo-transient continuation, after Kelley and Keyes. A backward-Euler mass
   term is kept purely as damping and the pseudo-time step is sized from the
   *residual* rather than from a local error estimate: on each accepted step
   ``dt`` grows by ``||F_prev||/||F_now||`` (Switched Evolution Relaxation, with
   a floor of 2). Under ``SteadyStateTest = "Residual"`` a step that increases
   the residual is rejected outright — the state is restored and ``dt`` cut by
   four. Under the default ``"NewtonStep"`` each step is a single Newton
   iteration, kept as it stands, and a step that increased the residual shrinks
   ``dt`` by the same ratio instead (see :ref:`steady-state-test`).
   ``PseudoTransientInitialStep``
   sets the first step, defaulting to ``initialTimestep`` and then ``delta_t``;
   ``PseudoTransientMaxStep`` caps it.

   The schedule itself is adjustable. On an accepted step,

   .. math::

      dt \leftarrow dt \cdot \max\!\left[
         \left( \frac{\|F_\mathrm{prev}\|}{\|F_\mathrm{now}\|} \right)^{r},\ f
      \right]

   with ``PseudoTransientSERRate`` the exponent :math:`r` (default 1) and
   ``PseudoTransientSERFloor`` the floor :math:`f` (default 2).

   ``r`` says how hard ``dt`` leans on the residual reduction: 0 ignores it and
   grows at the floor alone, 1 is plain SER, above 1 is more aggressive. It may
   not be negative — that would shrink ``dt`` as the residual falls.

   ``f`` is the least ``dt`` may grow on a step that reduced the residual, and is why
   plain SER is not enough on its own: the ratio is only as large as the
   residual reduction, and the reduction is only as large as ``dt`` allows, so a
   conservative first step is self-perpetuating. ``f = 1`` is "no floor", i.e.
   plain SER; below 1 is refused, since this branch runs only when the residual
   fell and so the ratio already exceeds 1 — a smaller floor could never bind.

   Both are worth reaching for when a problem sits at either extreme. Measured
   on the unit-test diffusion problem from ``dt = 1e-3``, in physics
   evaluations:

   .. list-table::
      :header-rows: 1

      * - ``r``
        - ``f``
        - evaluations
      * - 1
        - 2 *(defaults)*
        - **180**
      * - 1
        - 1 *(plain SER)*
        - 1236
      * - 2
        - 1
        - 636

   The converged state is identical in every case; only the number of
   continuation steps differs. Growing ``dt`` faster is not free, though — on a
   degenerate flux such as ``shestakov-nonlinear``'s a large step is what
   overshoots, which is the trade-off these two expose.

``Newton``
   The same code with an infinite first step, so the damping term is absent from
   the outset and this is Newton's method on the steady problem. Cheapest when
   it works; it has no globalisation, so it wants a decent starting state. A
   rejected step drops it to a finite ``dt`` and it continues as continuation.

``TimeMarch``
   The original behaviour: integrate with IDA until the state passes the same
   ``SteadyStateTest`` the other two stop on, checked at each output time --
   see below. Slower, and the only one of the three that selects
   a solution *branch* by following the physics — which matters for a problem
   with more than one steady state, such as a transport model with a barrier
   bifurcation.

.. _steady-merit-function:

What ``SteadyStateTolerance`` is measured against
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Under ``SteadyStateTest = "Residual"`` — the default is ``"NewtonStep"``, which
does not read the tolerance; see :ref:`steady-state-test` — the two continuation
modes compare it against a weighted norm of the undamped steady residual,

.. math::

   \|F\| = \Bigl[ \sum_i (w_i F_i)^2 \Bigr]^{1/2}, \qquad
   w_i = \begin{cases} h_K^{-1/2} & \text{row } i \text{ is in cell } K \\
                       1          & \text{row } i \text{ is a trace or a scalar}
         \end{cases}

*Undamped* is what makes it a merit function: the residual KINSOL sees carries
the backward-Euler term, which can be driven to zero by shrinking ``dt`` without
going anywhere.

The weights are there so that one tolerance means one thing on every mesh. A
cell row is a pairing against the basis — the assembly forms it through the cell
mass matrix, so it holds :math:`\langle R, \phi_i \rangle \sim h R(x_i)` for a
residual density :math:`R`. An unweighted 2-norm over :math:`n_\mathrm{cells}
(k+1)` such rows therefore goes like :math:`\sqrt{h}`, and dividing by
:math:`\sqrt{h_K}` recovers the discrete :math:`L^2` norm of the equation
residual, which is a property of the solution rather than of the discretisation.
Measured on the unit-test diffusion problem at 4/8/16/32/64 cells, same initial
function throughout: unweighted 0.5557, 0.3935, 0.2784, 0.1969, 0.1392 — ratios
converging on :math:`1/\sqrt2` — against weighted 1.11145, 1.11294, 1.11344,
1.11358, 1.11361, converging on a limit at second order.

The trace rows carry weight 1 because a ``lambda`` row is a flux condition at a
single face and has no :math:`h` in it; the global scalars are not spatial at
all. Near a solution the choice makes no measurable difference either way, since
those rows are the algebraic constraints and the solve has driven them to
round-off.

.. note::

   "Mesh-independent" holds **near a solution**, which is the regime the
   convergence test fires in, and not everywhere. Far from one the trace and
   derivative terms of the weak form dominate the cell rows instead; those are
   :math:`O(1)` per row, with no :math:`h` to divide out, and the norm then
   *grows* under refinement. So a reported starting ``||F||`` is not comparable
   across meshes even though the tolerance is. No fixed choice of :math:`w_i`
   fixes both, because the two mechanisms scale oppositely and which dominates is
   a property of the state;
   ``the_weighted_norm_is_mesh_independent_only_near_a_solution`` pins that.

KINSOL is handed the same weights as its ``f_scale``, so its own stopping test
and the continuation loop's are the identical quantity rather than two that
happen to agree — they match bit for bit in ``Newton`` mode, where the damping
term is identically zero. Its ``u_scale`` stays unit: that one is about the
solution's units, and it drives the step-length test and the Newton step clamp.
``NewtonScaling = "ErrorWeights"``, below, changes both.

``TimeMarch`` makes the same test, at each output time, on the state IDA
returns: under ``Residual`` this norm of the residual, with :math:`\partial_t u`
taken as zero, against ``SteadyStateTolerance``; under ``NewtonStep`` the
undamped Newton correction below. So the tolerance means one thing whichever
``SteadyStateSolver`` reaches the steady state. The test runs only at output
times, so ``delta_t`` sets how soon after the state settles the run can notice,
and its cost is per output: one residual under ``Residual``; under
``NewtonStep`` a residual, a solve and two Jacobian builds, the second
rebuilding the factorisation IDA is reusing so that a run which checks
integrates exactly as one which does not.

Measured on the benchmarks under ``python-examples/``, in the units
``PERFORMANCE.md`` asks for — flux and derivative evaluations per point — by
the reuse-1 columns of ``python-examples/paper-figures/steady_modes.py`` with
``MANTA_STEADY_TOL=1e-11``, and again with ``MANTA_STEADY_TEST=Residual`` for
the ``Residual`` entries (``RelativeTolerance = 1e-6``,
``AbsoluteTolerance = 1e-3``). The resolution
is stated because the counts depend on it: ``park-convergence`` at 4 cells, the
other two at 10, all three at :math:`k = 3`. These configurations set an output
cadence as long as the run, so ``TimeMarch`` makes its test once, at its first
output; the two figures in its column are that test's own cost under each rule.
Every answer agrees with the converged one in every digit printed, except
Shestakov under ``NewtonStep``, where ``Newton`` stops 6.5e-3 from the exact
solution and ``PseudoTransient`` 5.6e-3, against the converged state's 7.2e-3 —
within their ``AbsoluteTolerance``.

.. list-table::
   :header-rows: 1

   * - benchmark
     - ``TimeMarch``, ``NewtonStep`` / ``Residual``
     - ``PseudoTransient``, ``NewtonStep`` / ``Residual``
     - ``Newton``, ``NewtonStep`` / ``Residual``
   * - ``park-convergence``
     - 123 / 121
     - 7 / 10
     - **5** / **5**
   * - ``jardin-critical-gradient``
     - 186 / 184
     - 15 / 22
     - **11** / 15
   * - ``shestakov-nonlinear``
     - 260 / 258
     - 31 / 44
     - **29** / 37

The ``NewtonStep`` entries of the last two columns predate the residual a solve
now evaluates at the state it returns, which adds one flux evaluation to each.

Three things a steady solve does not pay for account for a constant few
evaluations of those two columns, and none of them for the order of magnitude in
the first row — that is the algorithm. It does not run ``IDACalcIC`` (see
:ref:`the-run-lifecycle` below); ``setInitialConditions`` does not solve the
initial ``du/dt`` out of the u row, a sweep whose whole product a steady solve
discards; and at ``dt = inf`` the merit function reads the residual norm KINSOL
already computed rather than evaluating it again. Every converged answer is
unchanged bit for bit by all three, and ``TimeMarch``, which needs the first two,
is untouched.

Under ``SteadyStateTest = "Residual"`` the budget that leaves is exact:
``2 + 3n`` physics sweeps for ``Newton`` and ``2 + 4n`` for
``PseudoTransient``, over ``n`` continuation steps. Two are fixed
— building ``sigma``, and the residual evaluation that tests whether the initial
state is already converged — and each step costs KINSOL's residual at both ends
plus a Jacobian, with a fourth sweep at finite ``dt`` where the damped residual
KINSOL drives to zero and the steady one the step-size rule needs are different
functions. Under the default ``"NewtonStep"`` there is no merit function: a
solve costs one sweep for ``sigma``, then one residual and one Jacobian per
Newton iteration -- one per damped step, and as many as the final undamped solve
takes -- and one residual at the state it returns, for ``residual_norm``.

Park's own solver reaches a steady state in 9–15 iterations on the nonlinear
problems he reports, which ``Newton`` matches or beats. On ``park-convergence``
itself the comparison is not that: the diffusivity there is constant, so his
relaxation is converged at its first iterate and he solves the linear system in
one pass over the grid. A method that does not know the problem is linear needs
at least a residual to form the right-hand side, a Jacobian, and a second
correction to learn the first was exact. ``shestakov-nonlinear``'s ``run.conf``
pins ``TimeMarch``, to follow the physics into the degenerate boundary it
documents; on this table's configuration both steady modes beat it.

.. note::

   A steady solve is also *better* for adjoints, not merely cheaper. The adjoint
   state method assumes ``F(y, p) = 0``; ``TimeMarch`` stops on the first output
   time that passes the test, where these two iterate until it does. On the
   ``test_adjoint.py`` fixture the gradient moves from ``4.7e-6`` to ``2e-8``
   against a finite-difference reference — the same accuracy as integrating far
   past the transient, for a fraction of the work.

   Explicitly time-dependent data — boundary values, sources — is frozen at
   ``t_initial``. There is no time axis to evaluate it on. So a case whose inputs
   switch on or decay in time — a ramp, a start-up source, a controller — is
   steady-solved at the state they reach: set ``t_initial`` past the switch-on.
   ``t_final`` plays no part, and a ``t_initial`` beyond it is accepted.

.. _steady-state-test:

Stopping on the Newton correction: ``SteadyStateTest``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The residual norm above weighs every row of every channel in one sum. A channel
whose rows are small at steady state — a density whose flux vanishes there —
hardly enters it, so the test fires on the other channels and returns that one
wherever continuation had got to. On T3D's ReLU benchmark (the ``t3d-relu``
example, which is on the ``feat/noisy-transport-system`` branch rather than on
``main``) a
solve stopped at ``||F|| < 3`` leaves the density 2.6% out, and still 1.9% at
``||F|| = 0.03``. Under a noisy flux it is worse: ``||F||`` floors, and a
tolerance below the floor rejects every step.

``SteadyStateTest = "NewtonStep"`` stops the way IDA's corrector does. It tests
the *undamped* Newton correction :math:`\delta = J_0^{-1} F` in IDA's
error-weighted norm,

.. math::

   s \, \|\delta\|_\mathrm{WRMS} \le \epsilon, \qquad
   w_i = \frac{1}{\mathrm{rtol}\,|y_i| + \mathrm{atol}_i},

with :math:`\epsilon` = ``SteadyStateStepTolerance`` (default 0.33, IDA's
corrector constant; ``IDACalcIC`` uses 0.0033) and :math:`s = r/(1-r)` the
distance left that a contraction rate :math:`r` implies, 20 on a first iteration.
Two guards differ from IDA, both because a steady solve can start far from its
answer where IDA's predictor starts near it: :math:`r` is the larger of IDA's
geometric-mean rate and the last ratio of corrections, and :math:`s` is never
below 1 — the distance left is taken to be at least the last correction, as in
Deuflhard's error-oriented Newton termination.
The correction is a distance to the solution per component, in units of the
run's own ``RelativeTolerance`` and ``AbsoluteTolerance``, so every channel is
judged on its own scale and ``SteadyStateTolerance``'s value is not read (its
presence still arms the solve). ``"NewtonStep"`` is the default; ``"Residual"``
is the merit-function test above, with KINSOL as the inner solver.

What changes with it:

* **The inner solver** is SUNDIALS' generic Newton, ``SUNNonlinSol_Newton``, with
  this test plugged in, as IDA plugs in its own — KINSOL has no hook for one.
  ``NewtonStepTolerance`` and ``NewtonScaling`` are KINSOL's and are not read.
* **A damped continuation step is one Newton iteration, kept as it stands** --
  Kelley and Keyes's pseudo-transient continuation. No requirement that
  ``||F||`` fall, which is what made a noisy residual reject every step; a step
  that raised it shrinks ``dt`` by the ratio instead, and the SER floor applies
  only to a step that reduced it. Only a correction or a Jacobian that is not
  finite, a model that throws, or a result that breaches a bound rejects a step
  (``dt`` cut by four).
* **A step that reverses the last one is halved.** Where the flux has a kink --
  a critical gradient, ``chi ~ (|q| - q_c)^(1/2)`` -- single iterations can
  bounce either side of it for ever, and no ``dt`` stops them, because the kink
  is in ``sigma`` and ``q``, which are algebraic and undamped. The signature is a
  correction pointing back the way the last one came (cosine below -0.5 in the
  error weights); each one halves the fraction of the correction applied, and
  two steps without one double it back towards 1. It costs no evaluations.
  Measured on the two-temperature problem 0.0054 above its threshold: without
  it, 200 steps alternating residuals 0.34 and 1.76; with it, 33 visits per
  point, against 209 by time marching.
* **Only an undamped solve can end the run**, iterated until the test passes. At
  finite ``dt`` the correction is :math:`(J_0 + M/dt)^{-1} F`, which a small
  enough ``dt`` makes small whatever :math:`F` is. Once a damped step's
  correction is within one tolerance unit, or ``dt`` has reached its cap, an
  undamped solve is tried from it; if it fails the state is put back and
  continuation goes on, trying again only after ``dt`` has grown sixteenfold.
  Where ``PseudoTransientMaxStep`` stops ``dt`` short of that, it tries again
  once a damped step's correction is within one tolerance unit, and after each
  further failure within a sixteenth of the last such bound: a wait on ``dt``
  alone would never end, and the run would converge under its damped steps
  without ever passing the test.
* **SER reads the steady residual at the start of each step**, which the step
  evaluates anyway, so the schedule costs nothing and lags by one step.
* **A damped step is accepted before its result is evaluated**, so it can land
  on a state with no finite residual or Jacobian, or one at which the case
  throws. Its residual does not depend on ``dt``, so retrying from it cannot help: the step
  that produced it is undone, and continuation resumes from where that step
  started with a quarter of its ``dt``. A case throwing or returning NaN at the
  initial state is still fatal, there being no step to undo.
* **A step whose result breaches a variable's bound is not taken**: it is
  checked before it is accepted, put back, and rejected with ``dt`` cut by four
  (:ref:`bounded-variables`).
* **The test never evaluates the converged iterate**, as IDA never evaluates its
  converged corrector. The solve does so once, on ending, to report
  ``residual_norm``: a ``Newton`` solve costs two flux sweeps plus one flux and
  one derivative sweep per Newton iteration.
* **NewtonMaxIterations caps the undamped solves only**; a damped step is always
  one iteration. ``NewtonJacobianReuse`` likewise matters only there.

**The test cannot be met below the correction's floor**, whether that floor is
set by noise in the flux or by round-off in the linear solve. A badly
conditioned discretisation — a graded mesh with cells ~5e-4 wide at a wall, say
— puts the round-off floor of :math:`\|\delta\|` near IDA's threshold at
``AbsoluteTolerance = 1e-6``, and the solve then runs out of steps with
``||F||`` already at 1e-9; ``python-examples/nc-toy-model`` did exactly that.
Ask for a tolerance the discretisation can resolve, or set
``SteadyStateTest = "Residual"``.

``SuppressAlgebraicError = true`` means here what it means to IDA: only ``u`` is
tested. Under a **noisy flux it is required** — ``sigma`` is an algebraic unknown
equal to the flux, so its correction carries the noise at full strength and no
``dt`` damps it. On the ReLU benchmark with ±20% noise, at ``rtol = atol =
1e-2``, it takes eight seeds of eight to convergence in a median 14 box calls
with exact derivatives, and eight of eight in 57 with T3D's finite-differenced
Jacobian. A tolerance below
the correction's noise floor cannot be met, and such a solve runs out of steps;
that example's own README has the tables behind both paragraphs.

The norm is a root mean square, IDA's, so a converged state can be several
tolerance units out at its worst point — up to 2.4 on that benchmark — and
with the algebraic rows masked the mean is still over every row, as IDA's is.
``SteadyStateMeasureCorrection = true`` reports :math:`\|\delta\|` at the end of
a ``Residual`` solve as well (one residual, one build, one solve), for comparing
the two tests on one run; both solves return it as ``correction_norm`` in
``steadyStats()``, and a ``NewtonStep`` solve also returns the tested
:math:`s\|\delta\|` as ``correction_test``.

.. _objective-steady-test:

Stopping on the objective: ``SteadyStateTest = "Objective"``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``NewtonStep`` converges every component of the solution to the run's
tolerances, and what that leaves in the output a study reports is nowhere
written down: on Shestakov's problem at its default it leaves the particle
inventory :math:`6.5\times10^{-4}` to :math:`1.8\times10^{-3}` from the fixed
point. ``SteadyStateTest = "Objective"`` asks
for the output instead. It stops when, for every objective :math:`G_g` the
case's adjoint problem defines,

.. math::

   |z_g^T F| \le \beta_\mathrm{alg}\,
   \max\left(\epsilon_g\,|G_g|,\ \epsilon^\mathrm{abs}_g\right),
   \qquad J^T z_g = \frac{\partial G_g}{\partial y},

with :math:`\epsilon_g` = ``ObjectiveTolerance``, :math:`\epsilon^\mathrm{abs}_g` =
``ObjectiveAbsoluteTolerance`` and :math:`\beta_\mathrm{alg}` the algebraic share
of ``ObjectiveBudget`` (default one half), :math:`G_g` and :math:`F` taken at the
iterate. :math:`z^T F` is the dual-weighted estimate of
:math:`G(y) - G(y^\star)`, how far the objective at the iterate is from its value
at the discrete fixed point. Each tolerance is one value for every objective or
an array with one per objective. It needs ``solveAdjoint``, which is what
attaches the objectives; see :ref:`objective-tolerance-config`.

.. warning::

   **It controls only the named objectives.** It stops when they are converged
   and says nothing about anything else the run reports, which may be less
   converged than ``NewtonStep`` would have left it: on the two-temperature
   problem at a tolerance of :math:`10^{-2}` the stored energies stop
   :math:`1.3\times10^{-3}` from the fixed point and the temperature profiles,
   pointwise, :math:`2.7\times10^{-3}`. Name every output that matters as an
   objective; each is held to its own tolerance.

What it is, against ``NewtonStep``:

* **The same continuation.** Damped steps are ``NewtonStep``'s, step for step;
  only the undamped solve that ends the run is tested differently.
* **No adjoint solve, and no physics call.** With :math:`J^T z = \partial
  G/\partial y`, :math:`z^T F = (\partial G/\partial y)\,J^{-1}F`, which is the
  change in :math:`G` that the Newton correction the iteration has just solved
  for makes. So the test costs the objective's ``dg`` and ``GFn`` per undamped
  iteration and nothing of the case's: an objective solve spends exactly the
  residuals, builds and solves a ``NewtonStep`` one does over the same
  iterations.
* **When the estimate is trusted.** From the second iteration on, once the
  corrections contract; on the first only when that correction is already
  within one unit of the error weights — the gauge the continuation uses for a
  state that has stopped moving. A first-order estimate from far off means
  little.
* **What is returned is better than what was tested.** The estimate is made at
  the iterate the correction starts from, and the correction is then applied, so
  the state returned is one Newton step past the one judged. On the four
  benchmarks in ``python-examples/objective-tolerance/`` every stop is inside its
  share, most by orders of magnitude.
* **What it saves is the last iteration or two, at a loose tolerance**, and what
  it buys is the accuracy asked for: on Jardin at :math:`10^{-2}`, four Newton
  iterations against ``NewtonStep``'s five; on Shestakov at :math:`10^{-3}`, two
  more than ``NewtonStep`` takes, and the inventory :math:`6.4\times10^{-8}`
  from the fixed point rather than :math:`6.5\times10^{-4}`. That example's
  README has the table.

**A tolerance the arithmetic cannot resolve ends** ``Stalled``. If the
correction reaches round-off in the error weights, or ``NewtonStep``'s own test
passes and the estimate stops falling, with the objective test still unmet, the
solve stops there and returns ``SteadyOutcome.Stalled`` — not ``Converged``, and
not a budget spent iterating to the cap — with the state as converged as the
iteration can make it. An objective that is zero at the answer with no
``ObjectiveAbsoluteTolerance`` is the usual way to get one.

``steadyStats()`` reports the verdict at the last undamped iteration:
``objective_error``, the estimates :math:`|z_g^T F|`; ``objective_tolerance``,
what each was held to; and ``objective_test``, the larger ratio of the two,
which is at most 1 on convergence. ``adjoint_solves`` is zero. The estimate is
of the **algebraic** error only — the solve against its own fixed point; the
discretisation share of ``ObjectiveBudget`` bounds the error of that fixed point,
which ``EstimateDiscretisationError`` estimates (:ref:`discretisation-estimate`)
and ``AdaptationTarget = "Objective"`` adapts the degree and the mesh to
(:ref:`adaptivity-objective`).

Refused, each where it can first be seen: without ``solveAdjoint``, under
``SteadyStateSolver = "TimeMarch"``, and an ``Objective*`` key under any other
test unless ``AdaptationTarget = "Objective"`` reads it, ``tauScaling =
"Diffusive"`` — whose :math:`\mathrm{d}\tau/\mathrm{d}y` the operator does not
carry — and ``FieldCoupling = "consistent"``, in the configuration; a tolerance
list neither one value nor one per objective, and an objective given neither
tolerance, when the solve starts. With global scalars the
estimate includes their share of the correction, through
:math:`\partial G/\partial\mu`.

.. _flux-balance:

Stopping on the flux balance: ``SteadyStateTest = "FluxBalance"``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In steady state the flux through a surface is fixed by the source inside it: in a
tokamak, the heat flux through a flux surface is the power deposited between it and
the axis. So at every cell face there are two values for the flux of a variable:
:math:`N`, the one the source needs, and :math:`F`, the one the case's flux function
gives for the profile the solve has. Their relative difference

.. math::

   r = \frac{N - F}{\max\left(|N|,\ f \max_\mathrm{faces} |N|\right)}

estimates the relative error in the flux, with no unknown constant in it. It
includes **both** errors, the solve's and the mesh's. The scheme conserves exactly
on any mesh, so the balance of its own numerical flux would say nothing; :math:`F`
is the case's flux at the trace and the cell's gradient, and does not conserve until
the profile is right.

``SteadyStateTest = "FluxBalance"`` continues as ``NewtonStep`` does and stops when
the largest :math:`|r|` over the faces is within ``FluxBalanceTolerance``, one value
or one per variable, at two states running. The state returned is the second of them,
so the number reported is the number that passed. With auxiliary variables, a pass
also needs their last change to be within the smallest tolerance. If ``NewtonStep``'s
own test passes first, the converged state is judged once.

A variable that needs no flux anywhere has nothing to be relative to. It passes while
the case's flux is within its ``AbsoluteTolerance``, and otherwise its ratio is
infinite. Where neither end gives the flux, that tolerance is instead the least flux
the difference is taken relative to.

The faces are points no other part of the solve evaluates, the ends of the domain
among them, so a case that divides by :math:`x` can fail there and nowhere else. A
solve whose converged state cannot be judged for that reason ends in an error; a
measure reports ``nan``, or nothing if the case threw.

.. code-block:: toml

   SteadyStateSolve     = true
   SteadyStateTest      = "FluxBalance"
   FluxBalanceTolerance = 0.02

**A target the mesh cannot meet ends** ``MeshLimited``: ``NewtonStep``'s test passes
with the balance still above it, or the balance stops changing while the Newton
corrections go on contracting. The run returns normally, with a warning that names
the variable and the face. Refining the mesh there or raising the degree is what
lowers it, and more iterations will not.

``MeasureFluxBalance = true`` reports the balance at the end of a steady solve under
any test, for one flux evaluation on both faces of every cell. The test costs that
at each state it judges, and no extra Jacobian. ``steadyStats()`` returns

* ``flux_balance``, the largest :math:`|r|`;
* ``flux_needed``, ``flux_model`` and ``flux_balance_ratio``, one row per variable
  and one column per face as each cell sees it (a cell's lower face, then its
  upper), in the sign of the physical flux; and ``flux_faces``, where they are.

What was measured, against a solve at :math:`k = 6` on 40 cells, for one stiff
critical-gradient model on 10 and 20 cells:

.. list-table::
   :header-rows: 1
   :widths: 64 36

   * - Case
     - Estimate / true error
   * - :math:`k` = 2 and 3: heating fixed or growing with :math:`u^2`, zero-flux or
       Neumann axis; two coupled channels; a flux depending on :math:`u`; a Dirichlet
       lower end; ``Superconvergent``; an auxiliary variable; geometry from an
       ``EquilibriumModel``
     - 0.97 to 1.03
   * - :math:`k = 1`, heating multiplied by :math:`1 + a u^2`, :math:`a` from 2 to 20
     - 0.88 to 1.09

On the examples in the tree, at :math:`k = 3` on 10 cells, in Jacobian builds:

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Example
     - ``NewtonStep``
     - target 0.1
     - target 0.02
   * - ``jardin-critical-gradient``
     - 18
     - 14
     - 16
   * - ``park-convergence``
     - 7
     - 4
     - 5
   * - ``shestakov-nonlinear``
     - 17
     - 14
     - 17, ``MeshLimited`` at 0.037

Shestakov's steady flux is known in closed form, and there the estimate is the true
error to three figures at every mesh tried. It is also a case refinement does not
cure. With its plain Neumann axis the scheme leaks a flux of order :math:`h` through
the axis, and the flux needed at the first face is of order :math:`h` too, so their
ratio stays at 0.036 from 20 cells to 80 at :math:`k = 3`; :math:`k = 5` halves it.
Declaring the axis zero-flux stops the leak, and moves the worst face to the axis
itself, where the error does fall with :math:`h`.

What it does not tell you:

* **It is the error in the flux, not in the profile.** Where transport is stiff a
  small flux error means a smaller one in the gradient. Where it is weak, it does
  not.
* **With a source that depends on the solution**, :math:`N` carries the error of the
  profile it was computed from. That was below 0.1% on the model above at
  :math:`k` = 2 and 3, with feedback that raised the heating twentyfold, and up to
  11% at :math:`k = 1`.
* **The flux has to be known at one end.** A zero-flux end gives it, and a Neumann
  end gives it through the case's flux at that gradient. With neither, the scheme's
  numerical flux at the lower end is used, and an error common to every face is not
  seen.
* **It is measured at the faces only.** ``FluxBalanceFloor`` (:math:`f`, default 0.1)
  sets what the difference is relative to where little flux is needed, the axis
  above all.

Refused: under ``SteadyStateSolver = "TimeMarch"``; and, for the test but not the
measure, with a ``FieldModel`` or global scalars, whose own equations the balance
does not see converge, and with degree or mesh adaptation or a ladder.

Output from a steady solve
~~~~~~~~~~~~~~~~~~~~~~~~~~

``PseudoTransient`` and ``Newton`` do not advance time, so there is no elapsed
time to report and no series of timeslices to write. A run in either mode
produces **exactly two** slices:

.. list-table::
   :header-rows: 1

   * - ``t``
     - what it holds
   * - ``0`` (strictly, ``t_initial``)
     - the initial condition, written by ``initialize()``
   * - ``1``
     - the converged steady state

**The second stamp is a label, not a time.** It is
``SystemSolver::STEADY_STATE_TIME``, fixed at ``1.0`` whatever ``t_initial`` and
``t_final`` are, and it carries no physical meaning: every time-dependent input
was frozen at ``t_initial``, as above. A fixed label is what separates the
answer from the initial condition in the file — the alternatives do not, since
the solver's clock never leaves ``t_initial`` on this path, and ``run_ss()``
calls the solver with ``tFinal = 0``. So read a steady run's answer as *the last
slice*, and do not difference the two for a rate of change. Only the stamp is
``1``: what the slice evaluates — a case's ``writeDiagnostics`` and a field or
equilibrium model's geometry — is evaluated at ``t_initial``, where the solve
froze its inputs and where the ``.restart.nc`` records the same state.

``WriteDatFile`` output follows the same shape: two blocks, the second being the
converged state.

``TimeMarch`` is unaffected — it writes a slice per output cadence at real times
and stops at the first that passes the steady test, so its last slice carries
the time the state was actually reached.

**A failed steady solve writes its last state too**, at the same ``t = 1``,
before the error propagates — which is exactly the run whose state is worth
looking at. On the "ran out of continuation steps" path that is the last
*accepted* iterate, as it is after any failure under ``"NewtonStep"`` or
``"Objective"``; after a hard ``KINSol`` failure under ``"Residual"`` it is
whatever KINSOL left. Note two things about it: ``dYdt`` is zero, since a steady
solve never computes one, so a diagnostic hook reading it there learns nothing
about how far from steady the state is; and **nothing in the file
distinguishes a failed last slice from a converged one** — the exception, the
logged error and the exit status do. Writing that slice can fail in its own
right, in a diagnostic hook for instance; that error is logged and the files are
closed, and the error the run raises is still the solve's. A time-marching run
whose ``IDASolve`` fails does the same with the state at which IDA stopped.

**Running out of rejected steps is not a failure.** A solve that has had more
than ``MaxRejectedSteps`` continuation steps rejected stops, logs a warning, and
returns ``OutOfSteps`` with its last accepted state — which the run then writes
and carries on with as its result, adjoint solve included. Under ``"Residual"``
the warning gives the residual reached, and one stalled just above the tolerance
at its round-off floor is the usual cause, that state being a usable one. Under
the other two a rejection usually means the case could not be evaluated or a
bound was breached, so look at the state before using it.

The step budget, and resuming
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``MaxContinuationSteps`` (default 200) is how many continuation steps one steady
solve may take: under ``"NewtonStep"`` a single damped Newton iteration or one
undamped solve, under ``"Residual"`` one ``KINSol`` call, a full Newton solve. A
healthy run uses ten or so and the default is a runaway backstop rather than a
budget.

Lowering it deliberately is how a solve is stopped early enough to be looked at.
Running out is not a failure of the method — the state reached and the
pseudo-time step SER has climbed to are both still good — so
``continueSteadyState()`` picks up both and carries on, where a second
``solveSteadyState()`` re-enters at ``PseudoTransientInitialStep`` and re-climbs
the ramp from the bottom.

The difference is the whole solve, not a margin on it. A nonlinear diffusion that
converges in 15 continuation steps uninterrupted takes **the same 15** in slices
of three when each slice resumes, and does not converge at all in 40 slices when
each one starts over.

Resuming drives the phases directly rather than going through ``runSolver()``,
which frees the state on its way out of a failed solve:

.. code-block:: cpp

   system.setMaxContinuationSteps(slice);
   system.initialize();
   for (bool first = true;; first = false)
   {
       try
       {
           first ? system.solveSteadyState() : system.continueSteadyState();
       }
       catch (std::exception const &)
       {
           // Out of steps for this slice, or failed: the outcome says which.
           // Nothing has been freed; Y still holds the last accepted iterate
           // and ptcStep the dt it was reached at.
       }
       if (system.lastSteadyOutcome() != SystemSolver::SteadyOutcome::OutOfSteps)
           break;
       // ... inspect lastSteadyStats(), lastObjectiveEstimate(), yJac ...
   }

``lastSteadyStats()`` describes the slice that just ran, not the solve as a
whole, so a caller wanting the total sums them. It includes the objective
estimate's cost when that is armed, so the number a driver reads is the whole of
what the slice spent.

From Python
"""""""""""

``manta.SteadySolve`` wraps the same three phases, and is the form to prefer: a
slice loop owns live SUNDIALS objects that nothing else frees, so leaving the
block is what guarantees teardown.

.. code-block:: python

   runner.configure({..., "MaxContinuationSteps": 5})

   with manta.SteadySolve(runner, estimate=False) as solve:
       for outcome, stats in solve:
           print(stats["residual_norm"], stats["pseudo_transient_step"])
           if good_enough(runner.getSolution(0, points)):
               solve.stop()

Iterating yields ``(outcome, stats)`` and ends of its own accord when a slice
returns anything but ``SteadyOutcome.OutOfSteps``, or ``Refined`` under
``DegreeAdaptation`` (below). ``stop()`` ends the loop and
still writes the result; ``abandon()``, and any exception out of the block, ends
it and writes nothing. ``runner.configure(...)`` while a loop is live abandons it
the same way.

``residual_norm`` is the steady :math:`\|F\|` at the state the slice returned, under
every ``SteadyStateTest``. The ``NewtonStep`` and ``Objective`` tests accept a step
without evaluating :math:`F` at its result, so for them it costs one residual a
slice, or none when the objective estimate is on and has just evaluated it. It is
``nan`` where the case has no residual at that state.

``OutOfSteps`` is *returned*, not raised — a budget, ``MaxContinuationSteps`` or
``MaxRejectedSteps``, is spent and nothing is wrong. So is ``Stalled``, under the
objective test, which ends the loop. A genuine ``SolverFailed`` raises, having written the last state it
reached, so a driver tells the two apart without reading a message.

The state between slices is the state reached: each slice refreshes what
``getSolution``, ``getDerivative`` and ``getPostprocessedSolution`` read. The
underlying methods are ``start_steady``, ``continue_steady``, ``finish_steady``
and ``abandon_steady`` for a driver that wants the loop written out.

``estimate`` is a cost knob. Every finished solve estimates the objective and its
remaining error (``objectiveEstimate()``), which costs a residual, a Jacobian
build and a solve — charged *per slice*, so a driver reading the estimate only at
the end should pass ``estimate=False`` and let the last slice produce the one
that counts. Without ``solveAdjoint`` there is nothing to estimate and nothing to
pay. ``EstimateObjectiveOnFinish = false`` turns it off for a whole run.

Under ``DegreeAdaptation`` each level is solved in slices. The slice that
converges a level finishes the run on it, exactly as an unsliced level ends, and
if the loop raises the degree it builds the next level from that answer and
returns ``SteadyOutcome.Refined``; the iterator carries on through it as through
``OutOfSteps``, and ``stats["degree"]`` names the level each slice was on. The
levels, and the answer, are those ``run_ss()`` reaches -- the two run one loop,
``DegreeAdaptationLoop``, and a sliced run lands on the same state bit for bit.
``stop()`` part way through a level writes the state reached, at the degree
reached. ``MeshAdaptation`` and the ladders are still refused: they replace the
mesh as well as the solver.

Through the JAX FFI
'''''''''''''''''''

``manta.jax.FFIRunner`` implements the same four names as FFI ops, so
``manta.SteadySolve(ffi_runner)`` works unchanged. They keep their lowercase
spelling rather than being disabled the way ``run`` and ``run_ss`` are, because
that is what the context manager calls.

``steadyStats()`` and ``objectiveEstimate()`` need no FFI op — they read
host-side state and touch no device memory, so the inherited ``Runner`` methods
serve. The same holds for ``solve_adjoint()`` and the three reads beside it
(:ref:`adjoint-on-demand`).

CPU only, like ``Run`` and ``Run_ss``. In eager code a slice returns a
``SteadyOutcome``, which forces the sync a Python ``while`` needs. Under a trace
— ``jit``, a ``custom_jvp`` — the solve has not run yet, so the outcome is the
traced ``int32`` it will produce. ``SteadyOutcome`` is an ``enum.IntEnum``, so
that scalar is tested against its members in the same way:

.. code-block:: python

   outcome = ffi_runner.start_steady()
   jax.lax.cond(jnp.equal(outcome, manta.SteadyOutcome.Converged),
                ffi_runner.finish_steady, ffi_runner.abandon_steady)

A *loop* of slices cannot be traced, since how many there are depends on the
outcomes; it belongs in eager code, or inside an ``io_callback``.

What the solve did
~~~~~~~~~~~~~~~~~~

Every steady solve prints what it is about to do — mode, mesh, the test and its
threshold, the starting ``dt`` and the SER settings, and under ``"Residual"`` the
starting ``||F||`` — then how it ended. That is
unconditional, matching ``TimeMarch``, which prints a line per output slice and
three IDA totals at the end.

``SteadyStateDiagnostics = true`` adds the cost. This is ``AdjointPoster`` under
``SteadyStateTest = "Residual"`` with ``NewtonJacobianReuse = 10``:

.. code-block:: text

   Steady solve: PseudoTransient on 6 cells at k = 3, tolerance 1e-10
     initial ||F|| = 11.6291, dt = 0.05, SER rate 1, floor 2, max step inf
     converged: ||F|| = 4.38347e-13 after 5 continuation steps.
   Steady solve statistics -- converged
     continuation steps      : 5  (0 rejected)
     KINSOL Newton iterations: 36
     residual evaluations    : 47  (of which KINSOL: 41)
     Jacobian builds         : 7  (KINSOL asked for 7)
     Jacobian solves         : 36

Under ``"NewtonStep"`` and ``"Objective"`` the block has the same lines. The
Newton iterations are then ``SUNNonlinSol_Newton``'s, whatever the label says,
and the two KINSOL counts in brackets are zero.

It is off by default because a steady solve is often run in a loop by an
optimisation driver, where a block per solve is noise. It prints on **failure**
as well, labelled with which failure — that is the case it is most useful in.

Reading the numbers:

* **continuation steps** are outer iterations, one ``KINSol`` call each under ``"Residual"``. A rejected one restored the state and cut ``dt``; a run that rejects most of its steps is one whose ``dt`` is growing faster than the problem will take, so lower ``PseudoTransientSERFloor``.
* **residual evaluations** are the true total. Under ``"Residual"`` that is KINSOL's own plus the merit function's, which costs one per continuation step plus one on entry; under the other two it is one per Newton iteration plus one at the state returned. It is the number ``PERFORMANCE.md`` cares about.
* **Jacobian builds against solves** is the useful split. A build assembles and factorises the per-cell blocks; a solve is the static condensation that reuses them. With ``NewtonJacobianReuse`` above 1 a factorisation is kept across Newton iterations, so on a nonlinear problem builds are far fewer — ``AdjointPoster`` above pays 7 against 36. At the default of 1, or on a *linear* problem, where each inner solve converges in one iteration, the two coincide.

The same numbers are available programmatically from
``SystemSolver::lastSteadyStats()``, filled in whether or not they were printed
and whether or not the solve converged.

Per continuation step
~~~~~~~~~~~~~~~~~~~~~

``SteadyStateStepDiagnostics = true`` reports each continuation step as it ends,
one row per step. For the same solve:

.. code-block:: text

   Steady solve: PseudoTransient on 6 cells at k = 3, tolerance 1e-10
     initial ||F|| = 11.6291, dt = 0.05, SER rate 1, floor 2, max step inf
     step          dt       ||F||  iters    res    jac  solves  outcome
        0   5.000e-02   2.293e+00     13     15      2      13  accepted
        1   2.536e-01   2.726e-01     11     13      2      11  accepted
        2   2.133e+00   5.258e-03      8     10      1       8  accepted
        3   1.106e+02   2.032e-06      3      5      1       3  accepted
        4   2.861e+05   4.383e-13      1      3      1       1  accepted
     converged: ||F|| = 4.38347e-13 after 5 continuation steps.

The point of the table is what the totals cannot say: **the cost is mostly in the
first two steps.** 24 of the 36 Newton iterations go on getting ``||F||`` from
11.6 to 0.27, and the last two steps together cost 4. A solve that took twenty cheap steps and one that
took three expensive ones report similar totals and want opposite things done to
them, and only the trace distinguishes the two.

The two flags are **independent** and compose: either can be had on its own. A
trace is the more specialised request, so it is not nested inside the summary.

Reading the columns, under ``"Residual"``:

* ``dt`` is the pseudo-time step the call was *damped with*, before SER updates it — so the row shows what was tried, not what will be tried next.
* ``||F||`` is the **steady** residual after the call, which is not the norm ``KINSol`` converged. KINSOL sees the damped residual, and a small enough ``dt`` makes that small whatever the state; the merit function re-evaluates at ``dt = infinity``. That extra evaluation is why ``res`` exceeds KINSOL's own count by exactly one per step.
* ``iters``, ``res``, ``jac``, ``solves`` are that step's Newton iterations, residual evaluations, Jacobian builds and Jacobian solves. They sum to the totals, with one documented offset: the merit function is evaluated once *before* the loop, so ``sum(res) + 1`` is the total. ``sum(jac)`` and ``sum(solves)`` are equalities unless the objective estimate or ``SteadyStateMeasureCorrection`` is on, which adds a residual, a build and a solve after the loop.
* ``outcome`` is ``accepted`` when the step reduced ``||F||``, ``rejected`` when it was rolled back and ``dt`` cut, and ``FAILED (n)`` for the ``KINSol`` return that ends the solve. A failing row is printed before the exception propagates, which is the case the trace is most useful in — and ``||F||`` is ``nan`` there, because no steady residual was evaluated after that call.

Under ``"NewtonStep"`` and ``"Objective"`` the same solve reads

.. code-block:: text

     step          dt       ||F||  iters    res    jac  solves        |d1|       ss|d|  outcome
        ...
        4   8.453e+00   7.536e-03      1      1      1       1   7.117e-01         nan  accepted
        5         inf   5.356e-05      1      1      1       1   4.023e-03   8.046e-02  converged

``||F||`` is there the steady residual at the **start** of the step. ``|d1|`` is
the step's first correction in the error weights, and ``ss|d|`` the quantity an
undamped solve is tested on, ``nan`` on a damped step; ``"Objective"`` adds a
column for its own test. ``dt = inf`` marks an undamped attempt, and ``outcome``
says in words what became of the step: a halved one is ``accepted, step x 0.5``,
and an undone or refused one says why.

``SystemSolver::lastSteadyStepStats()`` returns the same records as a vector, in
order, **filled whether or not they were printed** — so a driver can have the
trace without putting it through ``stdout``. It is cleared at the top of every
``solveSteadyState``, so it describes one solve rather than the solver's history,
which matters for ``PyRunner``: it runs many solves on one object.

Over a whole run
~~~~~~~~~~~~~~~~

One run holds one steady solve, except under :ref:`degree adaptation
<degree-adaptation>`, mesh adaptation and the ladders, which build a solver per
level and solve at each. There the totals above are *per level*, and
``SteadyStateDiagnostics`` adds a total over the degree loop's levels, or a
ladder's rungs (``Ladder totals``), after the last one:

.. code-block:: text

   Degree adaptation totals -- 4 levels, one steady solve each
     continuation steps      : 15  (0 rejected)
     KINSOL Newton iterations: 71
     residual evaluations    : 105  (of which KINSOL: 86)
     Jacobian builds         : 19  (KINSOL asked for 19)
     Jacobian solves         : 71

That is the number to compare against a fixed-degree run, since the whole bet of
adapting the degree is that the coarse levels are cheap enough to be worth
paying for. It is printed even at one level, where it duplicates that level's
own block: a log whose shape depends on how many levels a run happened to take
is one nothing can read mechanically.

.. note::

   Before this was fixed, a ``PseudoTransient`` or ``Newton`` run wrote **only**
   the ``t = 0`` slice: every output call lived inside the time loop, which
   those two modes skip. The converged state still reached ``getSolution()`` and
   the ``.restart.nc``, so the Python API was correct and only the files were
   wrong. A physics case's ``writeDiagnostics`` hook is called from the same
   place and so was never called at all, which is why a steady run's diagnostic
   groups were empty.

Under ``SteadyStateTest = "Residual"`` the inner solve for both modes is
**KINSOL**, and otherwise SUNDIALS' ``SUNNonlinSol_Newton``; both drive the same
static condensation IDA does. MaNTA links ``sundials_kinsol`` whichever a run
selects — see :doc:`install` if the build stops at ``kinsol/kinsol.h``.

Controlling the inner solve
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Four keys control it. They apply to ``PseudoTransient`` and ``Newton`` alike —
pseudo-transient continuation *is* Newton on a damped residual — and not at all
to ``TimeMarch``. The first two are read under every ``SteadyStateTest``; the last
two are KINSOL's, and read only under ``"Residual"``.

``NewtonJacobianReuse``
   How many Newton iterations of one inner solve may share one Jacobian
   factorisation (KINSOL's ``msbset``). ``1``, the default, is full Newton; larger is modified Newton. **This is the
   setting the** ``jac`` **and** ``solves`` **columns above measure**, and the
   section below is about why it is worth setting per case.

``NewtonMaxIterations``
   Newton iterations one inner solve may take before handing back to the
   continuation loop. Under ``SteadyStateTest = "Residual"`` that is every
   ``KINSol`` call, and the default is **20 against KINSOL's own 200**,
   deliberately: an inner solve only has to make progress, because SER re-damps
   and tries again from a better ``dt``. Under the default ``"NewtonStep"`` it caps
   only the undamped solves, a damped step being a single iteration. Raise it for
   ``SteadyStateSolver = "Newton"``, where there is no outer loop to fall back on.

``NewtonStepTolerance``
   KINSOL's scaled-step test. A ``KINSol`` below it returns
   ``KIN_STEP_LT_STPTOL`` — which the continuation loop treats as *ordinary* and
   answers by damping, not as a failure. So raising it makes inner solves give up
   sooner and ``dt`` be cut more eagerly: a continuation-schedule control wearing
   a tolerance's clothing. Zero leaves KINSOL's ``uround^(2/3)`` ≈ 3.7e-11.

``NewtonScaling``
   ``Unit`` (default) or ``ErrorWeights``. KINSOL's convergence tests are on
   *scaled* quantities, so unit scaling makes them dimensional: on a case carrying
   densities near 1e19 beside temperatures near 1e3, one ``SteadyStateTolerance``
   means something different for each variable and the largest dominates.
   ``ErrorWeights`` fills ``u_scale`` from the same weights IDA's WRMS norm uses
   (:ref:`error-weights`), refreshed every continuation step because they depend on
   the state and the state moves a long way, and multiplies ``f_scale``'s mesh
   weights by them. One honest limitation: the residual does not carry the
   solution's units, so a properly derived ``f_scale`` would be a different vector.

.. _jacobian-reuse-measurement:

What Jacobian reuse actually trades
"""""""""""""""""""""""""""""""""""

The three costs are not comparable, and the ordering is what makes this worth a
key rather than a constant:

* **A Jacobian solve is always cheap.** It is a static condensation against a
  factorisation that already exists.
* **A Jacobian assembly is at least as expensive as a residual evaluation**, and
  the ratio is set by *your physics case*, not by the solver. A case whose flux
  is differentiable — hand-written derivatives, ``AutodiffTransportSystem``, JAX —
  pays value-and-gradient against value, which is more but not by much. A case
  whose Jacobian comes from finite-differencing expensive flux calls pays many
  flux evaluations per assembly, and **assemblies then dominate the run**.

So raising ``NewtonJacobianReuse`` trades assemblies away for extra Newton
iterations, and each of those costs a residual evaluation plus a (cheap) solve.
Which side wins is a property of how your flux model is differentiated. **That is
the whole reason this is configurable**, and it is why there is no default that is
right for every case.

What follows was measured under ``SteadyStateTest = "Residual"``, where every
inner solve is iterated. Under ``"NewtonStep"`` a damped step is one iteration
with its own build, so reuse acts only in the undamped solves.

KINSOL's own default is 10. At the cheap-Jacobian end of the range that is
conservative — measured on ``AdjointPoster``, an analytic flux, at k = 3, driving
the residual to 1e-10:

.. list-table::
   :header-rows: 1

   * - ``NewtonJacobianReuse``
     - 800 cells
     - builds
     - solves
     - residual evals
   * - 1 (full Newton)
     - **3.39 s**
     - 15
     - 15
     - 26
   * - 2
     - 3.64 s
     - 10
     - 17
     - 28
   * - 5
     - 4.94 s
     - 8
     - 25
     - 36
   * - 10
     - 6.21 s
     - 7
     - 32
     - 43
   * - 20
     - 8.30 s
     - 5
     - 45
     - 56

Full Newton is 1.8× faster *there*, and the gap widens with the mesh — at 200
cells it is 0.18 s against 0.21 s. ``AdjointPoster`` differentiates cheaply, so it
sits at the end of the range where assemblies are nearly free.

Measured on the three benchmarks under ``python-examples/``, in the units
``PERFORMANCE.md`` uses — calls into the ``TransportSystem``, split into flux
evaluations (residual cost) and derivative evaluations (assembly cost):

.. list-table::
   :header-rows: 1

   * - case
     - mode
     - reuse
     - flux calls
     - derivative calls
   * - Park
     - ``TimeMarch``
     - —
     - 1504
     - 400
   * - Park
     - ``PseudoTransient``
     - 10 / 1
     - 176
     - 64
   * - Park
     - ``Newton``
     - 10 / 1
     - **128**
     - **48**
   * - Jardin
     - ``TimeMarch``
     - —
     - 4256
     - 1088
   * - Jardin
     - ``PseudoTransient``
     - 10
     - 2560
     - 384
   * - Jardin
     - ``PseudoTransient``
     - 1
     - 544
     - 320
   * - Jardin
     - ``Newton``
     - 10
     - 3264
     - 480
   * - Jardin
     - ``Newton``
     - 1
     - **416**
     - **256**
   * - Shestakov
     - ``TimeMarch``
     - —
     - 7808
     - 1216
   * - Shestakov
     - ``PseudoTransient``
     - 10
     - *fails*
     - *fails*
   * - Shestakov
     - ``PseudoTransient``
     - 1
     - 1920
     - 704
   * - Shestakov
     - ``Newton``
     - 10
     - *fails*
     - *fails*
   * - Shestakov
     - ``Newton``
     - 1
     - **1792**
     - **640**

Three things to take from it.

**Park does not care, and that is the control.** Its ``chi`` is constant, so the
flux is linear in the unknowns, every inner solve converges in one Newton
iteration, and there is never a second iteration to reuse a Jacobian across. A
setting that changed Park's numbers would be evidence of a bug, not of tuning.

**On the two nonlinear cases, reuse is not a trade — it loses on both axes.**
Jardin under ``Newton`` costs 416 flux and 256 derivative calls at reuse 1
against 3264 and 480 at reuse 10. Fewer assemblies *per iteration* bought so many
extra iterations that the total assembly count went up as well. The trade
described above is real only while the Jacobian is stable enough that a stale one
still points somewhere useful; on a strongly nonlinear problem it is not, and the
extra iterations are pure loss.

**At reuse 10, Shestakov does not converge at all**, in either steady mode,
returning ``KIN_MXNEWT_5X_EXCEEDED``. A Jacobian ten iterations old gives a bad
enough direction that the step clamp fires five times running. At reuse 1 both
modes converge, and ``PseudoTransient`` beats ``TimeMarch`` four to one — which
reverses the note in ``../shestakov-nonlinear/`` that continuation costs 2.5× what
time marching does. That measurement was taken at reuse 10 and is a statement
about ``msbset``, not about pseudo-transient continuation.

So KINSOL's default of 10 suits neither of MaNTA's nonlinear benchmarks, and on
one of them it is the difference between converging and not; MaNTA's default is
therefore 1. The cost model above says the opposite case exists -- a physics case
whose Jacobian is finite-differenced from expensive flux calls pays far more per
assembly than these do, and would rather have the iterations -- and that is what
raising it is for.

.. _bounded-variables:

Bounded variables
-----------------

A variable declared ``Positive`` or ``NonNegative`` (:doc:`physics_interface`,
"Bounding a variable") is held to its bound by every solve, in the same two
moves: a residual asked for at a breaching state is **refused** --- a recoverable
failure, with the physics not called --- and a step whose result breaches is
**not taken**. What each solver does with that:

``SteadyStateTest = "NewtonStep"`` (the default)
   Each Newton correction is first scaled so that it covers at most the fraction
   ``BoundStepFraction`` (default 0.9) of the distance from the iterate to the
   bound, at every value the bound is checked at --- the fraction-to-the-boundary
   rule of interior-point methods. The whole correction is scaled, so its
   direction is kept. A correction the rule shortened never ends the solve: near
   a bound it can be arbitrarily small with the iterate far from converged, so
   the convergence test waits for a correction the rule left whole. The rule
   changes the path of the iteration and never the solution it converges to.
   The steady statistics report ``shortened_steps`` and
   ``smallest_step_factor``, and ``SteadyStateStepDiagnostics`` marks each step
   that shortened any. ``BoundStepFraction = 1`` turns the rule off.

   A damped continuation step's result is still checked before it is accepted. If it
   breaches, ``Y`` goes back to where the step started and the step counts as a
   rejection: ``dt`` is cut by four, towards ``MaxRejectedSteps``. An undamped
   attempt whose iterate or result breaches fails like any other, and
   continuation carries on damped. Checking before acceptance is cheaper than
   discovering the breach at the next step and undoing it, which is what a
   non-finite residual costs. On the saturating-sink fixture of
   ``VariableBoundTests.cpp``, whose first damped step would take the profile
   far below zero, the solve takes 8 continuation steps with the rule, one of
   them shortened and none refused; 11 with the rule off, three refused; and 14
   when the breach is found only at the next step and undone.

``SteadyStateTest = "Residual"``
   KINSOL answers a refused residual by halving its Newton step, up to five
   times; a step still breaching after that ends the call, and the loop rejects
   it as it rejects a step that raised ``||F||`` --- ``uPrev`` restored, ``dt``
   cut by four. Every iterate KINSOL accepts has been evaluated, so none
   breaches.

Time marching
   IDA answers a refused residual by cutting the step by four and trying
   again, as for any convergence failure. Its converged corrector, which IDA
   never evaluates, is checked before the error test: with a bounded variable
   IDA is given SUNDIALS' Newton wrapped so that a breaching result is a
   convergence failure too. IDA's own ``IDASetConstraints`` is not used: it
   bounds only at zero, sees the coefficients rather than the :math:`u^*` the
   superconvergent scheme evaluates, and projects a small violation onto the
   bound instead of refusing it. ``IDACalcIC`` holds ``u`` fixed, so it can
   breach only through :math:`u^*`, which ``q`` moves; the consistent initial
   condition it returns is checked.

A breach no step size can cure --- the solution itself crossing the bound ---
ends the solve, and the message names the variable, the place, the value and
the bound: ``IDASolve could not complete at t = 0.1515: 30 states breached a
bound on the way, the last n = -4.35e-13 at x = 0.489, breaching the bound n > 0
(Positive)``. A steady solve stopped by ``MaxRejectedSteps`` or by its step
budget says the same in its warning or its exception. An initial condition, a
restart state or the state a steady solve starts from that breaches a bound is
refused before anything is evaluated, and named; for a ``NonNegative`` variable
that includes a state brought onto a new degree or mesh by adaptation, whose
projection can undershoot. ``SystemSolver::boundRejections()`` counts the states
a run refused, and ``lastBoundViolation()`` is the last of them.

A case that bounds nothing takes none of this path: no check, no wrapper, and
output bit for bit what it was.

.. _degree-adaptation:

Choosing the polynomial degree
------------------------------

``DegreeAdaptation = true`` picks the global polynomial degree by solving,
measuring how well resolved the answer is, and re-solving at a higher degree
until it is good enough:

.. code-block:: toml

   [configuration]
   SteadyStateSolver = "Newton"
   SteadyStateTolerance = 1.0e-10
   PolynomialDegree = 2           # where to start
   DegreeAdaptation = true
   DegreeTolerance = 1.0e-9       # relative L2 error to reach
   MaxPolynomialDegree = 12       # where to give up
   MaxDegreeIncrement = 3         # most degrees to add at once (the default)

On ``AdjointPoster`` at 6 cells, at the default ``tau = 1``, that is four
solves — ``k`` = 2, 5, 8, 11 — taking the estimated error 4.2e-2, 1.7e-4,
3.2e-7, 6.8e-10. The error against the case's closed-form steady state is
1.8–2.7 times the estimate at every level, ending at 1.3e-9; see the sixth point
below for why that ratio depends on ``tau``.

That is the default target, the solution. ``AdaptationTarget = "Objective"``
measures each level by the objectives instead — each one's estimated
discretisation error against its share of ``ObjectiveTolerance`` — and is
described, with what it costs and whether it meets its tolerance, in
:ref:`adaptivity-objective`. The estimate below, and the fourth and sixth of the points
after it, are the solution target's; the rest holds for both.

The estimate is the gap between the solution and its own postprocessing,
:math:`E_K^2 = \|u^* - u_h\|^2_{L^2(K)} / |K|` per cell (Capasso *et al.*
eq. 15). Every level reports two aggregates:

.. code-block:: text

   k = 2: relative L2 error 4.178e-02 (variable 0), absolute 2.454e-02,
          worst cell 5.062e-02 at cell 1

The **relative L2 error** drives the decision, because it is the quantity the
benchmarks quote. The **worst cell** is the binding constraint on a *single*
global degree, and is the one to look at if the loop converges while some corner
of the domain is plainly unresolved — a graded mesh, not a higher degree, is the
answer to that.

The degree rises by Giorgiani's rule, :math:`\Delta k = \lceil \log_b(E/\epsilon)
\rceil`, with :math:`b` = ``DegreeAdaptationBase`` between 10 and 100. A larger
base is a more aggressive assumption about what one extra degree buys, so it
asks for *fewer* of them. The rule assumes no convergence *order* at all, which
is deliberate: :math:`u^*`'s observed rate is not dependable enough to calibrate
against — see :doc:`superconvergence`.

``MaxDegreeIncrement`` then caps each step, at 3 by default. The rule is free to
ask for a large jump from a coarse first solve — the run above asked for +8 from
``k`` = 2 — and taking it would clear most of the budget without reporting
anything on the way. The cap costs solves and buys a legible trajectory; when it
binds, the run says so::

   raising k from 2 to 5 (the rule asked for +8, capped at +3)

Six things worth knowing:

* **Each level is a new evaluation plan** for the physics case, so the case has to
  be able to follow one: it declares ``RegridPolicy::InPlace``, or the
  configuration sets ``RebuildPhysicsOnRegrid = true`` to have a new instance
  built for each level. Otherwise the run is refused before its first solve.
  Every case in this tree declares ``InPlace``. See :ref:`evaluation-plans`.
* **It implies** ``Superconvergent = true``. The whole estimate rests on
  :math:`u^*` being the better of the two approximations, which is only assured
  with the superconvergent scheme on. Setting ``Superconvergent = false``
  alongside it is refused rather than silently overridden; leave the key out and
  it is enabled for you.
* **Steady solves only.** ``SteadyStateSolver = "TimeMarch"`` is refused: the
  estimate cannot separate spatial from temporal error, and the transfer between
  levels drops the BDF history.
* **The tolerance is relative**, to each variable's own :math:`L^2` norm, so one
  number means the same thing for variables in different units. It is floored by
  ``AbsoluteTolerance``, which is what stops a solution that is *identically
  zero* — ``LinearDiffusion`` with zero Dirichlet data at both ends, say — from
  dividing one round-off by another and climbing to the ceiling for nothing.
* **The ceiling warns rather than failing.** Reaching ``MaxPolynomialDegree``
  without meeting the tolerance leaves the best available answer in the output
  and logs a warning. A run that stopped there did not converge, whatever the
  files look like — and it may be telling you something: an endpoint
  singularity is exactly what raising the degree cannot fix. ``NonlinDiffTest``
  climbs to the ceiling because its steady state behaves like
  :math:`(1-x)^{1/3}` at the upper boundary, and the estimate falls only like
  :math:`1/k`. A graded mesh is the answer to that, not a higher degree; the
  *worst cell* line tells you where to put one.
* **The estimate depends on** ``tau``; **the error hardly does.** :math:`E`
  sees only the part of :math:`u_h`'s error that the postprocessing removes.
  That part grows as ``tau`` falls, and the rest, which :math:`u^*` shares,
  barely moves. On ``AdjointPoster`` at 6 cells :math:`E` falls roughly as
  ``1/tau`` between 0.1 and 20 while the error changes by less than ten. So a
  large ``tau`` makes the estimate optimistic and the loop stops short of its
  tolerance: at ``tau = 20`` it stops at ``k`` = 10 with an error of 1.1e-8
  against a target of 1e-9, and with ``tauScaling = "Diffusive"`` (``tau`` ≈
  50–220 there) at ``k`` = 9 with 6.9e-9. At ``tau = 0.1`` the estimate matches
  the error to 5%, but the error itself is larger and it takes a fifth solve.
  Under a large or diffusively scaled ``tau``, set ``DegreeTolerance`` below the
  accuracy you need. ``python-examples/paper-figures/degree_loop.py`` reproduces
  these numbers.

Each level writes output, so the files left behind are the final level's. Levels
after the first start from the previous one's solution, projected onto the new
space; see `Restarting`_ for what that projection costs, which for refining is
nothing.

.. note::

   The degree is **global**. Per-cell degrees are a much larger change than they
   look — ``DGSolnImpl`` holds one ``k`` and one basis by value, and there are
   some 320 ``(k+1)`` sites in the core — and the measurements in
   ``MESH-REFINEMENT.md`` say most of the available win does not need them.

   Adaptation is also refused alongside spatial adjoint parameters: those are
   indexed by physics node, so changing the degree changes how many parameters
   there are. So is a ``FieldModel`` or an ``EquilibriumModel``, which the adaptive
   drivers cannot carry from one level's solver to the next.

.. _error-weights:

Error weights
-------------

IDA's error test, its Newton test, the field sweep's stopping test and the
``NewtonStep`` steady test all measure in one weighted norm, with weight
:math:`1 / (\mathrm{rtol}\,|y_i| + \tau_i)` on every unknown. The relative part
is pointwise in every scheme; ``ErrorWeights`` chooses the absolute part
:math:`\tau_i`, class by class:

``AlgebraicMax`` (the default)
   ``u`` and ``lambda`` at ``AbsoluteTolerance``; ``sigma``, ``q`` and the
   auxiliary variables at the larger of that and ``RelativeTolerance`` times
   the variable's largest magnitude on the grid.
``Pointwise``
   ``AbsoluteTolerance`` for everything.
``AllMax``
   ``AlgebraicMax``, with ``u`` and ``lambda`` floored the same way.
``Derivative``
   ``q`` held to what ``u``'s tolerance implies across the cell,
   :math:`(\mathrm{rtol}\max|u| + \mathrm{atol}) / h`, and ``sigma`` to that
   times :math:`\max|\sigma| / \max|q|`.
``DerivativeLocal``
   ``Derivative``, with ``sigma``'s tolerance propagated through the local
   :math:`\partial\hat\sigma/\partial q` and :math:`\partial\hat\sigma/\partial u`
   that the last Jacobian build recorded -- no extra physics call, and lagging
   the state by however many steps ago that build was. Before the first build
   it is ``Derivative``.
``Hybrid``, ``HybridLocal``
   The stricter, per cell, of ``Derivative`` (or ``DerivativeLocal``) and
   ``AlgebraicMax``.

``SuppressAlgebraicError``, below, is a separate key and composes with any of
these.

**Why the default is not** ``Pointwise``. A pointwise absolute tolerance holds
``sigma`` and ``q``, wherever they pass near zero, to ``AbsoluteTolerance`` in
absolute terms. Next to a Dirichlet wall that goes wrong in a specific way: the
Chebyshev nodes crowd against the wall, the diffusive mode there is stiff, and
backward Euler puts a stiff component on its slow manifold with a lag of about
:math:`h\,\mathrm{d}g/\mathrm{d}t`. The lag is small in ``u``, but ``q`` and
``sigma`` are derivatives of it across the node spacing, and the weights demand
near-``atol`` precision of them. IDA then reads as local error something that is
constant while ``h`` is and jumps when ``h`` doubles: a step at ``h`` passes
with ``dsm`` 0.003, the doubled attempt fails with 1.6, and the order never
leaves one. Measured on the manufactured theta pinch at ``k = 5, 6`` with two
field intervals per cell, ``rtol`` 1e-9: under ``Pointwise``, 5 runs in 80
(10 ``rtol`` jitters of 1e-4, both field solves, two compilers) crawled at
~25000 steps against ~200, under the exact field solve as well as the
iterative one, at any ``FieldSolveTolerance``, and which runs crawled was set by
round-off -- a different compiler or BLAS picked different ones. Under every
other scheme, none did:

.. list-table::
   :header-rows: 1
   :widths: 22 12 16 50

   * - ``ErrorWeights``
     - crawls
     - steps
     - work against accuracy, regression configs
   * - ``Pointwise``
     - 5 / 80
     - 175–260
     - the baseline
   * - ``AlgebraicMax``
     - 0 / 80
     - 111–132
     - identical where nothing is near zero; better on ``AuxVarTest``,
       ``AuxVarADTest``, ``MatTestAlpha``; 1.3–2.5x the error at matched cost on
       ``ThetaPinch``; monotone in the tolerance everywhere
   * - ``AllMax``
     - 0 / 80
     - 110–126
     - worse on ``AuxVarTest`` (5x) and ``MatTest``
   * - ``Derivative``
     - 0 / 40
     - 92–95
     - best on ``ThetaPinch`` and ``AuxVarTest``; worse on ``LinearDiffusion``,
       ``nonlin``, ``MatTest``, ``MatTestAlpha``; error *rises* 6x as
       ``AuxVarADTest``'s tolerance tightens
   * - ``DerivativeLocal``
     - 0 / 80
     - 88–93
     - the best ``ThetaPinch`` point; local kappa helps where kappa varies
       (``nonlin``, 3.5x), but still loses on the same four
   * - ``Hybrid``, ``HybridLocal``
     - 0 / 80
     - 111–132
     - as ``AlgebraicMax``, but not monotone on ``AuxVarTest``

The regression column compares each scheme at a config's own tolerances and at
ten times tighter against a run a thousand times tighter under ``Pointwise``,
cost counted as residual evaluations plus twice the Jacobian builds; six
configs gave usable references. ``AlgebraicMax`` is the default because it is
the one scheme that ends the crawl without ever making a tolerance mean less.
The ``Derivative`` family shows what is right about the wall layer -- ``q``'s
tolerance follows from ``u``'s -- but :math:`\mathrm{tol}_u / h` is too loose in
general, since on a diffusion problem ``q`` drives the flux that drives ``u``.
``SuppressAlgebraicError``, measured on the same grid, also ends the crawl at a
third of the steps, and stops controlling the error on some configs; see below.

.. _suppress-algebraic-error:

Dropping the algebraic rows from the error test
-----------------------------------------------

``SuppressAlgebraicError = true`` calls SUNDIALS' ``IDASetSuppressAlg``, which
takes ``sigma``, ``q``, ``lambda`` and ``phi`` out of IDA's local error test and
leaves only ``u`` and the differential scalars in it. They stay in the Newton
test, so every step still solves for them; what goes is the check on their
truncation error.

**Absent, it is on for a run with a field and off otherwise** -- a field being a
``FieldModel`` or an ``EquilibriumModel``, at any ``FieldCoupling``. Neither
setting preserves answers, and the measurements below are why the default
differs between the two kinds of run. Set the key either way to override it.

**What it costs in accuracy.** Each regression config, at its own tolerances,
against the same config at a thousandth of them; the error is the largest
difference over every output time and point, relative to the reference's largest
magnitude, and cost is residual evaluations plus twice the Jacobian builds:

.. list-table::
   :header-rows: 1

   * - config
     - off: ``u`` / ``q``
     - on: ``u`` / ``q``
     - cost, on / off
   * - ``ADTest``
     - 6.3e-8 / 1.6e-7
     - 1.4e-7 / 3.5e-7
     - 0.54
   * - ``AdjointTestProblem``
     - 2.1e-5 / 2.6e-5
     - 6.6e-5 / 1.1e-4
     - 0.65
   * - ``AuxVarADTest``
     - 8.4e-7 / 2.9e-7
     - 1.5e-6 / 5.1e-7
     - 0.69
   * - ``AuxVarTest``
     - 4.8e-7 / 1.6e-7
     - 1.9e-7 / 1.4e-7
     - 0.88
   * - ``LinearDiffusion``
     - 2.3e-5 / 3.2e-4
     - 1.1e-4 / 1.1e-3
     - 0.90
   * - ``NeumannTestLower``
     - 5.7e-4 / 3.3e-4
     - 1.9e-3 / 1.1e-3
     - 0.80
   * - ``Nonlin2``
     - 2.3e-5 / 3.9e-5
     - 9.0e-5 / 1.5e-4
     - 0.52
   * - ``PIDTest``
     - 1.4e-5 / 6.3e-5
     - 6.8e-4 / 2.2e-3
     - 0.62
   * - ``ld``
     - 3.3e-5 / 4.2e-5
     - 3.1e-4 / 5.8e-4
     - 0.66
   * - ``nonlin``
     - 1.4e-4 / 9.6e-4
     - 6.7e-4 / 8.7e-3
     - 0.84
   * - ``nonlin_ss``
     - 6.9e-4 / 1.2e-3
     - 8.0e-4 / 1.4e-3
     - 0.48
   * - ``ThetaPinch``
     - 3.3e-7 / 1.2e-6
     - 5.7e-7 / 2.2e-6
     - 0.90
   * - ``ThetaPinchNative``
     - 3.2e-7 / 1.2e-6
     - 3.6e-7 / 2.9e-6
     - 0.96

So at a given tolerance it is 1-5 times the error for 4-52% less work, with
outliers in ``ld``, ``nonlin``'s ``q`` and ``PIDTest``. Tightened tenfold, which costs about what the
default does at the stock tolerance, it is the more accurate on 11 of the 15
configs whose references converged. The four it loses -- ``Nonlin2``,
``nonlin``, ``PIDTest`` and ``ld``'s ``q`` -- are where its error stops
following the tolerance: tightening ``Nonlin2`` tenfold takes it from 9.0e-5 to
8.2e-5 with this on, against 7.6 times better with it off. (``MatTest`` and
``MatTestAlpha`` are left out: a run a thousand times tighter is not converged
there.)

**What it costs a restart.** A restart reads ``sigma`` and ``q`` back from the
file and resumes from them, so their accuracy is the restarted run's starting
point. Split at half time and resumed, against the uninterrupted run, the plain
diffusion cases come out worse with it on -- ``LinearDiffusion``'s ``q`` from
3.2e-5 to 3.2e-3, ``Nonlin2``'s ``u`` from 3.4e-8 to 1.1e-6, ``nonlin``'s
``sigma`` from 2.7e-3 to 2.0e-2 -- while ``AuxVarTest``, ``AuxVarADTest`` and both
theta pinches are as faithful either way.

**Why a field turns it on.** With the algebraic unknowns in the error test,
IDA's order selection on the coupled theta pinch either holds order 2 for 120 to
200 steps early in the transient or climbs to order 5, and round-off decides
which: on the manufactured theta pinch at ``k = 3`` on 8 cells and ``rtol``
1e-9, a run takes anywhere from 149 to 290 steps as the tolerance moves by
:math:`\pm 8\%`, under either ``FieldSolve``, and 564 on one CI runner. With it
on, every one of those runs takes 99 to 101 steps, and the two field solves
agree to ten digits. Its time error there is about five times the default's --
``N`` 4e-10 to 8e-10 against 2e-11 to 3e-10 -- and both are a millionth of the
spatial error, 7.6e-5. The field's own quantities follow ``u``: ``psi``, ``V'``,
``B`` and the pressure are within a factor of three of the default's error on
both theta-pinch configs. A step count that round-off can triple is worse than a
time error nobody can see.

**What it buys without a field.** Any problem whose flux grows steeply -- a
degenerate diffusivity, a critical-gradient model near its kink -- puts a large
``sigma`` into an error test that no reduction in step size can satisfy, because
the offending component is algebraic. The signature is an ``IDA_ERR_FAIL`` (-3)
whose ``dsm`` in the SUNDIALS log is *identical* as ``h`` shrinks, with the
Newton converging each time. Setting this key is the direct fix.

So it is the right key for a hard solve whose output is ``u``, and the wrong
one, without a field, if you intend to restart from the result or want the
error to follow the tolerance on a nonlinear flux.
``python-examples/shestakov-nonlinear`` is a problem that cannot be integrated
at all without it -- though that turns out to depend on the initial condition
rather than on the formulation, which is worth knowing before reaching for this
key. A start whose flux is badly scaled needs it; the same problem from a
physically scaled start does not. That example's ``ANALYSIS.md`` measures both.

.. _the-run-lifecycle:

The three phases
----------------

``runSolver`` is a convenience wrapper around three steps that can also be driven
separately — which is what lets a caller stop between building the initial
condition and integrating:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Step
     - What it does
   * - ``initialize``
     - Allocates the SUNDIALS objects, builds the initial condition, runs
       ``IDACalcIC``, takes its corrected result back, and opens the output files.
       So the :math:`t_0` slice of every output is the **corrected** initial
       condition — the state the time loop actually starts from, rather than the
       guess handed to ``IDACalcIC``. The two differ only in the algebraic fields
       (:math:`q`, :math:`\sigma`, the auxiliary variables, and :math:`u^\star`
       through :math:`q`); :math:`u` is differential, so ``IDACalcIC`` holds it
       fixed and it is the same either way.

       **``IDACalcIC`` is not always run.** A steady solve skips it outright:
       ``solveSteadyState`` drives the whole residual to zero from the guess, so
       a correction made first is discarded by the first accepted continuation
       step. A time-marching run skips it when it resumes from a restart at the
       file's own mesh and degree — see :ref:`warm-starts`. Either way the :math:`t_0` slice is then the guess, which is the
       state the run really started from.
   * - ``integrate(tFinal)``
     - The time loop, then the adjoint solve if requested, then the final netCDF
       and restart output.
   * - ``destroySundials``
     - Frees all of it. Idempotent, and safe to call with no preceding
       ``initialize``.

Reusing a solver
~~~~~~~~~~~~~~~~

**The three phases can be run again on the same object**, and a reused solver
gives the same answer a fresh one would — *bit for bit*. That is pinned by
``a_second_integration_on_one_solver_matches_a_fresh_one`` in
``Tests/UnitTests/SolverLifecycleTests.cpp``, at exactly zero tolerance.

The tolerance is the point rather than a flourish. A second integration used to
fail outright, with ``IDASolve`` returning ``IDA_ERR_FAIL`` on its first step,
and two defects had to combine to produce it: ``id`` was left all zeros, so IDA
was told the whole system was algebraic and ``IDACalcIC``'s return value was
discarded when it failed; and ``initialiseMatrices``, which ``initialize`` skips
when it has already run, filled the boundary arrays at a hardcoded
:math:`t = 0`, so a second run solved its initial :math:`\mathrm{d}y/\mathrm{d}t`
out of the *previous* run's final-time boundary values. Once the first was
fixed, the second run completed and looked right — and was wrong in the eleventh
digit. An approximate comparison would not have caught it.

.. note::

   Anything that reuses a solver rests on that test, so do not relax it to
   something approximate. Note also that ``initialize`` skips
   ``initialiseMatrices`` when the solver is already initialised: anything that
   function computes *once* must either be genuinely run-independent or be
   refreshed per run.

The Python ``Runner`` is unaffected either way — ``configure`` builds a fresh
solver every time — which is why the loop-over-runs pattern in the optimisation
drivers was always safe.

If you hold on to the solution after a run, note that the object mapping the
live SUNDIALS vector dangles once the run is freed; the separately owned
``yJac``/``dydtJac`` views are the ones that outlive a solve, and they are valid
after ``initialize`` as well as after ``integrate``.
