Adaptivity: the indicators, and the p → h → p driver
====================================================

MaNTA can choose its own polynomial degree and its own mesh grading. This page
says what the three quantities it measures actually *are*, which one drives which
decision, and why the sequence runs in the order it does.

Everything here was measured on the benchmarks under ``python-examples/``;
``MESH-REFINEMENT.md`` in the repository root carries the numbers, the retractions
and the failures. Where a claim below has a margin, it is stated.

All of that measures the *solution*. ``AdaptationTarget = "Objective"`` measures
an output instead — the error in the objectives the case's adjoint problem
defines — and drives both decisions from it; see :ref:`adaptivity-objective`.

Every new mesh and every new degree is a new evaluation plan for the physics case,
so a case adapted this way either declares that it follows one in place or runs
with ``RebuildPhysicsOnRegrid = true``; otherwise the run is refused before it
starts. See :ref:`evaluation-plans`.

.. _adaptivity-quantities:

The three quantities
--------------------

All three are per cell, and they answer different questions. Mixing them up is the
easiest mistake here, so the distinction comes first: **two of them say where the
error is, and one says whether spending more degree will help.**

.. list-table::
   :header-rows: 1
   :widths: 22 20 58

   * - Quantity
     - Kind
     - Answers
   * - Accuracy indicator :math:`E_K`
     - *a posteriori*
     - How large is the error in this cell, now?
   * - Modal energy fraction :math:`S_K`
     - *a priori*
     - What share of this cell's content is in its finest mode?
   * - Decay rate :math:`s`
     - *a priori*
     - How fast does this cell's spectrum fall — i.e. how smooth is the solution
       here?

The accuracy indicator :math:`E_K`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Capasso *et al.* equation (15). Per cell,

.. math::

   E_K^2 = \frac{\lVert u^* - u_h \rVert^2_{L^2(K)}}{\lvert K \rvert}

the gap between the solution and its own postprocessing, divided by the cell width
so that cells of different sizes are comparable. :math:`u^*` is the degree-\
:math:`(k+1)` reconstruction described in :doc:`superconvergence`, built on every
run with :math:`k \ge 1`.

This is what ``DegreeAdaptation`` drives from, aggregated over the mesh. It is
*a posteriori*: it measures the error that is there, using no knowledge of the
solution beyond the two approximations MaNTA already has.

.. warning::

   :math:`E_K` **needs** ``Superconvergent = true``. The whole quantity rests on
   :math:`u^*` being the better of the two approximations, and plain interpolatory
   HDG loses that. Measured on Park, the Spearman rank correlation between
   :math:`E_K`'s per-cell ranking and the true per-cell error's is **+0.11 to
   +0.40 with the flag off** against **+0.98 to +1.00 with it on** — barely better
   than chance against essentially exact. ``DegreeAdaptation`` therefore turns the
   flag on, and refuses a configuration that asks for it off.

The modal energy fraction :math:`S_K`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Persson & Peraire's smoothness sensor, as used by Woopen §4.3 and identical to
Capasso equation (13). Writing :math:`w_H` for the :math:`L^2` projection of a
cell's solution onto :math:`P_{k-1}`,

.. math::

   S_K = \frac{(w - w_H,\, w - w_H)_K}{(w,\, w)_K}

In a Legendre basis that projection just drops the top coefficient, so the
whole thing collapses to a ratio of squares of the modal coefficients. MaNTA's
coefficients :math:`\hat u_j` are those of the *orthonormal* functions
:math:`\sqrt{(2j+1)/2}\, P_j`, every one of unit norm, so

.. math::

   S_K = \frac{\hat u_k^2}{\sum_j \hat u_j^2}

— which is the familiar :math:`[a_k^2/(2k+1)] / \sum_j a_j^2/(2j+1)` written for
coefficients :math:`a_j` of :math:`P_j` itself. Applying that weighting to
orthonormal coefficients counts the norm twice.

No quadrature, and no factor of :math:`\lvert K \rvert` — the :math:`h/2` from the
reference map cancels — so it is directly comparable across a non-uniform mesh.

.. note::

   **MaNTA does not threshold** :math:`S_K` **, and the reason is measured.** It is
   an energy *share*, so it has no fixed scale and any threshold on it is a
   per-degree quantity. Between a smooth benchmark and a singular one the
   separation is **389× at k = 4 and only 2.2× at k = 2**; on one unchanged
   function :math:`S_K` moves from 1.4e-2 to 4.2e-10 as :math:`k` goes 2 → 6,
   over seven orders, while the decay rate below moves 2.04 → 5.39. Persson &
   Peraire's own :math:`S^* \sim 1/k^4` is a per-degree calibration of exactly this
   kind, and it is tuned for shock capture — it sits orders of magnitude above
   anything seen here. :math:`S_K` is reported by the sensor and is useful for
   inspection; the decisions are driven from the rate.

.. _adaptivity-decay-rate:

The decay rate :math:`s`
~~~~~~~~~~~~~~~~~~~~~~~~

**This is the quantity the grading decision is made from, so it is worth being
precise about.** After Mavriplis: within each cell, take the modal coefficients
:math:`\hat u_j` of the solution, and fit a straight line to their magnitudes on
log–log axes against the mode number,

.. math::

   \log \lvert \hat u_j \rvert = c - s \log j,
   \qquad j = 1 \ldots k

by least squares. :math:`s` is the fitted slope, negated so that **larger means
smoother**. The name is literal: it is the exponent of the algebraic rate at which
the spectrum decays, since the fit asserts
:math:`\lvert \hat u_j \rvert \sim j^{-s}`.

Why an exponent rather than a magnitude: **its scale is fixed**. A function with an
:math:`x^{a}` singularity has Legendre coefficients falling like
:math:`j^{-(a+1)}`, so :math:`s` estimates :math:`a+1` — a property of the
*solution*, not of the discretisation, the units, or the degree. That is what lets
a rule like "rougher than the interior by 2×" mean the same thing at every degree
and on every problem, where a rule on :math:`S_K` or :math:`E_K` cannot.

The theory is checkable and checks out: for :math:`\lvert x \rvert^{4/3}` the
predicted rate is :math:`j^{-7/3}`, i.e. :math:`s = 2.333`, and the sensor measures
**2.4047** — 3% agreement, which is the strongest evidence in the tree that the fit
measures decay rather than merely producing a number.

Two values are reported rather than fitted, and they are the two ends of the range:

``infinity``
   The top mode is at the round-off floor, so the cell's solution is exactly
   representable below degree :math:`k` — a constant, or any polynomial the space
   already contains. Nothing left to resolve, and the decision rule reads this as
   perfectly smooth. This is the normal answer on a problem whose steady state is
   low-order, such as ``jardin-critical-gradient``.

   It is not larger than every finite rate, though, and the decision rule does not
   treat it so. The largest rate that can be *measured* at degree :math:`k` is the
   one whose top mode sits on the floor, :math:`s_{\max} = -\log((k+1)\epsilon) /
   \log k` — 31.5 at :math:`k = 3`, 24.8 at 4, 16.3 at 8 — and a cell just above
   the floor fits a rate just under it. Both are round-off, so every rate is
   compared capped at :math:`s_{\max}`.

``zero``
   Only the top mode is above round-off, so the spectrum has no decay in it at all.
   As rough as the sensor can report.

.. _adaptivity-floor:

Two traps in the fit, both hit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Neither is obvious and both change the sign of the answer, so they are recorded
here rather than only in the source.

**A coefficient at the round-off floor must be skipped, not fitted.** A function
that is even about a cell's centre has *every odd Legendre coefficient identically
zero*. Pinning those at the floor and running the least-squares line through the
resulting alternating sequence gives :math:`s = -8.3` at :math:`k = 6` for
:math:`\lvert x \rvert^{4/3}` — a **negative** rate, i.e. the exact opposite of the
truth, on the sharpest feature in the tree. Skipping them gives the 2.4047 quoted
above.

**The floor is** :math:`(k+1)\varepsilon` **of the cell's largest coefficient, not**
:math:`\varepsilon`. Each :math:`\hat u_j` is a length-\ :math:`(k+1)` dot product,
so its round-off is bounded by :math:`(k+1)\varepsilon` times the scale of the
data. At one epsilon exactly one structural zero survived the filter
(:math:`\hat u_1 / \text{scale} = 2.56 \times 10^{-16}`) and that single mode caused
the whole defect above. The two populations are eleven orders apart, so the exact
position in the gap does not matter — but being on the correct side of it does.

.. _adaptivity-low-k:

Why the decision needs :math:`k \ge 3`
--------------------------------------

``MeshAdaptation`` **refuses** ``PolynomialDegree < 3``. Not a warning, because
below it the verdict is not merely uncertain — it is *reversed*.

Measured with the rule described below, on a uniform mesh of 10 cells:

.. list-table::
   :header-rows: 1
   :widths: 34 16 16 16 16

   * - Problem
     - k = 2
     - k = 3
     - k = 4
     - k = 5
   * - Shestakov — *wants grading*
     - Lower, 2.69×
     - Lower, 3.09×
     - Lower, **6.80×**
     - Lower, 6.44×
   * - Park — *wants none*
     - **Lower, 3.63×**
     - uniform, 0.99
     - uniform, 1.19
     - uniform, 1.01
   * - Jardin — *wants none*
     - uniform, 0.97
     - uniform, 1.00
     - uniform, 0.97
     - uniform, 1.15

At :math:`k = 2` Park's roughness ratio *exceeds* Shestakov's, so **no threshold
works**: any rule that grades the singular problem also grades the entire one, and
harder. From :math:`k = 3` the two populations separate — 3.09–6.80 against
0.97–1.19 — so anything in (1.2, 3.0) works, and at :math:`k \ge 4` there is a
factor of 5.7 of headroom.

The mechanism is specific, and it is why raising the floor fixes it. The first
cell's spectra:

.. list-table::
   :header-rows: 1
   :widths: 28 18 18 18 18

   * -
     - :math:`\hat u_1`
     - :math:`\hat u_2`
     - :math:`\hat u_3`
     - :math:`\hat u_4`
   * - Shestakov
     - 4.76e-02
     - 6.81e-03
     - 1.90e-03
     - 9.72e-04
   * - Park
     - 7.92e-03
     - 2.63e-03
     - **7.91e-06**
     - 1.14e-06

Shestakov falls by 7.0×, 3.6×, 2.0× — slow and algebraic all the way out. Park
falls by 3.0× and then **332×**: its spectrum has a *knee*, and the honest decay
only begins at :math:`j = 3`. A two-point fit over :math:`j = 1, 2` sees the knee
and reports :math:`\log(2.63/7.92)/\log 2 = 1.575`, which is what was measured.
Nothing about roughness.

.. important::

   **The knee is not an accident of that problem — it is what a Neumann axis
   does.** Park is even about :math:`x = 0` and the axis is zero-flux, so the
   solution is locally flat there and its *linear* content on the first cell is
   suppressed relative to its quadratic content. Every MaNTA problem with a
   zero-flux axis has that, **on the very cell a driver is interrogating**. So the
   failure at :math:`k = 2` is not random bad luck on a smooth problem: it is
   systematic, in the direction of a false positive, exactly where the question is
   being asked.

.. _adaptivity-h0:

What grading buys, and what limits it
-------------------------------------

On Shestakov's problem — an :math:`x^{4/3}` singularity at the axis — the error was
measured to be

.. math::

   \text{relative } L^1 \text{ error} = 0.0487 \, h_0

in :math:`h_0`, the width of the cell touching the singularity, and to depend on
**nothing else** — not the cell count, and not whether the mesh got there by being
uniform or by being graded. The constant held to 0.5% across a 4600× range of
:math:`h_0` and across both mesh families.

That is what makes this a *redistribution* rather than a refinement, and it is the
whole argument for the driver:

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - At ``PolynomialDegree = 5``
     - cells
     - DOF
     - rel. error
   * - uniform
     - 10
     - 60
     - 4.91e-03
   * - **graded, same budget**
     - **10**
     - **60**
     - **3.29e-07**
   * - uniform, four times the budget
     - 40
     - 240
     - 1.22e-03

**Quadrupling the DOF buys 4.0×. Redistributing them buys 14900×**, for 1.5× the
physics evaluations. Extrapolating the law, matching the graded result on a uniform
mesh needs about 148000 cells.

.. warning::

   **A time-marching run's ceiling is the time integrator, not the
   discretisation, and it arrives early.** On the 10-cell ``k = 5`` family above,
   ``SteadyStateSolver = "TimeMarch"`` at its defaults solves down to
   :math:`h_0 / \text{span} = 6.6 \times 10^{-5}`; at :math:`2.3 \times 10^{-5}`
   IDA's corrector fails at :math:`\lvert h \rvert =` ``MinStepSize``, whose
   default is ``1e-7``. Lowering it to ``1e-12`` buys a decade, to
   :math:`6.6 \times 10^{-6}` — as do ``SuppressAlgebraicError = false`` and
   ``AbsoluteTolerance = 1e-6``, though not a tighter ``RelativeTolerance``. At
   :math:`1.5 \times 10^{-6}` nothing tried gets through, and at
   :math:`2.6 \times 10^{-8}` ``IDACalcIC`` cannot build a consistent initial
   condition at all. Across 112 hand-built gradings — eight mesh shapes, ``k``
   from 2 to 8, ratios 0.3 and 0.15 — time marching at its defaults failed 63,
   non-monotonically in everything: 20 of 56 at ratio 0.3 and 43 of 56 at 0.15,
   some with an innermost cell as wide as
   :math:`3.4 \times 10^{-4}`, and two meshes differing only in how many cells
   sat outside the layer gave one success and one failure.

   **A steady solve has no such ceiling.** ``Newton`` and ``PseudoTransient``
   solve all 112, and the family above down to :math:`h_0 / \text{span} = 2.6
   \times 10^{-15}`. What limits them is the discretisation: the error bottoms out
   at 1.39e-07 at :math:`h_0 = 1.5 \times 10^{-6}`, where the law stops holding
   because the cells outside the innermost are no longer negligible, and rises
   slowly below that. They need a steady test that resolves the error, though.
   The default ``NewtonStep`` test stops at the run's own tolerances — at
   ``AbsoluteTolerance = 1e-3`` that is an error of 1.9e-3 here, whatever the
   mesh — so set ``SteadyStateTest = "Residual"`` or a ``SteadyStateStepTolerance``
   of ``1e-6`` or below.

   So a time-marching run that dies here has **not** run out of accuracy to gain.
   ``MeshAdaptation`` treats a failed grading as a rejected step for that reason.

.. _adaptivity-driver:

The driver: p → h → p
---------------------

``MeshAdaptation = true`` runs the whole sequence. The order is *forced* by two
independent measurements, from opposite directions:

* grading only **pays** from :math:`k \ge 4` — at :math:`k = 2` the :math:`h_0` law
  breaks, and an 11× reduction in :math:`h_0` bought 1.19×, because the cells that
  are not the innermost stop resolving the singularity well enough to be
  negligible;
* the grading **decision** is only correct from :math:`k \ge 3`, per
  :ref:`adaptivity-low-k`.

So:

**1. p — one solve at** ``PolynomialDegree`` **on** ``GridSize`` **uniform cells.**
This is both the degree floor the decision needs and the sample it is read from.
You choose both numbers: the floor is 3, and 10 cells is already a reasonable
resolution for the sensor to work from.

**2. h — decide, and regrade at the same cell count.** Each end cell's decay rate
is compared against the **median over the interior**, and the end is graded if it
is rougher by ``MeshAdaptationThreshold`` (default 2.0). Comparing against the
interior rather than a fixed number is what makes the test scale-free and blind to
a uniform lack of resolution — which is the degree loop's business, not this one's.

Rates are compared capped at :math:`s_{\max}`, the largest measurable at the
degree. Without the cap a resolved problem gets graded. On Jardin's linear steady state at 10 cells and
:math:`k = 3`, every interior cell's top mode falls under the round-off floor and
reports :math:`\infty`, while the wall cell's lands just above it, at about 30. Taken
at face value that end is infinitely rougher; capped, the ratio is 1.05 and the
mesh stays uniform.

The regraded layer is **the end cell of the sampling mesh** unless
``LowerBoundaryFraction`` or ``UpperBoundaryFraction`` is given for that end. That
cell is the region the sensor judged rough, and keeping its inner face keeps
whatever the sampling mesh had resolved by putting a face there. Shestakov's
source switches off at :math:`x = 0.1`, where the uniform 10-cell mesh has a face.
Grading within the first cell takes the error at :math:`k = 3` from 1.36e-02 to
1.34e-06. Grading over a fifth of the domain instead moves that face off the
kink, and the error *rises*, to 1.58e-02.

The regraded mesh keeps ``GridSize`` cells. ``GradingCells = 0`` means *as many as
the budget allows*, i.e. ``GridSize - 1``, which minimises :math:`h_0`; note this
differs from what ``GradingCells = 0`` means on the manual ``GradedGridBoundary``
path, where it is a third of the grid for each end when both are graded and half
of it for one. Here exactly one end is being graded and the error
is known to be :math:`0.0487 h_0`, so filling the layer is the right default —
measured, 9 cells of 10 beat 5 of 10 by 48×.

**The graded solve starts from the sample.** Its state is projected onto the
graded mesh, the way a restart onto a different mesh is, and its first
pseudo-transient step is the one the sample finished at -- so it does not climb
the SER ramp again. On the wall-layer case in ``MESH-REFINEMENT.md`` that took
the graded solve from 19 continuation steps to 2, for the same answer to
:math:`10^{-10}`. If the warm start fails, the same mesh is solved cold before
anything is softened. The degree loop's levels carry the step the same way, from
the level before.

**A grading that fails to solve is a rejected step.** The ratio is softened towards
1 and retried, up to ``MeshAdaptationAttempts`` times (default 4); if none
converges the run continues on the uniform mesh and says so at ``WARNING``. Given
the failure rate above, a driver without this would die on a third of the problems
it was pointed at.

**3. p — the degree loop.** ``runAdaptiveDegree`` on whichever mesh won, to
``DegreeTolerance`` by Giorgiani's rule. See :ref:`degree-adaptation`. Its first
level is the solve stage 1 or 2 already made on that mesh at ``PolynomialDegree``,
so a run whose degree is already good enough costs the sampling solve plus, if it
graded, one more -- and nothing is solved twice.

.. code-block:: toml

   [configuration]
   PolynomialDegree = 4          # the floor is 3; 4 puts two decaying modes in the fit
   GridSize = 10                 # the budget, and it is not increased
   LowerBoundary = 0.0
   UpperBoundary = 1.0

   MeshAdaptation = true         # implies DegreeAdaptation, and so Superconvergent
   SteadyStateSolve = true       # steady solves only

   MeshAdaptationThreshold = 2.0
   GradingRatio = 0.3
   # LowerBoundaryFraction = 0.1 # the layer, if the lower end is chosen; by
                                 # default the first cell of the sampling mesh

A run reports each stage:

.. code-block:: text

   Mesh adaptation: sampling at k = 4 on 10 uniform cells
     decay rate: lower end 2.85, interior median 19.4, upper end 19.2; measurable up to 24.8
     roughness vs interior: lower 6.80x, upper 1.01x, threshold 2.00x -> grade Lower
     layer: 0.1 of the domain, the sampling mesh's end cell
     attempt 1: ratio 0.3, 9 cells in the layer, narrowest cell 6.561e-06 of the domain
   Mesh adaptation: adapting the degree on the regraded mesh

What it is worth, measured end to end on a problem whose steady state is
:math:`u = x - x^{4/3}` — an :math:`x^{4/3}` singularity at the axis, and linear in
:math:`u` so that Newton reaches it in one step. Ten cells throughout, so the DOF
budget is fixed and the mesh is the only thing that differs:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * -
     - :math:`h_{\min}/h_{\max}`
     - rel. :math:`L^1`
     - gain
   * - uniform, no adaptation
     - 1.00
     - 9.43e-03
     - —
   * - p only (``DegreeAdaptation``)
     - 1.00
     - 4.04e-03
     - 2.3×
   * - **p → h → p**
     - **1.6e-05**
     - **4.26e-05**
     - **221×**

**p alone buys 2.3× and then stops** — that is the regularity cap, and it is the
same wall measured on Shestakov, where the error fell 19× from :math:`k = 2` to
:math:`k = 12` and then nothing. Grading at the same budget buys 95× *on top of*
that. Both halves of the sequence are load-bearing, and the ``h`` half is the
larger one. The decision on that problem reads a lower-end decay rate of 1.20
against an interior median of 7.83 and an upper end of 9.63 — 6.51× rougher at the
axis, three times the margin it needed.

And on Shestakov's problem itself, which is where every grading measurement above
came from — ``python-examples/shestakov-nonlinear`` with :math:`n_b = 0.05`:
**10 cells at k = 3, relative error 1.36e-02 uniform against 1.34e-06 graded —
10,000×**, again at the same cell count, for 2.7× the physics evaluations of the
uniform solve. ``python-examples/paper-figures/adaptivity.py`` reproduces it,
along with Park and Jardin left uniform at no cost.

.. note::

   That run was impossible until the continuation loop's error handling was
   corrected, and the correction is worth knowing about because it was a single
   return code. ``KINSol`` returning ``KIN_MXNEWT_5X_EXCEEDED`` (−7) — "five
   consecutive Newton steps hit the maximum length" — was treated as fatal, where
   ``KIN_MAXITER_REACHED`` was already treated as *this dt was too ambitious, damp
   and retry*. Under pseudo-transient continuation those are the same signal, and
   the second response is the right one for both.

   What that one line was worth on Shestakov, at k = 2:

   .. list-table::
      :header-rows: 1
      :widths: 30 35 35

      * - cells
        - −7 fatal
        - −7 a rejected step
      * - 5, 8, 12, 20, 25, 30, 40, 50
        - **fail**
        - converge
      * - 10
        - converge
        - converge
      * - 6, 15
        - fail
        - fail *(differently — see below)*

   And with ``Superconvergent`` on, which ``MeshAdaptation`` requires, every
   combination of k = 2…5 at 10 and 20 cells went from failing to converging.

   The diagnosis was that **every schedule lever was inert**:
   ``PseudoTransientMaxStep`` from 1 to infinity, the SER rate and floor, an initial
   ``dt`` from 1e-4 to 1e3, and the tolerance over eight orders all failed at the
   *same* continuation step with the *same* residual. A failure that does not move
   when the schedule moves was never a schedule failure.

   Two counts still fail — 6 and 15 — but with a different and softer symptom: the
   loop exhausts its 200 continuation steps rather than hitting a hard ``KINSol``
   error. Both are rescued by putting a cell boundary on the source kink at
   :math:`x = 0.1` through ``GridPoints``, which drops each to the 10-cell error
   exactly. Note that cell-boundary alignment does *not* predict failure in general:
   5, 8, 12 and 25 cells are all misaligned and all converge, so the kink is
   implicated in those two cases without being the whole rule.

Starting from a graded or an explicit mesh
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``MeshAdaptation`` also starts from a ``GradedGridBoundary`` mesh, from
``GridPoints``, or from a restart file's mesh (a restart with no ``GridSize``).
Two things change: how each end is judged, and what is done to a rough one.

**Each end is compared with cells of its own width.** A singular cell's decay
rate does not depend on its width — the spectrum of :math:`x^a` on
:math:`[0, h]` is :math:`h^a` times its spectrum on :math:`[0, 1]` — while a
smooth cell reads smoother the narrower it is. Comparing an end with the median of
every interior cell therefore measures the mesh as well as the solution: on a
mesh graded at one end, the narrow layer cells lift the median until the wide
cell at the *other* end reads rough. Measured on the pinch benchmark's ``n``, that
false positive gives 2.26–3.25 against a threshold of 2.0. So each end is read
against one of:

* **Its peers**, the interior cells within a factor 2 of its width, when there
  are at least three (or every interior cell, on a mesh with fewer). On a uniform
  mesh every interior cell is a peer and the decision is the one above, bit for
  bit.
* **Its inward neighbour**, when the end is at least 1.5× narrower than it — a
  graded end, which has no peers. A smooth solution reads smoother in the narrower
  cell, so neighbour / end is below 1. A singular one reads rougher, by a factor
  set by the grading ratio alone, at every depth of grading. The end is rough when
  the ratio exceeds ``1 + MeshAdaptationNeighbourMargin`` (default 0.2) **and**
  its own rate is below half the measurable ceiling. That guard matters: without
  it, a smooth end whose top mode sits just above the round-off floor reads up to
  1.33×, against 1.36× for the mildest singular end measured.
* **Nothing**, otherwise, as for a wide end with no cell of its width. The end is
  left alone and the log says so. A ``GradedGridBoundary`` layer at ratio 0.5 is
  one of these: its wall cell's neighbour is no wider than it.

Across 368 solves — Shestakov, Park, the wall layer and the pinch, on uniform,
graded and random meshes at :math:`k = 3`–6 — this reading made **no false
negatives**. Its 4 false positives are all at a wall cell of :math:`10^{-6}` of
the domain, where discretisation error in :math:`u_h` reads as rough as a
singularity does at that width (``MESH-REFINEMENT.md`` §14). That is why the
driver never makes a wall cell narrower than :math:`10^{-5}` of the domain.

**A rough end of a graded or explicit mesh has its end cell split, and nothing
else moves.** The cell becomes a geometric layer of its own at ``GradingRatio``,
so the cell count grows by one less than the layer's cells:

* **How many cells.** For a ``GradedGridBoundary`` start, as many as the
  configured layer has. That takes a graded end's wall cell down by
  ``ratio^(cells - 1)``, and gives an ungraded end the wall cell a configured
  layer over its end cell would have had. For an explicit start,
  ``GradingCells``, or 4.
* **Why nothing else moves.** A mesh that was given says where its faces are,
  not why, and the sensor reads only the two ends, so a face sitting on an
  interior feature looks like any other. Shestakov's source edge at
  :math:`x = 0.1` is the measured case. Regrading its 0.2 layer by squaring the
  ratio — the same wall cell, but with every face of the layer moved — came out
  15–19× worse than adapting the degree alone. Taking cells from the bulk
  instead kept the faces but made each layer too shallow, and was up to 7000×
  worse on the wall layer than the split.
* **The floor.** The wall cell never goes below :math:`10^{-5}` of the domain.
  A narrow end cell gets a larger ratio, but never above 1/2, past which the
  cells beside the wall would be narrower than it. Failing that, it gets fewer
  cells. An end cell under twice the floor is left as it is.
* **Smooth graded ends** keep their grading.
* **The result is logged as a ``GridPoints`` line.** Running again from the
  restart file, with no ``GridSize``, splits a still-rough end again, inside
  the wall cell the last run made.
* **If a grading fails to solve**, its ratio is softened towards 1/2. The
  starting mesh is the fallback.

Measured end to end on the four problems from 9 starts each
(``MESH-REFINEMENT.md`` §14):

* Park and the pinch never had their mesh moved.
* The wall layer beat degree adaptation alone by 1170× to 5×10⁵ from every start
  where it acted.
* Shestakov won wherever :math:`x = 0.1` is a face — 80× from a graded start
  with a 0.1 layer. Where the edge sits inside a cell no rule here touches, it
  lost 1.14–1.41× against degree adaptation alone. That is the limit of a
  sensor that reads only the ends.

Restrictions, all refused rather than warned about:

* ``PolynomialDegree >= 3`` — see above.
* Steady solves only. Inherited from ``DegreeAdaptation``, and for the same reason:
  each stage would otherwise take the previous stage's final state as its initial
  condition and integrate the interval again.
* Not with ``DegreeLadder`` or ``GridLadder``, which choose the sequence of
  discretisations by hand where this driver chooses it itself.
* Not with a ``FieldModel`` or an ``EquilibriumModel``, which the driver cannot
  carry from one solver to the next, nor with spatial adjoint parameters, whose
  number depends on the degree.

.. note::

   **Scope, stated plainly.** The threshold was chosen from a gap between two
   populations of one and two problems. That is enough to establish the mechanism
   and the ordering; it is not a calibration. A singularity milder than
   :math:`x^{4/3}` would sit closer to the smooth population, and the honest
   response is that the threshold is a configuration key with this measurement
   beside it rather than a constant buried in the source.

   Per-cell degrees — a different degree in each cell — were scoped and **declined**:
   measured at 217 ``(k+1)`` sites in the core for a few percent of DOF, because the
   smooth region's degrees were measured to buy nothing at all.
   ``MESH-REFINEMENT.md`` has that analysis, which stays useful if the question
   returns for another reason.

.. _adaptivity-objective:

Adapting to an objective
------------------------

Everything above adapts to the solution: the degree loop drives
:math:`\lVert u^* - u_h \rVert` below ``DegreeTolerance``, and the mesh is graded
where the modal decay says the solution is rough. A study that wants one output
to a stated accuracy — the stored energy to :math:`10^{-5}` — is answering a
different question, and how a ``DegreeTolerance`` translates into the error in
that output is nowhere written down. ``AdaptationTarget = "Objective"`` adapts to
the output itself:

.. code-block:: toml

   [configuration]
   PolynomialDegree = 3
   GridSize = 10
   SteadyStateSolve = true
   solveAdjoint = true            # the objectives are the adjoint problem's
   MeshAdaptation = true          # or DegreeAdaptation = true for the degree alone
   AdaptationTarget = "Objective"
   ObjectiveTolerance = 1e-5      # relative to |G|, for every objective
   # ObjectiveBudget = [0.5, 0.5] # [discretisation, algebraic], the default

**The degree.** Each level's steady solve ends with the objective estimate, and
with it the dual-weighted discretisation estimate :math:`\eta_g` of
:ref:`discretisation-estimate`. The loop's control quantity is the worst
objective's

.. math::

   E = \max_g \frac{|\eta_g|}{\beta_\mathrm{disc}\,
       \max\left(\epsilon_g\,|G_g|,\ \epsilon^\mathrm{abs}_g\right)}

with :math:`\epsilon_g` = ``ObjectiveTolerance``, :math:`\epsilon^\mathrm{abs}_g`
= ``ObjectiveAbsoluteTolerance``, :math:`\beta_\mathrm{disc}` the discretisation
share of ``ObjectiveBudget`` and :math:`G_g` the objective at the discrete fixed
point. The run is done at :math:`E \le 1`, and otherwise raises the degree by the
same rule, :math:`\Delta k = \lceil \log_b E \rceil`. Measuring a level costs
nothing the solve did not: the estimate is read off the end of it.

**The mesh.** The objective decides *whether* to grade, and the modal decay still
decides *where*: a sample that meets its tolerance, :math:`E \le 1`, is not graded
however rough an end reads, and one that does not is graded as the solution target
would grade it. Measuring whether costs nothing either, being the sample's own
estimate. Why the per-cell estimate does not choose the end is below, in
:ref:`adaptivity-objective-where`.

**What it implies.** ``solveAdjoint`` is required; ``EstimateDiscretisationError``
is turned on, and ``EstimateObjectiveOnFinish`` has to stay on; the
``Objective`` steady test becomes the default ``SteadyStateTest``, so the
algebraic error is held to the other share of the same budget — name another test
and the algebraic error is whatever it leaves. ``DegreeTolerance`` is
the solution target's and is refused; ``MeshAdaptationThreshold`` and
``MeshAdaptationNeighbourMargin`` keep their meaning, since the decay reading is
the same. ``MeshAdaptation`` still needs ``PolynomialDegree >= 3``, for the decay
reading's sake.

A run reports the sample against its share, and each level after it — here
:math:`x - x^{4/3}` at :math:`10^{-5}`, with the solves' own lines left out:

.. code-block:: text

   Mesh adaptation: sampling at k = 3 on 10 uniform cells
     objectives: discretisation error 1.51x its share of ObjectiveTolerance; reading the decay
     decay rate: lower end 0.298, interior median 6.06, upper end 8.02; measurable up to 31.5
     roughness vs interior: lower 20.32x, upper 0.75x, threshold 2.00x -> grade Lower
     layer: 0.1 of the domain, the sampling mesh's end cell
     attempt 1: ratio 0.3, 9 cells in the layer, narrowest cell 6.561e-06 of the domain
   Mesh adaptation: adapting the degree on the regraded mesh
   Degree adaptation: starting at k = 3, ceiling 12, to the objectives' discretisation share 0.5 of ObjectiveTolerance, base 10
     k = 3: objective 0: discretisation error 7.510e-05 against 3.576e-07 (210x), G ~ 0.07143826966
     raising k from 3 to 6
     ...
     k = 9: objective 0: discretisation error 1.986e-07 against 3.571e-07 (0.556x), G ~ 0.07142861593
     converged at k = 9 after 5 solves

``MaxPhysicsBatch`` and the fills are as above. The estimate's batch, at
:math:`N(k+4)` points under the superconvergent scheme the drivers use, is not a
recurring one and so does not enter a level's rounds, but ``initialize()``
refuses a level whose estimate breaks the cap; the objective target therefore
holds its degree ceiling, and a filled graded mesh, to levels whose estimate fits
too.

The base, remeasured
~~~~~~~~~~~~~~~~~~~~

An objective converges faster in :math:`k` than the solution does, which is the
reason to remeasure ``DegreeAdaptationBase``. On 4 cells, from :math:`k = 1` to
7 or 8:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Problem, objective
     - :math:`|\eta|` per degree
     - :math:`\lVert u^* - u_h\rVert` per degree
   * - Park, :math:`\int x u\,dx`
     - 29
     - 22
   * - manufactured nonlinear, :math:`\int u^2\,dx`
     - 33
     - 9.8
   * - manufactured nonlinear, :math:`\int u\,dx`
     - 19
     - 9.8

Those are geometric means. A single degree buys anything from 2.8 to 390, because
the :math:`k+1`-point rule gains a degree of exactness at alternate :math:`k`, so
the estimate falls in steps — Park's goes 130×, 5×, 230×, 3.6×. Across nine runs
of those three problems at :math:`\epsilon_G` = 1e-3, 1e-5 and 1e-8, all of which
met the tolerance, a base of 10 took 20 levels and 4376 physics evaluations; 20
and 30 took 21 levels, 50 took 22 and 100 took 23, each more evaluations than 10.
Overshooting by a degree costs one degree; undershooting costs a whole solve. **The
default stays at 10.**

.. _adaptivity-objective-where:

Why the per-cell estimate does not choose the end
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The estimate comes per cell, :math:`\eta_{g,K}`, and the obvious rule is to grade
the end whose cells hold the error. Measured, it is not one:

* **The per-cell estimates cancel.** Each is the enriched residual of its cell
  tested against the whole enriched adjoint, not against the part of it the
  discretisation cannot represent, so a cell's contribution is not its error. On
  :math:`u = x - x^{4/3}` at 10 cells and :math:`k = 3` the end cell and its
  neighbour carry :math:`+1.00\times10^{-3}` and :math:`-1.00\times10^{-3}`
  against a total of :math:`5.4\times10^{-7}`; on the manufactured
  :math:`\sin \pi x` problem :math:`\sum_K |\eta_K|` is :math:`10^6` times
  :math:`|\eta|`. A rule on their size reads nothing about the error.
* **Their distribution decides only where the decay already does.** The share of
  :math:`\sum_K |\eta_K|` in an end region — the end cell and its neighbour, since
  the estimate shares each face's trace rows between the cells either side —
  separates the two populations on a uniform mesh: 0.998 or more at a singular
  end (:math:`x^{4/3}` at either end, Shestakov's axis), at most 0.948 at a smooth
  one at 3 cells and 0.773 from 4, at :math:`k = 3`–6. Off a uniform mesh it does
  not: a wide smooth end cell beside narrow ones holds all of a smooth problem's
  estimate, so the share reached 0.99 at 41 smooth ends of 1217 on graded, random
  and deeply graded meshes, while singular ends the decay reads rough held shares
  anywhere from 0.04 to 1. Only on three uniform cells does the share do better:
  with one interior cell to compare with, the decay reads both ends of
  :math:`\sin \pi x` rough at odd :math:`k`, for either target.
* **As a filter on the decay it only loses.** Required to hold a majority of the
  estimate as well as to read rough, an end was graded less often, and from 490
  non-uniform starts over seven problems the run met its tolerance in 347 against
  353 on the decay alone.

What it buys, measured
~~~~~~~~~~~~~~~~~~~~~~

``python-examples/objective-tolerance/adaptation.py``, on problems whose objective
has a closed form. Each run is compared with the solution target at the default
``DegreeTolerance = 1e-6`` and at a *tuned* one, the loosest half-decade at which
the error in :math:`G` is within :math:`\epsilon_G` — which needs the closed form
to find. Both targets stop each solve with the same ``Objective`` test, so only
what a level is measured by differs. The error is :math:`|G - G_\mathrm{exact}|
/ |G_\mathrm{exact}|` as ``Runner.G()`` reports it; the cost is whole sweeps of
the physics, flux and derivative, and the point evaluations in them.

.. list-table::
   :header-rows: 1
   :widths: 24 8 22 22 24

   * - Problem, driver, start
     - :math:`\epsilon_G`
     - ``Objective``
     - ``Solution``, ``1e-6``
     - ``Solution``, tuned
   * - manufactured :math:`\int u^2`, degree, :math:`k = 1`, 4 cells
     - 1e-3
     - 1.8e-5; k 1, 2; 25 / 368
     - 2.5e-12; k 1, 4, 7; 24 / 504
     - 1e-1: 1.8e-5; k 1, 2; 18 / 240
   * -
     - 1e-5
     - 2.2e-8; k 1, 4; 27 / 488
     - 2.5e-12; k 1, 4, 7; 26 / 552
     - 3e-2: 8.3e-7; k 1–3; 26 / 392
   * - Park :math:`\int x u`, degree, :math:`k = 1`, 4 cells
     - 1e-3
     - 1.9e-5; k 1, 3; 18 / 320
     - 2.2e-8; k 1, 4, 5; 18 / 384
     - 1e-2: 9.4e-5; k 1, 2; 12 / 168
   * -
     - 1e-5
     - 8.1e-8; k 1, 4; 18 / 356
     - 2.2e-8; k 1, 4, 5; 18 / 384
     - 1e-4: 8.1e-8; k 1, 4; 12 / 216
   * - Park, mesh, :math:`k = 3`, 10 cells
     - both
     - 4.6e-7; k 3, uniform; 9 / 490
     - 3.6e-10; k 3, 4, uniform; 12 / 660
     - 1e-1: 4.6e-7; k 3, uniform; 6 / 300
   * - :math:`x - x^{4/3}`, :math:`\int u`, mesh, :math:`k = 3`, 10 cells
     - 1e-3
     - 5.8e-6; k 3, **uniform**; 9 / 490
     - 2.7e-7; k 3, 6, 9, 12, graded; 30 / 2580
     - 3e-2: 3.5e-4; k 3, 4, graded; 18 / 960
   * -
     - 1e-5
     - 3.4e-6; k 3, 6–9, graded; 55 / 4610
     - 2.7e-7; k 3, 6, 9, 12, graded; 30 / 2580
     - 1e-3: 7.9e-6; k 3, 5–8, graded; 36 / 2640
   * - Shestakov :math:`\int u`, mesh, :math:`k = 3`, 10 cells
     - 1e-3
     - 4.9e-5; k 3, graded; 52 / 2680
     - 2.8e-7; k 3, 4, graded; 50 / 2560
     - 1e-1: 4.9e-5; k 3, graded; 44 / 2200
   * -
     - 1e-5
     - 5.0e-7; k 3, graded; 62 / 3180
     - 7.3e-7; k 3, 4, graded; 60 / 3060
     - 1e-1: 5.0e-7; k 3, graded; 54 / 2700
   * - Shestakov, degree only, :math:`k = 3`, 10 cells
     - both
     - 1.3e-3, at the ceiling
     - 1.3e-3, at the ceiling
     - not reachable

Each cell: the error in :math:`G`; the degrees solved and the final mesh; sweeps
/ point evaluations. A graded mesh here is 10 cells with the wall cell at
:math:`6.6\times10^{-6}` of the domain.

**It meets** :math:`\epsilon_G` **wherever that can be met, without knowing the
answer**, and says so where it cannot: on Shestakov's problem with the degree
alone, the regularity cap measured above, it stops at the ceiling with a warning,
as the solution target does. The tuned solution target matches it — but the
tuned ``DegreeTolerance`` runs from :math:`10^{-1}` to :math:`10^{-4}` across these
rows, and finding it took the closed form. No single value serves:
:math:`10^{-1}`, enough for four of the rows, leaves Park's stored energy 12×
outside :math:`10^{-3}`.

**It costs the estimate.** Each level adds the objective estimate's residual and
Jacobian build and the discretisation estimate's two sweeps at the enriched
nodes, four sweeps in all, which on these linear and nearly linear problems is
as much as the solve. Against the tuned solution target it spends 1.2–1.7× the
point evaluations wherever both take the same degrees. Against the default it
spends fewer in seven of the ten runs, up to 5× fewer where it decides correctly that
nothing needs doing: :math:`x - x^{4/3}` at :math:`10^{-3}` is met by the uniform
sample, so it does not grade, where the solution target grades and climbs to
:math:`k = 12` for an accuracy nobody asked for.

**It crawls where the error decays slowly in** :math:`k`. On the graded
:math:`x - x^{4/3}` mesh at :math:`10^{-5}` the estimate falls about 2.5× per
degree from :math:`k = 6`, so the rule, assuming 10×, raises one degree at a time
and takes five levels where the default solution target took four. Giorgiani's
rule assumes a rate; it does not measure one.

Whether it meets the tolerance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``adaptation.py --sweep`` runs the objective target from uniform meshes — the
manufactured problem and Park by both drivers, :math:`x - x^{4/3}`, its mirror
image and Shestakov's problem by ``MeshAdaptation`` — from :math:`k` = 3 and 4 on
5, 10 and 20 cells, at :math:`\epsilon_G` from :math:`10^{-3}` to
:math:`10^{-7}`: 210 runs. ``--starts`` runs ``MeshAdaptation`` from :math:`k = 3`
on 35 non-uniform meshes — graded at either end at three fractions and two
ratios, graded nine cells deep as a uniform start's grading leaves a mesh, and
random — for five of those problems at :math:`10^{-5}` and :math:`10^{-7}`: 350
runs.

* **From uniform meshes, 176 converged, every one within** :math:`\epsilon_G`
  against the closed form, the closest at 0.81 of it; **none converged outside
  it.** 34 stopped at the ceiling with the warning, 4 of them within
  :math:`\epsilon_G` all the same.
* **From non-uniform meshes, 232 converged within** :math:`\epsilon_G` **and one
  outside it**: :math:`(1-x) - (1-x)^{4/3}` from a random six-cell mesh at
  :math:`10^{-7}`, where the split wall cell is :math:`5.7\times10^{-3}` of the
  domain and the estimate there reads :math:`+1.8\times10^{-8}` of a true
  :math:`-5.9\times10^{-7}` — the wrong sign, and 30× short. 117 stopped at the
  ceiling, one within :math:`\epsilon_G` anyway. The solution target at the default
  ``DegreeTolerance`` over the same starts converged outside :math:`\epsilon_G` 21
  times, all on Shestakov's problem and by up to :math:`1.2\times10^{-2}`: it was
  never told the tolerance.
* **Every ceiling is on a singular problem**, on a mesh that cannot carry the
  accuracy, and the solution target reaches the same mesh. From uniform meshes:
  Shestakov's at 5 cells grades a layer :math:`[0, 0.2]` holding the source edge
  at :math:`x = 0.1` inside a cell, and at 20 cells puts 19 cells into
  :math:`[0, 0.05]` and one across the edge — the uniform start's layer is its end
  cell, and filling it leaves the bulk to one cell; :math:`x^{4/3}` at 20 cells
  past :math:`10^{-6}` and at 10 past :math:`10^{-7}` runs that single bulk cell
  out of degree. From non-uniform meshes: Shestakov's 67 of 70 — the source edge
  inside a cell on most of those meshes, and on the rest an end the decay cannot
  judge or a wall cell the degree no longer helps; :math:`x^{4/3}` and its mirror
  25 of 70 each, for the same two reasons. Every smooth run of either
  sweep converged within its tolerance on the mesh it started from.

The margin is the budget's, not the estimate's. An error that decays only
algebraically in :math:`k` is underestimated (:ref:`discretisation-estimate`
measures Shestakov's effectivity at 0.43–0.80), so the discretisation share can
be overspent: the converged runs closest to :math:`\epsilon_G` are the singular
ones, the other half of the budget is what keeps them inside it, and the one run
in 560 that missed is a singular wall cell the estimate misread outright. On
Shestakov's problem with the degree alone the run that stops at the ceiling
estimates a relative error of :math:`8.2\times10^{-4}` against a true
:math:`1.26\times10^{-3}`.

.. _adaptivity-parallelism:

Machines that evaluate N points at once
---------------------------------------

``PhysicsParallelism = N`` describes a machine on which a batch of :math:`M`
physics points takes :math:`\lceil M/N \rceil` rounds whatever :math:`M` is: a
flux model spread over :math:`N` GPUs or MPI ranks, say. A level whose batches
leave the last round part empty is paying for evaluations it does not make, so
every controller **fills** the level it chooses: having chosen it as it always
has, it takes the largest level beyond it that costs no more rounds. The extra
accuracy is free in physics time, and it often saves a later level.

What a level costs is read from its evaluation plan (:ref:`evaluation-plans`) —
the plan a solver at that level would make, not a formula for it. Each batched
site the run repeats counts as calls × :math:`\lceil \text{batch}/N \rceil`,
separately for what happens per residual, per Jacobian build and per continuation
step, and a level fills another only if it costs no more in each. Pointwise hooks
are not counted, because MaNTA calls them one point at a time; nor is anything
that happens once per run.

``DegreeAdaptation``
   After capping the rule's step at ``MaxDegreeIncrement``, raises :math:`k` to the
   largest degree that costs no more rounds, up to ``MaxPolynomialDegree``. The cap
   bounds how far one estimate may send the loop; degrees that cost nothing extra
   to evaluate are not a bet on the estimate, so they are not held to it.

``MeshAdaptation``
   Grades as many cells as cost no more rounds than the sample's. The extra cells
   go into the layer at the ratio that keeps the wall cell the sample's count would
   have had, for as long as that ratio stays at or below 1/2, and the rest into the
   bulk. At a fixed ratio each added layer cell would shrink the wall cell by the
   ratio again, which below the layer's own width loses accuracy; past 1/2 the
   layer's next cell would be narrower than the wall cell. ``GradingCells`` holds
   the layer where it is, and then every extra cell goes to the bulk.

``DegreeLadder`` / ``GridLadder``
   Each intermediate rung is filled — in degree, then in cells, along whichever of
   the two the ladder steps — but never past the configured resolution, and a rung
   filled up to the level after it is dropped.

The configured level itself is the one no controller chooses, so it is only warned
about: if a larger ``PolynomialDegree`` (up to ``MaxPolynomialDegree``) or
``GridSize`` would cost no more rounds, the run says so before it starts.

Measured on the :math:`n = 2.5` wall layer of ``MESH-REFINEMENT.md`` §12 —
5 cells at :math:`k = 4`, ``DegreeTolerance = 1e-6``:

.. list-table::
   :header-rows: 1

   * - ``PhysicsParallelism``
     - graded mesh
     - degrees solved
     - relative :math:`L^\infty`
   * - 1
     - 5 cells, 4 in the layer at 0.3
     - 4, 6, 7, 8, 9
     - 1.8e-5
   * - 64
     - 10 cells, 6 in the layer at 0.486
     - 4, 10
     - 9.3e-6

Both have the same wall cell, 5.4e-3 of the domain. Note what is *not* free:
filling raises the per-cell linear algebra, which grows like :math:`k^3`, and the
number of cells the trace solve spans. It is the right trade when the physics is
what a run waits for, which is the only situation in which the key is worth
setting.

.. _adaptivity-batch-cap:

A cap on the batch the physics is handed
----------------------------------------

``MaxPhysicsBatch = M`` promises the case that no batched call it receives on a
recurring basis — per residual, per Jacobian build, per continuation step — will
carry more than :math:`M` points. It is for a model that cannot take an arbitrary
batch at all: one compiled to a fixed shape, or one whose working memory on an
accelerator scales with the batch. ``PhysicsParallelism`` says what a batch
*costs*; this says what a batch may *be*. They are separate limits, because a
fill never adds rounds but always grows the batches.

What is bounded is the largest batch in the level's evaluation plan
(:ref:`evaluation-plans`) among the recurring sites. For one variable that is the
residual's, :math:`N(k+1)` points, or :math:`N(k+2)` superconvergent — so
``DegreeAdaptation`` and ``MeshAdaptation``, which imply ``Superconvergent``, are
bounded at :math:`N(k+2) \le M`.

``DegreeAdaptation``
   The ceiling becomes the highest degree within the cap, if that is below
   ``MaxPolynomialDegree``. Reaching it warns, naming the cap, and returns the best
   result available, exactly as reaching ``MaxPolynomialDegree`` does.

``MeshAdaptation``, the fills, ``DegreeLadder`` / ``GridLadder``
   Every level chosen by filling stops at the cap, and the warning about an
   underused configured level suggests nothing past it.

The configured level
   No controller chooses it, so it is checked instead: a solver whose own plan
   breaks the cap refuses to start, before the case is told the plan or asked
   for a single point. That is the backstop for every route to a level, adaptive
   or not.

0, the default, sets no cap.
