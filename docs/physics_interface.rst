Writing a transport system
==========================

A *transport system* supplies the physics: the flux, the source, any auxiliary
constraints, the initial condition and the boundary conditions. Everything
outside ``PhysicsCases/`` is generic, and the solver knows nothing about what
your variables mean.

This page documents the interface. It deliberately does not document any of the
cases that ship in ``PhysicsCases/`` — read those as examples, but treat the
interface described here as the contract.

Declaring what a case is
------------------------

A case describes itself as data, once, and cannot be constructed without doing
so. That description is a ``SystemSpec``:

.. code-block:: cpp

   MyProblem::MyProblem(toml::value const &config, Grid const &grid)
       : TransportSystem({.variables = {{"n", "density",  "m^-3",
                                         BoundaryKind::Neumann,
                                         BoundaryKind::Dirichlet},
                                        {"T", "temperature", "eV"}},
                          .scalars = {{"I", "plasma current", "A", /*differential=*/true}},
                          .aux     = {{"phi", "electrostatic potential", "V"}}})
   {
       // config parsing only
   }

``nVars``, ``nScalars`` and ``nAux`` are derived from it and are ``const``; the
names reach the netCDF output; the boundary *kind* is per variable and per end;
and ``differential`` marks a scalar whose constraint involves :math:`\dot y`.

The spec is validated in the constructor — it must declare at least one
variable, and names are unique across all three groups — so a case that fails
validation never becomes an object.

If the shape depends on the configuration, build the spec in a static helper and
pass it up, so it is still complete before the base class exists:

.. code-block:: cpp

   class MyProblem : public TransportSystem
   {
       static SystemSpec buildSpec(toml::value const &config);
       MyProblem(toml::value const &config, Grid const &grid)
           : TransportSystem(buildSpec(config)) { ... }
   };

.. note::

   ``numberedFields(n)`` / ``numberedScalars(n)`` / ``numberedAux(n)`` in
   ``SystemSpec.hpp`` produce the placeholder names ``Var0``, ``Scalar0``,
   ``AuxVariable0``. They are for a case whose *width comes from its
   configuration* and which therefore has no names to give —
   ``MatrixDiffusion``, ``MatrixDiffusionTest`` and ``LinearDiffSourceTest`` are
   the three in the tree. Every other case names its variables, and the netCDF
   groups take those names.

Two ways in
-----------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Base class
     - When to use it
   * - ``TransportSystem``
     - You write the flux, the source, and their derivatives. Full control;
       more to get wrong.
   * - ``AutodiffTransportSystem``
     - You write only ``Flux`` and ``Source``, in ``autodiff`` types, and every
       Jacobian entry is derived for you. Prefer this unless you have a reason
       not to.

The autodiff route
------------------

Derive from ``AutodiffTransportSystem`` and implement two functions:

.. code-block:: cpp

   Real Flux(Index i, RealVector u, RealVector q, Real x, Time t) override;

   Real Source(Index i, RealVector u, RealVector q, RealVector sigma,
               RealVector phi, Real x, Time t) override;

Its constructor takes the spec alongside the config and grid:

.. code-block:: cpp

   MyCase::MyCase(toml::value const &config, Grid const &grid)
       : AutodiffTransportSystem(config, grid, buildSpec(config)) {}

``Flux`` returns :math:`\hat\sigma_i` — the physical flux, exactly what
``SigmaFn`` would return — and the ``sigma`` that ``Source`` and the auxiliary
``GFunc`` are handed is that same physical flux, one entry per variable. The
sign convention discussed in :ref:`the formulation <sign-convention>` is applied
by the layer, not by you: the solver stores :math:`-\hat\sigma`, and the layer
negates it on the way in and negates the derivative it takes on the way out.

An ``[AutodiffTransportSystem]`` config section may set ``isUpperDirichlet`` /
``isLowerDirichlet``, which are applied to every variable; a case that declares
per-variable boundary kinds in its own spec keeps them unless those keys are
present.

.. tip::

   ``autodiff`` expression templates hold **references** to their operands. A
   lambda whose result is stored — anything passed to an integrator, for instance
   — must declare ``-> Real`` explicitly. With a deduced return type it hands back
   an expression referring to dead temporaries, and the symptom is a silently
   wrong (often zero) answer rather than a crash.

The explicit route
------------------

Derive from ``TransportSystem``. The pure virtuals you must implement:

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Hook
     - Returns
   * - ``SigmaFn(i, State, x, t)``
     - :math:`\hat\sigma_i`, the flux.
   * - ``Sources(i, State, x, t)``
     - :math:`S_i`, the source.
   * - ``dSigmaFn_du``, ``dSigmaFn_dq``
     - Derivatives of the flux with respect to :math:`u` and :math:`q`.
   * - ``dSources_du``, ``dSources_dq``, ``dSources_dsigma``
     - Derivatives of the source.
   * - ``InitialValue(i, x)``, ``InitialDerivative(i, x)``
     - The initial condition and its :math:`x` derivative.

One more is **optional**, with a default rather than a pure virtual:

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Hook
     - Returns
   * - ``aFn(i, x)``
     - :math:`a_i(x)`, the coefficient on :math:`\partial_t u_i`. Defaults to
       ``1.0``.

Override it where the conserved quantity is :math:`\int a_i u_i \,\mathrm{d}x`
rather than :math:`\int u_i \,\mathrm{d}x` — a geometric volume element, for
instance. It is a *weight on the mass matrix*, :math:`\int a_i \phi_j \phi_l
\,\mathrm{d}x`, integrated rather than sampled, so a position-dependent
:math:`a_i` costs no accuracy. ``ADTestProblem`` is the case in the tree that
uses it, and it is available from Python as well.

Reading the ``State``
~~~~~~~~~~~~~~~~~~~~~

Every hook receives a ``State``. Use the named accessors:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Accessor
     - Meaning
   * - ``s.u(i)``
     - the variable :math:`u_i`
   * - ``s.q(i)``
     - its derivative :math:`q_i = \partial_x u_i`
   * - ``s.sigma(i)``
     - the **stored** flux, :math:`-\hat\sigma_i`
   * - ``s.sigmaHat(i)``
     - the **physical** flux, the quantity ``SigmaFn`` returns
   * - ``s.phi(i)``
     - the auxiliary variable :math:`\phi_i`
   * - ``s.scalar(i)``
     - the global scalar :math:`\mu_i`
   * - ``s.udot(i)``
     - :math:`\partial_t u_i` — see :ref:`time-derivative-sources` below

They are bounds-checked in a ``DEBUG`` build, which is worth having: anything
indexed per auxiliary variable is sized ``nAux``, not ``nVars``, and those
coincide in almost every case.

.. note::

   The derivative hooks receive their output vector **already zeroed**. Assign
   only the entries that are nonzero; there is no need to call ``setZero()``
   first, and an omitted entry means zero rather than uninitialised memory.

.. _time-derivative-sources:

Sources that read a time derivative
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A source may depend on :math:`\partial_t u_j`, which is what a formulation whose
state variables are not the conserved quantities produces — a heat equation
carrying :math:`\partial_t n` on its right-hand side, for instance. Declare it on
the variable whose source does the reading, and supply the derivative:

.. code-block:: cpp

   SystemSpec spec{.variables = {{"n", "density", "m^-3"},
                                 {"T", "temperature", "eV"}}};
   spec.variables[1].sourceReadsTimeDerivatives = true;

   Value Sources(Index i, const State &s, Position x, Time t) override
   {
       if (i == 1)
           return heating(x, t) - Z * phi0 * s.udot(0);   // reads dn/dt
       return particleSource(x, t);
   }

   void dSources_dudot(Index i, VectorRef v, const State &s,
                       Position x, Time t) override
   {
       if (i == 1)
           v[0] = -Z * phi0;
   }

From Python the flag is ``manta.Field(..., source_reads_time_derivatives=True)``
and the value is ``state.udot[0]``; from ``AutodiffTransportSystem`` override the
``Source`` overload that takes a ``udot`` vector and the derivative is derived
for you.

A **vectorised** case — one that supplies ``ComputePhysics`` and
``ComputePhysicsDerivatives`` — reads it as the ``"VariableDot"`` entry of the
state dict, ``(nPoints, nVars)`` like the others, and returns the derivative from
``ComputeSourceTimeDerivatives``: one dict per variable, with
:math:`\partial S_i/\partial\dot u_j` in the **Variable** slice, because that
block has the shape :math:`\partial S_i/\partial u_j` has and lands in the same
place. It is a call of its own rather than a fourth group in
``ComputePhysicsDerivatives``, whose three-group shape is part of the interface
every vectorised case already implements. When no variable declares the flag the
entry is an *empty* array rather than a grid of zeros, so a case that wants to
work either way should test ``VariableDot.size`` rather than index it blind.

A ``manta.jax`` case needs neither: ``VariableDot`` is a field of the layer's
``State``, so the value arrives as ``state.VariableDot[j]`` and
``grad(source)`` carries :math:`\partial S/\partial\dot u` beside the four
blocks it already produced.

Four things are worth knowing before using it.

**It is meaningful in** ``Sources`` **and nowhere else.** ``SigmaFn`` and
``AuxG`` receive the same ``State``, so the value is there, but the Jacobian
carries no :math:`\partial\hat\sigma/\partial\dot u` or
:math:`\partial G/\partial\dot u` term. A flux that read it would be
differentiated wrongly, and the only symptom would be slow Newton convergence.

**There is no** ``qdot``, ``sigmadot`` **or** ``phidot``, and the reason is
``IDASetId``. IDA hands the residual a ``y'`` for every component, algebraic ones
included, so the values exist; what does not exist is a mass term for them. ``id``
marks :math:`u` differential and nothing else, so a source reading
:math:`\dot q` would put :math:`\alpha`-weighted entries in the :math:`q`
columns of :math:`\partial F/\partial y'` and make that declaration false. They
are also exactly zero at the initial point, because ``setInitialConditions``
fills only the differential rows and ``IDA_YA_YDP_INIT`` holds the algebraic
:math:`y'` fixed — so a term reading one would be wrong for the evaluations
``IDACalcIC`` converges on and right for every one after.

**It changes what multiplies the time derivative**, from :math:`X` to
:math:`X - \partial S/\partial\dot u`. A source containing :math:`a_i
\partial_t u_i` cancels its own mass term, which makes the row algebraic and
raises the index of the system; the solver assembles that operator at the initial
state and refuses the run by name rather than leaving it to IDA. A near-cancellation
warns instead, because pseudo-transient continuation damps with this operator
rather than with :math:`X`, so its step schedule may behave unlike it does
elsewhere.

**A steady solve sees** :math:`\dot u = 0`, which is the right reading of a
steady state: ``PseudoTransient`` drives its damping term to zero at the fixed
point and ``Newton`` never has one. The adjoint is built at :math:`\alpha = 0`
and so is unaffected by this feature entirely.

Boundary conditions
~~~~~~~~~~~~~~~~~~~

The *kind* is spec data. Only the *value* is a function you write, because it
can depend on :math:`t`:

.. code-block:: cpp

   Value LowerBoundary(Index i, Time t) const override;
   Value UpperBoundary(Index i, Time t) const override;

A datum that has to read the **geometry** at its own wall — a mirror's
:math:`g_D = V'(x_{\text{wall}}) n_{\text{wall}}` — overrides one hook instead
of that pair, and declares ``boundaryReadsGeometry`` beside ``readsGeometry``
in its spec:

.. code-block:: cpp

   Value BoundaryValue(Index i, BoundarySide side, Time t, GeometryView g) const override;
   Value dBoundaryValue_dt(Index i, BoundarySide side, Time t, GeometryView g) const override;
   void  dBoundaryValue_dGeometry(Index i, BoundarySide side, VectorRef out, Time t,
                                  GeometryView g) const override;

``g`` is the geometry slots at that face, and is **empty** unless the flag is
set and a field or equilibrium model is attached, so an override checks
``g.size()`` before it indexes. The defaults forward to the pair above, so
nothing changes for a case that leaves them alone. The datum is handed the
geometry rather than a ``State`` at the face on purpose: at a Dirichlet face
:math:`u` *is* the datum, so a datum reading it would be circular, and one
reading :math:`q` or :math:`\sigma` is a nonlinear Robin condition that the
trace machinery does not carry.

**Every kind of end may read the geometry**, at every tier. Where the datum
lands depends on the kind -- a Dirichlet datum enters the first or last cell's
:math:`q` and :math:`u` rows, and a Neumann, Mixed or linear general one enters
that face's trace row -- and the coupled Jacobian carries a block for each. A
general row that the ``BoundaryRows`` hook supplies is the one exception, and
not by refusal: it is handed a ``State`` with no geometry slots, so it has no
geometry to read.

``dBoundaryValue_dGeometry`` is the datum's share of the coupled Jacobian, and
is needed for the same reason every other geometry derivative is: left
unwritten it is zero, which costs Newton iterations rather than correctness.
Under ``GeometryDerivatives::Differenced`` the solver differences
``BoundaryValue`` for itself.

In Python the flag is ``boundaryReadsGeometry``, a class attribute like
``readsGeometry``, and the hooks are the same three with the out-parameter
turned into a return value:

.. code-block:: python

   class Case(manta.TransportSystem):
       readsGeometry = True
       boundaryReadsGeometry = True

       def BoundaryValue(self, index, side, t, geometry): ...
       def dBoundaryValue_dt(self, index, side, t, geometry): ...
       def dBoundaryValue_dGeometry(self, index, side, t, geometry): ...   # one entry per slot

``geometry`` is a read-only view indexed by slot name or by position --
``geometry["Vprime"]``, ``geometry[0]``, ``np.asarray(geometry)`` -- and is
empty for the same reasons it is empty in C++, so an override checks
``len(geometry)``. On ``manta.jax`` a case writes neither the derivatives nor
the dispatch: one pure ``boundary_value(index, side, t, geometry, params)``,
and the base derives all three from it, the two derivatives by ``jax.grad``.

.. note::

   An **adjoint** through a geometry-reading datum is available at
   ``FieldCoupling = "coupled"`` and refused at ``"reduced"``: tier 1's
   transposed coupling variable is the geometry at the physics nodes, cell by
   cell, and the datum's two faces are not among them. The run is refused when
   it starts, and every on-demand adjoint path refuses too.

   This said something stronger until the coupled blocks grew trace rows: only
   a Dirichlet end could read the geometry once the field was coupled, because
   a Neumann or Mixed datum enters the trace row and the coupled Jacobian had
   no trace rows at all. That refusal is gone, not narrowed.

A Dirichlet boundary fixes :math:`u`. **A Neumann boundary fixes** :math:`q`,
the gradient — *not* the flux :math:`\hat\sigma`, which this said until it was
measured. The two coincide only when :math:`\hat\sigma = q`, which is every case
in this tree that uses a nonzero value, so nothing noticed. For
:math:`\hat\sigma = \kappa q` the boundary value must be
:math:`\hat\sigma_{\text{wanted}}/\kappa`, and for a flux with a spatially
varying coefficient there is no single factor to divide by.

.. warning::

   Because it is a condition on :math:`q`, a problem whose flux vanishes at a
   boundary *by degeneracy* — :math:`\hat\sigma = x\,\chi(q)\,q` at :math:`x=0`,
   say — cannot be expressed by asking for a zero Neumann value. Doing so
   imposes :math:`q = 0` there, which is an extra condition the original problem
   does not have, and it is generally false: the true :math:`q` at such a
   boundary is whatever regularity demands, not zero. The symptom is a
   first-order error, independent of polynomial degree, from a one-cell layer at
   that boundary. ``python-examples/jardin-critical-gradient`` documents a worked
   case, where supplying the correct gradient instead takes the error from
   ``7e-4`` to machine precision at every resolution.

   The way to express such a boundary is a
   :ref:`mixed condition <mixed-boundaries>` below, which can constrain the flux
   directly. ``python-examples/shestakov-nonlinear``'s ``ANALYSIS.md`` §8 measures
   what that is worth on a worked case: the flux offset falls to round-off and the
   error by two to three orders.

.. _mixed-boundaries:

Mixed (Robin) boundaries
~~~~~~~~~~~~~~~~~~~~~~~~

A **mixed** end imposes one scalar equation per variable per end,

.. math::

   a\,u + b\,q + d\,\sigma = c,

with :math:`a`, :math:`b`, :math:`d` declared in the spec and :math:`c` returned
by the same ``LowerBoundary`` / ``UpperBoundary`` hook as any other kind — so the
coefficients are data and only the datum may depend on :math:`t`:

.. code-block:: cpp

   {"n", "density", "m^-3",
    BoundaryCondition::mixed(/* a */ 2.0, /* b */ -1.0, /* d */ 0.0),
    BoundaryKind::Dirichlet}

.. code-block:: python

   variables = [manta.Field("n", "density", "m^-3",
                            lower=manta.Mixed(a=2.0, b=-1.0),
                            upper=manta.Dirichlet)]

Four things to know before using it.

**Neumann is the** :math:`b = 1` **case; Dirichlet is not the** :math:`a = 1`
**case.** A Neumann end is assembled as exactly this row with :math:`b = 1` — or
:math:`d = 1` under :doc:`zeroFlux <configuration>` — and reproduces it bit for
bit. A Dirichlet end is imposed by a different mechanism: an identically zero
trace row *and* column, with the datum substituted into the cell rows. Asking for
:math:`a = 1` alone gives a *weakly imposed* Dirichlet instead, a different
discretisation reaching the same answer, so the spec validation refuses
:math:`b = d = 0` and points at ``BoundaryKind::Dirichlet``.

**Only one of** :math:`b` **and** :math:`d` **may be zero**, for the same reason:
the row has to constrain something other than :math:`u`.

**The** :math:`d` **coefficient multiplies the stored** :math:`\sigma`, which is
:math:`-\hat\sigma` — see :ref:`the sign convention <sign-convention>`. A
homogeneous flux condition is unambiguous, but a nonzero :math:`c` with
:math:`d \neq 0` inherits that sign.

.. warning::

   **The signs of** :math:`a` **and** :math:`b` **are not free if the run has to
   be stable.** The energy identity for a diffusion problem is
   :math:`\frac{d}{dt}\int u^2/2 = [u q] - \int q^2`, so the boundary term at the
   *lower* end is :math:`-u q`, and a homogeneous :math:`a u + b q = 0` there
   contributes :math:`+(a/b)\,u^2`. Dissipation therefore wants :math:`a` and
   :math:`b` of **opposite** signs at the lower end and of the **same** sign at
   the upper one. Choosing them the other way round is not a discretisation
   problem but an anti-dissipative boundary condition, and the symptom is a run
   that diverges rather than one that is merely inaccurate.

.. warning::

   **The flux has to be diffusive, and the precise condition is a sector
   condition on** :math:`\partial\hat\sigma_j/\partial q_k` **rather than
   positive definiteness.** Linearising the flux about a state,

   .. math::

      \hat\sigma_j \simeq V_j(u, q) + D_{jk}\,\delta q_k ,
      \qquad D_{jk} = \frac{\partial \hat\sigma_j}{\partial q_k} ,

   the eigenvalues of the semi-discrete operator are :math:`-\nu_n \mu_k`, with
   :math:`\nu_n > 0` the scalar discrete Dirichlet--Laplacian eigenvalues and
   :math:`\mu_k` the eigenvalues of :math:`D`. So the spectrum sits at angle
   :math:`\max_k |\arg \mu_k(D)|` from the negative real axis, whatever the mesh
   or the degree.

   Two things follow. :math:`\operatorname{Re}\mu_k > 0` is needed for the
   problem to be well posed at all --- reverse the sign and you have the backward
   heat equation, which diverges because the equation is ill posed and not
   because the scheme is. And the BDF of order three to five are
   :math:`A(\alpha)`-stable only for :math:`\alpha = 86.03^\circ`,
   :math:`73.35^\circ` and :math:`51.84^\circ`, so a :math:`D` that is positive
   definite but strongly non-symmetric can still sit outside the wedge:
   :math:`D = \left(\begin{smallmatrix}1 & b\\ -b & 1\end{smallmatrix}\right)`
   has symmetric part the identity and spectrum at
   :math:`\arctan b`, which leaves BDF5's wedge at :math:`b = 3`.

   A symmetric positive definite :math:`D` is at angle zero, and so is any
   :math:`D = SA` with :math:`S` and :math:`A` symmetric positive definite --- an
   Onsager matrix times a metric, which is the usual structure, and which stays
   at angle zero however asymmetric :math:`D` itself looks. An antisymmetric part
   is what tilts the spectrum, and Onsager--Casimir reciprocity in a magnetic
   field permits one. ``Tests/UnitTests/SpectrumTests.cpp`` measures all of this.

.. note::

   A **pure** flux condition (:math:`b = 0`) can leave the boundary gradient only
   weakly determined when the flux degenerates. Where
   :math:`\hat\sigma \sim q^3`, the sole constraint on :math:`q` at that boundary
   vanishes along with :math:`q` itself, and the corrector may struggle there;
   ``ANALYSIS.md`` §8 measured it failing at some resolutions, which converge now. A small
   :math:`b` alongside :math:`d` restores a non-vanishing derivative in the row
   while :math:`d` still pins the flux, which is the case such a problem wants.

   The datum of an end of any kind can be an adjoint **boundary parameter**; see
   :ref:`adjoint-boundary-parameters`.

.. _general-boundaries:

General boundary rows
~~~~~~~~~~~~~~~~~~~~~

A Dirichlet, Neumann or mixed end constrains each variable on its own, with
fixed coefficients. A **general** end imposes a system of rows that may couple
the variables there, and may be nonlinear. Each variable declares its row at an
end as one of two kinds.

A **trace row** constrains the traces alone,

.. math::

   \Psi_i(\lambda, t) = 0,

and is imposed strongly: it replaces variable :math:`i`'s trace row and carries
no :math:`\tau`. :math:`u_1 + 2 u_2 = c` at a wall is a trace row.

A **flux row** is

.. math::

   n\,\Phi_i(\lambda, q, \sigma, \phi, t) + \tau_i\,(u_i - \lambda_i) = 0,

with :math:`n` the outward normal, so that
:math:`\Phi_i = a\lambda_i + b q_i + d\sigma_i - c` is the mixed row exactly and
the case writes no normals. A zero net particle flux of two species,
:math:`\hat\sigma_1 + \hat\sigma_2 = 0`, is a flux row.

Both read the traces of every variable at that end, and a flux row also reads
the face values of every variable's :math:`q`, :math:`\sigma` and auxiliary
variables. Neither reads :math:`u_h` at the face, which enters a flux row only
through :math:`\tau`.

**A linear row is data.** Its coefficients are one per variable, and its datum
:math:`c_i` comes from ``LowerBoundary`` / ``UpperBoundary``, as a mixed
end's does:

.. code-block:: cpp

   // lambda_n + 2 lambda_T = c, and sigma_n + sigma_T = c, at the lower end
   {"n", "", "", BoundaryCondition::traceRow({1.0, 2.0}), BoundaryKind::Dirichlet},
   {"T", "", "", BoundaryCondition::fluxRow({0.0, 0.0}, {0.0, 0.0}, {1.0, 1.0}),
    BoundaryKind::Dirichlet}

The :math:`d` coefficients multiply the stored :math:`\sigma`, as a mixed
end's :math:`d` does, so a diagonal linear flux row is a mixed condition.

**A nonlinear row comes from a hook.** ``traceRow()`` or ``fluxRow()`` with no
coefficients asks the case for the row:

.. code-block:: cpp

   void BoundaryRows(BoundarySide side, State const &face, Time t, VectorRef out) override;
   void dBoundaryRows(BoundarySide side, State const &face, Time t,
                      BoundaryRowJacobian &out) override;
   void dBoundaryRows_dt(BoundarySide side, State const &face, Time t, VectorRef out) override;

One call returns every row at an end: ``out[i]`` is variable :math:`i`'s
:math:`\Psi_i` or :math:`\Phi_i`, read only where that variable's row is the
hook's. ``face`` is a ``State`` at the face. ``face.u(j)`` holds the trace
:math:`\lambda_j`, or the datum at a Dirichlet end; ``face.q(j)``,
``face.sigma(j)`` and ``face.phi(a)`` are the boundary cell's polynomials at the
face. It carries no scalars, geometry or :math:`\partial_t u`.
``face.sigma(j)`` is the stored flux and ``face.sigmaHat(j)`` the physical one,
as in every ``State``, and the ``sigma`` block of ``dBoundaryRows`` is by the
stored flux, as ``dSources_dsigma`` is. A row in
:math:`w = \log n` that fixes the gradient of :math:`n`, :math:`e^w w_x = g`,
is the flux row ``out[0] = exp(face.u(0)) * face.q(0) - g``, with derivatives
``out.lambda(0, 0) = exp(face.u(0)) * face.q(0)`` and
``out.q(0, 0) = exp(face.u(0))``.

An error in ``dBoundaryRows`` slows Newton's convergence and does not change
the answer, except in an adjoint, which transposes it: there it is a wrong
gradient. ``dBoundaryRows_dt`` is the rows' explicit time derivative at a
fixed face state; the solver needs it for a consistent initial condition, and
warns when the residual's own time difference disagrees with it.

**The rows must determine the traces.** Take each trace row's
:math:`\partial\Psi_i/\partial\lambda` and, for every other variable, the unit
row :math:`e_i`. That is the trace system as :math:`\tau` grows without bound,
and the run refuses an end where it is singular. :math:`\lambda_2 = c` as a
trace row for :math:`u_1`, beside a flux row for :math:`u_2`, fixes
:math:`\lambda_2` twice and :math:`\lambda_1` not at all.

**The signs matter, as for a mixed end.** For an end whose every row is a
linear flux row, a mixed or a Neumann one, the run warns when the rows are
anti-dissipative for a unit diffusion: when the symmetric part of
:math:`-(B - D)^{-1} A` is not positive semi-definite at the lower end, or not
negative semi-definite at the upper. With one variable this is the sign rule
above.

An adjoint can be solved through a general end, and a row's datum can be a
parameter: see :ref:`adjoint-boundary-parameters`. A hook row needs one more
derivative than the three above, ``dBoundaryRows_dp``, and only if its datum
is a parameter.

``aFn(i, x)`` supplies the coefficient :math:`a_i` multiplying
:math:`\partial_t u_i`, and defaults to 1.

Bounding a variable
-------------------

Nothing in the discretisation keeps a variable positive. HDG is free to
undershoot between and at the nodes, and a Newton step or an IDA corrector is
free to land anywhere, including on a state whose residual is perfectly finite
but whose density or temperature is negative. A variable the physics cannot be
evaluated at, or must not be, below some value declares it:

.. code-block:: cpp

   FieldSpec n{"n", "density", "m^-3"};
   n.bound = VariableBound::Positive;           // n > eps
   FieldSpec T{"T", "temperature", "keV"};
   T.bound = VariableBound::NonNegative;        // T >= -eps, read as max(T, 0)
   T.boundEpsilon = 1e-6;

.. code-block:: python

   variables = [manta.Field("n", "density", bound=manta.Bound.Positive),
                manta.Field("T", "temperature", bound=manta.Bound.NonNegative,
                            bound_epsilon=1e-6)]

``Uncontrolled``
   The default. The solver never looks.

``Positive``
   :math:`u > \epsilon`. For a variable the case divides by or takes the
   logarithm of. :math:`\epsilon` defaults to 0: strictly positive.

``NonNegative``
   :math:`u \ge -\epsilon`, and the physics is handed :math:`\max(u, 0)` in place
   of :math:`u`. For a variable that may legitimately reach zero, where an
   undershoot the solver cannot resolve must not reach the case.
   :math:`\epsilon` defaults to the variable's ``AbsoluteTolerance``, the size
   below which the solver cannot tell a value from zero.

The bound is on :math:`u` only; :math:`q` and :math:`\sigma` are signed by
nature. A margin with no bound, or a negative or non-finite one, is refused when
the spec is validated.

**Where it is checked: at the values the physics reads.** That is :math:`u_h` at
the :math:`k+1` basis nodes, or :math:`u^*` at the :math:`k+2` star nodes under
``Superconvergent = true`` --- a bound on the coefficients of :math:`u_h` would
say nothing about the values the case is actually handed there. With
``BoundCheck = "WholeCell"`` it is also checked over the whole of each cell's
interpolant of those values, through the interpolant's exact minimum: the
minimum of a polynomial on an interval is at an endpoint or at a real root of
its derivative, and the roots come from the eigenvalues of the derivative's
colleague matrix, so the check is exact up to round-off rather than sampled. It
costs a small eigenproblem per bounded variable per cell per check, and is off
by default. A ``Positive`` variable with a zero Dirichlet value cannot satisfy
it, since the interpolant reaches the wall; declare such a variable
``NonNegative``.

**What is guaranteed: the physics is never evaluated at a state that breaches a
bound, and no such state is accepted.** Every residual a solve asks for is
checked first and refused as a recoverable failure if it breaches --- the
physics is not called --- and every step is checked before it is accepted.
:doc:`running` says what each solve does with a refusal. A breach that no step
can cure, because the solution itself crosses the bound, ends the solve with the
variable, the place and the value named. An initial condition or restart state
that breaches a bound is refused before anything is evaluated.

**The clamp has a derivative, and the Jacobian carries it.** Below zero
:math:`\max(u, 0)` does not move, so every derivative in :math:`u` of the flux,
the sources and the auxiliary rows is zeroed at a clamped point: the Jacobian is
the derivative of the residual the case was actually evaluated for, which
``Tests/UnitTests/VariableBoundTests.cpp`` checks against a finite difference of
it. The clamp is applied in C++ before the state reaches the case, so a C++,
Python, vectorised Python or ``manta.jax`` case sees it alike. It applies to the
transport physics --- the flux, sources and auxiliary constraints, with their
derivatives, and ``dSources_dScalars`` --- and not to an adjoint objective or a
global scalar's ``ScalarG``, which read the state as it is.

.. note::

   ``NonNegative`` is refused with ``tauScaling = "Diffusive"``: the
   stabilisation evaluates :math:`\kappa` at the faces, from the trace, and
   differences it at the nodes, and neither applies the clamp. ``Positive`` has
   no clamp and works with either.

Limiting the Newton step
------------------------

An unknown that enters the physics through an exponential --- a potential in a
Boltzmann factor --- can have a Newton correction far too long wherever the
exponential is flat. One such step can carry it to a value where the physics
overflows. A bound does not help: the trouble is the size of the step, not the
side it lands on. Such an unknown declares the largest change one Newton
correction may make to it:

.. code-block:: cpp

   AuxSpec phi{"phi", "ambipolar potential", "T0/e"};
   phi.maxNewtonStep = 1.0;

.. code-block:: python

   aux = [manta.Aux("phi", "ambipolar potential", "T0/e", max_newton_step=1.0)]

A variable (``manta.Field``) and a global scalar (``manta.Scalar``) take the
same argument. A correction component beyond the limit is clipped to it, at
each node on its own; the rest of the correction is left alone. For a variable
the limit covers :math:`u` at every node and its trace at every face, not
:math:`q` or :math:`\sigma`. Circuit simulators limit a junction voltage in the
same way, for the same reason.

It applies to every Newton correction the solver takes: IDA's corrector and its
initial-condition solve, KINSOL's steps and the ``NewtonStep`` loop's. A clipped
step is not the Newton step, but the next one starts from where it landed; the
``NewtonStep`` loop does not converge on a clipped correction, since its size is
the limit's and not the distance left. Near a solution no correction is that
large, so the answer does not change; a limit
much smaller than the unknown's natural variation only slows convergence. The
steady statistics count the clipped components as ``limited_corrections``,
and ``SteadyStateStepDiagnostics`` marks each step that clipped any. A limit must be
positive; ``None`` (the default) limits nothing, and a run that sets none is bit
for bit what it was.

A derivative that is not finite
-------------------------------

A case can return a finite residual and a derivative that is NaN or infinite,
typically where a value has underflowed and its derivative has overflowed. The
solver checks every derivative the case returns for the Jacobian --- the
physics, ``ScalarGPrime`` and a field model's --- once per Jacobian build, and
names the first that is not finite and the point it is at. Each solve then
treats the state as one outside the case's domain: IDA cuts its step, the
``NewtonStep`` loop undoes the step that led there, and KINSOL's is a rejected
step. The check costs one pass over arrays the case has just filled.

Auxiliary variables and global scalars
--------------------------------------

Declare ``aux`` in the spec and implement ``AuxG`` (the constraint
:math:`G_j = 0`) and ``AuxGPrime``, plus ``dSources_dPhi`` and ``dSigma_dPhi``
so the solver knows how the flux and source depend on :math:`\phi`.
``InitialAuxValue`` seeds them. Both derivative hooks throw when ``nAux > 0`` and
they have not been overridden — a zero block has to be *stated*, because the base
cannot tell a derivative that is structurally zero from one that was forgotten.

.. warning::

   **On** ``AutodiffTransportSystem``\ **, the flux cannot depend on an auxiliary
   variable.** ``Flux`` is declared ``(Index, u, q, x, t)`` and is given no
   :math:`\phi`, so :math:`\partial\hat\sigma/\partial\phi` is identically zero
   and the layer overrides ``dSigma_dPhi`` to say so. A case that needs a flux
   depending on :math:`\phi` must implement ``TransportSystem`` directly, as
   ``AuxVarTest`` does. ``Source`` *does* take :math:`\phi`, so source coupling is
   available on either layer.

Declare ``scalars`` in the spec and implement two hooks, plus
``InitialScalarValue``, ``InitialScalarDerivative`` (consulted only for
differential scalars) and ``dSources_dScalars`` — which is indexed by
**scalar**, not by variable.

``dSources_dScalars`` is what the default batched ``dSources`` calls, point by
point, to fill the source derivative's per-point scalar block: a
``GlobalStateDerivative``'s ``Scalars()`` is ``(nScalars, nPoints)``, column
:math:`p` being :math:`\partial S_i(x_p)/\partial \mu`, where a
``GlobalState``'s is the one vector of global unknowns. The solver builds the
source–scalar coupling from that block. A case that overrides
``ComputePhysicsDerivatives`` may fill it there itself (``zeroScalarDerivatives()``,
then a column per point), and then need not implement ``dSources_dScalars`` at
all; a batched case that leaves it empty is asked for ``dSources_dScalars`` point
by point instead.

Only the **source's** per-point scalar block is read. The flux and auxiliary-``G``
records (``dSigma``, ``AuxGPrime``) are the same type and a Python dict may carry
a per-point ``"Scalars"`` for them, but the solver and the adjoint take no
:math:`\partial\sigma/\partial\mu` or :math:`\partial G_{\mathrm{aux}}/\partial\mu`
coupling from it, so whatever is put there is accepted and ignored.

The derivative records come in two kinds, after what they differentiate. A
``GlobalDerivativeArray`` holds the derivatives of a pointwise function — a
flux, a source, an auxiliary ``G`` — at every node, and is what
``ComputePhysicsDerivatives`` fills. A ``FunctionalDerivativeArray`` holds the
derivatives of a global functional — ``ScalarGPrime``'s :math:`G_s`, a field
model's :math:`R_m` — whose ``Scalars()`` is the one vector
:math:`\partial G_s/\partial\mu`, the row of :math:`N`:

.. code-block:: cpp

   Value ScalarG(Index s, GlobalState const &y, GlobalState const &ydot,
                 std::vector<Position> const &abscissae, Values const &weights,
                 Matrix const &phiBoundary, Time t) override;

   void ScalarGPrime(FunctionalDerivativeArray &dG, FunctionalDerivativeArray &dGdot,
                     GlobalState const &y, GlobalState const &ydot,
                     std::vector<Position> const &abscissae, Values const &weights,
                     Matrix const &phiBoundary, Time t) override;

A scalar constraint is a functional of the whole solution, so it is handed the
solution sampled on the element nodes rather than pointwise data:

* ``weights`` gives one quadrature weight per node, so an integral over the
  domain is ``ScalarHooks::integrate(y.Variable().row(i), weights)``. **Use
  these rather than a quadrature rule of your own** — see the warning below.
* ``phiBoundary`` is :math:`(k+1)\times 2`, the basis functions of the first and
  last cells evaluated at the ends of the domain. The nodes are Chebyshev points
  of the first kind and so are strictly interior, which makes this the only way
  to reach a boundary point value: ``ScalarHooks::boundaryValue(...)``.
* ``abscissae`` gives each node's position, for an integrand that depends on
  :math:`x` itself.

``ScalarGPrime`` reports **every** scalar at once, as the derivative with
respect to the degrees of freedom. For :math:`G = \mu - \int u\,dx` the
:math:`u` entry at node :math:`j` is :math:`-w_j`. ``dG[s]`` and ``dGdot[s]``
arrive zeroed. ``ScalarHooks::addBoundaryDerivative`` is the counterpart of
``boundaryValue`` for a constraint on a boundary point.

.. warning::

   Integrating with your own rule is how ``ScalarTestLD3`` came to disagree with
   itself. It computed its mass with a global adaptive Kronrod rule over a
   piecewise polynomial, which is not a smooth function of the coefficients, and
   its finite-difference reference disagreed with the exact :math:`\int\phi` by
   8% at :math:`k = 4` on 16 cells. The weights you are handed are the ones the
   solver integrates with.

.. _geometry-derivatives:

Reading the magnetic geometry
-----------------------------

When a :doc:`field model <field_coupling>` is attached, the metric fields it
derives from its own unknowns reach a physics case through ``State::geom(s)``,
slot by slot, exactly as ``u``, ``q``, ``sigma`` and ``phi`` do. Nothing else
changes: geometry is a function of :math:`(\psi, x)` evaluated at the same
nodes, cached per residual, in the same standing as :math:`\hat\sigma`.

**A case that reads geometry declares it**, in its spec:

.. code-block:: cpp

   SystemSpec{.variables = {...}, .aux = {...}, .readsGeometry = true}

A field model can be attached only to a case that does. Attached to any other
it is refused, by name, when it is attached: the geometry slots are a field's
only way into the transport physics, so the field could not reach the solution
and the run would pay for every field solve to change nothing. The declaration
is a permission rather than an obligation — a case may set it and read nothing —
and with no field model attached it changes nothing at all: the solver allocates
no geometry rows, ``State::geom()`` is empty, and a case that declares it
supplies its own fixed geometry, as ``ThetaPinchDiffusion``'s
``VacuumGeometry = true`` does.

Reading it in a value hook is all that is needed for the *residual* to be
right. For a coupled field's *Jacobian*, the solver also needs
:math:`\partial(\hat\sigma, S, G)/\partial g` at the physics nodes — the first
factor of the coupling block :math:`A_1`; the second,
:math:`\partial g/\partial\psi`, is the field model's. **A case says where that
comes from**, in its spec:

.. code-block:: cpp

   SystemSpec{.variables = {...}, .readsGeometry = true,
              .geometryDerivatives = GeometryDerivatives::Analytic}

* ``None``, the default: the case supplies none. A field cannot be coupled to it
  — ``setFieldModel`` refuses, naming the declaration — but it can run as a
  :ref:`black box <field-tier-0>`, which is what ``FieldCoupling = "auto"``
  chooses for it.
* ``Analytic``: the case's own hooks, pointwise,

  .. code-block:: cpp

     void dSigmaFn_dGeometry(Index i, VectorRef out, const State &s, Position x, Time t);
     void dSources_dGeometry(Index i, VectorRef out, const State &s, Position x, Time t);
     void dAuxG_dGeometry   (Index i, VectorRef out, const State &s, Position x, Time t);

  Each ``out`` is length ``nGeometry`` and, like every other derivative
  out-parameter, **arrives zeroed** — so a hook assigns only its nonzero entries.
  An ``AutodiffTransportSystem`` derives all three, so a case built on it can
  always declare ``Analytic``.
* ``Differenced``: the solver differences the case's values instead — one
  batched ``ComputePhysics`` per geometry slot, with that slot stepped at every
  node, and one at the nodes as they stand, per Jacobian build — and never calls
  the three hooks. It is for a case whose flux has no derivative in the
  geometry to give, a flux code driven as a black box. The step is
  :math:`\sqrt{\varepsilon}` relative to the slot's size, floored at its largest
  size on the grid, and the coupling block comes out within
  :math:`4\times10^{-7}` of the analytic one on the theta pinch (:math:`10^{-8}`
  on the manufactured fixture) — which leaves IDA's step sequence unchanged.

**The declaration is required because the hooks cannot speak for themselves.**
They default to no-ops meaning "no coupling", so nothing could tell a case that
supplies zero because its flux ignores the geometry from one that supplies zero
because nobody wrote the hook — and a coupled Jacobian built on that zero
costs Newton iterations in a forward run and is a silently wrong gradient in an
adjoint, whose operator *is* the transpose. Declaring derivatives without
``readsGeometry`` is refused by the spec itself.

**Global scalars see the geometry too.** ``dSources_dScalars`` is handed it at
the physics nodes, as the source is; ``ScalarG``, ``ScalarGPrime``,
``dScalarG_dt`` at the basis nodes, in the ``GlobalState``'s geometry rows; and
an ``InitialScalarDerivative`` that overrides the overload taking ``t`` reads
the same state through ``nodalStates(y, t)``. A constraint integrating over the
device — a mirror's :math:`V'` — reads it there. ``ScalarGPrime``'s ``dG`` then
has geometry rows of its own, and a case reports
:math:`\partial G_s/\partial g` at each basis node in them: that is the scalar
rows' coupling to the field, which a coupled Jacobian needs whatever
``geometryDerivatives`` says, since ``ScalarG`` is the case's own function and
is never differenced. A ``manta.jax`` case's ``scalar`` gets it from the same
gradient as the rest. A case whose constraints read no geometry leaves the rows
at zero. A source of geometry is never handed the scalars: the field is a
function of the transport state alone.

There is deliberately no hook for :math:`\partial q/\partial g` or for the trace
rows. :math:`q = \partial_x u` is a definition rather than a physical relation,
and a boundary datum that reads the geometry has a hook of its own,
``dBoundaryValue_dGeometry``, which reaches the cell rows of a Dirichlet end.

The three hooks are **pointwise only**. ``dSigma`` and ``dSources``, the batched
wrappers below, loop over ``GlobalDerivativeArray``'s ``Variable``/``Derivative``/
``Flux``/``Aux`` slices and there is no ``Geometry`` slice; the coupling
assembly calls the pointwise hooks directly instead.

Explicit time dependence
------------------------

A case whose formulas depend on :math:`t` explicitly -- a time-varying
coefficient, boundary data programmed in time -- reports that derivative the
way it reports every other one: :math:`\partial/\partial t` with every other
argument held fixed.

.. code-block:: cpp

   Value dSigmaFn_dt(Index i, const State &s, Position x, Time t);
   Value dSources_dt(Index i, const State &s, Position x, Time t);
   Value dAuxG_dt   (Index i, const State &s, Position x, Time t);
   Value dLowerBoundary_dt(Index i, Time t) const;
   Value dUpperBoundary_dt(Index i, Time t) const;
   Value dScalarG_dt(Index s, GlobalState const &y, GlobalState const &ydot,
                     std::vector<Position> const &x, Values const &w,
                     Matrix const &phiBoundary, Time t);

**All of them are zero by default**, which is right for a case whose formulas
do not depend on time, and that is most of them. ``ComputePhysicsTimeDerivatives``
is the batched form, in ``ComputePhysics``'s layout, and loops over the
pointwise hooks unless a case overrides it. A field model's counterpart is
``FieldModel::dFieldResidual_dt``. A Python case defines any of the pointwise
ones and the boundary pair as methods of the same names; absent, they are zero.

What reads them is the solver's :math:`\partial F/\partial t` at fixed state,
assembled exactly as the residual is. Its algebraic rows are the :math:`G_t` in
the differentiated constraints

.. math::

   G_z \, z' = -G_t - G_u \, u'

which a projected restart -- one onto a different polynomial degree -- solves
for the algebraic components :math:`z'` of :math:`y'`. ``IDACalcIC`` makes the
algebraic *values* consistent there but leaves their derivatives at zero, and a
zero tells IDA's first step that they are not moving. Leaving a hook zero that
is not makes :math:`z'` inexact, which costs that first step error-test
failures and nothing else.

``AutodiffTransportSystem`` cannot supply them for itself, because ``Flux`` and
``Source`` take ``t`` as a plain ``Time`` rather than a differentiable value; a
case built on it overrides the pointwise hooks above.

Pointwise and batched
---------------------

**Every physics hook exists in two forms**: pointwise, taking a ``State`` and one
position, and batched, taking a ``GlobalState`` and a vector of positions. The
batched versions have default implementations in ``TransportSystem.hpp`` that are
serial loops over the pointwise version.

**Serial always, including under** ``MANTA_OPENMP``. A case that supplies only
pointwise hooks is assumed to have a reason, and threading that fallback would
call arbitrary case code concurrently on one instance — a hook that writes to a
member, a cache, a scratch vector, would be a data race the solver cannot detect.
For a Python case it is worse than unsafe: every pointwise trampoline takes the
GIL, so threads serialise on it and pay a lock handoff per point, which measured
more than 13x *slower* than running serially.

A case that wants its physics evaluated in parallel overrides the batched level
and does so on its own terms — which is also where it can cross into Python once
for the whole grid instead of once per point, as ``manta.jax`` does. The solver's
own cell loops are threaded either way, so the assembly and the linear solve are
parallel regardless of which level a case implements.

A case may override either level. Overriding the batched level is how a
vectorised implementation — a JAX case, say — avoids being called once per point.
``ComputePhysics`` and ``ComputePhysicsDerivatives`` are the whole-state entry
points, and because they loop over ``states.size()`` rather than a fixed count,
they do not care how many points they are handed. That is what allows
``Superconvergent`` to evaluate the physics at :math:`k+2` points per cell
instead of :math:`k+1` without any physics case changing.

.. _evaluation-plans:

Evaluation plans
----------------

A case that compiles once per batch shape — a JAX case — or that tabulates an
:math:`x`-dependent profile on the points it will be evaluated at needs to know
those points *before* the first call. ``prepareEvaluation(plan)`` tells it, from
``SystemSolver::initialize()`` and before any physics call of the run, with an
``EvaluationPlan`` (``EvaluationPlan.hpp``): one ``EvaluationSite`` per kind of
evaluation, entry point and cadence, each carrying the abscissae it will pass. The
plan carries the grid and the degree too, so it is everything a case is told about
where it is. The default does nothing, and ``evaluationPlan()`` returns the last
plan delivered.

It arrives at ``initialize()`` rather than at construction because a case is built
from ``(config, grid)`` before any solver exists, and the degree,
``Superconvergent`` and the tau scaling are the solver's configuration rather than
the case's.

**It is called only when the plan changes**: on the first run an instance takes
part in, and afterwards only if a run would evaluate it differently from the last
plan it was handed. A rerun on the same mesh, degree and configuration says
nothing. That is possible because a plan depends only on the discretisation and the
configuration, never on the run — a site only some runs reach, such as the mass
matrix a solver's first run integrates or the initial-condition sweeps a restart
skips, is listed always, with its count as an upper bound — so ``==`` is plain
equality: the same evaluations at the same points.

The kinds, for :math:`N` cells at degree :math:`k`:

.. list-table::
   :header-rows: 1
   :widths: 18 30 14 38

   * - Kind
     - Entry point
     - Points
     - Cadence
   * - ``Residual``
     - ``ComputePhysics``
     - :math:`N(k+1)`, or :math:`N(k+2)` superconvergent
     - per residual
   * - ``Jacobian``
     - ``ComputePhysicsDerivatives`` (and ``ComputeSourceTimeDerivatives`` if a
       source reads ``udot``)
     - as ``Residual``
     - per Jacobian build; once more at the start of a run whose sources read
       ``udot``
   * - ``InitialCondition``
     - ``ComputePhysics``
     - as ``Residual``
     - once per run, at most: once to build ``sigma`` (skipped on a copied
       restart), once for the initial :math:`du/dt` (not on a steady solve)
   * - ``TauNodes``
     - ``ComputePhysicsDerivatives``
     - as ``Residual``
     - only with ``tauScaling = "Diffusive"`` and ``TauKappa = "Nodal"`` (the
       default): per residual and :math:`3n_{vars} + n_{aux}` per Jacobian build
       under ``tauUpdate = "Residual"``, plus one for a time march's initial
       :math:`du/dt`; once per run under the frozen updates, which otherwise read
       :math:`\kappa` off the Jacobian build's own derivatives
   * - ``TauFaces``
     - ``ComputePhysicsDerivatives``
     - :math:`2N`, both faces of each cell, one-sided
     - only with ``tauScaling = "Diffusive"`` and ``TauKappa = "Face"``: per
       residual and :math:`1 + 3n_{vars} + n_{aux}` per Jacobian build under
       ``tauUpdate = "Residual"``, plus one for a time march's initial
       :math:`du/dt`; per continuation step under the frozen updates, and per
       Jacobian build too under ``"JacobianBuild"``
   * - ``ScalarConstraint``, ``ScalarJacobian``
     - ``ScalarG`` (one call per scalar), ``ScalarGPrime``;
       ``InitialScalarDerivative``
     - :math:`N(k+1)` whatever ``Superconvergent`` says
     - per residual, per Jacobian build; once per run per differential scalar
   * - ``ScalarCoupling``, ``FieldCoupling``
     - pointwise ``dSources_dScalars`` (from the default batched ``dSources``, or
       directly when a batched case leaves its per-point scalar block empty);
       the three ``*_dGeometry`` hooks, or, for a
       case declaring ``GeometryDerivatives::Differenced``, ``ComputePhysics``
       :math:`n_{geom} + 1` times
     - as ``Residual``
     - per Jacobian build
   * - ``Adjoint``
     - ``ComputePhysicsDerivatives``
     - as ``Residual``
     - at most once, for the adjoint at the end of a run, when the last Jacobian
       build was not at the final state
   * - ``DiscretisationEstimate``
     - ``ComputePhysics`` and ``ComputePhysicsDerivatives``
     - :math:`N(k+3)`, or :math:`N(k+4)` superconvergent: the nodes of the basis
       two degrees beyond the physics interpolation
     - only with ``EstimateDiscretisationError``: once per objective estimate,
       at the end of each steady solve or slice
   * - ``FluxBalance``
     - ``ComputePhysics``
     - :math:`2N`, both faces of each cell, one-sided; and, in a second call, an
       end whose condition fixes the gradient
     - only with ``SteadyStateTest = "FluxBalance"``, per residual, or
       ``MeasureFluxBalance``, once per steady solve or slice
   * - ``InitialProjection``
     - pointwise ``InitialValue``, ``InitialDerivative``, ``InitialAuxValue``
     - :math:`30N` Gauss points
     - once per run, on a cold start only; :math:`k+1` visits per point
   * - ``BoundaryRows``
     - ``BoundaryRows``, ``dBoundaryRows``, ``dBoundaryRows_dt``
     - each end with a row the hook supplies
     - only with such a row: per residual, per Jacobian build, and twice at the
       start of a run
   * - ``Output``
     - ``ComputeOutputs``
     - the ``OutputPoints`` points of the output grid
     - only with declared profile outputs and ``WriteOutput``: once per written
       slice
   * - ``OutputTotals``
     - ``ComputeOutputTotals``
     - :math:`N(k+1)` basis nodes
     - only with declared totals and ``WriteOutput``: once per written slice
   * - ``MassMatrix``
     - pointwise ``aFn``
     - :math:`30N` Gauss points
     - the first run of a solver only, :math:`(k+1)^2` visits per point

Five cells at :math:`k = 4` therefore hand ``ComputePhysics`` batches of 25
points, and ``ComputePhysicsDerivatives`` batches of 25 — plus 10 with a Diffusive
tau and ``TauKappa = "Face"``, and 35 for the discretisation estimate. With ``Superconvergent`` every
batch at the cells' physics nodes becomes 30, the initial condition's included,
since it samples where the residual does, and the estimate's 40. ``plan.batchSizes(entry)`` lists the
distinct shapes of an entry; ``plan.points(kind)`` the abscissae of a kind.

**A cadence is not a count.** How many residuals or Jacobian builds a run takes is
decided by Newton and IDA as it goes, so the plan says what happens *when*, not
how often in total. **The plan is complete**: every batched call the solver makes
is at a point set it announced for that entry, and ``EvaluationPlanTests.cpp``
records what a case is actually handed across the solver's configurations and
fails on any call outside the plan. A case that wants to be told rather than trust
that can assert ``plan.announces(entry, abscissae)`` in its own hooks. Outside the
plan altogether: ``LowerBoundary``/``UpperBoundary`` and ``BoundaryValue``, which
take no position;
``writeDiagnostics``, which is the case's own; and a field model's hooks, which
belong to the model.

From Python the plan is a ``manta.EvaluationPlan`` whose point sets are numpy
arrays, and a case overrides the hook like any other:

.. code-block:: python

   class MyCase(manta.TransportSystem):
       def prepareEvaluation(self, plan):
           self.shapes = plan.batchSizes(manta.EvaluationEntry.ComputePhysics)
           self.profile = tabulate(plan.points(manta.EvaluationKind.Residual))

.. _geometry-plans:

Geometry plans
~~~~~~~~~~~~~~

The same promise, to the other party. A geometry source -- an
``EquilibriumModel`` or a ``FieldModel`` -- is asked for the metric at points
MaNTA chooses, and a model that solves on a mesh of its own and extracts lines
from the answer has to know which points before it can prepare for them.
``prepareGeometry(plan)`` tells it, from ``SystemSolver::initialize()`` and
before the run's first ``Solve``, with a ``GeometryPlan`` (``GeometryPlan.hpp``):
one ``GeometrySite`` per place geometry is evaluated, each carrying its points
and its cadence. The default does nothing, and the model is told only when the
plan changes, exactly as a case is told about evaluation.

There are two cadences, and the difference is what a model may do about them:

``GeometryCadence::EverySolve``
   Points the solve itself visits -- the physics nodes, the basis nodes when a
   scalar constraint reads geometry under ``Superconvergent``, both faces of
   every cell under a face tau, the two ends of the domain when a boundary datum
   reads geometry, and a tier-1 model's coupling points. These are
   asked for on every residual and Jacobian build, so they are what a model
   freezes, tabulates or compiles for.
``GeometryCadence::AtOutput``
   The output grid: ``OutputPoints`` points spanning the domain, asked for once
   a written state, and only when ``WriteOutput`` is on. They are *not* visited
   by any residual. Note that ``WriteGeometry`` does not remove them: a case's
   own ``writeDiagnostics`` and its declared outputs read geometry at the output
   points whether the model's own slots are written or not.

``plan.pointsAt(cadence)`` is the union of a cadence's sites, sorted and
deduplicated; ``plan.covers(x, cadence)`` asks about one point;
``plan.sitesOf(cadence)`` gives the sites with the strings that say what each is
for. As with an evaluation plan, the plan depends only on the discretisation and
the configuration and never on the run, so a site some runs never reach is
listed anyway and ``==`` is plain equality.

**The plan is complete, and it is tight.** Every point the solver asks a
geometry source at was announced at one cadence or the other, and every point
announced for ``EverySolve`` is in fact asked for --
``GeometryPlanTests.cpp``'s ``every_geometry_call_is_announced`` records what a
model is handed across the configurations that move the point sets and fails on
either. A model that honours the plan can therefore refuse anything outside it,
which is the point: an unannounced ask is a run that fails loudly rather than a
model that silently serves the wrong thing.

From Python the plan is a ``manta.GeometryPlan`` whose point sets are numpy
arrays:

.. code-block:: python

   class MyEquilibrium(manta.EquilibriumModel):
       def prepareGeometry(self, plan):
           self.frozen = plan.pointsAt(manta.GeometryCadence.EverySolve)
           self.for_output = plan.pointsAt(manta.GeometryCadence.AtOutput)

See :ref:`coupled-output` for ``OutputGeometry``, the hook the ``AtOutput``
points are asked through.

Regridding
~~~~~~~~~~

Once a case has been handed a plan, a plan that evaluates it at *different points*
is a regrid: a new mesh, or a new degree, which adds nodes and moves the old ones.
A plan that changes only how often the same points are visited is not -- a steady
solve after a time march on the same mesh, which skips the initial :math:`du/dt`
solve -- and every case takes it through ``prepareEvaluation``, whatever its
policy. The adaptation drivers —
``MeshAdaptation``, ``DegreeAdaptation`` and the ladders — make them, and so does
reconfiguring a Python ``Runner`` onto another grid with the same case object.
Whether a case can follow one is its own declaration, ``SystemSpec::regrid``:

``RegridPolicy::Fixed`` (the default)
   The case is evaluated at its first plan's points only. A plan at other points
   is refused with
   ``std::invalid_argument`` (``RuntimeError`` from ``Runner.configure``), before
   the solve that would need it — and a driver that may change the plan refuses
   before its first solve.
``RegridPolicy::InPlace``
   The case takes a changed plan through ``prepareEvaluation`` and rebuilds there
   whatever depended on the old one. A case that keeps nothing from its grid or its
   plan declares it and need do nothing more. In Python it is a class attribute,
   ``regrid = manta.Regrid.InPlace``, honoured whether the spec is built from class
   attributes or passed explicitly.

For a case written before plans existed there is a fallback, and the
*configuration* turns it on: ``RebuildPhysicsOnRegrid = true``. A driver meeting a
changed plan on a case that is not ``InPlace`` then destroys the case and builds a
new instance for the new grid from the registry — ``InstantiateProblem`` with the
name and table it was first built from — re-obtains the adjoint problem from the
new instance, and moves the warm-start restart state onto it. The new instance is
handed its first plan as usual. Only a registered case can be rebuilt this way:
``MaNTA`` with a config file, and a ``Runner`` constructed with a case *name*. A
case object handed to ``Runner`` cannot, and the key is refused at ``configure()``
for one; such a case declares ``InPlace`` instead.

The drivers refuse a ``Fixed`` case without the key up front whenever they *may*
change the plan, rather than at the moment they would: ``MeshAdaptation`` always,
``DegreeAdaptation`` whenever ``MaxPolynomialDegree`` leaves room above the
starting degree, and a ladder always. Whether a change happens depends on what the
solves find — the grading decision, the degree loop converging at once — and a
refusal after a sampling solve would cost the run it was meant to save. A run with
no adaptation never changes the plan, and a ``Fixed`` case is never refused there.

Every C++ case in this tree declares ``InPlace``. Most read nothing from their
grid; the rest take only the domain ends from it — ``NonlinDiffTest``,
``NeumannTest`` and the ``AutodiffTransportSystem`` cases — and take them again
from each plan in ``prepareEvaluation`` (for the autodiff cases, in
``AutodiffTransportSystem``'s). ``RebuildPhysicsOnRegrid`` is for cases outside the
tree that predate plans.

Declared outputs
----------------

A case **declares** the derived quantities it wants written and **returns**
their values; MaNTA owns the file. Declare them in the spec and write one hook:

.. code-block:: cpp

   SystemSpec{
       .variables = { ... },
       .outputs = {{"n", "density", "m^-3"},
                   {"p", "pressure", "Pa"}},
   }

   void ComputeOutputs(MatrixRef out, GlobalState const &states,
                       std::vector<Position> const &points, Time t) const override
   {
       for (Eigen::Index j = 0; j < out.cols(); ++j)
       {
           const State s = states[j];
           out(0, j) = s.u(0) / s.geom()(0);   // row 0 is the first declared output
           out(1, j) = s.u(1);
       }
   }

``out`` is ``(number of profiles, points.size())`` and arrives zeroed, row *o*
being the *o*'th declared **profile** — in declaration order, counting the
profiles alone — and column *j* the value at ``points[j]``. The points are the
output grid — the same ``x`` the solution profiles are written on, from
``OutputPoints``.

``states`` is the solution at those points **as the physics would see it**:
:math:`u^*` under the superconvergent scheme, since that is what the flux
reads; the ``NonNegative`` clamp applied, as at the physics nodes; and the
**geometry rows filled**, so an output may be a function of the metric a field
or equilibrium model supplies. ``State::sigma`` is the stored flux and
``State::sigmaHat`` the physical one, as in every other hook.

Totals
~~~~~~

An output declared ``OutputKind::Total`` is one number per written slice — a
time series on ``(t)`` alone — rather than a profile. Totals and profiles share
the spec, the group and the namespace; a total gets a second hook:

.. code-block:: cpp

   SystemSpec{
       .variables = { ... },
       .outputs = {{"n", "density", "m^-3"},
                   {"N", "particle inventory", "", OutputKind::Total}},
   }

   void ComputeOutputTotals(VectorRef out, GlobalState const &states,
                            std::vector<Position> const &points,
                            Values const &weights, Matrix const &phiBoundary,
                            Time t) const override
   {
       out(0) = weights.dot(states.Variable().row(0).transpose());
   }

``out`` is as long as the case declared totals and arrives zeroed, entry *o*
being the *o*'th declared **total**, counting the totals alone. The two hooks
are indexed within their own kind, so a spec may interleave them freely.

The points are the :math:`k+1` **basis nodes**, not the output grid, and
``weights`` holds one quadrature weight per node — so an integral over the
domain is ``weights.dot(states.Variable().row(i))``. This is ``ScalarG``'s
shape, and for ``ScalarG``'s reason: **use the framework's weights rather than
a rule of your own.** An integral taken with them is a smooth function of the
coefficients and one taken with a private rule is not — a constraint that
integrated a piecewise polynomial with a global adaptive rule disagreed with
the exact answer by 8% at :math:`k = 4` on 16 cells. ``phiBoundary`` is
:math:`(k+1) \times 2`, the first and last cells' basis functions at the two
ends, which is what makes a total of a *boundary* value expressible at all:
MaNTA's nodes are Chebyshev points of the first kind and strictly interior, so
:math:`\hat\sigma(x_R)` is not any nodal value. ``ScalarHooks::boundaryValue``
does the contraction.

``states`` is the state ``ScalarG`` is handed — the nodal :math:`u`, with the
geometry rows filled — and **not** the output state a profile gets: no
:math:`u^*` and no ``NonNegative`` clamp. The weights belong to the basis, so a
total taken on :math:`u^*` would be a quadrature of nothing in particular, and
a case that writes one quantity as a scalar constraint and as a total gets one
number rather than two.

Where the two kinds are written
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The outputs go into one netCDF group, ``Outputs`` by default and renamable with
``SystemSpec::outputGroup``; profiles are on ``(t, x)`` and totals on ``(t)``.
They are written at every slice — the ``t0`` slice, each output time, a steady
solve's slice, and a failure path that writes before giving up. They are
**not** written into the restart file: they are functions of the state, which
the restart file carries, so a restarted run computes its first slice from the
file's state.

Both calls are batched, one per written slice, and announced in the evaluation
plan as ``EvaluationKind::Output`` and ``EvaluationKind::OutputTotals`` — so a
case that compiles per batch shape knows both shapes in advance. Changing only
the number of output points is **not** a regrid: a ``Fixed`` case is refused a
new mesh or a new degree, but not more output points, because nothing it
compiled for the residual depends on where a slice is written.

A profile needs an output grid to be written on and a total does not, which is
the one place the two are gated differently: a run configured with a single
output point (``OutputPoints = 1``, which makes no grid) writes no profile and
still writes its totals.

A case that declares no outputs is never called, has no group in its file, and
has the evaluation plan it had before. So is one that declares profiles and no
totals, for the totals' hook and site.

From Python
~~~~~~~~~~~

The same two hooks, keyed by name rather than indexed by position:

.. code-block:: python

   class MyCase(manta.TransportSystem):
       outputs = [manta.Output("n", "density", "m^-3"),
                  manta.Output("N", "particle inventory", "",
                               kind=manta.OutputKind.Total)]

       def ComputeOutputs(self, states, points, t):
           return {"n": states["Variable"][:, 0] / states["Geometry"][:, 0]}

       def ComputeOutputTotals(self, states, points, weights, phi_boundary, t):
           return {"N": float(weights @ states["Variable"][:, 0])}

``outputs`` is a class attribute, beside ``variables``; a case whose shape
depends on its configuration passes ``outputs=`` in the spec instead, and
``outputGroup`` renames the group. ``states`` is the ``GlobalState`` dict of
``(nPoints, n)`` arrays -- transposed from the solver's ``(n, nPoints)`` by the
caster, as in every batched hook -- with its ``"Geometry"`` block filled.

**The dict must carry exactly the declared names of that kind**, and a missing
or misspelt one is an error naming it. That is the one asymmetry with C++, and
it is deliberate: a declared output nobody computed is *written*, as zero, and
no reader can tell that from a computed zero. A case that declares outputs and
defines no hook is refused the same way, at its first written slice.

On ``manta.jax`` a case writes pure functions instead and the base derives both
hooks:

.. code-block:: python

   def output(self, index, state, x, t, params):          # vmapped for you
       return state.Variable[0] / state.Geometry[0]

   def output_total(self, index, states, integrator, t, params):
       return integrator(states.Variable[:, 0])

``output`` is pointwise -- ``state`` is one output point's, as in ``sigma`` and
``source`` -- and ``output_total`` is handed the whole nodal state and the
run's quadrature, exactly as ``scalar`` is. ``index`` counts within the kind,
so it is the position among the profiles or among the totals.

Diagnostics
-----------

``initialiseDiagnostics`` and ``writeDiagnostics`` let a case add derived
quantities to the netCDF file alongside the solution. Names, descriptions and
units come from the spec and need no hooks. The ``t`` ``writeDiagnostics`` is
handed is the time the state was solved at, which is the slice's stamp except
in a steady solve: its answer is stamped ``1`` and evaluated at ``t_initial``
(:ref:`steady-state-solver`).

They remain for a C++ case that wants raw ``NetCDFIO`` access. Prefer declared
outputs for anything that is a profile: ``ComputeOutputs`` hands back values
rather than taking a file handle. The diagnostics hooks are C++ only and will
stay so -- a file handle in a case's hands is what a JAX case cannot be given
-- but declared outputs are not, and the next section is the Python half.

Registration
------------

Two macros connect a class name to the string used in a config file:

.. code-block:: cpp

   // in the header, inside the class
   REGISTER_PHYSICS_HEADER(MyProblem)

   // in the .cpp, at file scope
   REGISTER_PHYSICS_IMPL(MyProblem)

These declare and define a ``PhysicsCaseRegister<MyProblem>`` whose constructor
inserts a factory into a process-global map during static initialisation. Two
consequences worth knowing:

* **A case only appears if its object file is linked in.** Nothing references it
  directly, so a missing entry in the build is a link-line problem that produces
  **no compile error**. An unrecognised ``TransportSystem`` name now throws with
  the list of what *is* registered, which is usually enough to spot it. Every
  ``.cpp`` in ``PhysicsCases/`` is globbed into the build, so a new file in that
  directory needs no build edit; anywhere else, build the case
  :doc:`out of tree <out_of_tree>`.
* **A duplicate name is an error.** Registration used to be a silent no-op that
  kept the first registration, leaving the second case unreachable with nothing
  said; it throws now.

The constructor takes the parsed config and the grid:

.. code-block:: cpp

   explicit MyProblem(toml::value const &config, Grid const &grid);

so a case can read its own table out of the config file. Remember that unknown
keys are silently ignored; a typo in your own parameter name will leave you with
the default.

Debugging a new case
--------------------

The failure modes here are unusual enough to be worth stating plainly.

A wrong **derivative** hook does not give a wrong answer. Because the Jacobian is
never assembled, an error there costs Newton iterations, not accuracy — so the
run may simply be slow, or fail to converge, with no incorrect output to inspect.
The test that catches it is the one that finite-differences the residual and
requires :math:`J\,\delta y = g`. For a scalar constraint, ``checkScalarDerivative``
in ``Tests/UnitTests/ScalarDerivativeCheck.hpp`` does the same for any case and is
the first thing to run when a scalar system converges slowly.

A wrong **sign** on the flux does give a wrong answer, but a plausible-looking
one that converges at the correct rate to the wrong function. Only a comparison
against a closed-form solution finds it. See :doc:`testing` for both, and
:ref:`the sign convention <sign-convention>` for why.
