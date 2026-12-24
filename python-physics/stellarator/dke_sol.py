import os
from functools import partial
from typing import Callable
import jax.numpy as jnp
import numpy as np
import equinox as eqx
from stellarator_state import StellaratorParams, StellaratorState
from yancc.velocity_grids import MaxwellSpeedGrid, UniformPitchAngleGrid
from yancc.species import LocalMaxwellian, Electron, _nustar
from yancc.solve import solve_dke
import jax
from pitch_grids import resolve_mdke_pitchgrid, resolve_pitchgrid

_JOULE_PER_EV = 1.602176634e-19


def _print_unconverged(model, rho, T, nustar, residual, converged):
    """The host side of `_warn_unconverged`, for one point."""
    bad = ~np.atleast_1d(converged)
    if not bad.any():
        return
    # one entry per solve: several for the monoenergetic model, one per speed
    solves = ", ".join(
        f"nu* = {nu:.1e} (residual {r:.1e})"
        for nu, r in zip(np.atleast_1d(nustar)[bad], np.atleast_1d(residual)[bad])
    )
    print(
        f"WARNING: {model} solve NOT CONVERGED at rho = {float(rho):.4f}, "
        f"T_i = {float(T):.4g} eV: {solves}",
        flush=True,
    )


def _warn_unconverged(model, field, ions, nustar, residual, converged):
    """Print a line from inside the compiled flux where a yancc solve stopped
    short of its tolerance (config.StellaratorConfig.warnUnconverged). The flux
    is returned as it stands either way."""
    jax.debug.callback(
        partial(_print_unconverged, model),
        *jax.lax.stop_gradient(
            (field.rho, ions.temperature, nustar, residual, converged)
        ),
    )


def _species(state: StellaratorState, params: StellaratorParams, evolveDensity):
    """The plasma at one point as yancc wants it: SI densities, eV temperatures,
    gradients per unit rho. Ions only without evolveDensity."""
    c = params.constants
    ions = LocalMaxwellian(
        c.IonSpecies.yancc_species,
        temperature=state.Ti * c.T0eV,
        density=state.n * c.n0,
        dTdrho=state.dTidrho * c.T0eV,
        dndrho=state.dndrho * c.n0,
    )
    if not evolveDensity:
        return [ions]
    electrons = LocalMaxwellian(
        Electron,
        temperature=state.Te * c.T0eV,
        density=state.n * c.n0,
        dTdrho=state.dTedrho * c.T0eV,
        dndrho=state.dndrho * c.n0,
    )
    return [ions, electrons]


def yancc_moments(
    species, Erho, field, pitchgrid, speedgrid, evolveDensity, f1=None, warn=False
):
    """Fluxes from the drift-kinetic solve, in yancc's (SI) units.

    Returns per-species `<particle_flux>` [m^-3 s^-1] and `<heat_flux>`
    [W m^-3], both the flux-surface average of the flux dotted with grad(rho),
    the radial current `J_rho` [A m^-3], and the bootstrap current `<J||B>`
    [A T m^-2].

    With `f1` -- a previous solution at this point, shape (species, nx,
    nalpha, ntheta, nzeta) -- the solve starts from it rather than from zero,
    and the new solution is returned as a fifth element. Same equation, same
    tolerance; only where inside the tolerance the solve stops depends on the
    starting point (see config.StellaratorConfig.reuseF1).

    `warn` prints a line if the solve does not converge (`_warn_unconverged`).
    """
    if evolveDensity:
        rtol, max_grids = 1e-4, 3
    else:
        rtol, max_grids = 1e-5, 3

    # an AdaptivePitchGrid becomes this solve's grid here, where the plasma it
    # clusters for is known (pitch_grids.py)
    pitchgrid = resolve_pitchgrid(pitchgrid, field, species, Erho)
    sol, info = solve_dke(
        field,
        pitchgrid,
        speedgrid,
        species,
        Erho=Erho,
        # m=50,
        rtol=rtol,
        throw=False,
        verbose=0,
        multigrid_options={"smooth_solver": "dense", "max_grids": max_grids},
        f1=f1,
    )
    if warn:
        ions, *others = species
        _warn_unconverged(
            "drift-kinetic",
            field,
            ions,
            _nustar(ions, field, 1.0, *others),
            info["res"],
            info["success"],
        )
    moments = (
        sol.get("<particle_flux>"),
        sol.get("<heat_flux>"),
        sol.get("J_rho"),
        sol.get("<J||B>"),
    )
    if f1 is None:
        return moments
    # the solve does not depend on where it started, to first order, so no
    # derivative flows back through the guess
    return moments + (jax.lax.stop_gradient(sol.f1),)


def _solve_mdke_radial(
    field, pitchgrid, erhohat, nuhat, rtol, x0=None, coarse_N=4000
):
    """(D11, solution, (relative residual, converged)) of yancc's monoenergetic
    equation for the radial drive.

    yancc.solve_mdke less its second solve, for the parallel drive: only D11 is
    wanted here, and the two cost about the same. Built from the parts
    solve_mdke is built from, which are private to yancc -- so imported here,
    where a yancc that moved them breaks useMDKE and nothing else.
    """
    from yancc.solve import _freeze_preconditioner, _preconditioner_is_linear
    from yancc._finite_diff import DEFAULT_P1A, DEFAULT_P2A
    from yancc._krylov import gcrotmk
    from yancc._misc import mdke_rhs
    from yancc._preconditioner import MDKEPreconditioner
    from yancc._trajectories import MDKE

    M = MDKEPreconditioner(
        field=field,
        pitchgrid=pitchgrid,
        nuhat=nuhat,
        erhohat=erhohat,
        smooth_solver="dense",
        max_grids=3,
        # yancc factorises the coarsest grid densely, 8000 unknowns by
        # default, and mdke_moments has one such matrix per speed: 3.6 GB a
        # surface, 0.9 GB at 4000. On CPU 1000 is faster still, for some 20%
        # more iterations; 4000 is for a GPU, where the dense solve is cheap.
        coarse_N=coarse_N,
    )
    A = MDKE(
        field, pitchgrid, erhohat, nuhat, p1=DEFAULT_P1A, p2=DEFAULT_P2A, gauge=True
    )
    rhs = mdke_rhs(field, pitchgrid)[:, 0]
    g, _, _, res, success, *_ = gcrotmk(
        A,
        rhs,
        x0=jnp.zeros_like(rhs) if x0 is None else x0,
        MR=_freeze_preconditioner(M),
        m=150,
        k=10,
        rtol=jnp.asarray(rtol),
        maxiter=jnp.asarray(10),
        flexible=not _preconditioner_is_linear(M),
    )
    shape = (pitchgrid.nalpha, field.ntheta, field.nzeta)
    g = g.reshape(shape)
    D11 = jnp.sum(
        field.flux_surface_average(rhs.reshape(shape) * g) * pitchgrid.wxi, axis=-1
    )
    return D11, g, (res / jnp.linalg.norm(rhs), success)


def mdke_moments(
    species,
    Erho,
    field,
    pitchgrid,
    speedgrid,
    evolveDensity,
    f1=None,
    coarse_N=4000,
    warn=False,
):
    """`yancc_moments` from the monoenergetic equation instead of the full one.

    With only pitch-angle scattering in the collision operator the speeds
    decouple, and at each the distribution is

        f1 = (m v / q) F_M (A1 + x^2 A2) g,   x = v / v_th,

    g the solution of yancc's MDKE for the radial drive at nuhat = nu_D(v) / v
    and Erho / v. The fluxes are then speed integrals of D11 = <int s1 g dxi>,
    one MDKE solve per node of the speed grid. Left out against the full
    equation: energy scattering and the field-particle terms, so momentum is
    not conserved. nu_D is the full operator's own pitch-angle frequency, over
    the same species (ions on ions), so the difference is those terms alone.

    Same units and returns as `yancc_moments`, except that the bootstrap
    current is None: without momentum conservation it would be wrong, and the
    constant-density case this is for does not carry one. `f1` warm-starts the
    solves in the same shape, (1, nx, nalpha, ntheta, nzeta), but holds g
    rather than the distribution. `coarse_N` is `_solve_mdke_radial`'s. `warn`
    prints a line if any of the solves does not converge (`_warn_unconverged`).
    """
    if evolveDensity:
        raise ValueError("the monoenergetic model is for evolveDensity = False only")
    from yancc.species import _collisionality

    (ions,) = species
    m, q = ions.species.mass, ions.species.charge
    # yancc's temperatures are in eV and Erho in V, so q Erho / T is Z Erho / T
    Erho = jnp.reshape(jnp.asarray(Erho, dtype=float), ())
    A2 = ions.dTdrho / ions.temperature
    A1 = (
        ions.dndrho / ions.density
        - q / _JOULE_PER_EV * Erho / ions.temperature
        - 1.5 * A2
    )

    def solve(v, g0):
        nuhat, erhohat = _collisionality(ions, v) / v, Erho / v
        grid = resolve_mdke_pitchgrid(pitchgrid, field, nuhat, erhohat)
        D11, g, status = _solve_mdke_radial(
            field,
            grid,
            erhohat,
            nuhat,
            1e-5,
            None if g0 is None else g0.ravel(),
            coarse_N,
        )
        return D11, jax.lax.stop_gradient(g), (nuhat, *status)

    x = speedgrid.x
    v = x * ions.v_thermal
    D11, g, (nuhat, residual, converged) = jax.vmap(
        solve, in_axes=(0, None if f1 is None else 0)
    )(v, None if f1 is None else f1[0])
    if warn:
        nustar = field.R_major * nuhat / jnp.abs(field.iota)
        _warn_unconverged(
            "monoenergetic", field, ions, nustar, residual, converged
        )

    # v_d . grad(rho) = -(m v^2 / q) s1, and d^3v = 2 pi v_th^3 x^2 dx dxi
    d3v = 2 * jnp.pi * ions.v_thermal**3 * x**2 * speedgrid.wx
    dgamma = -d3v * (m * v**2 / q) * (m * v / q) * ions(v) * (A1 + x**2 * A2) * D11
    particle = jnp.sum(dgamma)[None]
    heat = jnp.sum(0.5 * m * v**2 * dgamma)[None]
    moments = (particle, heat, q * particle[0], None)
    return moments if f1 is None else moments + (g[None],)


def _normalized_fluxes(
    moments,
    _state,
    x,
    t,
    field,
    vp,
    vpp,
    pitchgrid,
    speedgrid,
    params: StellaratorParams,
    evolveDensity,
    f1=None,
):
    """Everything between the state MaNTA holds and the fluxes it wants back,
    around a `moments` function that works in SI units.

    With `f1`, `moments` is handed it as a starting guess and returns its new
    solution last; this returns `(fluxes, aux, f1_new)` instead of
    `(fluxes, aux)`.

    The physics in `moments` sees only physical quantities and returns only
    physical ones, so this function is the whole of the normalisation of the
    fluxes -- which is what lets a mock in SI units (`physical_test_flux`) test
    that the normalisation drops out.
    """
    state = StellaratorState.from_state(_state, x, vp, vpp, params)
    c = params.constants
    species = _species(state, params, evolveDensity)

    warm = () if f1 is None else (f1,)

    if not evolveDensity:
        _, heat_flux, _, _, *f1_new = moments(
            species, jnp.array(0.0), field, pitchgrid, speedgrid, evolveDensity, *warm
        )
        flux = -heat_flux[0] * vp / c.HeatEquationNormalization()
        return ([flux], [], *f1_new)

    particle, heat_flux, current, bootstrap, *f1_new = moments(
        species, state.Er * c.T0eV, field, pitchgrid, speedgrid, evolveDensity, *warm
    )

    # add a little extra diffusion to the density
    x0 = 0.9
    extra_diffusion = params.config.ADCoefficient * jax.lax.cond(
        jax.lax.ge(x, x0),
        lambda s: vp * (x - x0) / (1 - x0) * s.dndrho,
        lambda s: s.dndrho * 0.0,
        state,
    )

    # in theory the ion and electron particle flux should be equal, but try an average
    particle_flux = (
        -particle[1] * vp / c.DensityEquationNormalization()
    ) + extra_diffusion

    heat_flux = -heat_flux * vp / c.HeatEquationNormalization()

    # when the electric field diffusion equation is used, this becomes a source
    aux_g_out = vp * current / c.CurrentNormalization()

    # the bootstrap current is carried, not solved for: its row only sets the
    # aux to what the solve gives, so it feeds nothing back
    bootstrap_g_out = (
        StellaratorState.bootstrap_of(_state, params)
        - bootstrap / c.BootstrapCurrentNormalization()
    )

    return (
        [particle_flux, heat_flux[0], heat_flux[1]],
        [aux_g_out, bootstrap_g_out],
        *f1_new,
    )


# we keep this function pure and not dependent on class data so jax can save it in persistent cache
def compute_dke_sol(
    _state,
    x,
    t,
    field,
    vp,
    vpp,
    pitchgrid: UniformPitchAngleGrid,
    speedgrid: MaxwellSpeedGrid,
    params: StellaratorParams,
    evolveDensity=False,
    f1=None,
):
    """
    Computes neoclassical information for stellarator model

    Parameters
    ----------

    state : eqx.Module
        Object containing state information
    x : float
        Spatial location
    t : float
        Time
    field: yancc.Field
        Magnetic field object
    vp: float
        V'
    vpp: float
        V''
    params : NamedTuple
        Transport system parameters, passed for JAX PyTree compatibility
    pitchgrid: yancc.UniformPitchAngleGrid
    speedgrid: yancc.MaxwellSpeedGrid
    evolveDensity: bool
        whether to compute multichannel fluxes; without it, params.config.useMDKE
        takes the monoenergetic equation (mdke_moments) for the full one
    f1: jax.Array, optional
        a previous drift-kinetic solution here, to start the solve from
    Returns
    -------
    float
        Computed flux and aux terms (normalized), and with `f1` the new
        solution after them
    """
    # static fields, so this is settled when the call is traced
    if params.config.useMDKE:
        moments = partial(mdke_moments, coarse_N=params.config.MDKECoarseN)
    else:
        moments = yancc_moments
    if params.config.warnUnconverged:
        moments = partial(moments, warn=True)
    return _normalized_fluxes(
        moments,
        _state,
        x,
        t,
        field,
        vp,
        vpp,
        pitchgrid,
        speedgrid,
        params,
        evolveDensity,
        f1,
    )


class WarmFlux(eqx.Module):
    """A flux with `compute_dke_sol`'s signature, warm-started.

    Takes the previous drift-kinetic solution at the point as one more
    argument, last, and returns `((fluxes, aux), f1_new)`: the value the plain
    flux returns, and the carry `vmap_batched(..., has_carry=True)` keeps.
    """

    flux: Callable

    def __call__(self, *args):
        *args, f1 = args
        fluxes, aux, f1_new = self.flux(*args, f1=f1)
        return (fluxes, aux), f1_new


class WarmJac(eqx.Module):
    """`filter_jacrev(flux)` over the state, warm-started like `WarmFlux`.

    The new solution comes out as jacrev's aux, so it is not differentiated --
    the forward solve inside the jacrev is the one it keeps.
    """

    flux: Callable

    def __call__(self, state, *args):
        *args, f1 = args

        def value(s):
            fluxes, aux, f1_new = self.flux(s, *args, f1=f1)
            return (fluxes, aux), f1_new

        return eqx.filter_jacrev(value, has_aux=True)(state)


def dke_field_jac(
    states,
    positions,
    t,
    field,
    vp,
    vpp,
    pitchgrid,
    speedgrid,
    params,
    evolveDensity=False,
):
    def _dke_sol(tree_in):
        _field, _vp, _vpp = tree_in
        return compute_dke_sol(
            states,
            positions,
            t,
            _field,
            _vp,
            _vpp,
            pitchgrid,
            speedgrid,
            params,
            evolveDensity,
        )

    return eqx.filter_jacrev(_dke_sol)((field, vp, vpp))


"""
Linear diffusion with the same signature as above for testing purposes
"""

# STELLARATOR_TEST_D overrides it: base_config sets it from a run's
# test_flux_D
_TEST_D = float(os.environ.get("STELLARATOR_TEST_D", "0.25"))


def test_flux(
    _state,
    x,
    t,
    field,
    vp,
    vpp,
    pitchgrid: UniformPitchAngleGrid,
    speedgrid: MaxwellSpeedGrid,
    params: StellaratorParams,
    evolveDensity=False,
    f1=None,
):
    # f1 is handed back unchanged, so reuseF1's plumbing runs under
    # TEST_STELLARATOR too
    warm = () if f1 is None else (f1,)
    state = StellaratorState.from_state(_state, x, vp, vpp, params)

    def ambipolar(state, x, t, field, vp, vpp, *args):

        particle_flux = vp * _TEST_D * state.dndrho
        ion_heat_flux = vp * _TEST_D * state.dTidrho

        electron_heat_flux = vp * _TEST_D * state.dTedrho

        aux_g_out = 0.0 * vp
        # no bootstrap current: the row holds the aux at zero
        bootstrap_g_out = StellaratorState.bootstrap_of(_state, params) + 0.0 * vp

        return [particle_flux, ion_heat_flux, electron_heat_flux], [
            aux_g_out,
            bootstrap_g_out,
        ]

    def constant_density(state, x, t, field, vp, vpp, *args):
        return [vp * _TEST_D * state.dTidrho], []

    if evolveDensity:
        out = ambipolar(state, x, t, field, vp, vpp, pitchgrid, speedgrid, params)
    else:
        out = constant_density(
            state, x, t, field, vp, vpp, pitchgrid, speedgrid, params
        )
    return (*out, *warm)


def test_flux_field_jac(
    states,
    positions,
    t,
    field,
    vp,
    vpp,
    pitchgrid,
    speedgrid,
    params,
    evolveDensity=False,
):
    def _dke_sol(tree_in):
        _field, _vp, _vpp = tree_in
        return test_flux(
            states,
            positions,
            t,
            _field,
            _vp,
            _vpp,
            pitchgrid,
            speedgrid,
            params,
            evolveDensity,
        )

    return eqx.filter_jacrev(_dke_sol)((field, vp, vpp))


"""
A mock drift-kinetic solve in SI units, for checking the normalisation.

`test_flux` is written in normalised units, so its diffusivity *is* a
normalised number and changing the normalisation changes the physics it
describes. This one stands in for `yancc_moments` instead: physical species in,
physical fluxes out, through the same `_normalized_fluxes` as the real solve.
A result that moves with the normalisation under it is therefore a leak in the
normalisation, not in the mock.

Diffusive in each species, D ~ T^(7/2) / (n B^2) -- the 1/nu scaling, and so
the stiff case -- with B the flux-surface average of |B| from the field, and
with the neoclassical form of the particle
flux,

    Gamma = -D n (n'/n - Z Er/T + (D2/D1 - 3/2) T'/T),

so the Er drive gives the ambipolarity row a root that depends on the state,
and T' drives particles (thermodiffusion). D2/D1 = 7/2 is the 1/nu value. The
reference values are fixed physical constants, deliberately not
`params.constants`.
"""

_MOCK_D_ION = 0.003  # [1/s], at the temperature, density and field below
_MOCK_D_ELECTRON = 0.0015
_MOCK_T_REF = 1000.0  # [eV]
_MOCK_N_REF = 1e20  # [m^-3]
_MOCK_B_REF = 5.0  # [T]
_MOCK_T_EXPONENT = 1.5
_MOCK_N_EXPONENT = -1.0
_MOCK_D2_OVER_D1 = 3.5
# <J||B> = -C sum_s p_s' / a, the shape of a bootstrap current driven by the
# pressure gradient, with C a trapped fraction's order of magnitude
_MOCK_BOOTSTRAP = 0.5
_ELEMENTARY_CHARGE = 1.60217663e-19


def physical_test_moments(
    species, Erho, field, pitchgrid, speedgrid, evolveDensity, f1=None
):
    # state.Er is the one-entry aux vector; yancc reduces it to a scalar itself
    Erho = jnp.reshape(Erho, ())
    B = field.Bmag_fsa
    particle, heat = [], []
    for s, D_ref in zip(species, (_MOCK_D_ION, _MOCK_D_ELECTRON)):
        n, T = s.density, s.temperature
        Z = s.species.charge / _ELEMENTARY_CHARGE
        D = (
            D_ref
            * (T / _MOCK_T_REF) ** _MOCK_T_EXPONENT
            * (n / _MOCK_N_REF) ** _MOCK_N_EXPONENT
            * (_MOCK_B_REF / B) ** 2
        )
        gamma = -D * (
            s.dndrho - Z * n * Erho / T + (_MOCK_D2_OVER_D1 - 1.5) * n * s.dTdrho / T
        )
        q = 2.5 * T * _ELEMENTARY_CHARGE * gamma - D * n * _ELEMENTARY_CHARGE * s.dTdrho
        particle.append(gamma)
        heat.append(q)
    particle, heat = jnp.stack(particle), jnp.stack(heat)
    charges = jnp.stack([s.species.charge for s in species])
    # Pa per unit rho over a metre is A T m^-2
    dpdrho = sum(
        _ELEMENTARY_CHARGE * (s.temperature * s.dndrho + s.density * s.dTdrho)
        for s in species
    )
    bootstrap = -_MOCK_BOOTSTRAP * dpdrho / field.a_minor
    out = (particle, heat, jnp.sum(charges * particle), bootstrap)
    return out if f1 is None else out + (f1,)


def physical_test_flux(
    _state,
    x,
    t,
    field,
    vp,
    vpp,
    pitchgrid: UniformPitchAngleGrid,
    speedgrid: MaxwellSpeedGrid,
    params: StellaratorParams,
    evolveDensity=False,
    f1=None,
):
    return _normalized_fluxes(
        physical_test_moments,
        _state,
        x,
        t,
        field,
        vp,
        vpp,
        pitchgrid,
        speedgrid,
        params,
        evolveDensity,
        f1,
    )


def physical_test_flux_field_jac(
    states,
    positions,
    t,
    field,
    vp,
    vpp,
    pitchgrid,
    speedgrid,
    params,
    evolveDensity=False,
):
    def _dke_sol(tree_in):
        _field, _vp, _vpp = tree_in
        return physical_test_flux(
            states,
            positions,
            t,
            _field,
            _vp,
            _vpp,
            pitchgrid,
            speedgrid,
            params,
            evolveDensity,
        )

    return eqx.filter_jacrev(_dke_sol)((field, vp, vpp))
