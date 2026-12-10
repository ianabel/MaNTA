import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import pytest
import matplotlib.pyplot as plt

from mirror_plasma.constants import PlasmaConstants
from mirror_plasma.magnetic_field import StraightMagneticField
from mirror_plasma.ion_species import Hydrogen
from mirror_plasma.mirror_plasma import MirrorPlasma
from mirror_plasma.plasma_state import (
    MirrorPlasmaConfig,
    MirrorPlasmaState,
    MirrorPlasmaParams,
    Channel,
    Scalar,
)
from mirror_plasma.parallel_physics import CentrifugalPotential, InitialPhiValue
from mirror_plasma.parallel_physics import (
    ParallelCurrent,
    IonPastukhovLossRate,
    ElectronPastukhovLossRate,
    Xi_i,
)
from mirror_plasma.sources import ViscousHeating
from desc.backend import tree_unstack
from scipy.special import gammaincc

from manta.jax import State
import manta as MaNTA

# # B = StraightMagneticField(_m=0.5, _Rmin=0.01, _Rmax=0.2)
H = Hydrogen()


@pytest.fixture
def solver_config():
    k = 4
    n = 21
    return {
        "OutputFilename": "mirror",
        "PolynomialDegree": k,
        "GridSize": n,
        "tau": 0.1,
        "LowerBoundary": 0.0,
        "UpperBoundary": 1.0,
        "RelativeTolerance": 1e-3,
        "MinStepSize": 1e-10,
        "delta_t": 0.1,
    }


@pytest.fixture
def atol():
    return 1e-6


CONFIG_ARGS = {
    "Rmin": 0.1,
    "Rmax": 0.4,
    "MagneticFieldStrength": 0.34,
    # No artificial diffusion: the closed-form fluxes below have none. Both
    # parts must be zero -- ADFinalCoeffs is the floor the decaying
    # ADCoefficient term relaxes to, and defaults to 1e-2 in every channel.
    "ADCoefficient": 0.0,
    "ADFinalCoeffs": jnp.zeros((4,)),
}


@pytest.fixture
def config():
    return MirrorPlasmaConfig(**CONFIG_ARGS)


@pytest.fixture
def params(config):
    params = MirrorPlasmaParams.make(config)
    return params


@pytest.fixture
def B(params):
    return params.MagneticField


@pytest.fixture
def C(params):
    return params.Constants


@pytest.fixture
def psi(B, config):
    Rmin = config.Rmin
    Rmax = config.Rmax

    psi_min = 0.5 * Rmin**2 * B.B_z
    psi_max = 0.5 * Rmax**2 * B.B_z
    psi_grid = jnp.linspace(psi_min, psi_max)
    return psi_grid


@pytest.fixture
def VPrime(B):
    return 2 * jnp.pi * B.L_z / B.B_z


def make_x(psi, B):
    return (2 * jnp.pi * B.L_z * psi / B.B_z - B.Vmin) / (B.dV)


@pytest.fixture
def x(psi, B):
    return make_x(psi, B)


@pytest.fixture
def MP(config, solver_config):

    return MirrorPlasma(config=config, solver_config=solver_config)


@pytest.fixture
def MP_unnorm(solver_config):
    # A second config rather than eqx.tree_at on the first: NormalizeToR is an
    # eqx.field(static=True), so it is not a leaf of the pytree and tree_at
    # raises "Operation undefined, True is not a leaf of the pytree".
    config_unnorm = MirrorPlasmaConfig(**CONFIG_ARGS, NormalizeToR=False)
    return MirrorPlasma(config=config_unnorm, solver_config=solver_config)


def make_state(x, MP):
    n0 = MP.InitialValue(0, x)
    L0 = MP.InitialValue(1, x)
    ui0 = MP.InitialValue(2, x)
    ue0 = MP.InitialValue(3, x)

    dn0 = MP.InitialDerivative(0, x)
    dL0 = MP.InitialDerivative(1, x)
    dui0 = MP.InitialDerivative(2, x)
    due0 = MP.InitialDerivative(3, x)
    s0 = State(
        jnp.stack([n0, L0, ui0, ue0]).transpose(),
        jnp.stack([dn0, dL0, dui0, due0]).transpose(),
        Flux_=jnp.zeros((4,)),
        Aux_=jnp.zeros((1,)),
        Scalars_=jnp.zeros((3,)),
    )

    gamma0 = MP.sigma(0, s0, x, 0.0, MP.params)
    Pi0 = MP.sigma(1, s0, x, 0.0, MP.params)
    qi0 = MP.sigma(2, s0, x, 0.0, MP.params)
    qe0 = MP.sigma(3, s0, x, 0.0, MP.params)

    return eqx.tree_at(
        lambda s: s.Flux, s0, jnp.stack([gamma0, Pi0, qi0, qe0]).transpose()
    )


@pytest.fixture
def state(x, MP):
    return jax.vmap(make_state, in_axes=(0, None))(x, MP)


def make_mirror_state(x, MP):
    if jnp.isscalar(x):
        return MirrorPlasmaState.from_state(make_state(x, MP), x, MP.params)
    else:
        return jax.vmap(
            lambda x, MP: MirrorPlasmaState.from_state(make_state(x, MP), x, MP.params),
            in_axes=(0, None),
        )(x, MP)


def profiles(psi, MP):
    s = make_mirror_state(make_x(psi, MP.params.MagneticField), MP)
    return s.n, s.omega / MP.params.Constants.a, s.Ti, s.Te


def gradients(psi, MP):

    s = make_mirror_state(make_x(psi, MP.params.MagneticField), MP)
    return (
        s.dndpsi,
        s.domegadpsi / MP.params.Constants.a,
        s.dTidpsi,
        s.dTedpsi,
    )


def test_norm(C):
    B = StraightMagneticField()
    H = Hydrogen()
    ElectronMass = 9.1094e-31
    ProtonMass = 1.6726e-27
    ElementaryCharge = 1.60217663e-19
    VacuumPermittivity = 8.8541878128e-12

    T0 = C.T0eV * ElementaryCharge
    n0 = C.n0

    def make_norm(a, B0):
        rho_star = jnp.sqrt(T0 * ProtonMass) / (ElementaryCharge * a * B0)
        C = PlasmaConstants(H, B, _a=a, _B0=B0)
        tau = C.ReferenceIonCollisionTime() / rho_star**2
        omega0 = 1 / a * jnp.sqrt(T0 / ProtonMass)

        DENSITY_EQ_NORM = n0 / tau
        MOMENTUM_EQ_NORM = ProtonMass * n0 * a**2 * omega0 / tau
        HEAT_EQ_NORM = n0 * T0 / tau
        return DENSITY_EQ_NORM, MOMENTUM_EQ_NORM, HEAT_EQ_NORM, C

    t1 = (1.0, 1.0)
    t2 = (0.2, 1.0)
    t3 = (1.0, 0.2)
    ts = (t1, t2, t3)

    for t in ts:
        (dndt0, dLdt0, dudt0, C) = make_norm(*t)


def test_bfield(config):
    Rmax = config.Rmax
    Rmin = config.Rmin

    B = StraightMagneticField(_Rmin=Rmin, _Rmax=Rmax)
    psi_min = 0.5 * Rmin**2 * B.B_z
    psi_max = 0.5 * Rmax**2 * B.B_z
    psi_grid = jnp.linspace(psi_min, psi_max)

    x = (2 * jnp.pi * B.L_z * psi_grid / B.B_z - B.Vmin) / (B.dV)
    Vp = jax.vmap(B.VPrime)(x)
    Vp_test = 2 * jnp.pi * B.L_z / (B.B_z * B.dV)

    div = jax.vmap(jax.grad(lambda x: B.VPrime(x) * (B.B_z * B.R_x(x)) ** 2))(x)

    div_test = B.B_z**2 * (2 / B.B_z)

    assert jnp.sum((div_test - div) ** 2) == pytest.approx(0.0)


def test_neutrals(atol):

    H = Hydrogen()
    B = StraightMagneticField()
    v = 5.0
    n = 1.0
    pi = 1.0
    C = PlasmaConstants(H, B, _nIntPoints=200)
    T = pi / n

    vth2 = 2 * T * C.T0 / H.IonMass
    v *= C.cs0

    def XS(Energy):
        return 1e4

    def Ian(v):
        spi = np.sqrt(np.pi)
        v2 = v**2
        a1 = v2 * (2 * gammaincc(0.5, v2) - 2 * spi)
        a2 = 4 * gammaincc(1, v2) * v
        a3 = 2 * gammaincc(3.0 / 2.0, v2)

        return -0.25 * (a1 - a2 + a3 - spi)

    Rtest = (
        Ian(v / jnp.sqrt(vth2))
        * 2.0
        * jnp.sqrt(vth2)
        / jnp.sqrt(jnp.pi)
        / (v / jnp.sqrt(vth2))
    )
    R = C.NeutralProcess(XS, v, T, H.IonMass, 0.0)

    assert jnp.abs((R - Rtest) / Rtest) == pytest.approx(0.0, abs=atol)


def test_current(state, x, MP):

    mirror_state = make_mirror_state(x, MP)
    s1_unstack = tree_unstack(mirror_state)

    aux = np.zeros(x.shape)
    for i in range(0, len(x)):
        aux[i] = InitialPhiValue(s1_unstack[i], x[i], 0.0, MP.params)
    # plt.plot(x, s1.dndx)
    state = eqx.tree_at(lambda s: s.Aux, state, jnp.atleast_2d(aux).transpose())

    s2 = jax.vmap(MirrorPlasmaState.from_state, in_axes=(0, 0, None))(
        state, x, MP.params
    )

    dnidt = (
        IonPastukhovLossRate(s2, x, 0.0, MP.params)
        / MP.params.Constants.DensityEquationNormalization()
    )

    dnedt = (
        ElectronPastukhovLossRate(s2, x, 0.0, MP.params)
        / MP.params.Constants.DensityEquationNormalization()
    )

    assert (jnp.sum((dnidt - dnedt) ** 2 / dnidt)) == pytest.approx(0.0)


def gamma(psi, B, C, MP):
    R = jnp.sqrt(2 * psi / B.B_z)
    VPrime = 2 * jnp.pi * B.L_z / B.B_z
    (n, omega, Ti, Te) = profiles(psi, MP)
    (dn, domega, dTi, dTe) = gradients(psi, MP)

    pi = n * Ti
    pe = n * Te
    dpi = n * dTi + Ti * dn
    dpe = n * dTe + Te * dn

    Zi = C.IonSpecies.Charge
    Uei = dpe / pe + (Ti / (Zi * Te)) * dpi / pi + omega * R * R / (Zi * Te) * domega
    # Uei = 1.0

    gamma0 = (
        C.B0**2
        * C.n0
        * C.T0
        / (
            C.ElectronMass
            * C.ReferenceElectronGyrofrequency() ** 2
            * C.ReferenceElectronCollisionTime()
        )
    )

    D = gamma0 * VPrime * R**2 * pe / (C.ElectronCollisionTime(n, Te))

    return D * (Uei - 3.0 / 2.0 * dTe / Te)


def Pi(psi, B, C, MP):
    R = jnp.sqrt(2 * psi / B.B_z)
    VPrime = 2 * jnp.pi * B.L_z / B.B_z
    (n, omega, Ti, Te) = profiles(psi, MP)
    (dn, domega, dTi, dTe) = gradients(psi, MP)

    pi = n * Ti
    pe = n * Te
    dpi = n * dTi + Ti * dn
    dpe = n * dTe + Te * dn

    Pi0 = (C.B0**2 * C.n0 * C.T0 * C.omega0 * C.a) / (
        C.ReferenceIonGyrofrequency() ** 2 * C.ReferenceIonCollisionTime()
    )

    D = VPrime * 3.0 / 10.0 * Pi0 * R**4 * pi / C.IonCollisionTime(n, Ti)

    return D * domega + C.IonSpecies.IonMass * omega * C.omega0 * C.a * R**2 * gamma(
        psi, B, C, MP
    )


def qi(psi, B, C, MP):
    R = jnp.sqrt(2 * psi / B.B_z)
    VPrime = 2 * jnp.pi * B.L_z / B.B_z
    (n, omega, Ti, Te) = profiles(psi, MP)
    (dn, domega, dTi, dTe) = gradients(psi, MP)

    pi = n * Ti
    pe = n * Te
    dpi = n * dTi + Ti * dn
    dpe = n * dTe + Te * dn

    qi0 = (C.B0**2 * C.n0 * C.T0**2) / (
        C.IonSpecies.IonMass
        * C.ReferenceIonGyrofrequency() ** 2
        * C.ReferenceIonCollisionTime()
    )

    D = VPrime * 2 * qi0 * R**2 * pi * Ti / C.IonCollisionTime(n, Ti)

    return D * dTi / Ti - 0.5 * C.IonSpecies.IonMass * (
        R * omega * C.omega0 * C.a
    ) ** 2 * gamma(psi, B, C, MP)


def qe(psi, B, C, MP):
    R = jnp.sqrt(2 * psi / B.B_z)
    VPrime = 2 * jnp.pi * B.L_z / B.B_z
    (n, omega, Ti, Te) = profiles(psi, MP)
    (dn, domega, dTi, dTe) = gradients(psi, MP)

    pi = n * Ti
    pe = n * Te
    dpi = n * dTi + Ti * dn
    dpe = n * dTe + Te * dn

    Zi = C.IonSpecies.Charge
    Uei = dpe / pe + (Ti / (Zi * Te)) * dpi / pi + omega * R * R / (Zi * Te) * domega

    qe0 = (C.B0**2 * C.n0 * C.T0**2) / (
        C.ElectronMass
        * C.ReferenceElectronGyrofrequency() ** 2
        * C.ReferenceElectronCollisionTime()
    )

    D = VPrime * R**2 * qe0 * pe * Te / C.ElectronCollisionTime(n, Te)

    return D * (4.66 * dTe / Te - 3.0 / 2.0 * Uei)


def test_fluxes(psi, x, B, C, MP, VPrime, atol, subtests):
    """
    Compute test values
    """

    div_gamma_test = (
        1
        / VPrime
        * jax.vmap(jax.grad(gamma), in_axes=(0, None, None, None))(psi, B, C, MP)
    )
    div_pi_test = (
        1
        / VPrime
        * jax.vmap(jax.grad(Pi), in_axes=(0, None, None, None))(psi, B, C, MP)
    )
    div_qi_test = (
        1
        / VPrime
        * jax.vmap(jax.grad(qi), in_axes=(0, None, None, None))(psi, B, C, MP)
    )
    div_qe_test = (
        1
        / VPrime
        * jax.vmap(jax.grad(qe), in_axes=(0, None, None, None))(psi, B, C, MP)
    )
    """
    Compute values from MirrorPlasma
    """

    def flux(x, index):
        s0 = make_state(x, MP)
        return MP.sigma(index, s0, x, 0.0, MP.params)

    @jax.jit
    def div_flux(x, index):
        return jax.vmap(jax.grad(flux), in_axes=(0, None))(x, index)

    x = (2 * jnp.pi * B.L_z * psi / B.B_z - B.Vmin) / (B.dV)

    div_gamma = div_flux(x, 0) * MP.params.Constants.DensityEquationNormalization()
    div_pi = div_flux(x, 1) * MP.params.Constants.MomentumEquationNormalization()
    div_qi = div_flux(x, 2) * MP.params.Constants.HeatEquationNormalization()
    div_qe = div_flux(x, 3) * MP.params.Constants.HeatEquationNormalization()

    with subtests.test():
        assert jnp.sum((div_gamma_test - div_gamma) ** 2) / jnp.mean(
            div_gamma_test
        ) == pytest.approx(0.0, abs=atol)
    with subtests.test():
        assert jnp.sum((div_pi_test - div_pi) ** 2) / jnp.mean(
            div_pi_test
        ) == pytest.approx(0.0, abs=atol)
    with subtests.test():
        assert jnp.sum((div_qi_test - div_qi) ** 2) / jnp.mean(
            div_qi_test
        ) == pytest.approx(0.0, abs=atol)
    with subtests.test():
        assert jnp.sum((div_qe_test - div_qe) ** 2) / jnp.mean(
            div_qe_test
        ) == pytest.approx(0.0, abs=atol)


# end-to-end test that changing the length normalization just scales the fluxes and sources
def test_length_normalization(x, MP, MP_unnorm, atol, subtests):
    s1 = jax.vmap(make_state, in_axes=(0, None))(x, MP)
    s2 = jax.vmap(make_state, in_axes=(0, None))(x, MP_unnorm)
    s1 = s1.to_manta()
    s2 = s2.to_manta()

    p1 = MP.ComputePhysics(s1, x, 0.0)
    p2 = MP_unnorm.ComputePhysics(s2, x, 0.0)

    a = MP.params.Constants.a

    flux1 = p1[0]
    flux2 = p2[0]

    source1 = p1[1]
    source2 = p2[1]

    C1 = MP.params.Constants
    C2 = MP_unnorm.params.Constants

    with subtests.test():
        assert jnp.sum(
            (flux1[Channel.Density] - a**2 * flux2[Channel.Density]) ** 2
        ) == pytest.approx(0.0, abs=atol)

    with subtests.test():
        assert jnp.sum(
            (flux1[Channel.AngularMomentum] - a * flux2[Channel.AngularMomentum]) ** 2
        ) == pytest.approx(0.0, abs=atol)

    with subtests.test():
        assert jnp.sum(
            (flux1[Channel.IonEnergy] - a**2 * flux2[Channel.IonEnergy]) ** 2
        ) == pytest.approx(0.0, abs=atol)

    with subtests.test():
        assert jnp.sum(
            (flux1[Channel.ElectronEnergy] - a**2 * flux2[Channel.ElectronEnergy]) ** 2
        ) == pytest.approx(0.0, abs=atol)

    with subtests.test():
        assert jnp.sum(
            (source1[Channel.Density] - a**2 * source2[Channel.Density]) ** 2
        ) == pytest.approx(0.0, abs=atol)

    with subtests.test():
        assert jnp.sum(
            (source1[Channel.AngularMomentum] - a * source2[Channel.AngularMomentum])
            ** 2
        ) == pytest.approx(0.0, abs=atol)

    with subtests.test():
        assert jnp.sum(
            (source1[Channel.IonEnergy] - a**2 * source2[Channel.IonEnergy]) ** 2
        ) == pytest.approx(0.0, abs=atol)

    with subtests.test():
        assert jnp.sum(
            (source1[Channel.ElectronEnergy] - a**2 * source2[Channel.ElectronEnergy])
            ** 2
        ) == pytest.approx(0.0, abs=atol)


def scalar_hook_arguments(MP):
    """The six arguments the solver hands ScalarG and ScalarGPrime.

    The weights and phiBoundary are synthetic rather than the basis's own --
    there is no binding that exposes those to Python, and the structural
    question these tests ask (which terms exist in the constraint) does not
    depend on their values, only on their shapes.
    """
    pts = jnp.asarray(MP.points)
    nPoints = len(pts)

    # Both hooks are pointwise -- InitialDerivative is a jax.grad of a
    # scalar-output function -- so they are mapped over the nodes, not handed
    # the whole array.
    val = jax.vmap(MP.InitialValue, in_axes=(None, 0))
    der = jax.vmap(MP.InitialDerivative, in_axes=(None, 0))
    u = jnp.stack([val(i, pts) for i in range(MP.nVars)]).transpose()
    q = jnp.stack([der(i, pts) for i in range(MP.nVars)]).transpose()
    y = {
        "Variable": np.asarray(u),
        "Derivative": np.asarray(q),
        "Flux": np.zeros((nPoints, MP.nVars)),
        "Aux": np.zeros((nPoints, MP.nAux)),
        "Scalars": np.asarray(
            [float(MP.InitialScalarValue(s)) for s in range(MP.nScalars)]
        ),
    }
    ydot = {k: np.zeros_like(v) for k, v in y.items()}
    weights = np.full((nPoints,), 1.0 / nPoints)
    phib = np.ones((MP.k + 1, 2))
    return y, ydot, list(np.asarray(pts)), weights, phib, 0.0


def test_a_differential_scalars_constraint_reaches_a_calcic_unknown(MP):
    """A differential scalar's G must contain some time derivative.

    Solver.cpp calls IDACalcIC with IDA_YA_YDP_INIT, which solves for algebraic
    *values* and differential *derivatives* while holding differential values
    fixed. So if a scalar is declared differential and its constraint reaches
    no ydot at all, every quantity in that row is frozen: the residual is a
    constant, no Newton direction can reduce it, and IDACalcIC backtracks to
    IDA_LINESEARCH_FAIL (-13) before the first step is ever attempted.

    That is what useConstantVoltage did. G_Error is the algebraic relation
    E = V0/omega0 - Phi(u), with E and u both differential, so its residual --
    4.3e-6, the gap between InitialScalarValue integrating Phi by trapezoid and
    ScalarG integrating it with the solver's quadrature weights -- was
    irreducible. The C++ MirrorPlasma carried the same declaration and the same
    two quadratures, and nothing ever ran that mode.
    """
    if MP.nScalars == 0:
        pytest.skip("this config has no controller scalars")

    y, ydot, absc, weights, phib, t = scalar_hook_arguments(MP)
    _, dGdot = MP.ScalarGPrime(y, ydot, absc, weights, phib, t)

    for s, spec in enumerate(MP.spec.scalars):
        if not spec.differential:
            continue
        # empty entries (an absent VariableDot or Geometry) reach nothing
        reach = max(
            float(np.abs(a).max())
            for a in map(np.asarray, dGdot[s].values())
            if a.size > 0
        )
        assert reach > 0.0, (
            f"scalar {s} ({spec.name}) is declared differential, but its "
            f"constraint contains no time derivative -- IDACalcIC cannot "
            f"satisfy it. Either give it one or declare it algebraic."
        )


def test_the_controller_jacobian_is_the_derivative_of_its_residual(MP):
    """ScalarGPrime against central differences of ScalarG, entry by entry,
    in every argument the controller reads: the scalars, their time
    derivatives, the variables at sampled nodes and the angular-momentum flux
    at every node. The flux one is the boundary term of the current balance:
    ScalarG once took Pi at the first and last *nodes*, which are interior,
    while ScalarGPrime claimed the boundary values through phiBoundary, with
    the opposite sign -- a Jacobian that was not the residual's, and IDA's
    corrector failing at scattered parameter values. The flux, phiBoundary and
    t here are generic (nonzero, unequal, inside the current's ramp), so no
    term can agree by vanishing."""
    if MP.nScalars == 0:
        pytest.skip("this config has no controller scalars")
    y, ydot, absc, weights, phib, _ = scalar_hook_arguments(MP)
    rng = np.random.default_rng(0)
    y["Flux"] = rng.normal(size=y["Flux"].shape)
    ydot["Scalars"] = rng.normal(size=ydot["Scalars"].shape)
    phib = rng.normal(size=phib.shape)
    t = 0.5
    dG, dGdot = MP.ScalarGPrime(y, ydot, absc, weights, phib, t)

    def fd(s, which, key, idx):
        args = {"y": y, "ydot": ydot}
        target = args[which][key]
        h = 1e-6 * (abs(float(target[idx])) + 1.0)
        out = []
        for sign in (1.0, -1.0):
            moved = {k: v.copy() for k, v in args[which].items()}
            moved[key][idx] += sign * h
            a = {**args, which: moved}
            out.append(float(MP.ScalarG(s, a["y"], a["ydot"], absc, weights, phib, t)))
        return (out[0] - out[1]) / (2 * h)

    nodes = list(range(0, len(absc), max(1, len(absc) // 7))) + [len(absc) - 1]
    checks = [("y", "Scalars", (j,)) for j in range(MP.nScalars)]
    checks += [("ydot", "Scalars", (j,)) for j in range(MP.nScalars)]
    checks += [("y", "Flux", (j, Channel.AngularMomentum)) for j in range(len(absc))]
    checks += [("y", "Variable", (j, v)) for j in nodes for v in range(MP.nVars)]
    for s in range(MP.nScalars):
        scale = max(float(np.abs(np.asarray(a)).max()) for a in dG[s].values() if np.size(a) > 0) + 1.0
        for which, key, idx in checks:
            hook = float(np.asarray((dG if which == "y" else dGdot)[s][key])[idx])
            assert hook == pytest.approx(fd(s, which, key, idx), rel=1e-5, abs=1e-7 * scale), (s, which, key, idx)


def test_sources(psi, x, MP, B, C, VPrime, atol):

    mirror_state = make_mirror_state(x, MP)
    n, omega, Ti, Te = profiles(psi, MP)
    dn, domega, dTi, dTe = gradients(psi, MP)

    pi_test = jax.vmap(Pi, in_axes=(0, None, None, None))(psi, B, C, MP)
    viscous_heating_test = -domega * C.a * C.omega0 * pi_test / VPrime

    """
    Compute values from MirrorPlasma
    """
    viscous_heating = C.HeatEquationNormalization() * jax.vmap(
        ViscousHeating, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None)
    )(mirror_state, x, 0.0, MP.params)

    """

    """
    assert jnp.sum((viscous_heating_test - viscous_heating) ** 2) / jnp.mean(
        viscous_heating_test
    ) == pytest.approx(0.0, abs=atol)
    #
    # JxBtest = state.Current / VPrime
    #
    # JxB = MP.JxBForce(mirror_state[0], x[0], 0.0, MP.params)
    #
    # assert jnp.abs(JxB - JxBtest) == pytest.approx(0.0, abs=atol)


def test_the_ambipolar_potential_takes_limited_newton_steps(config):
    """Its constraint is nearly flat in it where both end losses are
    exponentially small, so an unlimited correction can carry it to where the
    physics' derivatives overflow (buildSpec)."""
    from mirror_plasma.mirror_plasma import AMBIPOLAR_PHI_MAX_STEP, buildSpec

    (phi,) = buildSpec(config).aux
    assert phi.name == "AmbipolarPhi"
    assert phi.max_newton_step == AMBIPOLAR_PHI_MAX_STEP
    assert all(v.max_newton_step is None for v in buildSpec(config).variables)


def test_the_time_derivative_hooks_agree_with_a_difference_in_t(solver_config):
    """dSigmaFn_dt, dSources_dt and dScalarG_dt against a central difference
    in t of the function each differentiates, at a t inside every ramp: the
    artificial diffusion's decay (switched on here -- the closed-form flux
    tests switch it off), the start-up sources' 0.01, and the controller's
    CurrentDecay. The solver checks the algebraic rows the same way at every
    start and warns where they disagree; this pins all three, sources too,
    which no row of that check reaches."""
    config = MirrorPlasmaConfig(
        **{**CONFIG_ARGS, "ADCoefficient": 0.1}
    )
    MP = MirrorPlasma(config=config, solver_config=solver_config)
    y, ydot, absc, weights, phib, _ = scalar_hook_arguments(MP)
    t, h = 2e-3, 1e-7

    def agrees(hook, value, scale):
        fd = (value(t + h) - value(t - h)) / (2 * h)
        assert hook == pytest.approx(fd, rel=1e-5, abs=1e-8 * scale)

    for j in (0, len(absc) // 2, len(absc) - 1):
        point = {k: v[j] if k != "Scalars" else v for k, v in y.items()}
        state = State.from_manta(point)
        x = absc[j]
        for i in range(MP.nVars):
            for name, f in (("dSigmaFn_dt", MP.sigma), ("dSources_dt", MP.source)):
                agrees(
                    getattr(MP, name)(i, point, x, t),
                    lambda tt: float(f(i, state, x, tt, MP.params)),
                    abs(float(f(i, state, x, t, MP.params))) + 1.0,
                )

    G = lambda s, tt: float(MP.ScalarG(s, y, ydot, absc, weights, phib, tt))
    for s in range(MP.nScalars):
        agrees(
            MP.dScalarG_dt(s, y, ydot, absc, weights, phib, t),
            lambda tt: G(s, tt),
            abs(G(s, t)) + 1.0,
        )

    # and t really is in them, so agreeing is not 0 == 0
    assert MP.dSigmaFn_dt(0, point, x, t) != 0.0
    assert MP.dSources_dt(0, point, x, t) != 0.0
    assert MP.dScalarG_dt(Scalar.Current, y, ydot, absc, weights, phib, t) != 0.0


@pytest.mark.parametrize("n0, T0", [(3e19, 400.0), (2e20, 5000.0)])
def test_the_collision_times_do_not_move_with_the_normalisation(config, n0, T0):
    """The physical tau_e and tau_i at a physical (n, T) -- the normalised time
    at the normalised point, times the reference time -- must not depend on
    n0 and T0. They did: each reference collision time took its Coulomb
    logarithm from the other species' formula, so the logarithm reaching every
    flux at a given point moved with the normalisation by ~2%."""
    B = config.MagneticField
    C_ref = PlasmaConstants(H, B)  # n0 = 1e20, T0 = 1 keV
    C = PlasmaConstants(H, B, _n0=n0, _T0=T0)
    n, T = 5e19, 2000.0  # m^-3, eV

    def taus(C):
        nn, TT = n / C.n0, T / C.T0eV
        return (
            C.ElectronCollisionTime(nn, TT) * C.ReferenceElectronCollisionTime(),
            C.IonCollisionTime(nn, TT) * C.ReferenceIonCollisionTime(),
        )

    for got, want in zip(taus(C), taus(C_ref)):
        assert float(got) == pytest.approx(float(want), rel=1e-12)


def test_the_dt_reactivity_is_bosch_hales():
    """D-T <sigma v> against Bosch & Hale's own table (1992, Table VIII):
    1.136e-16 cm^3/s at 10 keV, 4.330e-16 at 20. FusionRate is n^2/4 <sigma v>
    in cm^-3 s^-1, so n = 2 cm^-3 makes it <sigma v> itself. The D(d,p)T
    coefficients it carried gave 5.8e-19 at 10 keV."""
    from mirror_plasma.ion_species import DeuteriumTritium

    DT = DeuteriumTritium()
    assert float(DT.FusionRate(2.0, 10.0)) == pytest.approx(1.136e-16, rel=5e-3)
    assert float(DT.FusionRate(2.0, 20.0)) == pytest.approx(4.330e-16, rel=5e-3)


def test_the_alpha_energy_is_3_5_MeV(config):
    """TotalAlphaPower is 3.5 MeV per fusion, in the heat equation's units:
    it was 3.5e6 * T0, i.e. 1000x too large at T0 = 1 keV. D-T, since
    hydrogen's fusion rate is zero and 0 == 0 would pass either way."""
    from mirror_plasma.ion_species import DeuteriumTritium

    C = PlasmaConstants(DeuteriumTritium(), config.MagneticField)
    n, pi = 1.0, 10.0  # Ti = 10 T0
    assert float(C.FusionRate(n, pi)) > 0.0
    expected = 3.5e6 * C.ElementaryCharge * C.FusionRate(n, pi)
    assert float(C.TotalAlphaPower(n, pi) * C.HeatEquationNormalization()) == (
        pytest.approx(float(expected), rel=1e-12)
    )


# ---------------------------------------------------- artificial diffusion --


def ad_case(solver_config, final):
    """The temperatures given a profile: the defaults are flat, and every
    force must be nonzero for its sign to be checked."""
    config = MirrorPlasmaConfig(
        **{
            **CONFIG_ARGS,
            "ADFinalCoeffs": jnp.asarray(final),
            "InitialIonTemperatureHeight": 0.3,
            "InitialElectronTemperatureHeight": 0.3,
        }
    )
    return MirrorPlasma(config=config, solver_config=solver_config)


def test_the_density_diffusion_is_driven_by_the_friction_force(solver_config):
    """Gamma's artificial diffusion is driven by n U, as the classical Gamma
    is, not by dn/dpsi: at a point where U and dTe/dpsi vanish -- the
    rotation shear set to cancel the pressure gradients -- the whole of
    Gamma vanishes, the artificial part with it, though dn/dpsi does not."""
    MP = ad_case(solver_config, [1.0, 0.0, 0.0, 0.0])
    p, t = MP.params, 0.0
    for x in (0.2, 0.5, 0.8):
        state = make_mirror_state(x, MP)
        Zi = p.IonSpecies.Charge
        cancel = -(Zi * state.Te) / (state.omega * state.R**2) * (
            state.dpedpsi / state.pe + state.Ti / (Zi * state.Te) * state.dpidpsi / state.pi
        )
        still = eqx.tree_at(lambda s: (s.domegadpsi, s.dTedpsi), state, (cancel, 0.0 * state.dTedpsi))
        assert abs(float(MP.Uei(still, p))) < 1e-12 * abs(float(state.dpedpsi / state.pe))
        assert float(still.dndpsi) != 0.0
        scale = abs(float(MP.Gamma(state, x, t, p)))
        assert scale > 0.0
        assert abs(float(MP.Gamma(still, x, t, p))) < 1e-10 * scale


@pytest.mark.parametrize("final", [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0]])
def test_the_artificial_diffusion_is_diagonal_and_positive_in_the_forces(solver_config, final):
    """Each flux's artificial part is linear in its coefficient and has the
    sign of its own classical force (n U, d omega, d Ti, d Te), so the
    added transport matrix is diagonal and non-negative in the forces and
    produces no negative entropy. The density's is checked on its own:
    Gamma's artificial part also reaches Pi and qi through their advective
    terms, which are not diffusion."""
    MP0, MP1, MP2 = (ad_case(solver_config, c * jnp.asarray(final)) for c in (0.0, 1.0, 2.0))
    t = 0.0
    fluxes = [
        (Channel.Density, lambda M, s, x: M.Gamma(s, x, t, M.params), lambda M, s: s.n * M.Uei(s, M.params)),
        (Channel.AngularMomentum, lambda M, s, x: M.Pi(s, x, t, M.params), lambda M, s: s.domegadpsi),
        (Channel.IonEnergy, lambda M, s, x: M.qi(s, x, t, M.params), lambda M, s: s.dTidpsi),
        (Channel.ElectronEnergy, lambda M, s, x: M.qe(s, x, t, M.params), lambda M, s: s.dTedpsi),
    ]
    for x in (0.2, 0.5, 0.8):
        for c, flux, force in fluxes:
            if final[c] == 0.0:
                continue
            s0 = make_mirror_state(x, MP0)
            base = float(flux(MP0, s0, x))
            d1 = float(flux(MP1, make_mirror_state(x, MP1), x)) - base
            d2 = float(flux(MP2, make_mirror_state(x, MP2), x)) - base
            f = float(force(MP0, s0))
            assert f != 0.0, (x, c)
            assert d1 * f > 0.0, (x, c)
            assert d2 == pytest.approx(2.0 * d1, rel=1e-8), (x, c)
