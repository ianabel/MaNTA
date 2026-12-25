// GlobalStateDerivative: a GlobalState whose global scalars are per point.
//
// A derivative of a pointwise function at every node has d(f at x_p)/d(mu) at
// every node too, (nScalars x nPoints), where a state's scalars are one global
// Vector. The per-point block is born empty and stays so unless something fills
// it, which is how SystemSolver::evaluateScalarCoupling tells a case that
// supplied it from one that did not. These pin that contract.
#include <boost/test/unit_test.hpp>

#include "../../State.hpp"

BOOST_AUTO_TEST_SUITE(global_state_derivative_tests)

namespace
{
constexpr Index nCells = 2, k = 1, nVars = 2, nScalars = 3, nAux = 0;
constexpr Index nPoints = nCells * (k + 1);
} // namespace

BOOST_AUTO_TEST_CASE(a_state_has_its_scalars_and_a_derivative_starts_without)
{
    GlobalState state(nCells, k, nVars, nScalars, nAux);
    BOOST_TEST(state.Scalars().size() == nScalars);

    GlobalStateDerivative d(nCells, k, nVars, nScalars, nAux);
    BOOST_TEST(d.Scalars().size() == 0);
    BOOST_TEST(!d.hasScalarDerivatives());

    d.zeroScalarDerivatives();
    BOOST_TEST(d.hasScalarDerivatives());
    BOOST_TEST(d.Scalars().rows() == nScalars);
    BOOST_TEST(d.Scalars().cols() == nPoints);
    BOOST_TEST(d.Scalars().cwiseAbs().maxCoeff() == 0.0);
}

BOOST_AUTO_TEST_CASE(a_derivatives_point_carries_its_own_column)
{
    GlobalStateDerivative d(nCells, k, nVars, nScalars, nAux);
    d.zeroScalarDerivatives();
    for (Index p = 0; p < nPoints; ++p)
        for (Index s = 0; s < nScalars; ++s)
            d.Scalars()(s, p) = 10.0 * p + s;

    for (Index p = 0; p < nPoints; ++p)
    {
        const State at = d[p];
        for (Index s = 0; s < nScalars; ++s)
            BOOST_TEST(at.scalar(s) == 10.0 * p + s);
    }
}

BOOST_AUTO_TEST_CASE(set_with_state_writes_a_column_only_into_a_filled_block)
{
    State s(nVars, nScalars, nAux);
    s.scalars() << 1.0, 2.0, 3.0;

    GlobalStateDerivative empty(nCells, k, nVars, nScalars, nAux);
    empty.setWithState(1, s);
    BOOST_TEST(!empty.hasScalarDerivatives());

    GlobalStateDerivative filled(nCells, k, nVars, nScalars, nAux);
    filled.zeroScalarDerivatives();
    filled.setWithState(1, s);
    BOOST_TEST(filled.Scalars().col(1).isApprox(s.scalars()));
    BOOST_TEST(filled.Scalars().col(0).cwiseAbs().maxCoeff() == 0.0);
}

BOOST_AUTO_TEST_CASE(assignment_takes_the_sources_block_even_when_it_is_empty)
{
    // The solver never fills this block itself, so an assignment from a record
    // without one must not leave an earlier evaluation's values behind.
    GlobalStateDerivative target(nCells, k, nVars, nScalars, nAux);
    target.zeroScalarDerivatives();
    target.Scalars().setConstant(7.0);

    GlobalStateDerivative none(nCells, k, nVars, nScalars, nAux);
    target = none;
    BOOST_TEST(!target.hasScalarDerivatives());

    GlobalStateDerivative some(nCells, k, nVars, nScalars, nAux);
    some.zeroScalarDerivatives();
    some.Scalars().setConstant(2.0);
    target = some;
    BOOST_TEST(target.hasScalarDerivatives());
    BOOST_TEST(target.Scalars().cwiseAbs().minCoeff() == 2.0);
}

BOOST_AUTO_TEST_CASE(assignment_rejects_a_block_of_the_wrong_shape)
{
    GlobalStateDerivative target(nCells, k, nVars, nScalars, nAux);

    GlobalStateDerivative wrongPoints(nCells, k, nVars, nScalars, nAux);
    wrongPoints.Scalars().setZero(nScalars, nPoints + 1);
    BOOST_CHECK_THROW(target = wrongPoints, std::runtime_error);

    GlobalStateDerivative wrongScalars(nCells, k, nVars, nScalars, nAux);
    wrongScalars.Scalars().setZero(nScalars - 1, nPoints);
    BOOST_CHECK_THROW(target = wrongScalars, std::runtime_error);
}

BOOST_AUTO_TEST_CASE(the_two_arrays_hold_their_own_kind)
{
    GlobalDerivativeArray pointwise(1);
    pointwise.add(nCells, k, nVars, nScalars, nAux);
    BOOST_TEST(!pointwise[0].hasScalarDerivatives());

    FunctionalDerivativeArray functional(1);
    functional.add(nCells, k, nVars, nScalars, nAux);
    BOOST_TEST(functional[0].Scalars().size() == nScalars);
}

BOOST_AUTO_TEST_SUITE_END()
