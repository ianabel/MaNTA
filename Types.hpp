#ifndef TYPES_HPP
#define TYPES_HPP

#include <sundials/sundials_types.h>        /* defs of realtype, sunindextype  */
#include <Eigen/Core>

using Index = Eigen::Index;
using Value = double;

using Vector = Eigen::Matrix<double,Eigen::Dynamic,1>;
using Matrix = Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic>;

using MatrixRef = Eigen::Ref<Matrix>;
using VectorRef = Eigen::Ref<Vector>;

using MatrixWrapper = Eigen::Map<Matrix>;
using VectorWrapper = Eigen::Map<Vector>;

using Position = double;
using Time = double;
using Values = Vector;

// One point's geometry slots, read-only and without a copy: a column of
// GlobalState::GeometryMatrix(), or State::geom(), handed to a hook that is
// evaluated at a single position. Empty -- size() == 0 -- where there is no
// geometry to hand over, which is every run with no field or equilibrium
// model attached, so a hook must check before it indexes.
using GeometryView = Eigen::Ref<const Vector>;

constexpr static size_t NPHYSICS_FUNCTIONS = 3; 
using PhysicsOutput = std::array<std::vector<Values>, NPHYSICS_FUNCTIONS>;
#endif // TYPES_HPP
