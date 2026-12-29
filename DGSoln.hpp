#ifndef DGSOLN_HPP
#define DGSOLN_HPP

#include "State.hpp"
#include "gridStructures.hpp"
#include "DGApprox.hpp"
#include <functional>
#include <cassert>


template <class BasisType>
class DGSolnImpl
{
public:
    typedef BasisType basis_type;
    using DGApprox = DGApproxImpl<BasisType>;
    DGSolnImpl(Index n_var, Grid const &_grid, Index Order, Index Scalars = 0, Index aux = 0, Index nField = 0) : nVars(n_var), grid(_grid), k(Order), nScalars(Scalars), nAux(aux), nField(nField), mu_(nullptr, 0), psi_(nullptr, 0), Basis(BasisType::getBasis(Order)) {};

    DGSolnImpl(Index n_var, Grid const &_grid, Index Order, double *memory, Index Scalars = 0, Index naux = 0, Index nField = 0) : nVars(n_var), grid(_grid), k(Order), nScalars(Scalars), nAux(naux), nField(nField), mu_(nullptr, 0), psi_(nullptr, 0), Basis(BasisType::getBasis(Order)) { Map(memory); };

    virtual ~DGSolnImpl() = default;

    Index getNumVars() const { return nVars; };
    Index getScalars() const { return nScalars; };
    Index getAux() const { return nAux; };

    // The length of the flat vector this view imposes structure on, from the
    // problem's shape alone -- no instance needed.
    //
    // Static because the formula had five copies: this member, Solver.cpp where
    // the N_Vector is allocated, NetCDFIO.cpp where a restart file is sized, and
    // MaNTA.cpp and PyRunner.cpp where a restart file's length is checked against
    // the case. All five had to agree, and nothing said so. Callers that already
    // hold a DGSoln keep using the no-argument overload below; the rest ask here.
    //
    // 3 = u + q + sigma, each nVars fields of (k+1) coefficients in every cell.
    // lambda is a trace unknown, so there are nCells+1 of them per variable -- one
    // per face, both ends included. Scalars carry no spatial discretisation at all.
    // Auxiliary variables do, so each carries nCells*(k+1) like a field.
    //
    // nField is required rather than defaulted: the field model's unknowns go
    // last, and a copy of this formula that did not know about them once wrote a
    // short restart file whose recorded length matched the uncoupled formula, so
    // the truncated file read back as consistent.
    static constexpr size_t getDoF(Index nVars, Grid::Index nCells, Index k,
                                   Index nScalars, Index nAux, Index nField)
    {
        return nCells * nVars * (k + 1) * 3 + (nCells + 1) * nVars + nScalars +
               nCells * nAux * (k + 1) + nField;
    };

    size_t getDoF() const
    {
        // The field model's unknowns are appended last, so adding them shifts
        // nothing before them.
        return getDoF(nVars, grid.getNCells(), k, nScalars, nAux, nField);
    };

    void Map(double *Y)
    {
        data_ = Y;
        u_.clear();
        u_.reserve(nVars);
        q_.clear();
        q_.reserve(nVars);
        sigma_.clear();
        sigma_.reserve(nVars);
        lambda_.clear();
        lambda_.reserve(nVars);

        aux_.clear();
        aux_.reserve(nAux);

        auto nCells = grid.getNCells();

        size_t per_cell_dof = (3 * nVars + nAux) * (k + 1);
        size_t sigma_offset = 0;
        size_t q_offset = nVars * (k + 1);
        size_t u_offset = 2 * nVars * (k + 1);
        size_t aux_offset = 3 * nVars * (k + 1);
        size_t lambda_offset = (3 * nVars + nAux) * (k + 1) * nCells;
        size_t scalar_offset = (3 * nVars + nAux) * (k + 1) * nCells + nVars * (nCells + 1);

        for (int var = 0; var < nVars; var++)
        {
            sigma_.emplace_back(grid, Basis, (Y + sigma_offset + var * (k + 1)), per_cell_dof);
            q_.emplace_back(grid, Basis, (Y + q_offset + var * (k + 1)), per_cell_dof);
            u_.emplace_back(grid, Basis, (Y + u_offset + var * (k + 1)), per_cell_dof);

            lambda_.emplace_back(Y + lambda_offset + var * (nCells + 1), (nCells + 1));
        }

        new (&mu_) VectorWrapper(Y + scalar_offset, nScalars);

        size_t field_offset = scalar_offset + nScalars;
        new (&psi_) VectorWrapper(Y + field_offset, nField);

        for (int a = 0; a < nAux; a++)
            aux_.emplace_back(grid, Basis, Y + aux_offset + a * (k + 1), per_cell_dof);
    };

    // Accessors, both const & non-const
    DGApprox &u(Index i) { return u_[i]; };
    DGApprox const &u(Index i) const { return u_[i]; };

    DGApprox &q(Index i) { return q_[i]; };
    DGApprox const &q(Index i) const { return q_[i]; };

    DGApprox &sigma(Index i) { return sigma_[i]; };
    DGApprox const &sigma(Index i) const { return sigma_[i]; };

    VectorWrapper &lambda(Index i) { return lambda_[i]; };
    VectorWrapper const &lambda(Index i) const { return lambda_[i]; };

    double Scalar(Index j) const { return mu_[j]; };
    double &Scalar(Index j) { return mu_[j]; };

    VectorWrapper const &Scalars() const { return mu_; };
    VectorWrapper &Scalars() { return mu_; };

    Index getFieldDOF() const { return nField; };

    /// Attach (or resize) the field block after construction.
    ///
    /// Every other part of a DGSoln's shape is fixed at construction and stays
    /// that way. This one cannot be: SystemSolver builds y, dydt, yJac and
    /// dydtJac in its constructor initialiser list, and a field model
    /// arrives later -- setFieldModel() is what a configuration calls, and a
    /// configuration cannot run before the object it configures exists.
    ///
    /// The field block is last in the layout, so nothing before it moves. What
    /// does move is getDoF(): any memory already mapped is now the wrong length,
    /// so re-Map() after calling this, and re-allocate first if the DGSoln owns
    /// what it maps.
    void setFieldDOF(Index n) { nField = n; };

    double Field(Index j) const { return psi_[j]; };
    double &Field(Index j) { return psi_[j]; };

    VectorWrapper const &getField() const { return psi_; };
    VectorWrapper &getField() { return psi_; };

    // Auxiliary variables that are purely algebraic
    DGApprox &Aux(Index i) { return aux_[i]; };
    DGApprox const &Aux(Index i) const { return aux_[i]; };

    State eval(double x) const
    {
        State out(nVars, nScalars, nAux);
        for (Index i = 0; i < nVars; ++i)
        {
            out.u(i) = u_[i](x);
            out.q(i) = q_[i](x);
            out.sigma(i) = sigma_[i](x);
        }
        for (Index i = 0; i < nScalars; ++i)
        {
            out.scalar(i) = mu_[i];
        }
        for (Index i = 0; i < nAux; ++i)
        {
            out.phi(i) = aux_[i](x);
        }
        return out;
    }

    std::vector<Position> getPoints() const
    {
        Index nCells = grid.getNCells();
        auto nodes = Basis.getNodes();

        std::vector<Position> xout;
        xout.reserve((k + 1) * nCells);
        for (Index i = 0; i < nCells; i++)
        {
            Interval const &I = grid[i];
            for (Index j = 0; j < k + 1; j++)
                xout.push_back(I.fromRef(nodes[j]));
        }
        return xout; 
    }

    GlobalState eval(std::vector<Position> xs) const
    {
        GlobalState out(grid.getNCells(), k, nVars, nScalars, nAux);

        for (size_t i = 0; i < xs.size(); i++)
        {
            out.setWithState(i, eval(xs[i]));
        }

        return out;
    }

    GlobalState evalOnNodes() const 
    {
        GlobalState out(grid.getNCells(), k, nVars, nScalars, nAux);

        for (size_t i = 0; i < grid.getNCells(); i++)
        {
            for (Index j = 0; j < k + 1; j++)
            {
                out.setWithState(i * (k + 1) + j, evalOnNode(i, j));
            }
        }
        return out;
    }

    State evalOnNode(Index cell, Index node) const
    {
        State out(nVars, nScalars, nAux);
        for (Index i = 0; i < nVars; ++i)
        {
            out.u(i) = u_[i].getCoeff(cell).second(node);
            out.q(i) = q_[i].getCoeff(cell).second(node);
            out.sigma(i) = sigma_[i].getCoeff(cell).second(node);
        }
        for (Index i = 0; i < nScalars; ++i)
        {
            out.scalar(i) = mu_[i];
        }
        for (Index i = 0; i < nAux; ++i)
        {
            out.phi(i) = aux_[i].getCoeff(cell).second(node);
        }
        return out;
    }

    // Deep copy of the data in other to the memory we are
    // wrapping
    void copy(DGSolnImpl<BasisType> const &other)
    {
        if (nVars != other.nVars)
            throw std::invalid_argument("Cannot add two DGSoln's with different numbers of variables");
        if (grid != other.grid)
            throw std::invalid_argument("Cannot add two DGSoln's with different grids");
        // psi_ is an Eigen::Map, so `psi_ = other.psi_` at a different length is
        // not a resize -- it is an assertion under a debug Eigen and undefined
        // behaviour without one. The way to get here is a restart whose file was
        // written by a run with a different field model, or with none; that is a
        // configuration error and it says so rather than corrupting the block
        // after the one it was aimed at.
        if (nField != other.nField)
            throw std::invalid_argument("Cannot copy two DGSoln's with different numbers of field unknowns");
        for (Index i = 0; i < nVars; ++i)
        {
            u_[i].copy(other.u_[i]);
            q_[i].copy(other.q_[i]);

            sigma_[i].copy(other.sigma_[i]);

            lambda_[i] = other.lambda_[i];
        }
        mu_ = other.mu_;
        psi_ = other.psi_;
        for (Index i = 0; i < nAux; ++i)
        {
            aux_[i].copy(other.aux_[i]);
        }
    }

    DGSolnImpl<BasisType> &operator+=(DGSolnImpl<BasisType> const &other)
    {
        if (nVars != other.nVars)
            throw std::invalid_argument("Cannot add two DGSoln's with different numbers of variables");
        if (grid != other.grid)
            throw std::invalid_argument("Cannot add two DGSoln's with different grids");
        for (Index i = 0; i < nVars; ++i)
        {
            u_[i] += other.u_[i];
            q_[i] += other.q_[i];

            sigma_[i] += other.sigma_[i];

            lambda_[i] += other.lambda_[i];
        }
        return *this;
    }

    // Lambdas rather than std::bind for the same reason the callers use them
    // rather than std::bind_front: the bind family's call operators are where
    // libstdc++ and clang disagree (see SystemSolver::setInitialConditions).
    // Capturing by reference is safe -- the parameter outlives the loop, and
    // DGApproxImpl::operator= projects onto the basis immediately rather than
    // storing the callable.
    void AssignU(std::function<double(Index, double)> u_fn)
    {
        for (Index i = 0; i < nVars; ++i)
        {
            u_[i] = [&u_fn, i](double x) { return u_fn(i, x); };
        }
    };

    void AssignQ(std::function<double(Index, double)> q_fn)
    {
        for (Index i = 0; i < nVars; ++i)
        {
            q_[i] = [&q_fn, i](double x) { return q_fn(i, x); };
        }
    };

    void AssignAux(std::function<double(Index, double)> phi_fn)
    {
        for (Index i = 0; i < nAux; ++i)
        {
            aux_[i] = [&phi_fn, i](double x) { return phi_fn(i, x); };
        }
    };

    /*
        Set u, q or the auxiliary variables from values at this basis's own
        nodes: `values` is (rows, nCells * (k + 1)), cell-major, so column
        cell * (k + 1) + j is node j of that cell -- the layout GlobalState
        uses, and the order geometryPlanFor announces the basis nodes in.

        This basis is nodal, so a cell's stored coefficients *are* the values at
        its nodes (see NodalBasis::ToModal in Basis.hpp). So this is
        interpolation, exact at the nodes, and **not** the L2 projection at
        Gauss points that AssignU above takes. The two give different answers
        for any function not in P_k, which is why the geometry path that uses
        these is opt-in: changing every existing case's initial condition is
        what the `cmp` rule forbids.
    */
    void AssignUFromNodes(Matrix const &values) { assignFromNodes(u_, nVars, values, "u"); }
    void AssignQFromNodes(Matrix const &values) { assignFromNodes(q_, nVars, values, "q"); }
    void AssignAuxFromNodes(Matrix const &values) { assignFromNodes(aux_, nAux, values, "aux"); }

    /*
        q from the derivative of the interpolated u, cell by cell.

        The default when a case forms its initial state and does not fill
        Derivative. q is algebraic -- IDACalcIC corrects it on a time march and
        the steady Newton solves it -- so q0 is a guess whose quality costs
        iterations, not accuracy; this is the best guess available from u0
        alone, and it is exact whenever u0 is in P_k.

        Element-local and one-sided at the cell faces by construction, which is
        what the HDG q row expects: q is the derivative of the *element*
        polynomial, not of a continuous reconstruction.
    */
    void AssignQFromU()
    {
        const Index nCells = grid.getNCells();
        Vector const &nodes = Basis.getNodes();
        for (Index v = 0; v < nVars; ++v)
            for (Index cell = 0; cell < nCells; ++cell)
            {
                Interval const &I = grid[cell];
                Vector const &uc = u_[v].coeffs[cell].second;
                Vector qc(k + 1);
                for (Index i = 0; i < k + 1; ++i)
                {
                    const Position x = I.fromRef(nodes(i));
                    double d = 0.0;
                    for (Index j = 0; j < k + 1; ++j)
                        d += uc(j) * Basis.Prime(I, j, x);
                    qc(i) = d;
                }
                q_[v].coeffs[cell].second = qc;
            }
    }

    // Sets lambda = {{u}} + (1/(2*tau))*[[q.n]]
    void EvaluateLambda()
    {
        Index nCells = grid.getNCells();
        for (Index var = 0; var < nVars; ++var)
        {
            lambda_[var].setZero();
            for (Index i = 0; i < nCells; ++i)
            {
                Interval const &I = grid[i];
                lambda_[var](i) += Basis.Evaluate(I, u_[var].coeffs[i].second, I.x_l) / 2.0;
                lambda_[var](i + 1) += Basis.Evaluate(I, u_[var].coeffs[i].second, I.x_u) / 2.0;
            }
            // Just set boundaries to the trace value of u. BCs are someone else's job
            lambda_[var](0) = Basis.Evaluate(grid[0], u_[var].coeffs[0].second, grid.lowerBoundary());
            lambda_[var](nCells) = Basis.Evaluate(grid[nCells - 1], u_[var].coeffs[nCells - 1].second, grid.upperBoundary());
        }
    };

    // Sets lambda = {{u}} + (1/(2*tau))*[[q.n]]
    void EvaluateLambda(double tau)
    {
        Index nCells = grid.getNCells();
        for (Index var = 0; var < nVars; ++var)
        {
            lambda_[var].setZero();
            for (Index i = 0; i < nCells; ++i)
            {
                Interval const &I = grid[i];
                lambda_[var](i) += Basis.Evaluate(I, u_[var].coeffs[i].second, I.x_l) / 2.0;
                lambda_[var](i + 1) += Basis.Evaluate(I, u_[var].coeffs[i].second, I.x_u) / 2.0;

                lambda_[var](i) += Basis.Evaluate(I, q_[var].coeffs[i].second, I.x_l) / (2.0 * tau);
                lambda_[var](i + 1) -= Basis.Evaluate(I, q_[var].coeffs[i].second, I.x_u) / (2.0 * tau);
            }
            // Just set boundaries to the trace value of u. BCs are someone else's job
            lambda_[var](0) = Basis.Evaluate(grid[0], u_[var].coeffs[0].second, grid.lowerBoundary());
            lambda_[var](nCells) = Basis.Evaluate(grid[nCells - 1], u_[var].coeffs[nCells - 1].second, grid.upperBoundary());
        }
    };

    void AssignSigma(std::function<Value(Index, const State &, Position, Time)> sigmaFn)
    {

        Index nCells = grid.getNCells();
        for (Index var = 0; var < nVars; ++var)
        {
            for (Index cellIndex = 0; cellIndex < nCells; ++cellIndex)
            {
                Interval const &I = sigma_[var].coeffs[cellIndex].first;

                Vector nodes = Basis.getNodes();
                for (Index i = 0; i < nodes.size(); ++i)
                {
                    State s(nVars, nScalars);
                    for (Index j = 0; j < nVars; ++j)
                    {
                        s.u(j) = u_[j].coeffs[cellIndex].second(i);
                        s.q(j) = q_[j].coeffs[cellIndex].second(i);
                    }
                    // Sigma isn't allowed to depend on scalars so we don't need to fill them in s
                    // Now just eval on Node
                    sigma_[var].coeffs[cellIndex].second(i) = sigmaFn(var, s, I.fromRef(nodes(i)), 0.0);
                }
            }
        }
    }

    void AssignSigma(GlobalState &sin)
    {
        Index nCells = grid.getNCells();
        for (Index var = 0; var < nVars; ++var)
        {
            for (Index cellIndex = 0; cellIndex < nCells; ++cellIndex)
            {
                Vector nodes = Basis.getNodes();

                const auto cellwiseFlux = sin.cellwiseFlux(cellIndex);
                for (Index i = 0; i < nodes.size(); ++i)
                {
                    sigma_[var].coeffs[cellIndex].second(i) = cellwiseFlux(var, i);
                }
            }
        }
    }

    void zeroCoeffs()
    {
        Index nInitialised = u_.size();
        assert(nInitialised == 0 || nInitialised == nVars);
        if (nInitialised == 0)
            return;
        for (Index i = 0; i < nVars; ++i)
        {
            u_[i].zeroCoeffs();
            q_[i].zeroCoeffs();
            sigma_[i].zeroCoeffs();
            lambda_[i].setZero();
        }
        mu_.setZero();
        psi_.setZero();
        for (Index i = 0; i < nAux; ++i)
        {
            aux_[i].zeroCoeffs();
        }
    }

    // Evaluates the integral of a function over the domain
    Value EvaluateIntegral(std::function<Value(const DGSolnImpl<BasisType> &, Position)> fn) const
    {
        return Basis.integrator.integrate([&](Position x)
                                          { return fn(*this, x); }, grid.lowerBoundary(), grid.upperBoundary());
    }

    BasisType const &getBasis() const { return Basis; };

    Grid const &getGrid() const { return grid; };

    // The flat vector this view maps, getDoF() long, or null before the first
    // Map(). For asking whether two states are the same one bit for bit, which
    // the per-field accessors can answer only field by field.
    double const *data() const { return data_; };

private:
    const Index nVars;
    /// Shared by the three AssignFromNodes above: the shape check and the
    /// cell-major copy, written once so the three cannot drift apart.
    void assignFromNodes(std::vector<DGApprox> &fields, Index rows, Matrix const &values,
                         char const *what)
    {
        const Index nCells = grid.getNCells();
        if (values.rows() != rows || values.cols() != nCells * (k + 1))
            throw std::invalid_argument(
                std::string("DGSoln::Assign") + what + "FromNodes: values are (" +
                std::to_string(values.rows()) + ", " + std::to_string(values.cols()) +
                "), but this state wants (" + std::to_string(rows) + ", " +
                std::to_string(nCells * (k + 1)) + ") -- one row per field and one column "
                "per basis node, cell-major.");

        for (Index f = 0; f < rows; ++f)
            for (Index cell = 0; cell < nCells; ++cell)
                fields[f].coeffs[cell].second =
                    values.block(f, cell * (k + 1), 1, k + 1).transpose();
    }

    const Grid &grid;
    const Index k;
    const Index nScalars, nAux;
    // Not const, unlike everything above it: see setFieldDOF.
    Index nField;
    std::vector<DGApprox> u_;
    std::vector<DGApprox> q_;
    std::vector<DGApprox> sigma_;
    std::vector<VectorWrapper> lambda_;
    VectorWrapper mu_;
    VectorWrapper psi_;
    std::vector<DGApprox> aux_;
    double *data_ = nullptr;
    const BasisType Basis;

    friend class IntegrationPoints;
};

using DGSoln = DGSolnImpl<NodalBasis>;

#endif // DGSOLN_HPP
