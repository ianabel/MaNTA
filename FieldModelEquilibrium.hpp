#ifndef FIELDMODELEQUILIBRIUM_HPP
#define FIELDMODELEQUILIBRIUM_HPP

#include "EquilibriumModel.hpp"
#include "FieldModel.hpp"

#include <memory>

/*
    Any residual-form FieldModel, run as a tier-0 equilibrium.

    Solve is Newton on the model's field rows alone, R(psi; p) = 0, with the
    transport state held fixed: the model's own dR/dpsi through its
    updateFieldJacobian and solveB, at alpha = 0. It starts from the previous
    equilibrium's psi when there is one and from InitialFieldValue when there is
    not, and iterates to round-off -- the field work is free on the cost that
    matters here, and a looser equilibrium would put its error into every
    transport residual.

    A model with a differential DOF is refused: a field with dynamics of its own
    is not an instantaneous function of the transport state, which is all tier 0
    can express.

    The response is the model's own, exactly (tier 1, EquilibriumResponse::Model):
    the field rows hold R(psi(p); p) = 0, so

        dpsi = -(dR/dpsi)^-1 (dR/dp) dp,   dg = (dGeometry/dpsi) dpsi,

    the tier-2 coupling blocks with psi eliminated -- which is what makes the
    theta pinch at tier 1 checkable against tier 2 -- and its transpose is
    exact the same way, -(dR/dp)^T B^-T (dGeometry/dpsi)^T dg. `differencedResponse` keeps
    the base class's forward difference of Solve instead, so that the default
    every black-box model gets is exercised on a real field too.
 */
class FieldModelEquilibrium : public EquilibriumModel
{
public:
    explicit FieldModelEquilibrium(std::shared_ptr<FieldModel> model, bool differencedResponse = false);

    std::unique_ptr<Equilibrium> Solve(GlobalState const &states, std::vector<Position> const &points,
                                       Vector const &weights, Time t, Equilibrium const *warm) override;

    void Geometry(MatrixRef g, Equilibrium const &e, std::vector<Position> const &points) override;

    // psi0 from the model's profiles overload, wrapped as an equilibrium.
    // Forwarded for prepareGeometry's reason, and non-null always: see the
    // definition.
    std::unique_ptr<Equilibrium> InitialEquilibrium(InitialProfiles const &profiles,
                                                    std::vector<Position> const &points,
                                                    Vector const &weights, Time t0) override;

    // The two hooks that are the model's and not this adapter's. Neither has
    // anything to do with running a field as an equilibrium: the plan is a
    // statement about where MaNTA will ask, and OutputGeometry is the model's
    // chance to serve the output grid its own way. Forwarded rather than
    // defaulted, because the base class's defaults are silent -- a plan that
    // stops here leaves a model that freezes what it serves with nothing
    // frozen, free to refuse the first point it is handed, and an
    // OutputGeometry that stops here asks Geometry for every slot at every
    // output point, which is the cost the hook exists to remove.
    void prepareGeometry(std::shared_ptr<const GeometryPlan> plan) override;

    void OutputGeometry(MatrixRef out, Equilibrium const &e, std::vector<Position> const &points,
                        std::vector<Index> const &slots) override;

    void applyResponse(MatrixRef dg, Equilibrium const &e, GlobalState const &states, GlobalState const &dp,
                       std::vector<Position> const &inputPoints, Vector const &weights, Time t,
                       std::vector<Position> const &geometryPoints) override;

    // dp = -(dR/dp)^T B^-T (dGeometry/dpsi)^T dg, the transpose of the above
    // through the same linearisation; the base class's assembled transpose with
    // `differencedResponse`.
    void applyResponseTranspose(GlobalState &dp, Equilibrium const &e, GlobalState const &states,
                                Matrix const &dg, std::vector<Position> const &inputPoints,
                                Vector const &weights, Time t,
                                std::vector<Position> const &geometryPoints) override;

    // The model's own output group, forwarded with psi in place of the
    // equilibrium -- which is what the equilibrium holds. Forwarded for
    // prepareGeometry's reason: the hooks are the model's and have nothing to
    // do with the tier it is run at, and a default that silently wrote nothing
    // would make a model's group depend on its FieldCoupling key.
    void initialiseOutput(ModelOutput &out, Equilibrium const &e, Time t) override
    {
        model->initialiseOutput(out, psi(e), t);
    }

    void writeOutput(ModelOutput &out, Equilibrium const &e, Time t, size_t tIndex) override
    {
        model->writeOutput(out, psi(e), t, tIndex);
    }

    void finaliseOutput(ModelOutput &out) override { model->finaliseOutput(out); }

    // ---- The model's own restart data ------------------------------------
    //
    // Forwarded for the output hooks' reason: a field model that carries state
    // across a restart carries it whichever tier it is run at.
    void WriteRestart(Equilibrium const &e, std::string const &path) override
    {
        model->WriteRestart(psi(e), path);
    }

    /*
        The read forwards and then returns **null**, which is not an oversight.

        At this tier psi is the wrapped model's alone -- it is not a solver
        unknown, so MaNTA's own restart file does not carry it -- and this class
        does not own the file the model just read, so it cannot build a
        FieldModelState out of it. What it can do is let the model restore
        itself, and the way that psi comes back is `Solve`'s existing cold
        path: with no warm start it asks `InitialFieldValue`, which a model that
        has just restored its state answers with the psi it restored.

        So the warm start arrives through the model's own hook rather than
        through this return value, and the Newton loop in `Solve` starts where
        the previous run finished. Returning a FieldModelState here would need
        this class to agree with the model about the file's contents, which is
        exactly the coupling the restart hooks exist to avoid.
    */
    std::unique_ptr<Equilibrium> ReadRestart(std::string const &path, GlobalState const &,
                                             std::vector<Position> const &, Vector const &,
                                             Time) override
    {
        model->ReadRestart(Vector(), path);
        return nullptr;
    }

    void resetForRun() override { model->resetForRun(); }

    FieldModel const &fieldModel() const { return *model; }

    /// The field unknowns of an equilibrium this adapter produced.
    static Vector const &psi(Equilibrium const &e);

    /// Newton iterations over the adapter's lifetime: the field-side cost.
    long newtonIterations() const { return iterations; }

    // Newton stops when a step is this small relative to psi, or gives up and
    // throws after maxIterations.
    static constexpr double relativeStep = 1e-13;
    static constexpr int maxIterations = 50;

private:
    std::shared_ptr<FieldModel> model;
    long iterations = 0;
    void linearise(Equilibrium const &e, GlobalState const &states, std::vector<Position> const &inputPoints,
                   Vector const &weights, std::vector<Position> const &geometryPoints);

    // The equilibrium whose dR/dpsi the model's own factorisation currently
    // holds, or null. Solve refactorises it at every Newton step, so a response
    // applied after another Solve has to put its own back first.
    Equilibrium const *factorisedFor = nullptr;
};

#endif // FIELDMODELEQUILIBRIUM_HPP
