
#include <ranges>
#include <stdexcept>

#include "NetCDFIO.hpp"
#include "SystemSolver.hpp"
// SystemSolver.hpp only forward-declares FieldModel; the field group below needs
// the spec that names its variables.
#include "FieldModel.hpp"
#include "EquilibriumModel.hpp"

namespace
{
/// Installs an output slice on the case for one write and takes it away again,
/// including when the write throws -- a refused output ends the run now, and
/// the slice lives on the writing frame's stack.
class ScopedOutputSlice
{
public:
	ScopedOutputSlice(TransportSystem *problem, std::vector<Position> points, Time t)
		: m_problem(problem), m_slice{std::move(points), t}
	{
		m_problem->setOutputSlice(&m_slice);
	}
	~ScopedOutputSlice() { m_problem->setOutputSlice(nullptr); }

	ScopedOutputSlice(ScopedOutputSlice const &) = delete;
	ScopedOutputSlice &operator=(ScopedOutputSlice const &) = delete;

private:
	TransportSystem *m_problem;
	TransportSystem::OutputSlice m_slice;
};
} // namespace

// Code for NetCDF interface
//

using namespace netCDF;

NetCDFIO::NetCDFIO()
{
}

void NetCDFIO::Open(const std::string &file)
{
	filename = file;
	data_file.open(file, netCDF::NcFile::FileMode::replace);
	TimeDim = data_file.addDim("t");
	TimeVar = data_file.addVar("t", netCDF::NcDouble(), TimeDim);
	TimeVar.putAtt("description", "Time since start of simulation");
	TimeVar.putAtt("units", "s");
	TimeVar.putVar({0}, 0.0);
}

void NetCDFIO::Close()
{
	filename = "";
	data_file.close();
}

NetCDFIO::~NetCDFIO()
{
	if (filename != "")
		Close();
}

void NetCDFIO::AddScalarVariable(std::string name, std::string description, std::string units, double value)
{
	NcVar newvar = data_file.addVar(name, netCDF::NcDouble());
	newvar.putAtt("description", description);
	if (units != "")
		newvar.putAtt("units", units);
	double tmp = value;
	newvar.putVar(&tmp);
}

void NetCDFIO::AddScalarVariable(std::string groupName, std::string name, std::string description, std::string units, double value)
{
	NcVar newvar = data_file.getGroup(groupName).addVar(name, netCDF::NcDouble());
	newvar.putAtt("description", description);
	if (units != "")
		newvar.putAtt("units", units);
	double tmp = value;
	newvar.putVar(&tmp);
}

void NetCDFIO::AddTextVariable(std::string name, std::string description, std::string units, std::string text)
{
	NcVar newvar = data_file.addVar(name, netCDF::NcString());
	newvar.putAtt("description", description);
	if (units != "")
		newvar.putAtt("units", units);
	std::string value(text);
	const char *pStr = value.c_str();
	newvar.putVar(&pStr);
}

void NetCDFIO::AddArray(std::string const &groupName, std::string const &name, std::string const &description,
						std::string const &dimName, std::vector<double> const &values)
{
	NcGroup group = groupName.empty() ? NcGroup(data_file) : data_file.getGroup(groupName);
	NcDim dim = group.getDim(dimName, NcGroup::Current);
	if (dim.isNull())
		dim = group.addDim(dimName, values.size());
	NcVar newvar = group.addVar(name, netCDF::NcDouble(), dim);
	newvar.putAtt("description", description);
	newvar.putVar(values.data());
}

void NetCDFIO::AddTimeSeries(std::string name, std::string description, std::string units, double InitialValue)
{
	NcVar newvar = data_file.addVar(name, netCDF::NcDouble(), TimeDim);
	newvar.putAtt("description", description);
	if (units != "")
		newvar.putAtt("units", units);
	newvar.putVar({0}, InitialValue);
}

void NetCDFIO::AddTimeSeries(std::string groupName, std::string name, std::string description, std::string units, double InitialValue)
{
	netCDF::NcGroup group = data_file.getGroup(groupName);
	NcVar newvar = group.addVar(name, netCDF::NcDouble(), TimeDim);
	newvar.putAtt("description", description);
	if (units != "")
		newvar.putAtt("units", units);
	newvar.putVar({0}, InitialValue);
}

size_t NetCDFIO::AddTimeSlice(double T)
{
	size_t next = TimeDim.getSize();
	std::vector<size_t> v = {next};
	TimeVar.putVar(v, T);
	return next;
}

void NetCDFIO::AppendToTimeSeries(std::string const &name, double value, size_t tIndex)
{
	NcVar variable = data_file.getVar(name);
	std::vector<size_t> v = {tIndex};
	variable.putVar(v, value);
}

void NetCDFIO::AppendToTimeSeries(std::string const &groupName, std::string const &name, double value, size_t tIndex)
{
	netCDF::NcVar variable = data_file.getGroup(groupName).getVar(name);
	std::vector<size_t> v = {tIndex};
	variable.putVar(v, value);
}

void NetCDFIO::SetOutputGrid(std::vector<double> const &gridpoints_)
{
	gridpoints = gridpoints_;
	SpaceDim = data_file.addDim("x", gridpoints.size());
	SpaceVar = data_file.addVar("x", netCDF::NcDouble(), SpaceDim);
	SpaceVar.putVar({0}, {gridpoints.size()}, gridpoints.data());
}

void NetCDFIO::AddValues(std::string const &groupName, std::string const &name, std::string const &description,
						 std::string const &units, std::vector<double> const &values)
{
	if (values.size() != gridpoints.size())
		throw std::logic_error("NetCDFIO::AddValues: " + std::to_string(values.size()) + " values for " +
							   std::to_string(gridpoints.size()) + " output points");
	netCDF::NcVar newvar = data_file.getGroup(groupName).addVar(name, netCDF::NcDouble(), {TimeDim, SpaceDim});
	newvar.putAtt("description", description);
	if (units != "")
		newvar.putAtt("units", units);
	newvar.putVar({0, 0}, {1, gridpoints.size()}, values.data());
}

void NetCDFIO::AppendValues(std::string const &groupName, size_t tIndex, std::string const &name,
							std::vector<double> const &values)
{
	if (values.size() != gridpoints.size())
		throw std::logic_error("NetCDFIO::AppendValues: " + std::to_string(values.size()) + " values for " +
							   std::to_string(gridpoints.size()) + " output points");
	data_file.getGroup(groupName).getVar(name).putVar({tIndex, 0}, {1, gridpoints.size()}, values.data());
}

void NetCDFIO::AddGroup(std::string name, std::string description)
{
	NcGroup newgroup = data_file.addGroup(name);
	newgroup.putAtt("description", description);
}

netCDF::NcGroup NetCDFIO::CreateGroup(std::string name, std::string description)
{
	NcGroup newgroup = data_file.addGroup(name);
	newgroup.putAtt("description", description);
	return newgroup;
}

// SystemSolver routines that use NetCDFIO

void NetCDFIO::StoreGridInfo(const Grid &grid, unsigned int k)
{
	std::vector<double> CellBoundaries(grid.getNCells() + 1);
	CellBoundaries[0] = grid.lowerBoundary();
	for (Grid::Index i = 0; i < grid.getNCells(); ++i)
		CellBoundaries[i + 1] = grid[i].x_u;
	NcGroup gridGroup = data_file.addGroup("Grid");
	gridGroup.putAtt("Description", "Information about the underlying grid used for the simulation");
	std::vector<int> indexes(CellBoundaries.size());
	int n = 0;
	std::ranges::generate(indexes, [&n]() mutable
						  { return n++; });
	NcDim indexDim = gridGroup.addDim("Index", CellBoundaries.size());
	NcVar indexVar = gridGroup.addVar("Index", netCDF::NcInt(), indexDim);
	indexVar.putVar({0}, {indexes.size()}, indexes.data());
	NcVar cellBoundaries = gridGroup.addVar("CellBoundaries", netCDF::NcDouble(), indexDim);
	cellBoundaries.putVar({0}, {CellBoundaries.size()}, CellBoundaries.data());

	NcVar order = gridGroup.addVar("PolyOrder", netCDF::NcInt());
	order.putAtt("Description", "Order of Polynomials used in HDG representation");
	order.putVar(&k);
}

void SystemSolver::initialiseNetCDF(std::string const &NetcdfOutputFile, size_t nOut)
{
	nc_output.Open(NetcdfOutputFile);
	// outputGridFor is the one authority on these points, shared with the
	// evaluation plan's Output site and the geometry plan's AtOutput set, so a
	// point announced to a case or a source is the point it is asked at. Its
	// nOut argument is the member, which is what `nOut` here already was:
	// Solver.cpp passes it in.
	//
	// The argument says the same thing as the member -- Solver.cpp passes the
	// member in -- and now that the grid is built from the member, a caller
	// that disagreed would get a file whose points were not the announced
	// ones, silently. Checked rather than trusted.
	if (static_cast<int>(nOut) != this->nOut)
		throw std::logic_error("initialiseNetCDF was given " + std::to_string(nOut) +
							   " output points but the solver is configured for " +
							   std::to_string(this->nOut) +
							   "; the announced output grid is built from the latter");
	nc_output.SetOutputGrid(outputGridFor(grid));

	nc_output.StoreGridInfo(grid, k);

	nc_output.AddScalarVariable("nVariables", "Number of independent variables", "", static_cast<double>(nVars));

	// u_star is the element-local postprocessed value: superconvergent where the
	// theory applies, and in any case a strictly better representation of u than
	// u itself. Absent when k = 0, where there is no reconstruction to do.
	if (postprocessor)
		postprocessor->computeUStar(y);

	for (Index i = 0; i < nVars; ++i)
	{
		nc_output.AddGroup(problem->getVariableName(i), problem->getVariableDescription(i));
		nc_output.AddVariable(problem->getVariableName(i), "u", "Value", problem->getVariableUnits(i), y.u(i));
		// No units on q or sigma: the case declares units for u alone, and neither
		// derived field shares them -- q is u per unit x, and x carries no units
		// to divide by. An absent attribute says "not recorded"; a copy of u's
		// would say something false.
		nc_output.AddVariable(problem->getVariableName(i), "q", "Derivative", "", y.q(i));
		nc_output.AddVariable(problem->getVariableName(i), "sigma", "Flux", "", y.sigma(i));
		if (postprocessor)
			nc_output.AddVariable(problem->getVariableName(i), "u_star",
								  "Postprocessed value", problem->getVariableUnits(i),
								  postprocessor->uStar(i));
	}

	for (Index i = 0; i < nScalars; ++i)
	{
		nc_output.AddTimeSeries(problem->getScalarName(i), problem->getScalarDescription(i), problem->getScalarUnits(i), y.Scalar(i));
	}

	for (Index i = 0; i < nAux; ++i)
	{
		nc_output.AddVariable(problem->getAuxVarName(i), problem->getAuxDescription(i), problem->getAuxUnits(i), y.Aux(i));
	}

	// `t` rather than t0 spelled out: setInitialConditions sets it to t0 and
	// nothing in the time loop moves it, so the two are the same here -- but t is
	// what the rest of this function's state was built at.
	initialiseFieldOutput(nc_output, t);
	// After MaNTA's own writes to the group, so that a name the model tries to
	// take is refused against what is already there rather than racing it.
	initialiseModelOutput(nc_output, t);
	initialiseDeclaredOutputs(nc_output, t);

	const ScopedOutputSlice slice(problem, nc_output.OutputGrid(), t);
	problem->initialiseDiagnosticsAt(y, dydt, t, nc_output);
}

// See the declaration. Creates the group and writes its t0 slice; the geometry
// slots go in as spatial variables because that is what they are, and the field
// DOFs as time series because psi has no x dependence -- the same split the
// transport variables and the global scalars already get.
//
// The group, its label and the geometry slots come from whichever source of
// geometry is attached; only a field model has DOFs to write. Geometry is read
// through geometryForOutput on `y` -- one OutputGeometry call a written state,
// at every chosen slot and every output point together, cached per state and
// grid so the last slice and the restart file share it, and on the solve's
// equilibrium when it is at this state or on one solved for the output
// otherwise (outputEquilibriumAt). Without writeGeometry the slots are left
// out and nothing is asked of the model; GeometryOutputSlots chooses among
// them, and a slot left out is not asked for either.
namespace
{
struct FieldOutputSpec
{
	std::string name, label;
	std::vector<FieldSlot> const *geometry = nullptr;
};
} // namespace

void SystemSolver::initialiseFieldOutput(NetCDFIO &file, Time tEval)
{
	if (!fieldModel && !equilibriumModel)
		return;

	FieldOutputSpec out = fieldModel ? FieldOutputSpec{fieldModel->getSpec().name, fieldModel->getSpec().label,
													   &fieldModel->getSpec().geometry}
									 : FieldOutputSpec{equilibriumModel->getSpec().name,
													   equilibriumModel->getSpec().label,
													   &equilibriumModel->getSpec().geometry};

	NcGroup group = file.CreateGroup(out.name, "Self-consistent magnetic field model");
	// What the model's x means. MaNTA does not interpret it -- the provider
	// declares its own coordinate and supplies the metric on it -- so recording
	// it is the only way a reader can tell what the geometry is a function of.
	group.putAtt("label", out.label);

	if (fieldModel)
	{
		FieldModelSpec const &fspec = fieldModel->getSpec();
		for (Index f = 0; f < nField; ++f)
			file.AddTimeSeries(fspec.name, fspec.dofs[f].name, fspec.dofs[f].description,
							   fspec.dofs[f].units, y.Field(f));
	}

	if (!writeGeometry)
		return;
	// G's rows are outputGeometrySlotsWanted(), which is geometryOutputSlots
	// itself unless the case declares outputs -- see the declaration. So the
	// row a slot is on is looked up rather than assumed to be r.
	Matrix const &G = geometryForOutput(y, tEval, file.OutputGrid());
	const std::vector<Index> wanted = outputGeometrySlotsWanted();
	for (size_t r = 0; r < geometryOutputSlots.size(); ++r)
	{
		FieldSlot const &slot = (*out.geometry)[geometryOutputSlots[r]];
		const Vector row = G.row(rowOfOutputSlot(wanted, geometryOutputSlots[r])).transpose();
		file.AddValues(out.name, slot.name, slot.description, slot.units,
					   std::vector<double>(row.data(), row.data() + row.size()));
	}
}

// See the declarations. The model's own group, through its three hooks.
//
// The equilibrium handed over is outputEquilibriumAt's -- the state being
// written, which at an output time is the output cache's and not the last one
// Solve returned -- so a model's own output and the geometry slots beside it
// describe one state rather than two. A field model gets psi from the solution
// vector instead, where it already is.
bool SystemSolver::modelWritesOutput() const
{
	if (equilibriumModel)
		return equilibriumModel->getSpec().writesOutput;
	if (fieldModel)
		return fieldModel->getSpec().writesOutput;
	return false;
}

std::vector<std::string> SystemSolver::modelOutputReservedNames() const
{
	std::vector<std::string> names;
	// A FieldModelEquilibrium's spec carries the geometry slots and not the
	// DOFs, and a run at tier 0 writes no DOFs into the group -- so asking the
	// attached source for what it declares is also asking what the group holds.
	if (fieldModel)
	{
		for (FieldDOF const &d : fieldModel->getSpec().dofs)
			names.push_back(d.name);
		for (FieldSlot const &g : fieldModel->getSpec().geometry)
			names.push_back(g.name);
	}
	else if (equilibriumModel)
	{
		for (FieldSlot const &g : equilibriumModel->getSpec().geometry)
			names.push_back(g.name);
	}
	return names;
}

void SystemSolver::initialiseModelOutput(NetCDFIO &file, Time tEval)
{
	if (!modelWritesOutput())
		return;

	std::string const &name =
		fieldModel ? fieldModel->getSpec().name : equilibriumModel->getSpec().name;
	modelOutputWriter = std::make_unique<ModelOutput>(file, name, modelOutputReservedNames());

	const ModelOutput::Scope open(*modelOutputWriter);
	if (equilibriumModel)
		equilibriumModel->initialiseOutput(*modelOutputWriter, outputEquilibriumAt(y, tEval), tEval);
	else
	{
		const Vector psi = y.getField();
		fieldModel->initialiseOutput(*modelOutputWriter, psi, tEval);
	}
}

void SystemSolver::writeModelTimeslice(size_t tIndex, Time tEval)
{
	if (!modelOutputWriter)
		return;

	const ModelOutput::Scope open(*modelOutputWriter);
	if (equilibriumModel)
		equilibriumModel->writeOutput(*modelOutputWriter, outputEquilibriumAt(y, tEval), tEval, tIndex);
	else
	{
		const Vector psi = y.getField();
		fieldModel->writeOutput(*modelOutputWriter, psi, tEval, tIndex);
	}
}

void SystemSolver::finaliseModelOutput()
{
	if (!modelOutputWriter)
		return;

	const ModelOutput::Scope open(*modelOutputWriter);
	if (equilibriumModel)
		equilibriumModel->finaliseOutput(*modelOutputWriter);
	else
		fieldModel->finaliseOutput(*modelOutputWriter);
}

void SystemSolver::writeFieldTimeslice(NetCDFIO &file, size_t tIndex, Time tEval)
{
	if (!fieldModel && !equilibriumModel)
		return;

	std::string const &name = fieldModel ? fieldModel->getSpec().name : equilibriumModel->getSpec().name;
	std::vector<FieldSlot> const &geometry =
		fieldModel ? fieldModel->getSpec().geometry : equilibriumModel->getSpec().geometry;

	if (fieldModel)
		for (Index f = 0; f < nField; ++f)
			file.AppendToTimeSeries(name, fieldModel->getSpec().dofs[f].name, y.Field(f), tIndex);

	if (!writeGeometry)
		return;
	Matrix const &G = geometryForOutput(y, tEval, file.OutputGrid());
	const std::vector<Index> wanted = outputGeometrySlotsWanted();
	for (size_t r = 0; r < geometryOutputSlots.size(); ++r)
	{
		const Vector row = G.row(rowOfOutputSlot(wanted, geometryOutputSlots[r])).transpose();
		file.AppendValues(name, tIndex, geometry[geometryOutputSlots[r]].name,
						  std::vector<double>(row.data(), row.data() + row.size()));
	}
}

// See the declaration. The state the physics would see at the output points,
// built the way physicsNodesAt builds the state at the physics nodes and
// differing from it only in where it is evaluated.
//
// GlobalState's shape is (nCells, k) and its column count nCells * (k + 1), so
// a point set that no cell count divides is given as (points.size(), 0) -- one
// "cell" a point, with one node each. faceStates does the same thing with
// k = 1 for the two faces of every cell; the pair of them is why the shape is
// worth stating here rather than being inferred from the solver's own.
GlobalState SystemSolver::outputStatesAt(DGSoln const &Y, std::vector<Position> const &points, Time tEval)
{
    const Index n = static_cast<Index>(points.size());
    GlobalState states(n, 0, nVars, nScalars, nAux, nGeom);

    // u* is what the flux reads under the superconvergent scheme, so it is
    // what an output derived from u should read too. computeUStar is the same
    // call initialiseNetCDF and WriteTimeslice already make before writing, and
    // it is idempotent at a given state.
    if (superconvergent)
        postprocessor->computeUStar(Y);

    for (Index j = 0; j < n; ++j)
    {
        const Position x = points[static_cast<size_t>(j)];
        State s(nVars, nScalars, nAux, nGeom);
        for (Index v = 0; v < nVars; ++v)
        {
            s.u(v) = superconvergent ? postprocessor->uStar(v)(x) : Y.u(v)(x);
            s.q(v) = Y.q(v)(x);
            // The stored flux, as every other physics hook is handed:
            // State::sigmaHat negates it into the physical one. See the sign
            // convention in docs/formulation.rst.
            s.sigma(v) = Y.sigma(v)(x);
        }
        for (Index a = 0; a < nAux; ++a)
            s.phi(a) = Y.Aux(a)(x);
        for (Index c = 0; c < nScalars; ++c)
            s.scalars()(c) = Y.Scalar(c);
        states.setWithState(j, s);
    }

    // The NonNegative clamp, as at the physics nodes. Written out rather than
    // through clampForPhysics because that takes a PhysicsNodes, whose
    // `clamped` list exists to zero Jacobian entries; nothing here is
    // differentiated, so there is nothing to record.
    if (!clampedVars.empty())
    {
        Matrix &u = states.Variable();
        for (Index v : clampedVars)
            for (Index c = 0; c < u.cols(); ++c)
                u(v, c) = std::max(u(v, c), 0.0);
    }

    if (nGeom > 0)
        states.GeometryMatrix() = geometryForOutput(Y, tEval, points);

    return states;
}

// See the declaration. One ComputeOutputs call, on the state above.
Matrix SystemSolver::computeDeclaredOutputs(DGSoln const &Y, std::vector<Position> const &points, Time tEval)
{
    const Index nProfiles = problem->numOutputProfiles();
    if (nProfiles == 0 || points.empty())
        return Matrix(0, 0);

    const GlobalState states = outputStatesAt(Y, points, tEval);
    Matrix out = Matrix::Zero(nProfiles, static_cast<Index>(points.size()));
    problem->ComputeOutputs(out, states, points, tEval);
    return out;
}

// See the declaration. The state a declared total is handed: the one ScalarG
// is handed, with the geometry of a write.
GlobalState SystemSolver::totalStatesAt(DGSoln const &Y, Time tEval,
                                        std::vector<Position> const &points)
{
    GlobalState states = Y.evalOnNodes();
    if (nGeom > 0)
    {
        states.setGeometrySlots(nGeom);
        states.GeometryMatrix() = geometryForOutput(Y, tEval, points);
    }
    return states;
}

// See the declaration. One ComputeOutputTotals call, on the state above.
Vector SystemSolver::computeDeclaredOutputTotals(DGSoln const &Y, Time tEval)
{
    const Index nTotals = problem->numOutputTotals();
    if (nTotals == 0)
        return Vector(0);

    // The basis nodes, from DGSoln::getPoints -- which is the arithmetic
    // basisNodesOf repeats for the two plans, so the points the case is handed
    // are the points it was promised, bit for bit.
    const std::vector<Position> points = Y.getPoints();
    const GlobalState states = totalStatesAt(Y, tEval, points);
    Vector out = Vector::Zero(nTotals);
    problem->ComputeOutputTotals(out, states, points,
                                 integrator.integrationWeights(Y.getBasis(), grid),
                                 integrator.phiBoundary(Y.getBasis(), grid), tEval);
    return out;
}

void SystemSolver::initialiseDeclaredOutputs(NetCDFIO &file, Time tEval)
{
    std::vector<Position> const &points = file.OutputGrid();
    // A profile needs an output grid to be written on and a total does not, so
    // the two are asked separately -- and a group with nothing in it is not
    // created at all.
    const bool profiles = problem->numOutputProfiles() > 0 && !points.empty();
    const bool totals = problem->numOutputTotals() > 0;
    if (!profiles && !totals)
        return;

    const Matrix values = profiles ? computeDeclaredOutputs(y, points, tEval) : Matrix(0, 0);
    // Last, and deliberately: it asks the model for the basis nodes, which
    // displaces the output grid from geometryForOutput's one-state cache. Taken
    // after everything that reads the grid, that costs one extra call a slice
    // rather than one per writer.
    const Vector sums = totals ? computeDeclaredOutputTotals(y, tEval) : Vector(0);

    file.AddGroup(problem->outputGroupName(), "Derived quantities the physics case declares");
    Index profile = 0, total = 0;
    for (auto const &o : problem->outputs())
    {
        if (o.kind == OutputKind::Total)
        {
            file.AddTimeSeries(problem->outputGroupName(), o.name, o.description, o.units,
                               sums(total++));
            continue;
        }
        if (!profiles)
            continue;
        const Vector row = values.row(profile++).transpose();
        file.AddValues(problem->outputGroupName(), o.name, o.description, o.units,
                       std::vector<double>(row.data(), row.data() + row.size()));
    }
}

void SystemSolver::writeDeclaredOutputs(NetCDFIO &file, size_t tIndex, Time tEval)
{
    std::vector<Position> const &points = file.OutputGrid();
    const bool profiles = problem->numOutputProfiles() > 0 && !points.empty();
    const bool totals = problem->numOutputTotals() > 0;
    if (!profiles && !totals)
        return;

    const Matrix values = profiles ? computeDeclaredOutputs(y, points, tEval) : Matrix(0, 0);
    const Vector sums = totals ? computeDeclaredOutputTotals(y, tEval) : Vector(0);

    Index profile = 0, total = 0;
    for (auto const &o : problem->outputs())
    {
        if (o.kind == OutputKind::Total)
        {
            file.AppendToTimeSeries(problem->outputGroupName(), o.name, sums(total++), tIndex);
            continue;
        }
        if (!profiles)
            continue;
        const Vector row = values.row(profile++).transpose();
        file.AppendValues(problem->outputGroupName(), tIndex, o.name,
                          std::vector<double>(row.data(), row.data() + row.size()));
    }
}

void SystemSolver::WriteTimeslice(double tLabel, Time tEval)
{
	size_t tIndex = nc_output.AddTimeSlice(tLabel);

	if (postprocessor)
		postprocessor->computeUStar(y);

	for (Index i = 0; i < nVars; ++i)
	{
		nc_output.AppendToGroup<DGSoln::DGApprox>(problem->getVariableName(i), tIndex, {{"u", y.u(i)}, {"q", y.q(i)}, {"sigma", y.sigma(i)}});
		if (postprocessor)
			nc_output.AppendToGroup<DGSoln::DGApprox>(problem->getVariableName(i), tIndex,
													  "u_star", postprocessor->uStar(i));
	}

	for (Index i = 0; i < nAux; ++i)
	{
		nc_output.AppendToVariable(problem->getAuxVarName(i), y.Aux(i), tIndex);
	}

	for (Index i = 0; i < nScalars; ++i)
		nc_output.AppendToTimeSeries(problem->getScalarName(i), y.Scalar(i), tIndex);

	writeFieldTimeslice(nc_output, tIndex, tEval);
	writeModelTimeslice(tIndex, tEval);
	writeDeclaredOutputs(nc_output, tIndex, tEval);

	const ScopedOutputSlice slice(problem, nc_output.OutputGrid(), tEval);
	problem->writeDiagnostics(y, dydt, tEval, nc_output, tIndex);
}

// The objectives, their gradients and their adjoint states, at the end of a run
// that solved the adjoint. See WriteAdjoints in docs/adjoints.rst for the layout.
void SystemSolver::WriteAdjoints()
{
	const Index ng = adjointProblem->getNg();
	const Index np = adjointProblem->getNp();
	const Index npInternal = adjointProblem->getNpInternal();
	const bool spatial = adjointProblem->areParametersSpatial();
	const Index nPoints = static_cast<Index>(nCells * (k + 1));

	nc_output.AddScalarVariable("ng", "", "", ng);
	nc_output.AddScalarVariable("np", "", "", np);
	nc_output.AddScalarVariable("np_boundary", "", "", adjointProblem->getNpBoundary());

	// The objective G_p differentiates, which under the superconvergent scheme is
	// the u*-based one.
	if (superconvergent)
		postprocessor->computeUStar(y);

	const std::vector<Position> nodes = y.getPoints();
	for (Index i = 0; i < ng; ++i)
	{
		const std::string Gi = "G" + std::to_string(i);
		nc_output.AddScalarVariable(Gi, "G function", "", objectiveValue(*adjointProblem, i, y, jt));
		nc_output.AddGroup(Gi + "_p", "Gradients of G using adjoint state method");
		nc_output.AddGroup(Gi + "_boundary", "Gradients of G on boundary using adjoint state method");

		// With spatial parameters a gradient is one value per node, so each
		// parameter is an array on the nodes rather than a scalar.
		auto column = [&](Index j)
		{
			std::vector<double> out(nPoints);
			for (Index m = 0; m < nPoints; ++m)
				out[m] = G_p(i * nPoints + m, j);
			return out;
		};
		if (spatial)
		{
			nc_output.AddArray(Gi + "_p", "x", "Node positions", "node", nodes);
			nc_output.AddArray(Gi + "_boundary", "x", "Node positions", "node", nodes);
		}
		for (Index j = 0; j < npInternal; ++j)
		{
			if (spatial)
				nc_output.AddArray(Gi + "_p", adjointProblem->getName(j),
								   "Gradient of G with respect to the parameter at each node", "node",
								   column(j));
			else
				nc_output.AddScalarVariable(Gi + "_p", adjointProblem->getName(j), "", "", G_p(i, j));
		}
		for (Index j = 0; j < adjointProblem->getNpBoundary(); ++j)
		{
			const std::string name = "p" + std::to_string(j);
			if (spatial)
				nc_output.AddArray(Gi + "_boundary", name, "Gradient of G at each node", "node",
								   column(j + npInternal));
			else
				nc_output.AddScalarVariable(Gi + "_boundary", name, "", "", G_p(i, j + npInternal));
		}

		// The adjoint state, beside the solution it is the adjoint of: in each
		// variable's group, and beside each auxiliary variable and field DOF.
		AdjointSolution const *z = adjointSolution(i, y);
		if (z == nullptr)
			continue;

		std::vector<double> zMem(y.getDoF(), 0.0);
		DGSoln zh(nVars, grid, k, zMem.data(), nScalars, nAux, nField);
		for (Index c = 0; c < static_cast<Index>(nCells); ++c)
			std::copy(z->squ[c].data(), z->squ[c].data() + localDOF, zMem.data() + c * localDOF);
		for (Index v = 0; v < nVars; ++v)
			zh.lambda(v) = z->lambda.segment(v * (nCells + 1), nCells + 1);
		for (Index f = 0; f < nField; ++f)
			zh.Field(f) = z->field(f);

		const std::string zi = "z" + std::to_string(i);
		const std::string about = "Adjoint state of " + Gi + ", ";
		for (Index v = 0; v < nVars; ++v)
		{
			const std::string group = problem->getVariableName(v);
			nc_output.AddProfile(group, zi + "_u", about + "u row", "", zh.u(v));
			nc_output.AddProfile(group, zi + "_q", about + "q row", "", zh.q(v));
			nc_output.AddProfile(group, zi + "_sigma", about + "sigma row", "", zh.sigma(v));
		}
		for (Index a = 0; a < nAux; ++a)
			nc_output.AddProfile("", problem->getAuxVarName(a) + "_" + zi, about + "auxiliary row", "",
								 zh.Aux(a));
		if (fieldModel)
		{
			FieldModelSpec const &fspec = fieldModel->getSpec();
			for (Index f = 0; f < nField; ++f)
				nc_output.AddScalarVariable(fspec.name, fspec.dofs[f].name + "_" + zi,
											about + "field row", "", z->field(f));
		}
	}
}

void SystemSolver::WriteRestartFile(std::string const &fname, N_Vector const &Y, N_Vector const &dYdt, size_t nOut)
{
	restart_file.Open(fname);

	// Include profiles for debugging, on the output grid -- from outputGridFor,
	// which is the one authority on those points. This had a second copy of the
	// arithmetic, and the two agreed for every nOut but one: at nOut == 1 the
	// formula is 0 * (b - a) / 0, so every point came out NaN and the first
	// profile write threw "Evaluation outside of grid". A run configured with a
	// single output point therefore died at its restart write, with a message
	// about the solution rather than about the grid. Both callers take the
	// points from one function now, which is what the geometry plan's AtOutput
	// comment already claimed.
	//
	// The argument now says the same thing as the member, as initialiseNetCDF's
	// does, so it is checked rather than trusted: a caller that disagreed would
	// get a restart file whose profiles were on points the run never announced.
	if (static_cast<int>(nOut) != this->nOut)
		throw std::logic_error("WriteRestartFile was given " + std::to_string(nOut) +
							   " output points but the solver is configured for " +
							   std::to_string(this->nOut) +
							   "; the announced output grid is built from the latter");
	restart_file.SetOutputGrid(outputGridFor(grid));

	restart_file.StoreGridInfo(grid, k);

	restart_file.AddScalarVariable("nVariables", "Number of independent variables", "", static_cast<double>(nVars));

	if (postprocessor)
		postprocessor->computeUStar(y);

	for (Index i = 0; i < nVars; ++i)
	{
		restart_file.AddGroup(problem->getVariableName(i), problem->getVariableDescription(i));
		restart_file.AddVariable(problem->getVariableName(i), "u", "Value", problem->getVariableUnits(i), y.u(i));
		// No units on q or sigma, for the reason given in initialiseNetCDF.
		restart_file.AddVariable(problem->getVariableName(i), "q", "Derivative", "", y.q(i));
		restart_file.AddVariable(problem->getVariableName(i), "sigma", "Flux", "", y.sigma(i));
		if (postprocessor)
			restart_file.AddVariable(problem->getVariableName(i), "u_star",
									 "Postprocessed value", problem->getVariableUnits(i),
									 postprocessor->uStar(i));
	}

	for (Index i = 0; i < nScalars; ++i)
	{
		restart_file.AddTimeSeries(problem->getScalarName(i), problem->getScalarDescription(i), problem->getScalarUnits(i), y.Scalar(i));
	}

	for (Index i = 0; i < nAux; ++i)
	{
		restart_file.AddVariable(problem->getAuxVarName(i), problem->getAuxDescription(i), problem->getAuxUnits(i), y.Aux(i));
	}

	// `tret`, not the member `t`: t is set to t0 by setInitialConditions and
	// nothing in the time loop moves it, whereas the state being written here is
	// the one the run *ended* at. Geometry is a function of (psi, x, t), so the
	// two choices differ for any model with explicit time dependence. tret is
	// initialised to t0 in initialize(), so the steady-state path -- which never
	// enters the time loop and freezes time-dependent data at t_initial -- gets
	// the time it means.
	initialiseFieldOutput(restart_file, tret);

	// Save N_Vector directly
	NcGroup RestartGroup = restart_file.CreateGroup("RestartData", "Restart group");

	// Asked of the DGSoln rather than open-coded, which is what this line used to
	// be. There were three copies of this formula -- here, the N_VNew_Serial in
	// Solver.cpp and the read-side consistency check in MaNTA.cpp -- and a field
	// model lengthens the vector, so a copy that did not know about nField wrote
	// a *short* file: psi dropped, and an nDOF recorded that matches the
	// uncoupled formula, so the truncated file would read back as consistent.
	// Under-writing rather than overrunning is what makes that silent. The
	// solver's own `y` maps the vector being written, so it is the authority on
	// how long it is; there is now one fewer place for the two to disagree.
	const size_t nDOF = y.getDoF();
	NcDim yDim = RestartGroup.addDim("nDOF", nDOF);
	RestartGroup.addVar("nVars", netCDF::NcInt()).putVar(&nVars);
	RestartGroup.addVar("nAux", netCDF::NcInt()).putVar(&nAux);
	RestartGroup.addVar("nScalars", netCDF::NcInt()).putVar(&nScalars);

	// psi has been *in* Y since the DoF accounting above stopped being open-coded
	// -- what was missing was any record of how much of Y it is. Without this the
	// reader has to infer nField by subtracting the uncoupled formula from nDOF,
	// which is exactly the arithmetic that was wrong in three places; and a file
	// written with a field model would read back into a solver configured without
	// one as a length mismatch blamed on nVars/nAux/nScalars. Written
	// unconditionally, so an uncoupled restart file says nField = 0 rather than
	// leaving a reader to distinguish "no field" from "old file".
	RestartGroup.addVar("nField", netCDF::NcInt()).putVar(&nField);

	RestartGroup.addVar("Y", netCDF::NcDouble(), yDim).putVar({0}, {nDOF}, N_VGetArrayPointer(Y));
	RestartGroup.addVar("dYdt", netCDF::NcDouble(), yDim).putVar({0}, {nDOF}, N_VGetArrayPointer(dYdt));

	restart_file.Close();
}
