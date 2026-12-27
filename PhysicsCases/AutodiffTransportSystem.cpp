#include "AutodiffTransportSystem.hpp"
#include "PyIntegrator.hpp"
#include <autodiff/forward/dual.hpp>
#include <iostream>
#include <filesystem>
#include <string>

SystemSpec AutodiffTransportSystem::withBoundaryConfig(SystemSpec spec, toml::value const &config)
{
	if (config.count("AutodiffTransportSystem") != 1)
		return spec;

	auto const &InternalConfig = config.at("AutodiffTransportSystem");

	auto kind = [](bool dirichlet)
	{ return dirichlet ? BoundaryKind::Dirichlet : BoundaryKind::Neumann; };

	if (InternalConfig.contains("isUpperDirichlet"))
	{
		const auto upper = kind(toml::find<bool>(InternalConfig, "isUpperDirichlet"));
		for (auto &v : spec.variables)
			v.upper = upper;
	}

	if (InternalConfig.contains("isLowerDirichlet"))
	{
		const auto lower = kind(toml::find<bool>(InternalConfig, "isLowerDirichlet"));
		for (auto &v : spec.variables)
			v.lower = lower;
	}

	return spec;
}

AutodiffTransportSystem::AutodiffTransportSystem(toml::value const &config, Grid const &grid, SystemSpec spec)
	: TransportSystem(withBoundaryConfig(std::move(spec), config))
{
	if (config.count("AutodiffTransportSystem") == 1)
	{
		auto const &InternalConfig = config.at("AutodiffTransportSystem");

		xL = grid.lowerBoundary();
		xR = grid.upperBoundary();

		std::vector<double> InitialHeights_v = toml::find<std::vector<double>>(InternalConfig, "InitialHeights");
		InitialHeights = VectorWrapper(InitialHeights_v.data(), nVars);

		std::vector<std::string> profile = toml::find<std::vector<std::string>>(InternalConfig, "InitialProfile");

		for (auto &p : profile)
		{
			InitialProfile.push_back(InitialProfiles[p]);
		}

		uL = toml::find<std::vector<double>>(InternalConfig, "uL");
		uR = toml::find<std::vector<double>>(InternalConfig, "uR");
	}
}

Value AutodiffTransportSystem::SigmaFn(Index i, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector geom(s.geom());

	return Flux(i, u, q, geom, x, t).val;
}

Value AutodiffTransportSystem::Sources(Index i, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector Scalar(s.scalars());
	RealVector geom(s.geom());
	RealVector udot(s.udot());

	return Source(i, u, q, sigma, phi, Scalar, geom, udot, x, t).val;
}

// We need derivatives of the flux functions
void AutodiffTransportSystem::dSigmaFn_du(Index i, VectorRef grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector geom(s.geom());

	Real uout;

	autodiff::gradient([this, i](RealVector uD, RealVector qD, RealVector geomD, Position X, Time T)
					   { return this->Flux(i, uD, qD, geomD, X, T); }, wrt(u), at(u, q, geom, x, t), uout, grad);
}

void AutodiffTransportSystem::dSigmaFn_dq(Index i, VectorRef grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector geom(s.geom());

	Real uout;

	autodiff::gradient([this, i](RealVector uD, RealVector qD, RealVector geomD, Position X, Time T)
					   { return this->Flux(i, uD, qD, geomD, X, T); }, wrt(q), at(u, q, geom, x, t), uout, grad);
}

void AutodiffTransportSystem::dSigmaFn_dGeometry(Index i, VectorRef grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector geom(s.geom());

	Real uout;

	autodiff::gradient([this, i](RealVector uD, RealVector qD, RealVector geomD, Position X, Time T)
					   { return this->Flux(i, uD, qD, geomD, X, T); }, wrt(geom), at(u, q, geom, x, t), uout, grad);
}

// and for the sources
void AutodiffTransportSystem::dSources_du(Index i, VectorRef grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector Scalar(s.scalars());
	RealVector geom(s.geom());
	RealVector udot(s.udot());

	Real uout;

	gradient([this, i](RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector ScalarD, RealVector geomD, RealVector udotD, Position X, Time T)
			 { return this->Source(i, uD, qD, sD, phiD, ScalarD, geomD, udotD, X, T); },
			 wrt(u), at(u, q, sigma, phi, Scalar, geom, udot, x, t), uout, grad);
}

void AutodiffTransportSystem::dSources_dq(Index i, VectorRef grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector Scalar(s.scalars());
	RealVector geom(s.geom());
	RealVector udot(s.udot());

	Real uout;

	gradient([this, i](RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector ScalarD, RealVector geomD, RealVector udotD, Position X, Time T)
			 { return this->Source(i, uD, qD, sD, phiD, ScalarD, geomD, udotD, X, T); },
			 wrt(q), at(u, q, sigma, phi, Scalar, geom, udot, x, t), uout, grad);
}

void AutodiffTransportSystem::dSources_dsigma(Index i, VectorRef grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector Scalar(s.scalars());
	RealVector geom(s.geom());
	RealVector udot(s.udot());

	Real uout;

	gradient([this, i](RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector ScalarD, RealVector geomD, RealVector udotD, Position X, Time T)
			 { return this->Source(i, uD, qD, sD, phiD, ScalarD, geomD, udotD, X, T); },
			 wrt(sigma), at(u, q, sigma, phi, Scalar, geom, udot, x, t), uout, grad);

	// d/d(sigma_hat) above; the Jacobian's column is the stored sigma = -sigma_hat.
	grad = -grad;
}

void AutodiffTransportSystem::dSources_dPhi(Index i, VectorRef grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector Scalar(s.scalars());
	RealVector geom(s.geom());
	RealVector udot(s.udot());
	// phi.resize(nVars);
	Real uout;

	gradient([this, i](RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector ScalarD, RealVector geomD, RealVector udotD, Position X, Time T)
			 { return this->Source(i, uD, qD, sD, phiD, ScalarD, geomD, udotD, X, T); },
			 wrt(phi), at(u, q, sigma, phi, Scalar, geom, udot, x, t), uout, grad);
}

void AutodiffTransportSystem::dSources_dScalars(Index i, VectorRef grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector Scalar(s.scalars());
	RealVector geom(s.geom());
	RealVector udot(s.udot());

	Real uout;

	gradient([this, i](RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector ScalarD, RealVector geomD, RealVector udotD, Position X, Time T)
			 { return this->Source(i, uD, qD, sD, phiD, ScalarD, geomD, udotD, X, T); },
			 wrt(Scalar), at(u, q, sigma, phi, Scalar, geom, udot, x, t), uout, grad);
}

void AutodiffTransportSystem::dSources_dGeometry(Index i, VectorRef grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector Scalar(s.scalars());
	RealVector geom(s.geom());
	RealVector udot(s.udot());

	Real uout;

	gradient([this, i](RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector ScalarD, RealVector geomD, RealVector udotD, Position X, Time T)
			 { return this->Source(i, uD, qD, sD, phiD, ScalarD, geomD, udotD, X, T); },
			 wrt(geom), at(u, q, sigma, phi, Scalar, geom, udot, x, t), uout, grad);
}

// The new one. Identical to dSources_du but for `wrt`, which is the whole point
// of routing every source derivative through the same overload: a case that
// writes `udot(j)` into its Source gets this block for free and by construction
// consistent with the value, and a case that does not gets an identically zero
// one from the same mechanism.
void AutodiffTransportSystem::dSources_dudot(Index i, VectorRef grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector Scalar(s.scalars());
	RealVector geom(s.geom());
	RealVector udot(s.udot());

	Real uout;

	gradient([this, i](RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector ScalarD, RealVector geomD, RealVector udotD, Position X, Time T)
			 { return this->Source(i, uD, qD, sD, phiD, ScalarD, geomD, udotD, X, T); },
			 wrt(udot), at(u, q, sigma, phi, Scalar, geom, udot, x, t), uout, grad);
}

// Through the *geometry-aware* Flux overload, like every other hook here.
//
// This differentiated the 4-arg one until the adjoint learned about the field
// coupling, and the difference was not academic. The 4-arg overload is the
// mandatory pure virtual, so a geometry-dependent case is forced to write some
// body for it to compile at all; whatever that stand-in computes is what this
// function would have differentiated, rather than the real flux. dSigmaFn_dp
// feeds F_p in computeAdjointGradients, so the symptom would have been a wrong
// gradient beside a perfectly good G -- the one failure shape the adjoint has
// nothing to report it with.
void AutodiffTransportSystem::dSigmaFn_dp(Index i, Index pIndex, Value &grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector geom(s.geom());
	// make sure all gradients are zero
	Real p = getPval(pIndex);

	grad = autodiff::derivative(
		[this, i, pIndex](Real p, RealVector uD, RealVector qD, RealVector geomD, Position X, Time T)
		{
			setPval(pIndex, p);
			return Flux(i, uD, qD, geomD, X, T);
		},
		wrt(p), at(p, u, q, geom, x, t));

	clearGradients();
}

// The same fix as dSigmaFn_dp above, for Source: the 9-arg geometry-aware
// overload, not the 8-arg one every geometry-dependent case would only have
// written to satisfy the compiler.
void AutodiffTransportSystem::dSources_dp(Index i, Index pIndex, Value &grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector Scalar(s.scalars());
	RealVector geom(s.geom());
	RealVector udot(s.udot());

	Real p = getPval(pIndex);

	grad = autodiff::derivative(
		[this, i, pIndex](Real p, RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector ScalarD, RealVector geomD, RealVector udotD, Position X, Time T)
		{
			setPval(pIndex, p);
			Real S = Source(i, uD, qD, sD, phiD, ScalarD, geomD, udotD, X, T);
			return S;
		},
		wrt(p), at(p, u, q, sigma, phi, Scalar, geom, udot, x, t));

	// make sure all gradients are zero
	clearGradients();
}

// The same again for the auxiliary equations, on the geometry-aware GFunc.
// AdjointProblem::ComputePhysicsDerivatives asks for dAux_dp for every aux
// variable whatever it reads, so without this an autodiff case with any
// auxiliary variable could not compute a gradient at all.
void AutodiffTransportSystem::dAuxG_dp(Index i, Index pIndex, Value &grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector geom(s.geom());

	Real p = getPval(pIndex);

	grad = autodiff::derivative(
		[this, i, pIndex](Real p, RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector geomD, Position X, Time T)
		{
			setPval(pIndex, p);
			return GFunc(i, uD, qD, sD, phiD, geomD, X, T);
		},
		wrt(p), at(p, u, q, sigma, phi, geom, x, t));

	clearGradients();
}

Value AutodiffTransportSystem::AuxG(Index i, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector geom(s.geom());

	return GFunc(i, u, q, sigma, phi, geom, x, t).val;
}

void AutodiffTransportSystem::AuxGPrime(Index i, State &out, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector geom(s.geom());

	Real uout;

	autodiff::gradient([this, i](RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector geomD, Position X, Time T)
					   { return this->GFunc(i, uD, qD, sD, phiD, geomD, X, T); }, wrt(u), at(u, q, sigma, phi, geom, x, t), uout, out.u());

	autodiff::gradient([this, i](RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector geomD, Position X, Time T)
					   { return this->GFunc(i, uD, qD, sD, phiD, geomD, X, T); }, wrt(q), at(u, q, sigma, phi, geom, x, t), uout, out.q());

	autodiff::gradient([this, i](RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector geomD, Position X, Time T)
					   { return this->GFunc(i, uD, qD, sD, phiD, geomD, X, T); }, wrt(sigma), at(u, q, sigma, phi, geom, x, t), uout, out.sigma());
	// As in dSources_dsigma: d/d(stored sigma) = -d/d(sigma_hat).
	out.sigma() = -out.sigma();

	autodiff::gradient([this, i](RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector geomD, Position X, Time T)
					   { return this->GFunc(i, uD, qD, sD, phiD, geomD, X, T); }, wrt(phi), at(u, q, sigma, phi, geom, x, t), uout, out.phi());
}

void AutodiffTransportSystem::dAuxG_dGeometry(Index i, VectorRef grad, const State &s, Position x, Time t)
{
	RealVector u(s.u());
	RealVector q(s.q());
	RealVector sigma = physicalFlux(s);
	RealVector phi(s.phi());
	RealVector geom(s.geom());

	Real uout;

	autodiff::gradient([this, i](RealVector uD, RealVector qD, RealVector sD, RealVector phiD, RealVector geomD, Position X, Time T)
					   { return this->GFunc(i, uD, qD, sD, phiD, geomD, X, T); }, wrt(geom), at(u, q, sigma, phi, geom, x, t), uout, grad);
}

// and initial conditions for u & q
Value AutodiffTransportSystem::InitialValue(Index i, Position x) const
{
	if (loadInitialConditionsFromFile)
	{
		return (*NcFileInitialValues[i])(x);
	}
	else
	{
		return InitialFunction(i, x, 0.0).val.val;
	}
}

Value AutodiffTransportSystem::InitialDerivative(Index i, Position x) const
{
	if (loadInitialConditionsFromFile)
	{
		return (*NcFileInitialValues[i]).prime(x);
	}
	else
	{
		Real2nd pos = x;
		Real2nd t = 0.0;
		auto InitialValueFn = [this](Index j, Real2nd X, Real2nd T)
		{
			return InitialFunction(j, X, T);
		};
		double deriv = derivative(InitialValueFn, wrt(pos), at(i, pos, t));
		return deriv;
	}
}

Real2nd AutodiffTransportSystem::InitialFunction(Index i, Real2nd x, Real2nd t) const
{
	Real2nd a, b, c, d;
	Real2nd u = 0;
	Real2nd v = 0;
	Real2nd xMid = 0.5 * (xR + xL);
	double u_L = uL[i];
	double u_R = uR[i];
	double m = (u_L - u_R) / (xL - xR);
	double shape = 5; // 10 / (xR - xL) * ::log(10);

	switch (InitialProfile[i])
	{
	case ProfileType::Gaussian:
		u = u_L + InitialHeights[i] * (exp(-(x - xMid) * (x - xMid) * shape) - exp(-(xL - xMid) * (xL - xMid) * shape));
		break;
	case ProfileType::Cosine:
		u = u_L + m * (x - xL) + InitialHeights[i] * cos(M_PI * (x - xMid) / (xR - xL));
		break;
	case ProfileType::CosineSquared:
		v = cos(M_PI * (x - xMid) / (xR - xL));
		u = u_L + m * (x - xL) + InitialHeights[i] * v * v;
		break;
	case ProfileType::Uniform:
		u = InitialHeights[i];
		break;
	case ProfileType::Linear:
		u = u_L + m * (x - xL);
		break;
	default:
		break;
	};
	return u;
}

void AutodiffTransportSystem::LoadDataToSpline(const std::string &file)
{
	try
	{
		data_file.open(file, netCDF::NcFile::FileMode::read);
	}
	catch (...)
	{
		std::string msg = "Failed to open netCDF file at: " + std::string(std::filesystem::absolute(std::filesystem::path(file)));
		throw std::runtime_error(msg);
	}

	auto x_dim = data_file.getDim("x");
	auto t_dim = data_file.getDim("t");
	auto nPoints = x_dim.getSize();
	auto nTime = t_dim.getSize();

	std::vector<double> x(nPoints);
	data_file.getVar("x").getVar(x.data());
	double h = x[1] - x[0];

	std::vector<double> temp(nPoints);
	std::vector<double> temp_deriv(nPoints);
	netCDF::NcGroup tempGroup;

	std::vector<size_t> start = {nTime - 1, 0};
	std::vector<size_t> count = {1, nPoints};

	for (Index i = 0; i < nVars; ++i)
	{
		// getVariableName(i), not "Var" + i: this reads back a file MaNTA wrote,
		// and NetCDFIO names those groups after the case's own variables. The
		// literal only worked while every case used the placeholder names.
		tempGroup = data_file.getGroup(getVariableName(i));
		if (tempGroup.isNull())
			throw std::runtime_error(
				"Initial-condition file " + file + " has no group '" + getVariableName(i) +
				"'. A file written before this case's variables were named will use the "
				"old names; regenerate it, or rename the groups.");

		tempGroup.getVar("u").getVar(start, count, temp.data());
		tempGroup.getVar("q").getVar(start, count, temp_deriv.data());
		NcFileInitialValues.push_back(std::make_unique<spline>(temp.begin(), temp.end(), x[0], h, temp_deriv.front(), temp_deriv.back()));

		NcFileInitialDerivatives.push_back(std::make_unique<spline>(temp_deriv.begin(), temp_deriv.end(), x[0], h));
	}
	for (Index i = 0; i < nAux; ++i)
	{
		data_file.getVar("AuxVariable" + std::to_string(i)).getVar(start, count, temp.data());
		NcFileInitialAuxValue.push_back(std::make_unique<spline>(temp.begin(), temp.end(), x[0], h));
	}
	data_file.close();
}

Real2nd AutodiffTransportSystem::MMS_Solution(Index i, Real2nd x, Real2nd t)
{
	Real2nd tfac = growth * tanh(growth_rate * t);
	Real2nd S = (1 + tfac) * InitialFunction(i, x, 0.0);
	return S;
}

// See the declaration. Everything is evaluated through the overloads the solver
// evaluates: a geometry-dependent case is forced to give the geometry-blind Flux
// some body to compile, and a source differentiated from that stand-in converges
// at the right rate to the wrong function.
Value AutodiffTransportSystem::MMS_Source(Index i, Position x, Time t)
{
	if (nScalars > 0)
		throw std::logic_error("MMS_Source cannot evaluate Source for a case with global scalars: "
							   "there is no manufactured value for them.");

	Real2nd xval = x;
	Real2nd tval = t;

	RealVector u(nVars), q(nVars), udot(nVars);
	Values d2udx2(nVars);
	for (Index j = 0; j < nVars; ++j)
	{
		auto solution = [this, j](Real2nd X, Real2nd T) -> Real2nd
		{ return this->MMS_Solution(j, X, T); };
		auto [uval, qval, d2udx2val] = derivatives(solution, wrt(xval, xval), at(xval, tval));
		u(j) = uval;
		q(j) = qval;
		d2udx2(j) = d2udx2val;
		udot(j) = derivative(solution, wrt(tval), at(xval, tval));
	}

	const Index nGeom = static_cast<Index>(MMS_Geometry(xval, tval).size());
	if (nGeom == 0 && spec().readsGeometry)
		throw std::logic_error("This case declares readsGeometry, so MMS_Source needs the geometry of its "
							   "manufactured solution: override MMS_Geometry.");
	RealVector geom(nGeom);
	Values dgeom_dx(nGeom);
	for (Index g = 0; g < nGeom; ++g)
	{
		auto slot = [this, g](Real2nd X, Real2nd T) -> Real2nd
		{ return this->MMS_Geometry(X, T)(g); };
		const auto dg = derivatives(slot, wrt(xval), at(xval, tval));
		geom(g) = dg[0];
		dgeom_dx(g) = dg[1];
	}

	// d/dx of sigma_hat_i along the solution, by the chain rule.
	Real xreal = x;
	auto flux = [this, i, t](RealVector uD, RealVector qD, RealVector geomD, Real X) -> Real
	{ return this->Flux(i, uD, qD, geomD, X, t); };

	Real F;
	Vector dF_du(nVars), dF_dq(nVars), dF_dgeom(nGeom);
	gradient(flux, wrt(u), at(u, q, geom, xreal), F, dF_du);
	gradient(flux, wrt(q), at(u, q, geom, xreal), F, dF_dq);
	if (nGeom > 0)
		gradient(flux, wrt(geom), at(u, q, geom, xreal), F, dF_dgeom);
	const double dF_dx = derivative(flux, wrt(xreal), at(u, q, geom, xreal));

	double dSigma_dx = dF_dx + dF_dgeom.dot(dgeom_dx);
	for (Index j = 0; j < nVars; ++j)
		dSigma_dx += dF_du(j) * q(j).val + dF_dq(j) * d2udx2(j);

	// Source sees each variable's own flux in its slot of sigma.
	RealVector sigma(nVars);
	for (Index j = 0; j < nVars; ++j)
		sigma(j) = Flux(j, u, q, geom, xreal, t);

	RealVector phi(nAux);
	for (Index j = 0; j < nAux; ++j)
		phi(j) = InitialAuxValue(j, x, t);

	const RealVector scalars(0);
	const double S = Source(i, u, q, sigma, phi, scalars, geom, udot, xreal, t).val;

	return aFn(i, x) * udot(i).val - dSigma_dx - S;
}

// The t0 slice of each diagnostic is the same function of the state as every
// slice writeDiagnostics appends: the auxiliary and scalar residuals at the
// initial condition, not the initial values of the variables they constrain.
// Called without a state -- directly, not through initialiseDiagnosticsAt --
// there is no residual to take, and the initial values are what is left.
void AutodiffTransportSystem::initialiseDiagnostics(NetCDFIO &nc)
{
	InitialDiagnosticState const &initial = initialDiagnosticState();

	if (nAux > 0)
	{
		nc.AddGroup("AuxG", "Auxiliary functions");
		for (Index i = 0; i < nAux; ++i)
		{
			if (initial.y)
				nc.AddVariable("AuxG", "Aux" + std::to_string(i), "Auxiliary function", "-",
							   [this, i, &initial](double x)
							   {  State s = initial.y->eval(x);
								  fillGeometry(s, *initial.y, x, initial.t);
								  return this->AuxG(i, s, x, initial.t); });
			else
				nc.AddVariable("AuxG", "Aux" + std::to_string(i), "Auxiliary function", "-", [this, i](double x)
							   { return this->InitialAuxValue(i, x); });
		}
	}

	if (nScalars > 0)
	{
		nc.AddGroup("ScalarG", "Scalar functions");
		for (Index i = 0; i < nScalars; ++i)
		{
			double value = InitialScalarValue(i);
			if (initial.y)
			{
				// nodalStates, not evalOnNodes: the basis nodes *with the
				// geometry there*, which is what the residual's
				// scalarStatesAt hands ScalarG. A bare evalOnNodes carries no
				// geometry rows, so a constraint reading State::geom(i) read
				// off the end of an empty matrix. The dot state matches the
				// residual too, which fills no geometry into it.
				const GlobalState states = nodalStates(*initial.y, initial.t);
				const GlobalState states_dt = initial.dydt->evalOnNodes();
				const Grid &grid = initial.y->getGrid();
				const Vector &weights = m_integrator.integrationWeights(initial.y->getBasis(), grid);
				const Matrix &phiBoundary = m_integrator.phiBoundary(initial.y->getBasis(), grid);
				value = ScalarG(i, states, states_dt, initial.y->getPoints(), weights, phiBoundary, initial.t);
			}
			nc.AddTimeSeries("ScalarG", "ScalarG" + std::to_string(i), "Scalar function", "-", value);
		}
	}

	if (useMMS)
	{
		nc.AddGroup("MMSSource", "MMS sources");
		for (Index i = 0; i < nVars; ++i)
			nc.AddVariable("MMSSource", "Var" + std::to_string(i), "MMS source", "-", [this, i, &initial](double x)
						   { return this->MMS_Source(i, x, initial.t); });
	}
}

void AutodiffTransportSystem::writeDiagnostics(DGSoln const &y, DGSoln const &dydt, Time t, NetCDFIO &nc, size_t tIndex)
{
	if (nAux > 0)
	{
		for (Index i = 0; i < nAux; ++i)
			nc.AppendToGroup("AuxG", tIndex, "Aux" + std::to_string(i), [this, i, &y, &t](double x)
							 {  State s = y.eval(x);
								fillGeometry(s, y, x, t);
								return this->AuxG(i, s, x, t); });
	}

	if (nScalars > 0)
	{
		// Sampled once for all the scalars, as the residual does.
		const GlobalState states = nodalStates(y, t);
		const GlobalState states_dt = dydt.evalOnNodes();
		const Grid &grid = y.getGrid();
		const Vector &weights = m_integrator.integrationWeights(y.getBasis(), grid);
		const Matrix &phiBoundary = m_integrator.phiBoundary(y.getBasis(), grid);

		for (Index i = 0; i < nScalars; ++i)
			nc.AppendToTimeSeries("ScalarG", "ScalarG" + std::to_string(i),
								  ScalarG(i, states, states_dt, y.getPoints(), weights, phiBoundary, t),
								  tIndex);
	}

	if (useMMS)
	{
		for (Index i = 0; i < nVars; ++i)
			nc.AppendToGroup("MMSSource", tIndex, "Var" + std::to_string(i), [this, i, t](double x)
							 { return this->MMS_Source(i, x, t); });
	}
}
