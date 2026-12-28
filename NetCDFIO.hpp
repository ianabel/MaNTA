#ifndef NETCDFIO_HPP
#define NETCDFIO_HPP

#include <netcdf>
#include <string>
#include <vector>
#include <utility>

// netCDF's own fill for a double, which a reader already knows to treat as
// "no value here". Named so that the one place MaNTA writes it deliberately --
// a geometry source that could not serve the output grid -- says what it means
// without every caller reaching for the C header.

#include "gridStructures.hpp"

/*
 * Class for storing MaNTA run details in a NetCDF file.
 */

class NetCDFIO
{
public:
	NetCDFIO();
	~NetCDFIO();
	void Open(const std::string &file);
	void Close();
	void AddScalarVariable(std::string name, std::string description, std::string units, double value);
	void AddScalarVariable(std::string groupName, std::string name, std::string description, std::string units, double value);
	void AddTextVariable(std::string name, std::string description, std::string units, std::string text);

	void SetOutputGrid(std::vector<double> const &gridpoints);
	std::vector<double> const &OutputGrid() const { return gridpoints; }

	// A variable of a group on the output grid, its first slice given as values
	// at the OutputGrid() points rather than as a function of x; and a later
	// slice of the same. For values computed for all the points at once.
	void AddValues(std::string const &groupName, std::string const &name, std::string const &description,
				   std::string const &units, std::vector<double> const &values);
	void AppendValues(std::string const &groupName, size_t tIndex, std::string const &name,
					  std::vector<double> const &values);

	void AddTimeSeries(std::string name, std::string description, std::string units, double initialValue);
	void AddTimeSeries(std::string groupName, std::string name, std::string description, std::string units, double initialValue);

	template <typename T>
	void AddVariable(std::string name, std::string description, std::string units, T const &initialValue)
	{
		netCDF::NcVar newvar = data_file.addVar(name, netCDF::NcDouble(), {TimeDim, SpaceDim});
		newvar.putAtt("description", description);
		if (units != "")
			newvar.putAtt("units", units);
		std::vector<double> gridValues;
		gridValues.resize(gridpoints.size());
		for (size_t i = 0; i < gridpoints.size(); ++i)
			gridValues[i] = initialValue(gridpoints[i]);

		newvar.putVar({0, 0}, {1, gridpoints.size()}, gridValues.data());
	}

	template <typename T>
	void AddVariable(std::string groupName, std::string name, std::string description, std::string units, T const &initialValue)
	{
		netCDF::NcGroup group = data_file.getGroup(groupName);
		netCDF::NcVar newvar = group.addVar(name, netCDF::NcDouble(), {TimeDim, SpaceDim});
		newvar.putAtt("description", description);
		if (units != "")
			newvar.putAtt("units", units);
		std::vector<double> gridValues;
		gridValues.resize(gridpoints.size());
		for (size_t i = 0; i < gridpoints.size(); ++i)
			gridValues[i] = initialValue(gridpoints[i]);

		newvar.putVar({0, 0}, {1, gridpoints.size()}, gridValues.data());
	}

	// A profile on the output grid with no time dimension, for a quantity a run
	// defines once, at its end. An empty groupName is the file's root.
	template <typename T>
	void AddProfile(std::string const &groupName, std::string const &name, std::string const &description,
					std::string const &units, T const &f)
	{
		netCDF::NcGroup group = groupName.empty() ? netCDF::NcGroup(data_file) : data_file.getGroup(groupName);
		netCDF::NcVar newvar = group.addVar(name, netCDF::NcDouble(), SpaceDim);
		newvar.putAtt("description", description);
		if (units != "")
			newvar.putAtt("units", units);
		std::vector<double> values(gridpoints.size());
		for (size_t i = 0; i < gridpoints.size(); ++i)
			values[i] = f(gridpoints[i]);
		newvar.putVar(values.data());
	}

	// Values on a dimension of the group's own, created on first use with the
	// length of the first array put on it. For quantities that live on the
	// solver's nodes rather than on the output grid.
	void AddArray(std::string const &groupName, std::string const &name, std::string const &description,
				  std::string const &dimName, std::vector<double> const &values);

	void AddGroup(std::string name, std::string description);

	netCDF::NcGroup CreateGroup(std::string name, std::string description);

	// A group that already exists, and the file's own two dimensions. For
	// ModelOutput, which writes into one group of a file it does not own: it
	// needs the group to write into and `t` and `x` to put variables on, and
	// nothing else of the file. Null if there is no such group, which is the
	// caller's to report -- NetCDFIO has nothing to say about why one was
	// expected.
	netCDF::NcGroup GetGroup(std::string const &name) { return data_file.getGroup(name); }
	netCDF::NcDim TimeDimension() const { return TimeDim; }
	netCDF::NcDim SpaceDimension() const { return SpaceDim; }

	size_t AddTimeSlice(double T);

	void AppendToTimeSeries(std::string const &name, double value, size_t tIndex);

	void AppendToTimeSeries(std::string const &groupName, std::string const &name, double value, size_t tIndex);

	template <typename T>
	void AppendToVariable(std::string const &name, T const &var, size_t tIndex)
	{
		netCDF::NcVar variable = data_file.getVar(name);
		std::vector<double> gridValues;
		gridValues.resize(gridpoints.size());
		for (size_t i = 0; i < gridpoints.size(); ++i)
			gridValues[i] = var(gridpoints[i]);

		variable.putVar({tIndex, 0}, {1, gridpoints.size()}, gridValues.data());
	}

	template <typename T>
	void AppendToGroup(std::string const &name, size_t tIndex, const std::initializer_list<std::pair<std::string, T const &>> &vars)
	{

		std::vector<double> gridValues;
		gridValues.resize(gridpoints.size());

		netCDF::NcGroup group = data_file.getGroup(name);
		for (auto &var : vars)
		{
			for (size_t i = 0; i < gridpoints.size(); ++i)
				gridValues[i] = var.second(gridpoints[i]);

			group.getVar(var.first).putVar({tIndex, 0}, {1, gridpoints.size()}, gridValues.data());
		}
	}

	template <typename T>
	void AppendToGroup(std::string const &name, size_t tIndex, std::string varname, T const &var)
	{

		std::vector<double> gridValues;
		gridValues.resize(gridpoints.size());

		netCDF::NcGroup group = data_file.getGroup(name);

		for (size_t i = 0; i < gridpoints.size(); ++i)
			gridValues[i] = var(gridpoints[i]);

		group.getVar(varname).putVar({tIndex, 0}, {1, gridpoints.size()}, gridValues.data());
	}

	void StoreGridInfo(const Grid &, unsigned int);

private:
	std::string filename;
	std::vector<double> gridpoints;
	netCDF::NcFile data_file;
	netCDF::NcDim TimeDim;
	netCDF::NcVar TimeVar;
	netCDF::NcDim SpaceDim;
	netCDF::NcVar SpaceVar;
};

#endif // NETCDFIO_HPP
