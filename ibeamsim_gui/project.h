#pragma once

#include <ibeamsim/engine.h>
#include <ibeamsim/r33.h>
#include <toml++/toml.hpp>
#include <QString>
#include <filesystem>
#include <initializer_list>
#include <map>

namespace ibeamsim_gui {
namespace fs = std::filesystem;
using Key = std::initializer_list<std::string_view>;
using Curves = std::map<std::string, ibeamcore::Counts>;
inline constexpr double defaultResolvingTimeS=4.5e-7;

struct Project {
    toml::table document;
    fs::path file;
    toml::table &section(Key);
    const toml::table &section(Key) const;
    static Project open(const fs::path &);
    void save(const fs::path &);
    ibeamcore::Experiment experiment() const;
    ibeamsim::CalculationSettings calculation(const ibeamcore::Experiment &, double maximumBeamEnergyKeV = 0) const;
    Curves spectra() const;
    void putSpectrum(std::string name, const ibeamcore::Counts &);
};

fs::path localPath(const QString &);
QString displayPath(const fs::path &);
toml::table encodeLayer(const ibeamcore::Layer &);
std::vector<ibeamcore::Layer> readLayers(const toml::table &);
std::map<std::string,std::pair<std::string,ibeamsim::Ion>> activeTargets(const Project &);
bool angleMatches(double file, double setup);
}
