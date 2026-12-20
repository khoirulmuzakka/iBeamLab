#include "physics_data.h"
#include <ibeamsim/straggling.h>
#include <ibeamcore/isotopes.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ibeamsim {
std::filesystem::path detail::internal_stopping_directory() {
    static int moduleAnchor;
#ifdef _WIN32
    HMODULE module = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&moduleAnchor), &module)) {
        std::wstring name(32768, L'\0');
        const auto length = GetModuleFileNameW(module, name.data(), static_cast<DWORD>(name.size()));
        if (length == 0 || length == name.size())
            throw std::runtime_error("cannot resolve the iBeamSim library path");
        name.resize(length);
        const auto installed = std::filesystem::path(name).parent_path().parent_path() / "physics_data" / "stopping";
        if (module != GetModuleHandleW(nullptr) || std::filesystem::is_directory(installed))
            return installed;
    }
#else
    Dl_info module{};
    if (dladdr(&moduleAnchor, &module) && module.dli_fname) {
        const std::filesystem::path library(module.dli_fname);
        const auto name = library.filename().string();
        if (name.ends_with(".so") || name.find(".so.") != std::string::npos || name.ends_with(".dylib"))
            return std::filesystem::absolute(library).parent_path().parent_path() / "physics_data" / "stopping";
    }
#endif
    // A standalone static archive has no loaded library path at runtime.
    return std::filesystem::path(IBEAMSIM_BUILD_PHYSICS_DATA) / "stopping";
}

namespace {
std::ifstream open_table(const std::filesystem::path &path) {
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("cannot open straggling table: " + path.string());
    input.imbue(std::locale::classic());
    return input;
}

std::vector<double> read_row(const std::string &line, const std::string &source) {
    std::istringstream input(line);
    input.imbue(std::locale::classic());
    std::vector<double> row;
    for (std::string token; input >> token;) {
        std::istringstream cell(token);
        cell.imbue(std::locale::classic());
        double value;
        if (!(cell >> value) || !cell.eof() || !std::isfinite(value))
            throw std::invalid_argument("invalid straggling table row: " + source);
        row.push_back(value);
    }
    return row;
}

std::size_t atomic_index(double z, const std::string &source) {
    if (!(z >= 1 && z <= 99) || z != std::trunc(z))
        throw std::invalid_argument("invalid target atomic number in " + source);
    return static_cast<std::size_t>(z);
}

double charge_fraction_squared(int z, int targetZ, double energyPerU, double fermiVelocity) {
    if (z == 1)
        return 1.;
    const double logEnergy = std::log(energyPerU);
    const double shell = std::exp(-std::pow(7.6 - logEnergy, 2));
    if (z == 2) {
        const double q = std::max(0., logEnergy);
        const double polynomial = 0.2865 + q * (0.1266 + q * (-0.001429 +
                                  q * (0.02402 + q * (-0.01135 + 0.001475 * q))));
        const double correction = 1 + (0.007 + 0.00005 * targetZ) *
                                         std::exp(-std::pow(7.6 - q, 2));
        return -std::expm1(-polynomial) * correction * correction;
    }

    // Ziegler/Brandt–Kitagawa effective charge. Velocities are in Bohr units.
    constexpr double keVPerUAtBohrVelocity = 24.8014;
    const double velocitySquared = energyPerU / keVPerUAtBohrVelocity;
    const double fermiSquared = fermiVelocity * fermiVelocity;
    const double speedRatio = velocitySquared / fermiSquared;
    const double relativeVelocity = speedRatio >= 1
        ? std::sqrt(velocitySquared) * (1 + 1 / (5 * speedRatio))
        : (3. / 4) * fermiVelocity * (1 + speedRatio * (2. / 3 - speedRatio / 15));
    const double zRoot = std::cbrt(static_cast<double>(z));
    const double y = relativeVelocity / (zRoot * zRoot);
    const double y03 = std::pow(y, 0.3);
    const double q = std::clamp(-std::expm1(0.803 * y03 - 1.3167 * y03 * y03 -
                                            y * (0.38157 + 0.008983 * y)), 0., 1.);
    const double screening = 10 * fermiVelocity * std::pow(1 - q, 2. / 3) / (zRoot * (6 + q));
    const double gamma = (q + (1 - q) * std::log1p(screening * screening) / (2 * fermiSquared)) *
                         (1 + (0.18 + 0.0015 * targetZ) * shell / (z * z));
    return gamma * gamma;
}

double yang_fluctuation(int z, int targetZ, double energyMeVPerU) {
    // Yang, O'Connor and Wang (1991), solid-target fits.
    constexpr std::array hydrogen{0.1955, 0.6941, 2.522, 1.040};
    constexpr std::array heavier{0.01273, 0.03458, 0.3951, 3.812};
    const auto &coefficients = z == 1 ? hydrogen : heavier;
    const auto [amplitude, resonance, width, rate] = coefficients;
    const double energy = z == 1 ? energyMeVPerU :
        energyMeVPerU / (z * std::sqrt(static_cast<double>(z * targetZ)));
    const double scale = z == 1 ? 1. : z * std::cbrt(static_cast<double>(z) / targetZ);
    const double gamma = -width * std::expm1(-rate * energy);
    const double offset = energy - resonance;
    return scale * amplitude * gamma / (offset * offset + gamma * gamma);
}
}

StragglingCorrections StragglingCorrections::load_chu(const std::filesystem::path &path) {
    StragglingCorrections data(StragglingModel::chu);
    data.source_ = path.generic_string();
    auto input = open_table(path);
    std::string line;
    std::getline(input, line);
    data.energies_ = read_row(line, data.source_);
    if (data.energies_.size() < 2 || data.energies_.back() <= 0 ||
        std::adjacent_find(data.energies_.begin(), data.energies_.end(),
                           std::less_equal<>()) != data.energies_.end())
        throw std::invalid_argument("expected decreasing energies in " + data.source_);
    std::reverse(data.energies_.begin(), data.energies_.end());
    for (; std::getline(input, line);) {
        auto row = read_row(line, data.source_);
        if (row.empty())
            continue;
        const auto z = atomic_index(row.front(), data.source_);
        auto &values = data.elements_[z].chu;
        if (!values.empty() || row.size() != data.energies_.size() + 1 ||
            std::any_of(row.begin() + 1, row.end(), [](double v) { return v < 0; }))
            throw std::invalid_argument("invalid Chu factors in " + data.source_);
        values.assign(row.rbegin(), row.rend() - 1);
    }
    if (input.bad() || std::none_of(data.elements_.begin(), data.elements_.end(),
                                    [](const Element &e) { return !e.chu.empty(); }))
        throw std::invalid_argument("missing Chu factors in " + data.source_);
    return data;
}

StragglingCorrections StragglingCorrections::load_chu_yang(const std::filesystem::path &yangPath,
                                                         const std::filesystem::path &fermiPath) {
    StragglingCorrections data(StragglingModel::chu_yang);
    data.source_ = yangPath.generic_string() + "," + fermiPath.generic_string();
    auto yang = open_table(yangPath);
    std::string line;
    for (int i = 0; i < 3; ++i)
        std::getline(yang, line);
    for (; std::getline(yang, line);) {
        const auto row = read_row(line, yangPath.string());
        if (row.empty())
            continue;
        const auto z = atomic_index(row.front(), yangPath.string());
        if (row.size() != 5 || data.elements_[z].yang)
            throw std::invalid_argument("invalid Yang coefficients in " + yangPath.string());
        data.elements_[z].yang = {row[1], row[2], row[3], row[4]};
    }
    auto fermi = open_table(fermiPath);
    std::getline(fermi, line);
    std::getline(fermi, line);
    for (; std::getline(fermi, line);) {
        const auto row = read_row(line, fermiPath.string());
        if (row.empty())
            continue;
        if (row.front() == 0)
            break;
        const auto z = atomic_index(row.front(), fermiPath.string());
        if (row.size() < 7 || row[6] <= 0 || data.elements_[z].fermiVelocity != 0)
            throw std::invalid_argument("invalid Fermi velocity in " + fermiPath.string());
        data.elements_[z].fermiVelocity = row[6];
    }
    if (yang.bad() || fermi.bad() ||
        std::none_of(data.elements_.begin(), data.elements_.end(), [](const Element &e) { return e.yang.has_value(); }) ||
        std::none_of(data.elements_.begin(), data.elements_.end(), [](const Element &e) { return e.fermiVelocity > 0; }))
        throw std::invalid_argument("missing Chu–Yang data in " + data.source_);
    return data;
}

std::shared_ptr<const StragglingCorrections> StragglingCorrections::load_internal(StragglingModel model) {
    if (model == StragglingModel::chu) {
        static const auto data = std::make_shared<const StragglingCorrections>(
            load_chu(detail::internal_stopping_directory() / "CHU_CORR.DAT"));
        return data;
    }
    if (model == StragglingModel::chu_yang) {
        static const auto data = [] {
            const auto directory = detail::internal_stopping_directory();
            return std::make_shared<const StragglingCorrections>(
                load_chu_yang(directory / "YANG_COEFF.DAT", directory / "SCOEF.95A"));
        }();
        return data;
    }
    throw std::invalid_argument("the selected straggling model has no correction tables");
}

double StragglingCorrections::factor(Ion particle, int targetZ, double energyKeV) const {
    if (targetZ <= 0 || targetZ >= static_cast<int>(elements_.size()) ||
        !(particle.massU > 0) || particle.atomicNumber <= 0 ||
        !(energyKeV > 0) || !std::isfinite(energyKeV))
        throw std::invalid_argument("invalid ion or energy for straggling corrections");
    const auto &element = elements_[targetZ];
    const double energyPerU = energyKeV / particle.massU;
    if (model_ == StragglingModel::chu) {
        if (element.chu.empty())
            throw std::out_of_range("missing Chu data for target Z=" + std::to_string(targetZ));
        if (energyPerU <= energies_.front())
            return element.chu.front();
        if (energyPerU >= energies_.back())
            return element.chu.back();
        const auto hi = std::lower_bound(energies_.begin(), energies_.end(), energyPerU);
        const auto index = static_cast<std::size_t>(hi - energies_.begin());
        return std::lerp(element.chu[index - 1], element.chu[index],
                         (energyPerU - *(hi - 1)) / (*hi - *(hi - 1)));
    }

    if (!element.yang || (particle.atomicNumber > 2 && element.fermiVelocity <= 0))
        throw std::out_of_range("missing Chu–Yang data for target Z=" + std::to_string(targetZ));
    const auto [a1, a2, a3, a4] = *element.yang;
    const double e = energyPerU / 1000;
    const double chuFit = 1 / (1 + a1 * std::pow(e, a2) + a3 * std::pow(e, a4));
    const double result = charge_fraction_squared(particle.atomicNumber, targetZ,
                                                  energyPerU, element.fermiVelocity) * chuFit +
                          yang_fluctuation(particle.atomicNumber, targetZ, e);
    if (!(result >= 0) || !std::isfinite(result))
        throw std::domain_error("invalid Chu–Yang variance correction");
    return result;
}

double StragglingCorrections::variance_rate(Ion particle, const ibeamcore::Layer &material,
                                          double energyKeV) const {
    double weighted = 0;
    for (const auto &species : material.species) {
        if (species.concentration <= 0)
            continue;
        const int z = ibeamcore::atomic_number(species.element);
        weighted += species.concentration * z * factor(particle, z, energyKeV);
    }
    return 0.00026 * particle.atomicNumber * particle.atomicNumber * weighted;
}
}
