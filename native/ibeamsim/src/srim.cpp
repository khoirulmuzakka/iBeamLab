#include <ibeamsim/srim.h>
#include <ibeamcore/isotopes.h>

#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <mutex>
#include <numbers>
#include <random>
#include <set>
#include <sstream>
#include <tuple>
#endif

namespace ibeamsim {
#ifdef _WIN32
namespace {
namespace fs = std::filesystem;
constexpr char executable[] = "SRModule.exe";
constexpr std::array moduleFiles{executable, "SCOEF03.dat", "SNUC03.dat", "VERSION"};
constexpr char outputName[] = "stopping.txt";

struct Element {
    int atomicNumber;
    double mass, density;
};

std::map<std::string, Element> read_elements(const fs::path &path) {
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("Cannot read SRIM Data/ATOMDATA. Select the SRIM installation folder.");
    std::map<std::string, Element> elements;
    for (std::string line; std::getline(input, line);) {
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        Element element{};
        std::string symbol, name;
        int isotope;
        double isotopeMass;
        if (row >> element.atomicNumber >> symbol >> name >> isotope >> isotopeMass >> element.mass >> element.density)
            if (element.mass > 0 && element.density > 0)
                elements.emplace(std::move(symbol), element);
    }
    return elements;
}

class Workspace {
public:
    explicit Workspace(const fs::path &module) {
        const auto temporary = fs::temp_directory_path();
        std::random_device random;
        for (int attempt = 0; attempt < 16; ++attempt) {
            auto candidate = temporary / ("ibeamsim-srim-" + std::to_string(random()) + "-" + std::to_string(random()));
            if (fs::create_directory(candidate)) {
                path = std::move(candidate);
                break;
            }
        }
        if (path.empty())
            throw std::runtime_error("Cannot create a temporary SRIM workspace");
        try {
            for (const auto *name : moduleFiles)
                fs::copy_file(module / name, path / name);
        } catch (...) {
            clean();
            throw;
        }
    }

    ~Workspace() { clean(); }

    fs::path path;
private:
    void clean() noexcept {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

void execute_module(const fs::path &workspace) {
    const auto program = workspace / executable;
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(program.c_str(), nullptr, nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                        nullptr, workspace.c_str(), &startup, &process))
        throw std::runtime_error("Cannot start SRIM stopping module (Windows error " +
                                 std::to_string(GetLastError()) + ")");
    CloseHandle(process.hThread);
    const auto wait = WaitForSingleObject(process.hProcess, 30000);
    DWORD code = 1;
    if (wait == WAIT_OBJECT_0)
        GetExitCodeProcess(process.hProcess, &code);
    else if (TerminateProcess(process.hProcess, 1))
        WaitForSingleObject(process.hProcess, 1000);
    CloseHandle(process.hProcess);
    if (wait != WAIT_OBJECT_0 || code != 0)
        throw std::runtime_error(wait == WAIT_TIMEOUT ? "SRIM stopping module timed out" :
                                 "SRIM stopping module failed (exit code " + std::to_string(code) + ")");
}

class IncompleteTable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

bool stopping_units(std::string line) {
    std::erase_if(line, [](unsigned char ch) { return std::isspace(ch) || ch == '^'; });
    std::transform(line.begin(), line.end(), line.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return (line.find("ev/(1e15atoms/cm2)") != std::string::npos ||
            line.find("ev/(1015atoms/cm2)") != std::string::npos ||
            line.find("ev/1e15atoms/cm2") != std::string::npos) &&
           line.find("kev/") == std::string::npos && line.find("mev/") == std::string::npos;
}

std::vector<StoppingPoint> generate(const fs::path &scratch, Ion moving, const std::string &symbol,
                                    Element target, double lower, double upper, int intervals = 900) {
    fs::remove(scratch / outputName);
    {
        std::ofstream input(scratch / "SR.IN", std::ios::binary);
        input.imbue(std::locale::classic());
        input << std::setprecision(14)
              << "---Stopping/Range Input Data (Number-format: Period = Decimal Point)\r\n---Output File Name\r\n\"" << outputName
              << "\"\r\n---Ion(Z), Ion Mass(u)\r\n" << moving.atomicNumber << ' ' << moving.massU
              << "\r\n---Target Data: (Solid=0,Gas=1), Density(g/cm3), Compound Corr.\r\n0 "
              << target.density << " 1\r\n---Number of Target Elements\r\n1\r\n"
              << "---Target Elements: (Z), Target name, Stoich, Target Mass(u)\r\n"
              << target.atomicNumber << " \"" << symbol << "\" 1 " << target.mass
              << "\r\n---Output Stopping Units (1-8)\r\n7\r\n---Ion Energy : E-Min(keV), E-Max(keV)\r\n0 0\r\n";
        // SR Module accepts up to 1000 explicit energies in keV.
        for (int i = 0; i <= intervals; ++i)
            input << std::exp(std::lerp(std::log(lower), std::log(upper), double(i) / intervals)) << "\r\n";
        input << "0\r\n";
        input.close();
        if (!input)
            throw std::runtime_error("Cannot write SRIM stopping module input");
    }
    execute_module(scratch);

    std::vector<StoppingPoint> points;
    std::ifstream output(scratch / outputName);
    if (!output)
        throw IncompleteTable("SRIM Module completed without creating stopping.txt");
    bool expectedUnits = false;
    for (std::string line; std::getline(output, line);) {
        expectedUnits |= stopping_units(line);
        std::replace(line.begin(), line.end(), ',', '.');
        std::istringstream row(line);
        row.imbue(std::locale::classic());
        StoppingPoint point{};
        if (!(row >> point.energyKeV))
            continue;
        row >> std::ws;
        if (std::isalpha(static_cast<unsigned char>(row.peek()))) {
            std::string unit;
            row >> unit;
            if (unit == "eV") point.energyKeV *= .001;
            else if (unit == "MeV") point.energyKeV *= 1000.;
            else if (unit != "keV") continue;
        }
        if (row >> point.power.electronic >> point.power.nuclear) {
            if (!(point.power.electronic >= 0. && point.power.nuclear >= 0.) ||
                !std::isfinite(point.energyKeV) || !std::isfinite(point.power.electronic) ||
                !std::isfinite(point.power.nuclear))
                continue;
            point.power.electronic *= .001;
            point.power.nuclear *= .001;
            if (points.empty() || point.energyKeV > points.back().energyKeV)
                points.push_back(point);
        }
    }
    if (!expectedUnits || points.size() < 2 || points.front().energyKeV > lower * 1.01 ||
        points.back().energyKeV < upper * .999) {
        std::ostringstream message;
        message.imbue(std::locale::classic());
        message << "SRIM returned " << points.size() << " stopping rows";
        if (!points.empty())
            message << " spanning " << points.front().energyKeV << " to " << points.back().energyKeV << " keV";
        message << " for the requested " << lower << " to " << upper << " keV range";
        if (!expectedUnits)
            message << " (expected eV per 10^15 atoms/cm^2)";
        throw IncompleteTable(message.str());
    }
    return points;
}

std::vector<StoppingPoint> generate_with_retry(const fs::path &scratch, Ion moving, const std::string &symbol,
                                                Element target, double lower, double upper, double retryLower) {
    try {
        return generate(scratch, moving, symbol, target, lower, upper);
    } catch (const IncompleteTable &) {
        // Retry with shorter explicit-energy lists and avoid querying
        // below the range required for transport.
        std::vector<StoppingPoint> combined;
        double a = retryLower;
        constexpr int chunks = 6;
        for (int i = 1; i <= chunks; ++i) {
            const double b = i == chunks ? upper :
                std::exp(std::lerp(std::log(retryLower), std::log(upper), double(i) / chunks));
            auto part = generate(scratch, moving, symbol, target, a, b, 150);
            for (const auto &point : part)
                if (combined.empty() || point.energyKeV > combined.back().energyKeV)
                    combined.push_back(point);
            a = b;
        }
        return combined;
    }
}

struct TableKey {
    fs::path installation;
    int charge, isotope;
    std::string element;
    double lower, upper;
    auto operator<=>(const TableKey &) const = default;
};
} // namespace
#endif

std::shared_ptr<const StoppingPowerProvider> srim_stopping_power(
    const std::filesystem::path &installation, const ibeamcore::Experiment &experiment,
    const CalculationSettings &settings, double maximumBeamEnergyKeV) {
#ifndef _WIN32
    (void)installation;
    (void)experiment;
    (void)settings;
    (void)maximumBeamEnergyKeV;
    throw std::runtime_error("SRIM stopping requires Windows and an installed SRIM Module");
#else
    if (installation.empty())
        throw std::invalid_argument("Select the SRIM installation folder for SRIM stopping");
    const auto root = fs::weakly_canonical(installation);
    const auto module = root / "SR Module";
    for (const auto *name : moduleFiles)
        if (!fs::is_regular_file(module / name))
            throw std::invalid_argument("SRIM installation is missing SR Module/" + std::string(name));
    const auto elements = read_elements(root / "Data" / "ATOMDATA");

    const double cutoff = settings.transport.cutoffKeV;
    if (!(cutoff >= .001) || !std::isfinite(cutoff))
        throw std::invalid_argument("SRIM stopping requires a transport cutoff of at least 0.001 keV");
    std::set<std::string> targetElements;
    auto collect = [&](const auto &layers) {
        for (const auto &layer : layers)
            for (const auto &species : layer.species)
                if (species.concentration > 0 || maximumBeamEnergyKeV > 0)
                    targetElements.insert(species.element);
    };
    collect(experiment.sample.layers);
    for (const auto &foil : experiment.sample.foils)
        collect(foil.layers);

    std::map<std::pair<int, int>, Ion> movingIons;
    auto add_ion = [&](Ion moving) { movingIons.try_emplace({moving.atomicNumber, moving.massNumber}, moving); };
    double maximumEnergy = cutoff;
    for (const auto &m : experiment.setup.measurements) {
        const auto projectile = ion(m.beam.particle);
        add_ion(projectile);
        const auto incoming = std::max(m.beam.energy, maximumBeamEnergyKeV);
        maximumEnergy = std::max(maximumEnergy, incoming);
        const auto options = std::find_if(settings.measurements.begin(), settings.measurements.end(),
            [&](const auto &entry) { return entry.measurement == m.label; });
        const auto detected = options == settings.measurements.end() ? DetectedProduct::first : options->detected;
        const auto cross = options != settings.measurements.end() && options->crossSection
            ? options->crossSection : settings.crossSection.provider;
        if (!cross && (detected == DetectedProduct::first || !settings.crossSection.includeElastic))
            continue;

        const auto cosine = std::cos(m.detector.geometry.scatteringAngle * std::numbers::pi / 180.);
        std::set<std::pair<std::string, int>> targets;
        for (const auto &layer : experiment.sample.layers)
            for (const auto &species : layer.species)
                if (species.concentration > 0 || maximumBeamEnergyKeV > 0)
                    for (const auto &isotope : ibeamcore::resolved_isotopes(species))
                        if (isotope.fraction > 0)
                            targets.emplace(species.element, isotope.massNumber);
        std::vector<ReactionChannel> reactions;
        for (const auto &[symbol, isotope] : targets) {
            const auto target = ion(symbol, isotope);
            if (detected == DetectedProduct::second && settings.crossSection.includeElastic)
                add_ion(target);
            if (!cross)
                continue;
            reactions.clear();
            cross->append_reactions(projectile, target, detected, cosine, reactions);
            for (const auto &reaction : reactions) {
                add_ion(detected == DetectedProduct::first ? reaction.first : reaction.second);
                maximumEnergy = std::max(maximumEnergy, incoming + reaction.qKeV);
            }
        }
    }
    // Reserve room for the engine's outgoing range-grid rounding and reuse common
    // energy windows across setup edits and fitting runs.
    const double upper = std::exp2(std::ceil(std::log2(std::max(8192., maximumEnergy + 256.))));
    const double lower = cutoff >= 1. ? .1 : .0009;
    if (targetElements.empty() || movingIons.empty() || !std::isfinite(upper))
        throw std::invalid_argument("SRIM stopping requires a sample and a finite beam energy");

    static std::mutex mutex;
    static std::map<TableKey, std::vector<StoppingPoint>> cache;
    std::lock_guard lock(mutex);
    std::optional<Workspace> scratch;
    std::vector<ElementStoppingTable> tables;
    for (const auto &[identity, moving] : movingIons)
        for (const auto &symbol : targetElements) {
            const auto target = elements.find(symbol);
            if (target == elements.end())
                throw std::invalid_argument("SRIM does not provide elemental data for " + symbol);
            const double retryLower = std::max(lower, std::min(1., .9 * cutoff));
            const TableKey key{root, identity.first, identity.second, symbol, retryLower, upper};
            auto found = cache.find(key);
            if (found == cache.end()) {
                try {
                    if (!scratch)
                        scratch.emplace(module);
                    auto points = generate_with_retry(scratch->path, moving, symbol, target->second, lower, upper, retryLower);
                    if (cache.size() >= 512)
                        cache.erase(cache.begin());
                    found = cache.emplace(key, std::move(points)).first;
                } catch (const std::exception &error) {
                    throw std::runtime_error("SRIM stopping for Z=" + std::to_string(moving.atomicNumber) +
                        ", A=" + std::to_string(moving.massNumber) + " in " + symbol + ": " + error.what());
                }
            }
            tables.push_back({moving, symbol, found->second});
        }
    return std::make_shared<ElementalStoppingPower>(std::move(tables), "SRIM Module");
#endif
}
}
