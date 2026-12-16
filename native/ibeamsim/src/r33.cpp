#include <ibeamsim/r33.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <locale>
#include <map>
#include <numbers>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace ibeamsim {
namespace {
std::string trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r");
    if (first == std::string_view::npos)
        return {};
    return std::string(text.substr(first, text.find_last_not_of(" \t\r") - first + 1));
}

std::string lower(std::string text) {
    for (auto &character : text)
        character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    return text;
}

std::vector<double> numbers(std::string text) {
    std::replace(text.begin(), text.end(), ',', ' ');
    std::istringstream input(text);
    input.imbue(std::locale::classic());
    std::vector<double> result;
    for (std::string token; input >> token;) {
        std::istringstream value(token);
        value.imbue(std::locale::classic());
        double number;
        if (!(value >> number) || !value.eof() || !std::isfinite(number))
            throw std::invalid_argument("invalid numeric field: " + token);
        result.push_back(number);
    }
    return result;
}

Ion reaction_ion(const std::string &name) {
    if (name == "p") return ion("1H");
    if (name == "d") return ion("2H");
    if (name == "t") return ion("3H");
    if (name == "a") return ion("4He");
    return ion(name);
}

struct R33Table {
    ReactionChannel channel;
    double angle;
    std::string notation;
    std::vector<CrossSectionPoint> points;
    CrossSectionUnits units;
};

constexpr double cosineTolerance = 1e-10;

std::string reaction_key(std::string text) {
    std::erase_if(text, [](unsigned char ch) { return std::isspace(ch); });
    return lower(std::move(text));
}

R33Table read_table(const std::filesystem::path &file) {
    std::ifstream input(file);
    if (!input)
        throw std::runtime_error("cannot open file");

    std::map<std::string, std::string> headers;
    std::vector<CrossSectionPoint> points;
    bool in_data = false;
    for (std::string line; std::getline(input, line);) {
        if (line.starts_with("\xEF\xBB\xBF"))
            line.erase(0, 3);
        line = trim(line);
        if (line.empty() || line.starts_with('#'))
            continue;
        if (lower(line) == "enddata:" || lower(line) == "enddata")
            break;
        if (!in_data && lower(line) == "data") {
            in_data = true;
            continue;
        }
        if (in_data) {
            const auto row = numbers(line);
            if (row.size() != 4)
                throw std::invalid_argument("expected four numbers in each data row");
            points.push_back({row[0], row[2]});
            continue;
        }
        const auto colon = line.find(':');
        if (colon == std::string::npos)
            continue;
        const auto key = lower(trim(line.substr(0, colon)));
        in_data = key == "data";
        headers[key] = trim(line.substr(colon + 1));
    }
    if (input.bad())
        throw std::runtime_error("failed while reading file");
    if (!in_data || points.size() < 2)
        throw std::invalid_argument("expected at least two points in the Data block");
    if (!headers["version"].empty() && lower(headers["version"]) != "r33")
        throw std::invalid_argument("unsupported R33 version");
    if (lower(headers["distribution"]) != "energy")
        throw std::invalid_argument("expected an Energy distribution");
    const auto theta = numbers(headers["theta"]);
    if (theta.size() != 1)
        throw std::invalid_argument("expected one laboratory angle in Theta");
    const auto units = lower(headers["units"]);
    if (!units.empty() && units != "mb" && units != "rr")
        throw std::invalid_argument("expected differential units mb or rr");
    const auto energyFactors = numbers(headers["enfactors"]);
    const auto sigmaFactors = numbers(headers["sigfactors"]);
    if ((!energyFactors.empty() && (energyFactors.front() != 1 ||
                                   (energyFactors.size() > 2 && energyFactors[2] != 0))) ||
        (!sigmaFactors.empty() && sigmaFactors.front() != 1))
        throw std::invalid_argument("non-identity energy or cross-section scaling is unsupported");

    // The target and residual identify individual isotopes. A numeric
    // suffix on the ejectile selects one branch with the declared Q-value.
    static const std::regex reaction(
        R"(^([0-9]+[A-Za-z]+)\s*\(\s*([0-9]*[A-Za-z]+)\s*,\s*([0-9]*[A-Za-z]+)([0-9]*)\s*\)\s*([0-9]+[A-Za-z]+)$)");
    std::smatch match;
    const auto &notation = headers["reaction"];
    if (!std::regex_match(notation, match, reaction) || !headers["composition"].empty())
        throw std::invalid_argument("expected an isotope-specific single-branch two-body reaction");
    const Ion target = reaction_ion(match[1].str());
    const Ion projectile = reaction_ion(match[2].str());
    const auto qValues = numbers(headers["qvalue"]);
    const Ion ejectile = reaction_ion(match[3].str());
    const Ion residual = reaction_ion(match[5].str());
    const ReactionChannel channel{projectile, target, ejectile, residual,
                                  qValues.empty() ? 0 : qValues.front()};
    if ((!channel.elastic() && qValues.empty()) ||
        (!qValues.empty() && std::any_of(qValues.begin() + 1, qValues.end(),
                                         [](double q) { return q != 0; })))
        throw std::invalid_argument("expected one Q-value for this reaction branch");
    if (projectile.atomicNumber + target.atomicNumber != ejectile.atomicNumber + residual.atomicNumber ||
        projectile.massNumber + target.massNumber != ejectile.massNumber + residual.massNumber)
        throw std::invalid_argument("reaction does not conserve charge and mass number");
    if (units == "rr" && !channel.elastic())
        throw std::invalid_argument("Rutherford ratios require elastic scattering");

    const auto zeds = numbers(headers["zeds"]);
    const auto masses = numbers(headers["masses"]);
    if (!zeds.empty() && zeds != std::vector<double>{double(projectile.atomicNumber),
            double(target.atomicNumber), double(ejectile.atomicNumber), double(residual.atomicNumber)})
        throw std::invalid_argument("Zeds disagree with Reaction");
    if (!masses.empty() && (masses.size() != 4 || std::round(masses[0]) != projectile.massNumber ||
        std::round(masses[1]) != target.massNumber || std::round(masses[2]) != ejectile.massNumber ||
        std::round(masses[3]) != residual.massNumber))
        throw std::invalid_argument("Masses disagree with Reaction");

    return {channel, theta.front(), notation, std::move(points),
            units == "rr" ? CrossSectionUnits::rutherford_ratio : CrossSectionUnits::mb_per_sr};
}
}

bool R33CrossSection::Entry::matches(const ReactionChannel &reaction, DetectedProduct detected,
                                     double labCosine) const {
    return detected == DetectedProduct::first && channel == reaction &&
           std::abs(cosine - labCosine) <= cosineTolerance;
}

R33CrossSection::R33CrossSection(const std::vector<std::filesystem::path> &files)
    : R33CrossSection([&] {
          std::vector<R33Selection> selections;
          selections.reserve(files.size());
          for (const auto &file : files) {
              R33Selection selection;
              selection.file = file;
              selections.push_back(std::move(selection));
          }
          return selections;
      }()) {}

R33CrossSection::R33CrossSection(const std::vector<R33Selection> &selections) {
    if (selections.empty())
        throw std::invalid_argument("at least one R33 file is required");
    tables_.reserve(selections.size());
    std::map<std::string, ReactionChannel> namedChannels;
    for (const auto &selection : selections) {
        const auto &file = selection.file;
        try {
            const bool rutherford = file == "default_rbs";
            if (rutherford && (!selection.projectile || !selection.target || !selection.labAngleDegrees ||
                               !selection.minimumKeV || !selection.maximumKeV || selection.elastic == false))
                throw std::invalid_argument("default_rbs requires an elastic channel, lab angle and both energy bounds");
            auto loaded = rutherford
                ? R33Table{{*selection.projectile, *selection.target, *selection.projectile, *selection.target},
                           *selection.labAngleDegrees, {}, {}, CrossSectionUnits::mb_per_sr}
                : read_table(file);
            if (!rutherford) {
                const auto key = reaction_key(loaded.notation);
                if (!selection.reaction.empty() && reaction_key(selection.reaction) != key)
                    throw std::invalid_argument("Reaction header does not match the project channel name");
                // A named branch has one kinematics definition even when sources round Q differently.
                const auto [channel, inserted] = namedChannels.try_emplace(key, loaded.channel);
                if (!inserted)
                    loaded.channel.qKeV = channel->second.qKeV;
            }
            if ((selection.projectile && loaded.channel.projectile != *selection.projectile) ||
                (selection.target && loaded.channel.target != *selection.target) ||
                (selection.elastic && loaded.channel.elastic() != *selection.elastic))
                throw std::invalid_argument("reaction does not match the project selection");
            const double cosine = std::cos(loaded.angle * std::numbers::pi / 180);
            if (!(loaded.angle >= 0 && loaded.angle <= 180) ||
                (selection.labAngleDegrees &&
                 (!(*selection.labAngleDegrees >= 0 && *selection.labAngleDegrees <= 180) ||
                  std::abs(cosine - std::cos(*selection.labAngleDegrees * std::numbers::pi / 180)) >
                      cosineTolerance)))
                throw std::invalid_argument("laboratory angle does not match the project setup");
            const double fileMin = rutherford ? *selection.minimumKeV : loaded.points.front().energyKeV;
            const double fileMax = rutherford ? *selection.maximumKeV : loaded.points.back().energyKeV;
            const auto lower = selection.minimumKeV.value_or(fileMin);
            const auto upper = selection.maximumKeV.value_or(fileMax);
            if (!(lower >= 0 && upper > lower && std::isfinite(upper)))
                throw std::invalid_argument("invalid selected energy interval");
            const auto minimum = std::max(lower, fileMin);
            const auto maximum = std::min(upper, fileMax);
            if (minimum >= maximum)
                throw std::invalid_argument("selected energy interval does not intersect the file's coverage");
            for (const auto &entry : tables_) {
                if (entry.channel == loaded.channel &&
                    std::abs(entry.cosine - cosine) <= 2 * cosineTolerance &&
                    std::max(entry.selectedMinimumKeV, lower) < std::min(entry.selectedMaximumKeV, upper))
                    throw std::invalid_argument("overlapping incoming-energy ranges with " +
                        (entry.table ? entry.table->provenance() : std::string("default_rbs")));
            }
            Entry entry{loaded.channel, cosine, minimum, maximum, lower, upper, std::nullopt};
            if (!rutherford)
                entry.table.emplace(loaded.channel, DetectedProduct::first, loaded.angle,
                                    std::move(loaded.points), file.generic_string(), loaded.units);
            tables_.push_back(std::move(entry));
        } catch (const std::exception &error) {
            throw std::runtime_error("R33 " + file.generic_string() + ": " + error.what());
        }
    }
    std::sort(tables_.begin(), tables_.end(), [](const Entry &a, const Entry &b) {
        return a.minimumKeV > b.minimumKeV;
    });
}

double R33CrossSection::mb_per_sr(const CrossSectionQuery &query) const {
    bool explicitRutherford = false;
    for (const auto &entry : tables_) {
        if (!entry.matches(query.channel, query.detected, query.labCosine))
            continue;
        if (query.energyKeV >= entry.minimumKeV && query.energyKeV <= entry.maximumKeV)
            return entry.table ? entry.table->mb_per_sr(query) : RutherfordCrossSection{}.mb_per_sr(query);
        explicitRutherford |= !entry.table;
    }
    return query.channel.elastic() && !explicitRutherford ? RutherfordCrossSection{}.mb_per_sr(query) : 0.;
}

void R33CrossSection::append_reactions(Ion projectile, Ion target, DetectedProduct detected,
                                      double cosine, std::vector<ReactionChannel> &channels) const {
    for (const auto &entry : tables_)
        if (!entry.channel.elastic() && entry.channel.projectile == projectile &&
            entry.channel.target == target && entry.matches(entry.channel, detected, cosine) &&
            std::find(channels.begin(), channels.end(), entry.channel) == channels.end())
            channels.push_back(entry.channel);
}

void R33CrossSection::append_energy_boundaries(const ReactionChannel &channel,
                                               DetectedProduct detected, double cosine,
                                               std::vector<double> &boundaries) const {
    for (const auto &entry : tables_)
        if (entry.matches(channel, detected, cosine)) {
            boundaries.push_back(entry.minimumKeV);
            boundaries.push_back(entry.maximumKeV);
        }
}

std::string R33CrossSection::provenance() const {
    std::string result = "r33;rutherford-fallback";
    for (const auto &entry : tables_) {
        result += ";" + (entry.table ? entry.table->provenance() : std::string("default_rbs"));
        result += "[" + std::to_string(entry.minimumKeV) + "," +
                  std::to_string(entry.maximumKeV) + "]keV";
    }
    return result;
}
}
