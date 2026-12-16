#include <ibeamsim/stopping_power.h>
#include <ibeamcore/isotopes.h>
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <tuple>

namespace ibeamsim {
namespace {
void validate_points(std::span<const StoppingPoint> points) {
    if (points.empty())
        throw std::invalid_argument("empty stopping table");
    double last = -1;
    for (const auto &point : points) {
        if (!(point.energyKeV >= 0 && point.energyKeV > last &&
              std::isfinite(point.energyKeV) && point.power.electronic >= 0 &&
              std::isfinite(point.power.electronic) && point.power.nuclear >= 0 &&
              std::isfinite(point.power.nuclear)))
            throw std::invalid_argument("invalid stopping table point");
        last = point.energyKeV;
    }
}

StoppingPower interpolate(std::span<const StoppingPoint> points, double energy) {
    if (!(energy >= points.front().energyKeV && energy <= points.back().energyKeV))
        throw std::out_of_range("stopping table does not cover " + std::to_string(energy) + " keV");
    const auto high = std::lower_bound(points.begin(), points.end(), energy,
                                      [](const auto &p, double e) { return p.energyKeV < e; });
    if (high == points.begin() || high->energyKeV == energy)
        return high->power;
    const auto &low = *(high - 1);
    const double fraction = (energy - low.energyKeV) / (high->energyKeV - low.energyKeV);
    return {std::lerp(low.power.electronic, high->power.electronic, fraction),
            std::lerp(low.power.nuclear, high->power.nuclear, fraction)};
}

bool same_composition(std::span<const ibeamcore::Species> a, std::span<const ibeamcore::Species> b) {
    if (std::count_if(a.begin(), a.end(), [](const auto &s) { return s.concentration > 0; }) !=
        std::count_if(b.begin(), b.end(), [](const auto &s) { return s.concentration > 0; }))
        return false;
    for (const auto &species : a) {
        if (species.concentration == 0)
            continue;
        const auto match = std::find_if(b.begin(), b.end(), [&](const auto &other) {
            return species.element == other.element && other.concentration > 0;
        });
        if (match == b.end() || std::abs(species.concentration - match->concentration) > 1e-10 ||
            !ibeamcore::same_isotopes(ibeamcore::resolved_isotopes(species), ibeamcore::resolved_isotopes(*match)))
            return false;
    }
    return true;
}
}

ElementalStoppingPower::ElementalStoppingPower(std::vector<ElementStoppingTable> tables,
                                               std::string source)
    : tables_(std::move(tables)), source_(std::move(source)) {
    if (source_.empty() || tables_.empty())
        throw std::invalid_argument("stopping tables require source and data");
    std::set<std::tuple<int, int, std::string>> keys;
    for (const auto &table : tables_) {
        ibeamcore::atomic_number(table.element);
        if (!keys.emplace(table.ion.atomicNumber, table.ion.massNumber, table.element).second)
            throw std::invalid_argument("duplicate elemental stopping table");
        validate_points(table.points);
    }
}

StoppingPower ElementalStoppingPower::evaluate(Ion moving, const ibeamcore::Layer &material,
                                                double energy) const {
    StoppingPower result;
    for (const auto &species : material.species) {
        if (species.concentration == 0)
            continue;
        const auto table = std::find_if(tables_.begin(), tables_.end(), [&](const auto &t) {
            return t.ion == moving && t.element == species.element;
        });
        if (table == tables_.end())
            throw std::out_of_range("missing stopping table for " + species.element);
        const auto power = interpolate(table->points, energy);
        result.electronic += species.concentration * power.electronic;
        result.nuclear += species.concentration * power.nuclear;
    }
    return result;
}

std::string ElementalStoppingPower::provenance() const { return source_; }

CompoundStoppingPower::CompoundStoppingPower(
    std::vector<CompoundStoppingTable> tables, std::string source,
    std::shared_ptr<const StoppingPowerProvider> fallback)
    : tables_(std::move(tables)), source_(std::move(source)), fallback_(std::move(fallback)) {
    if (source_.empty() || tables_.empty())
        throw std::invalid_argument("compound stopping tables require source and data");
    for (std::size_t i = 0; i < tables_.size(); ++i) {
        const auto &table = tables_[i];
        ibeamcore::Sample{{{1, 0, 0, 0, table.composition}}, {}}.validate();
        validate_points(table.points);
        for (std::size_t j = 0; j < i; ++j)
            if (tables_[j].ion == table.ion &&
                same_composition(tables_[j].composition, table.composition))
                throw std::invalid_argument("duplicate compound stopping table");
    }
}

StoppingPower CompoundStoppingPower::evaluate(Ion moving, const ibeamcore::Layer &material,
                                               double energy) const {
    for (const auto &table : tables_)
        if (table.ion == moving && same_composition(table.composition, material.species))
            return interpolate(table.points, energy);
    if (fallback_)
        return fallback_->evaluate(moving, material, energy);
    throw std::out_of_range("no compound stopping table for material");
}

std::string CompoundStoppingPower::provenance() const {
    return source_ + (fallback_ ? ";fallback=" + fallback_->provenance() : "");
}
}
