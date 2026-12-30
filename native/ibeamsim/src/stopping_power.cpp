#include <ibeamsim/stopping_power.h>
#include <ibeamcore/isotopes.h>
#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <mutex>
#include <shared_mutex>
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

StoppingPower interpolate_between(const StoppingPoint &low, const StoppingPoint &high, double energy) {
    const double fraction = (energy - low.energyKeV) / (high.energyKeV - low.energyKeV);
    return {std::lerp(low.power.electronic, high.power.electronic, fraction),
            std::lerp(low.power.nuclear, high.power.nuclear, fraction)};
}

StoppingPower interpolate(std::span<const StoppingPoint> points, double energy) {
    if (!(energy >= points.front().energyKeV && energy <= points.back().energyKeV))
        throw std::out_of_range("stopping table does not cover " + std::to_string(energy) + " keV");
    const auto high = std::lower_bound(points.begin(), points.end(), energy,
                                      [](const auto &p, double e) { return p.energyKeV < e; });
    if (high == points.begin() || high->energyKeV == energy)
        return high->power;
    return interpolate_between(*(high - 1), *high, energy);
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

struct ElementalStoppingPower::GridCache {
    static constexpr std::size_t blockSize = 2048;
    static constexpr std::size_t capacity = 1024;
    using Block = std::array<StoppingPower, blockSize>;

    std::shared_ptr<const Block> get(std::size_t table, std::span<const StoppingPoint> points,
                                     double origin, double spacing, std::size_t block) {
        const auto key = std::tuple{table, origin, spacing, block};
        {
            std::shared_lock lock(mutex);
            const auto found = blocks.find(key);
            if (found != blocks.end())
                return found->second;
        }

        auto samples = std::make_shared<Block>();
        const auto first = block * blockSize;
        const double start = origin + static_cast<double>(first) * spacing;
        auto high = std::lower_bound(points.begin(), points.end(), start,
            [](const StoppingPoint &point, double energy) { return point.energyKeV < energy; });
        for (std::size_t i = 0; i < blockSize; ++i) {
            const double energy = origin + static_cast<double>(first + i) * spacing;
            while (high != points.end() && high->energyKeV < energy)
                ++high;
            if (high == points.end())
                break;
            if (energy >= points.front().energyKeV)
                (*samples)[i] = high == points.begin() || high->energyKeV == energy
                    ? high->power : interpolate_between(*(high - 1), *high, energy);
        }

        std::unique_lock lock(mutex);
        // Keep the published blocks immutable. At capacity, serve grids
        // with temporary blocks without growing the shared allocation.
        if (blocks.size() >= capacity)
            return samples;
        return blocks.try_emplace(key, std::move(samples)).first->second;
    }

private:
    std::shared_mutex mutex;
    std::map<std::tuple<std::size_t, double, double, std::size_t>, std::shared_ptr<const Block>> blocks;
};

void StoppingPowerProvider::evaluate_grid(Ion moving, const ibeamcore::Layer &material,
                                          double originKeV, double spacingKeV,
                                          std::span<StoppingPower> grid, std::size_t offset) const {
    for (std::size_t i = 0; i < grid.size(); ++i)
        grid[i] = evaluate(moving, material, originKeV + static_cast<double>(offset + i) * spacingKeV);
}

ElementalStoppingPower::ElementalStoppingPower(std::vector<ElementStoppingTable> tables,
                                               std::string source)
    : tables_(std::move(tables)), gridCache_(std::make_shared<GridCache>()), source_(std::move(source)) {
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

void ElementalStoppingPower::evaluate_grid(Ion moving, const ibeamcore::Layer &material,
                                           double originKeV, double spacingKeV,
                                           std::span<StoppingPower> grid, std::size_t offset) const {
    if (grid.empty())
        return;
    if (!(spacingKeV >= 0) || !std::isfinite(spacingKeV) || !std::isfinite(originKeV) ||
        offset > std::numeric_limits<std::size_t>::max() - (grid.size() - 1))
        throw std::invalid_argument("invalid stopping energy grid");
    std::fill(grid.begin(), grid.end(), StoppingPower{});
    const double firstKeV = originKeV + static_cast<double>(offset) * spacingKeV;
    const double lastKeV = originKeV + static_cast<double>(offset + grid.size() - 1) * spacingKeV;
    struct WorkerBlocks {
        std::weak_ptr<GridCache> owner;
        std::map<std::tuple<std::size_t, double, double, std::size_t>,
                 std::shared_ptr<const GridCache::Block>> blocks;
    };
    thread_local WorkerBlocks worker;
    if (worker.owner.owner_before(gridCache_) || gridCache_.owner_before(worker.owner)) {
        worker.blocks.clear();
        worker.owner = gridCache_;
    }
    for (const auto &species : material.species) {
        if (species.concentration == 0)
            continue;
        const auto table = std::find_if(tables_.begin(), tables_.end(), [&](const auto &t) {
            return t.ion == moving && t.element == species.element;
        });
        if (table == tables_.end())
            throw std::out_of_range("missing stopping table for " + species.element);
        const auto &points = table->points;
        if (!(firstKeV >= points.front().energyKeV && lastKeV <= points.back().energyKeV))
            throw std::out_of_range("stopping table does not cover the energy grid");
        const auto index = static_cast<std::size_t>(table - tables_.begin());
        const double concentration = species.concentration;
        for (std::size_t assembled = 0; assembled < grid.size();) {
            const auto position = offset + assembled;
            const auto inBlock = position % GridCache::blockSize;
            const auto length = std::min(grid.size() - assembled, GridCache::blockSize - inBlock);
            const auto block = position / GridCache::blockSize;
            const auto key = std::tuple{index, originKeV, spacingKeV, block};
            auto cached = worker.blocks.find(key);
            if (cached == worker.blocks.end()) {
                if (worker.blocks.size() >= 64)
                    worker.blocks.clear();
                cached = worker.blocks.emplace(key, gridCache_->get(index, points, originKeV, spacingKeV, block)).first;
            }
            const auto *source = cached->second->data() + inBlock;
            auto *destination = grid.data() + assembled;
            for (std::size_t i = 0; i < length; ++i) {
                destination[i].electronic += concentration * source[i].electronic;
                destination[i].nuclear += concentration * source[i].nuclear;
            }
            assembled += length;
        }
    }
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
