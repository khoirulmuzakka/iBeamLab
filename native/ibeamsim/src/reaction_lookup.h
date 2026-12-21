#pragma once

#include "reaction_moments.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace ibeamsim::reaction_moments {

// Each worker owns its cache. A cell is built only when a fit visits it.
class Lookup {
    struct Cell {
        std::array<WeightedReaction, 4> corners{};
        bool usable = false;
    };

    struct PreparedSchedule {
        std::vector<double> knots;
        std::vector<double> boundaries;
        std::vector<ReactionSegment> segments;
    };

public:
    struct Surface {
        CrossSectionQuery query;
        unsigned branch;
        bool compiled;
        double cutoff;
        std::unordered_map<std::uint64_t, Cell> cells;
        std::span<const double> knots;
        std::span<const double> boundaries;
        std::span<const ReactionSegment> schedule;
        std::unordered_map<std::uint64_t, WeightedReaction> nodes;
        std::shared_ptr<const PreparedSchedule> prepared;
    };

    void prepare(const std::shared_ptr<const DifferentialCrossSection> &provider) {
        if (hasProvider_ != static_cast<bool>(provider) || provider_.lock() != provider ||
            surfaces_.size() > 64) {
            surfaces_.clear();
            cells_ = 0;
        }
        provider_ = provider;
        hasProvider_ = static_cast<bool>(provider);
    }

    Surface &surface(const CrossSectionQuery &query, unsigned branch, double cutoff,
                     const DifferentialCrossSection &provider, bool compile = true) {
        for (auto &entry : surfaces_)
            if (entry.query.channel == query.channel && entry.query.detected == query.detected &&
                entry.query.labCosine == query.labCosine && entry.query.screening == query.screening &&
                entry.branch == branch && entry.compiled == compile && entry.cutoff == cutoff)
                return entry;
        auto prepared = prepare_schedule(provider, query, branch, compile);
        surfaces_.push_back({query, branch, compile, cutoff, {}, prepared->knots, prepared->boundaries,
                             prepared->segments, {}, std::move(prepared)});
        return surfaces_.back();
    }

    WeightedReaction evaluate(Surface &surface, const DifferentialCrossSection &provider,
                              double mean, double variance, double upper, std::span<const double> knots) {
        const auto exact = [&](double energy, double v, double bound) {
            auto query = surface.query;
            query.energyKeV = energy;
            return integrate(provider, query, surface.branch, v, surface.cutoff, bound, knots, false, surface.schedule);
        };
        const double sigma = std::sqrt(variance);
        if (!(sigma >= .125 && sigma <= 1024. && mean > 0. && mean <= 1e6))
            return exact(mean, variance, upper);

        constexpr int subdivisions = 16;
        static const auto mantissas = [] {
            std::array<double, subdivisions + 1> values{};
            for (int i = 0; i <= subdivisions; ++i)
                values[i] = std::exp2(static_cast<double>(i) / subdivisions);
            return values;
        }();
        int exponent;
        const double mantissa = 2. * std::frexp(sigma, &exponent);
        --exponent;
        const int subdivision = static_cast<int>(
            std::upper_bound(mantissas.begin(), mantissas.end(), mantissa) - mantissas.begin()) - 1;
        const int row = subdivisions * exponent + subdivision;
        const double lowSigma = std::ldexp(mantissas[subdivision], exponent);
        const double highSigma = std::ldexp(mantissas[subdivision + 1], exponent);
        const double step = std::min(.75, std::ldexp(.25, exponent));
        const auto column = static_cast<std::uint32_t>(mean / step);
        const double left = column * step, right = left + step;
        // A cell touching a physical support boundary depends on that boundary
        // and can change sharply as the beam energy varies during fitting.
        if (left - 8. * highSigma <= surface.cutoff || right + 8. * highSigma >= upper)
            return exact(mean, variance, upper);
        const auto key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(row)) << 32) |
                         column;
        auto found = surface.cells.find(key);
        if (found == surface.cells.end()) {
            if (surface.cells.size() == 4096) {
                surface.cells.erase(surface.cells.begin());
                --cells_;
            }
            if (cells_ == 16384) {
                // Evict storage without changing the numerical policy for
                // cells that happen to arrive after the cache is full.
                for (auto &entry : surfaces_)
                    if (!entry.cells.empty() && &entry != &surface) {
                        cells_ -= entry.cells.size();
                        entry.cells.clear();
                        entry.nodes.clear();
                        break;
                    }
            }
            auto &cell = surface.cells[key];
            ++cells_;
            constexpr auto infinite = std::numeric_limits<double>::infinity();
            const auto corner = [&](double energy, double width, int widthRow) {
                // All supported energy spacings are multiples of 1/32 keV,
                // including the capped spacing across width octaves.
                const auto energyIndex = static_cast<std::uint32_t>(32. * energy);
                const auto nodeKey = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(widthRow)) << 32) |
                                     energyIndex;
                if (const auto node = surface.nodes.find(nodeKey); node != surface.nodes.end())
                    return node->second;
                if (surface.nodes.size() == 4096)
                    surface.nodes.erase(surface.nodes.begin());
                const auto result = exact(energy, width * width, infinite);
                surface.nodes.emplace(nodeKey, result);
                return result;
            };
            cell.corners = {corner(left, lowSigma, row), corner(right, lowSigma, row),
                            corner(left, highSigma, row + 1), corner(right, highSigma, row + 1)};
            const double centerEnergy = std::midpoint(left, right);
            const double centerSigma = std::midpoint(lowSigma, highSigma);
            const auto reference = exact(centerEnergy, centerSigma * centerSigma, infinite);
            const auto estimate = interpolate(cell, centerEnergy, .5, .5);
            double smallest = reference.crossSection, largest = smallest;
            for (const auto &node : cell.corners) {
                smallest = std::min(smallest, node.crossSection);
                largest = std::max(largest, node.crossSection);
            }
            cell.usable = largest == 0. ||
                (smallest > 0. && largest <= 1.5 * smallest &&
                 std::abs(estimate.crossSection - reference.crossSection) <= .002 * reference.crossSection &&
                 std::abs(estimate.energy - reference.energy) <= .015 + .004 * centerSigma &&
                 std::abs(std::sqrt(estimate.variance) - std::sqrt(reference.variance)) <= .015 + .004 * centerSigma);
            found = surface.cells.find(key);
        }
        if (!found->second.usable)
            return exact(mean, variance, upper);
        return interpolate(found->second, mean, (mean - left) / step,
                           (sigma - lowSigma) / (highSigma - lowSigma));
    }

private:
    std::shared_ptr<const PreparedSchedule> prepare_schedule(const DifferentialCrossSection &provider,
                                                             const CrossSectionQuery &query, unsigned branch,
                                                             bool compile) {
        const auto build = [&] {
            auto result = std::make_shared<PreparedSchedule>();
            if (const auto *r33 = dynamic_cast<const R33CrossSection *>(&provider)) {
                r33->append_energy_boundaries(query.channel, query.detected, query.labCosine, result->boundaries);
                std::sort(result->boundaries.begin(), result->boundaries.end());
            }
            provider.append_weighting_knots(query.channel, query.detected, query.labCosine, result->knots);
            append_kinematic_thresholds(query.channel, query.detected, query.labCosine, result->knots);
            std::sort(result->knots.begin(), result->knots.end());
            result->knots.erase(std::unique(result->knots.begin(), result->knots.end()), result->knots.end());
            if (compile)
                result->segments = compile_schedule(provider, query, branch, result->knots);
            return result;
        };
        const auto owner = provider_.lock();
        if (owner.get() != &provider)
            return build();
        struct Entry {
            std::weak_ptr<const DifferentialCrossSection> provider;
            CrossSectionQuery query;
            unsigned branch;
            bool compiled;
            std::shared_ptr<const PreparedSchedule> schedule;
        };
        static std::mutex mutex;
        static std::deque<Entry> shared;
        const std::lock_guard lock(mutex);
        for (const auto &entry : shared)
            if (entry.provider.lock() == owner && entry.branch == branch && entry.compiled == compile &&
                entry.query.channel == query.channel && entry.query.detected == query.detected &&
                entry.query.labCosine == query.labCosine && entry.query.screening == query.screening)
                return entry.schedule;
        std::erase_if(shared, [](const Entry &entry) { return entry.provider.expired(); });
        if (shared.size() >= 128)
            shared.pop_front();
        auto schedule = build();
        shared.push_back({owner, query, branch, compile, schedule});
        return schedule;
    }

    static WeightedReaction interpolate(const Cell &cell, double mean, double x, double y) {
        x = std::clamp(x, 0., 1.);
        y = std::clamp(y, 0., 1.);
        const std::array weights{(1. - x) * (1. - y), x * (1. - y), (1. - x) * y, x * y};
        double zero = 0., first = 0., second = 0.;
        for (std::size_t i = 0; i < cell.corners.size(); ++i) {
            const auto &corner = cell.corners[i];
            const double mass = weights[i] * corner.crossSection;
            const double offset = corner.energy - mean;
            zero += mass;
            first += mass * offset;
            second += mass * (corner.variance + offset * offset);
        }
        if (zero == 0.)
            return {0., mean, 0.};
        const double offset = first / zero;
        return {zero, mean + offset, std::max(0., second / zero - offset * offset)};
    }

    std::weak_ptr<const DifferentialCrossSection> provider_;
    bool hasProvider_ = false;
    std::deque<Surface> surfaces_;
    std::size_t cells_ = 0;
};

} // namespace ibeamsim::reaction_moments
