#pragma once

#include "reaction_moments.h"

#include <deque>
#include <memory>
#include <mutex>

namespace ibeamsim::reaction_moments {

// A quadratic is stored in coordinates relative to the center of the
// approved energy interval. Reaction and coverage boundaries are hard breaks.
struct SmoothRegion {
    double lower, upper, center, radius, value, slope, curvature;

    double at(double energy) const {
        const double x = (energy - center) / radius;
        return value + x * (slope + x * curvature);
    }
};

inline std::vector<SmoothRegion> compile_smooth_regions(const DifferentialCrossSection &provider,
                                                       CrossSectionQuery query, unsigned branch,
                                                       std::span<const double> knots,
                                                       std::span<const double> boundaries) {
    const auto *direct = dynamic_cast<const LabCrossSectionTable *>(&provider);
    if (!direct && !dynamic_cast<const R33CrossSection *>(&provider) &&
        !dynamic_cast<const RutherfordCrossSection *>(&provider))
        return {};
    std::vector<double> breaks{1., 1e6};
    for (double energy : boundaries)
        if (energy > breaks[0] && energy < 1e6)
            breaks.push_back(energy);
    append_kinematic_thresholds(query.channel, query.detected, query.labCosine, breaks);
    if (direct || !query.channel.elastic())
        for (double energy : knots)
            if (energy > 1. && energy < 1e6)
                breaks.push_back(energy);
    std::sort(breaks.begin(), breaks.end());
    breaks.erase(std::unique(breaks.begin(), breaks.end()), breaks.end());

    const auto evaluate = [&](double energy) {
        query.energyKeV = energy;
        const auto solutions = two_body(query.channel, query.detected, energy, query.labCosine);
        if (branch >= solutions.size || (direct && !direct->covers(query)))
            return 0.;
        query.branchCount = solutions.size;
        query.solution = solutions.values[branch];
        return provider.weighting_value(query);
    };
    std::vector<SmoothRegion> regions;
    const auto fit = [&](double lo, double hi) -> std::pair<std::optional<SmoothRegion>, bool> {
        const double mid = std::midpoint(lo, hi), radius = (hi - lo) / 2.;
        const double center = evaluate(mid);
        const double left = evaluate(std::nextafter(lo, hi));
        const double right = evaluate(std::nextafter(hi, lo));
        const auto begin = std::upper_bound(knots.begin(), knots.end(), lo);
        const auto end = std::lower_bound(begin, knots.end(), hi);
        if (left == 0. && center == 0. && right == 0. && begin == end)
            return {{}, false};
        if (radius <= .15 * mid && center > 0. && std::min(left, right) >= .6 * center &&
            std::max(left, right) <= 1.5 * center && end - begin <= 64) {
            const SmoothRegion region{lo, hi, mid, radius, center,
                .5 * (right - left), .5 * (right + left) - center};
            const auto matches = [&](double energy) {
                const double xs = evaluate(energy);
                return std::abs(region.at(energy) - xs) <= .00075 * xs;
            };
            bool valid = true;
            double previous = lo;
            for (auto k = begin; valid && k != end; ++k) {
                valid = matches(*k) && matches(std::midpoint(previous, *k));
                previous = *k;
            }
            if (valid && matches(std::midpoint(previous, hi)) &&
                matches(mid - .5 * radius) && matches(mid + .5 * radius))
                return {region, false};
        }
        return {{}, true};
    };
    const auto prepare = [&](auto &&self, double lo, double hi) -> void {
        if (hi - lo < 1. || regions.size() >= 4096)
            return;
        const auto [region, splitNeeded] = fit(lo, hi);
        if (region)
            regions.push_back(*region);
        if (!splitNeeded)
            return;
        const double mid = std::midpoint(lo, hi);
        // A geometric split limits the number of preparatory evaluations
        // over long Rutherford tails while preserving resolution at low energy.
        const double split = hi > 4. * lo ? std::sqrt(lo * hi) : mid;
        self(self, lo, split);
        self(self, split, hi);
    };
    std::vector<SmoothRegion> bridges;
    for (std::size_t i = 1; i < breaks.size(); ++i) {
        if (breaks[i - 1] < 1. || breaks[i] > 1e6)
            continue;
        const auto first = regions.size();
        prepare(prepare, breaks[i - 1], breaks[i]);
        // Bridge artificial subdivision seams. A brick's energy spread
        // can cross these seams while staying inside one validated region.
        for (auto j = first + 1; j < regions.size(); ++j) {
            const auto &left = regions[j - 1];
            const auto &right = regions[j];
            if (left.upper != right.lower)
                continue;
            const auto bridge = fit(left.center, right.center).first;
            if (bridge)
                bridges.push_back(*bridge);
        }
    }
    regions.insert(regions.end(), bridges.begin(), bridges.end());
    // Bridges run from one region's center to its neighbor's center, so
    // sorting by lower energy also keeps the upper endpoints increasing.
    std::sort(regions.begin(), regions.end(),
              [](const auto &a, const auto &b) { return a.lower < b.lower; });
    return regions;
}

// Coalesce neighboring linear ordinates once per lookup schedule. Checking
// both endpoints of every original segment bounds the relative interpolation
// error throughout the segment, including for a Rutherford ratio.
inline void compact_weighting_schedule(std::vector<ReactionSegment> &segments,
                                       std::span<const double> boundaries) {
    constexpr double relativeTolerance = 1e-4;
    constexpr std::size_t maxRun = 32;
    std::size_t out = 0;
    for (std::size_t first = 0; first < segments.size();) {
        const auto start = segments[first];
        auto merged = start;
        std::size_t next = first + 1;
        if (start.rule == SegmentRule::rutherford_ratio || start.rule == SegmentRule::affine) {
            for (; next < segments.size() && next - first < maxRun; ++next) {
                const auto &last = segments[next];
                if (last.rule != start.rule || !std::isfinite(last.upper) ||
                    std::binary_search(boundaries.begin(), boundaries.end(), last.lower))
                    break;
                const double endValue = last.valueAtLower + last.slope * (last.upper - last.lower);
                const double slope = (endValue - start.valueAtLower) / (last.upper - start.lower);
                const auto matches = [&](double energy, double value) {
                    if (!(value > 0.))
                        return false;
                    const double candidate = start.valueAtLower + slope * (energy - start.lower);
                    return std::abs(candidate - value) <= relativeTolerance * value;
                };
                bool valid = true;
                for (std::size_t i = first; valid && i <= next; ++i) {
                    const auto &part = segments[i];
                    valid = matches(part.lower, part.valueAtLower) &&
                        matches(part.upper, part.valueAtLower + part.slope * (part.upper - part.lower));
                }
                if (!valid)
                    break;
                merged.upper = last.upper;
                merged.slope = slope;
            }
        }
        segments[out++] = merged;
        first = next;
    }
    segments.resize(out);
}

// Each worker owns its cache. A cell is built only when a fit visits it.
class ScheduleCache {
    struct PreparedSchedule {
        std::vector<double> knots;
        std::vector<double> boundaries;
        std::vector<ReactionSegment> segments;
        std::vector<SmoothRegion> regions;
    };

public:
    struct Surface {
        CrossSectionQuery query;
        unsigned branch;
        bool compiled, smooth;
        double cutoff;
        std::span<const double> knots;
        std::span<const double> boundaries;
        std::span<const ReactionSegment> schedule;
        std::span<const SmoothRegion> smoothRegions;
        std::shared_ptr<const PreparedSchedule> prepared;
    };

    void prepare(const std::shared_ptr<const DifferentialCrossSection> &provider) {
        if (hasProvider_ != static_cast<bool>(provider) || provider_.lock() != provider ||
            surfaces_.size() > 64) {
            surfaces_.clear();
        }
        provider_ = provider;
        hasProvider_ = static_cast<bool>(provider);
    }

    Surface &surface(const CrossSectionQuery &query, unsigned branch, double cutoff,
                     const DifferentialCrossSection &provider, bool compile = true, bool smooth = false) {
        for (auto &entry : surfaces_)
            if (entry.query.channel == query.channel && entry.query.detected == query.detected &&
                entry.query.labCosine == query.labCosine && entry.query.screening == query.screening &&
                entry.branch == branch && entry.compiled == compile && entry.smooth == smooth && entry.cutoff == cutoff)
                return entry;
        auto prepared = prepare_schedule(provider, query, branch, compile, smooth);
        surfaces_.push_back({query, branch, compile, smooth, cutoff, prepared->knots, prepared->boundaries,
                             prepared->segments, prepared->regions, std::move(prepared)});
        return surfaces_.back();
    }

private:
    std::shared_ptr<const PreparedSchedule> prepare_schedule(const DifferentialCrossSection &provider,
                                                             const CrossSectionQuery &query, unsigned branch,
                                                             bool compile, bool smooth) {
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
            if (compile) {
                result->segments = compile_schedule(provider, query, branch, result->knots);
                if (smooth)
                    compact_weighting_schedule(result->segments, result->boundaries);
            }
            if (smooth)
                result->regions = compile_smooth_regions(provider, query, branch, result->knots, result->boundaries);
            return result;
        };
        const auto owner = provider_.lock();
        if (owner.get() != &provider)
            return build();
        struct Entry {
            std::weak_ptr<const DifferentialCrossSection> provider;
            CrossSectionQuery query;
            unsigned branch;
            bool compiled, smooth;
            std::shared_ptr<const PreparedSchedule> schedule;
        };
        static std::mutex mutex;
        static std::deque<Entry> shared;
        const std::lock_guard lock(mutex);
        for (const auto &entry : shared)
            if (entry.provider.lock() == owner && entry.branch == branch && entry.compiled == compile && entry.smooth == smooth &&
                entry.query.channel == query.channel && entry.query.detected == query.detected &&
                entry.query.labCosine == query.labCosine && entry.query.screening == query.screening)
                return entry.schedule;
        std::erase_if(shared, [](const Entry &entry) { return entry.provider.expired(); });
        if (shared.size() >= 128)
            shared.pop_front();
        auto schedule = build();
        shared.push_back({owner, query, branch, compile, smooth, schedule});
        return schedule;
    }

    std::weak_ptr<const DifferentialCrossSection> provider_;
    bool hasProvider_ = false;
    std::deque<Surface> surfaces_;
};

} // namespace ibeamsim::reaction_moments
