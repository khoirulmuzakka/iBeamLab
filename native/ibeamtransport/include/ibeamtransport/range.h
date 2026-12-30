#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace ibeamtransport {

using WeakNoiseIntegrals = std::array<std::vector<double>, 5>;

WeakNoiseIntegrals build_weak_noise_integrals(double spacing, std::span<const double> power,
    std::span<const double> varianceRates, std::span<const double> j2);
void build_weak_noise_integrals(WeakNoiseIntegrals &output, double spacing, std::span<const double> power,
    std::span<const double> varianceRates, std::span<const double> j2, bool withThird);

struct WeakNoiseCorrection {
    double mean = 0., third = 0.;
};

// Cumulative integrals on a uniform grid starting at the transport cutoff.
// The tables are written by the thread that owns the simulation workspace.
struct TransportTable {
    bool hasVariance = false;
    std::size_t failedSteps = 0;
    double maximumEnergy = 0;
    double spacing = 0;
    std::vector<double> ranges, stoppingPowers, varianceIntegral, thirdIntegral, fourthIntegral;
    WeakNoiseIntegrals weakNoise;
};

struct RangePoint {
    std::size_t index;
    double fraction;
};

struct RangeArrival {
    double energy;
    double initialPower = 1, finalPower = 1, addedVariance = 0, addedThird = 0;
    RangePoint start{}, end{};
};

inline RangePoint range_point(const TransportTable &table, double cutoff, double energy) {
    const double coordinate = (energy - cutoff) / table.spacing;
    const auto index = std::min(static_cast<std::size_t>(std::max(0., coordinate)), table.ranges.size() - 2);
    return {index, std::clamp(coordinate - static_cast<double>(index), 0., 1.)};
}

inline double interpolate(std::span<const double> values, RangePoint point) {
    return std::lerp(values[point.index], values[point.index + 1], point.fraction);
}

inline RangePoint inverse_range(const TransportTable &table, double range, std::size_t end) {
    const auto &values = table.ranges;
    // Thin traversals often stay in the same interval or cross one knot.
    // Search the remaining prefix only when the local bracket misses.
    if (range < values[end]) {
        --end;
        if (range < values[end])
            end = static_cast<std::size_t>(
                std::lower_bound(values.begin() + 1, values.begin() + end + 1, range) - values.begin() - 1);
    }
    return {end, (range - values[end]) / (values[end + 1] - values[end])};
}

inline double range_energy(const TransportTable &table, double cutoff, RangePoint point) {
    return cutoff + table.spacing * (static_cast<double>(point.index) + point.fraction);
}

inline double integral_difference(std::span<const double> values, RangePoint high, RangePoint low) {
    if (high.index == low.index)
        return (high.fraction - low.fraction) * (values[high.index + 1] - values[high.index]);
    return high.fraction * (values[high.index + 1] - values[high.index]) +
           (values[high.index] - values[low.index + 1]) +
           (1. - low.fraction) * (values[low.index + 1] - values[low.index]);
}

inline WeakNoiseCorrection weak_noise_correction(const WeakNoiseIntegrals &tables,
    std::span<const double> j2, RangePoint start, RangePoint end, double normalizedVariance,
    double finalPower, bool withThird) {
    if (tables[0].empty())
        return {};
    const double a = normalizedVariance + interpolate(j2, start);
    const auto integral = [&](std::size_t k) { return integral_difference(tables[k], start, end); };
    const double curvature = integral(0);
    const double curvatureJ = integral(1);
    const double first = std::fma(a, curvature, -curvatureJ);
    WeakNoiseCorrection result{-.5 * finalPower * first};
    if (withThird) {
        const double squared = std::fma(a, std::fma(a, curvature, -2. * curvatureJ), integral(2));
        result.third = 3. * finalPower * finalPower * finalPower *
            (std::fma(a, integral(3), -integral(4)) - squared);
    }
    return result;
}

inline RangeArrival range_arrival(const TransportTable &table, double cutoff, double energy, double distance,
                                  bool withVariance, bool withThird = false, bool withPowers = false) {
    const auto initial = range_point(table, cutoff, energy);
    const double remaining = interpolate(table.ranges, initial) - distance;
    if (remaining <= 0)
        return {cutoff};
    const auto final = inverse_range(table, remaining, initial.index);
    RangeArrival result{range_energy(table, cutoff, final)};
    result.start = initial;
    result.end = final;
    if (withVariance || withPowers) {
        const auto power = [&](RangePoint point) {
            if (!table.stoppingPowers.empty())
                return interpolate(table.stoppingPowers, point);
            // The piecewise-linear range map has dE/dR equal to its inverse slope.
            const auto index = std::min(point.index, table.ranges.size() - 2);
            return table.spacing / (table.ranges[index + 1] - table.ranges[index]);
        };
        result.initialPower = power(initial);
        result.finalPower = power(final);
    }
    if (withVariance)
        result.addedVariance = std::max(0., integral_difference(table.varianceIntegral, initial, final));
    if (withThird)
        result.addedThird = integral_difference(table.thirdIntegral, initial, final);
    return result;
}

} // namespace ibeamtransport

