#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <numeric>
#include <span>

namespace ibeamsim::detector_response {
inline constexpr double responseExtent = 8;
// The lookup path omits at most 3.8e-8 of a Gaussian's area. Keep
// the full response extent for analytic rendering and channel sizing.
inline constexpr double lookupResponseExtent = 5.5;
// Shared by all workers and independent of detector calibration and FWHM.
// The Gaussian deposition interval is ±8 sigma (approximately ±5.66 here).
inline constexpr int erfGridScale = 2048;
inline constexpr int erfGridRadius = 6 * erfGridScale;
inline const auto erfGrid = [] {
    std::array<double, 2 * erfGridRadius + 1> values{};
    for (int i = -erfGridRadius; i <= erfGridRadius; ++i)
        values[i + erfGridRadius] = std::erf(static_cast<double>(i) / erfGridScale);
    return values;
}();

inline double lookup_erf(double x) {
    const double coordinate = std::clamp(x * erfGridScale + erfGridRadius, 0.,
                                        static_cast<double>(2 * erfGridRadius));
    const auto index = std::min(static_cast<std::size_t>(coordinate), erfGrid.size() - 2);
    const double low = erfGrid[index];
    return low + (coordinate - static_cast<double>(index)) * (erfGrid[index + 1] - low);
}

inline std::size_t channel_at(std::span<const double> edges, double energy, double linearSpacing) {
    if (energy < edges.front())
        return 0;
    if (energy >= edges.back())
        return edges.size() - 1;
    if (linearSpacing > 0) {
        const double coordinate = (energy - edges.front()) / linearSpacing;
        if (coordinate >= 0 && coordinate < static_cast<double>(edges.size() - 1)) {
            const auto estimated = static_cast<std::size_t>(coordinate);
            if (edges[estimated] <= energy && energy < edges[estimated + 1])
                return estimated;
        }
    }
    const auto upper = std::upper_bound(edges.begin() + 1, edges.end(), energy);
    return static_cast<std::size_t>(upper - edges.begin() - 1);
}

inline void deposit_point(std::span<const double> edges, std::span<double> counts, double energy,
             double sigma, double yield, bool useLookup, double linearSpacing) {
    if (sigma == 0) {
        if (energy >= edges.front() && energy < edges.back())
            counts[channel_at(edges, energy, linearSpacing)] += yield;
        return;
    }
    const double extent = (useLookup ? lookupResponseExtent : responseExtent) * sigma;
    const double lower = energy - extent;
    const double upper = energy + extent;
    if (lower > edges.back() || upper < edges.front())
        return;
    auto index = channel_at(edges, lower, linearSpacing);
    const double scale = 1 / (sigma * std::numbers::sqrt2);
    auto accumulate = [&](auto erf) {
        double previous = erf((edges[index] - energy) * scale);
        const double halfYield = yield / 2;
        for (; index < counts.size() && edges[index] <= upper; ++index) {
            const double next = erf((edges[index + 1] - energy) * scale);
            counts[index] += halfYield * (next - previous);
            previous = next;
        }
    };
    if (useLookup)
        accumulate([](double x) { return lookup_erf(x); });
    else
        accumulate([](double x) { return std::erf(x); });
}

// Convolve a constant-yield energy interval with the Gaussian response.
inline void deposit_interval(std::span<const double> edges, std::span<double> counts, double lower,
                  double upper, double sigma, double yield, bool useLookup, double linearSpacing) {
    const double width = upper - lower;
    constexpr int gridScale = 2048;
    constexpr int gridRadius = 8 * gridScale;
    constexpr int lookupRadius = 5 * gridScale;
    const auto primitive = [](double z) {
        return z * std::erfc(-z / std::numbers::sqrt2) / 2 +
               std::exp(-z * z / 2) / std::sqrt(2 * std::numbers::pi);
    };
    static const auto grid = [primitive] {
        std::array<double, 2 * gridRadius + 1> values{};
        const double tail = primitive(-5.);
        for (int i = -gridRadius; i <= gridRadius; ++i)
            values[i + gridRadius] = gridScale * (primitive(static_cast<double>(i) / gridScale) - tail);
        values[gridRadius - lookupRadius] = 0.;
        values[gridRadius + lookupRadius] = lookupRadius;
        return values;
    }();
    // Sub-grid intervals magnify the interpolation error in the difference
    // of two primitives. Keep the analytic convolution for those intervals.
    if (useLookup && sigma > 0 && width >= 2. * sigma / gridScale &&
        std::isfinite(gridScale / sigma) &&
        std::isfinite(width * (gridScale / sigma))) {
        // The omitted Gaussian tail beyond five standard deviations is below
        // 3e-7 per side. Use the same linear continuation as the analytic CDF.
        const double extent = 5 * sigma;
        auto index = channel_at(edges, lower - extent, linearSpacing);
        const double scale = gridScale / sigma;
        const double integralScale = (sigma / width) / gridScale;
        const double normalizedWidth = width * scale;
        const auto integral = [&](double coordinate) {
            if (coordinate <= -lookupRadius)
                return 0.;
            if (coordinate >= lookupRadius)
                return coordinate;
            const double shifted = coordinate + gridRadius;
            const auto offset = static_cast<std::size_t>(shifted);
            const double first = grid[offset];
            return first + (shifted - static_cast<double>(offset)) * (grid[offset + 1] - first);
        };
        const auto cumulative = [&](double edge) {
            const double coordinate = (edge - lower) * scale;
            return std::clamp(integralScale *
                (integral(coordinate) - integral(coordinate - normalizedWidth)), 0., 1.);
        };
        double previous = cumulative(edges[index]);
        const double end = upper + extent;
        if (linearSpacing > 0 && sigma >= 8 * linearSpacing) {
            // For a broad response on a linear calibration, interpolate the
            // CDF at the odd edges of a six-channel block. The even edges
            // retain the tabulated values, including the block's total area.
            for (; index + 6 <= counts.size() && edges[index + 6] <= end; index += 6) {
                const double c0 = previous;
                const double c2 = std::max(c0, cumulative(edges[index + 2]));
                const double c4 = std::max(c2, cumulative(edges[index + 4]));
                const double c6 = std::max(c4, cumulative(edges[index + 6]));
                const double c1 = (5 * c0 + 15 * c2 - 5 * c4 + c6) / 16;
                const double c3 = (-c0 + 9 * c2 + 9 * c4 - c6) / 16;
                const double c5 = (c0 - 5 * c2 + 15 * c4 + 5 * c6) / 16;
                const auto pair = [&](std::size_t offset, double low, double center, double high) {
                    center = std::clamp(center, low, high);
                    counts[index + offset] += yield * (center - low);
                    counts[index + offset + 1] += yield * (high - center);
                };
                pair(0, c0, c1, c2);
                pair(2, c2, c3, c4);
                pair(4, c4, c5, c6);
                previous = c6;
            }
        }
        for (; index < counts.size() && edges[index] <= end; ++index) {
            const double next = std::max(previous, cumulative(edges[index + 1]));
            counts[index] += yield * (next - previous);
            previous = next;
        }
        return;
    }
    static const double analyticTail = primitive(-responseExtent);
    const auto cdf = [&](double edge) {
        if (sigma == 0)
            return std::clamp((edge - lower) / width, 0., 1.);
        const auto integral = [&](double z) {
            if (z <= -8)
                return 0.;
            if (z >= 8)
                return z;
            return primitive(z) - analyticTail;
        };
        return std::clamp(sigma / width *
            (integral((edge - lower) / sigma) - integral((edge - upper) / sigma)), 0., 1.);
    };
    const double supportLow = lower - responseExtent * sigma;
    const double supportHigh = upper + responseExtent * sigma;
    const auto start = std::upper_bound(edges.begin() + 1, edges.end(), supportLow);
    auto index = static_cast<std::size_t>(start - edges.begin() - 1);
    double cumulative = cdf(edges[index]);
    for (; index < counts.size() && edges[index] <= supportHigh; ++index) {
        const double next = std::max(cumulative, cdf(edges[index + 1]));
        counts[index] += yield * (next - cumulative);
        cumulative = next;
    }
}

inline void accumulate(std::span<const double> edges, std::span<double> counts,
                       double lower, double upper, double sigma, double yield,
                       bool useLookup, double linearSpacing) {
    if (upper - lower > std::max(1e-8, sigma * 1e-4))
        deposit_interval(edges, counts, lower, upper, sigma, yield, useLookup, linearSpacing);
    else
        deposit_point(edges, counts, std::midpoint(lower, upper), sigma, yield, useLookup, linearSpacing);
}
} // namespace ibeamsim::detector_response
