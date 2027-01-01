#pragma once

#include "two_piece_normal.h"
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
    constexpr int lookupRadius = 5 * gridScale;
    const auto primitive = [](double z) {
        return z * std::erfc(-z / std::numbers::sqrt2) / 2 +
               std::exp(-z * z / 2) / std::sqrt(2 * std::numbers::pi);
    };
    static const auto grid = [primitive] {
        std::array<double, 2 * lookupRadius + 1> values{};
        const double tail = primitive(-5.);
        for (int i = -lookupRadius; i <= lookupRadius; ++i)
            values[i + lookupRadius] = gridScale * (primitive(static_cast<double>(i) / gridScale) - tail);
        values.front() = 0.;
        values.back() = lookupRadius;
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
            const double shifted = coordinate + lookupRadius;
            const auto offset = static_cast<std::size_t>(shifted);
            const double first = grid[offset];
            return first + (shifted - static_cast<double>(offset)) * (grid[offset + 1] - first);
        };
        const auto cumulative = [&](double coordinate) {
            return std::clamp(integralScale *
                (integral(coordinate) - integral(coordinate - normalizedWidth)), 0., 1.);
        };
        const double startCoordinate = (edges[index] - lower) * scale;
        double previous = cumulative(startCoordinate);
        const double end = upper + extent;
        const double coordinateStep = linearSpacing * scale;
        double coordinate = startCoordinate;
        if (linearSpacing > 0 && sigma >= 8 * linearSpacing) {
            // For a broad response on a linear calibration, interpolate the
            // CDF at the odd edges of a six-channel block. The even edges
            // retain the tabulated values, including the block's total area.
            for (; index + 6 <= counts.size() && edges[index + 6] <= end; index += 6) {
                const double c0 = previous;
                const double c2 = std::max(c0, cumulative(coordinate + 2 * coordinateStep));
                const double c4 = std::max(c2, cumulative(coordinate + 4 * coordinateStep));
                coordinate += 6 * coordinateStep;
                const double c6 = std::max(c4, cumulative(coordinate));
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
            coordinate = linearSpacing > 0 ? coordinate + coordinateStep : (edges[index + 1] - lower) * scale;
            const double next = std::max(previous, cumulative(coordinate));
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

inline void accumulate_asymmetric(std::span<const double> edges, std::span<double> counts,
                                  double lower, double upper, const straggling_shape::TwoPieceNormal &shape,
                                  double yield, bool useLookup, double linearSpacing) {
    const double width = upper - lower;
    const double widest = std::max(shape.lowSigma, shape.highSigma);
    const bool interval = width > std::max(1e-8, widest * 1e-4);
    constexpr int scale = 2048;
    constexpr int radius = 8 * scale;
    static const auto primitive = [] {
        std::array<double, radius + 1> values{};
        for (int i = 0; i <= radius; ++i) {
            const double z = -static_cast<double>(i) / scale;
            values[i] = .5 * z * std::erfc(-z / std::numbers::sqrt2) +
                        std::exp(-.5 * z * z) / std::sqrt(2. * std::numbers::pi);
        }
        return values;
    }();
    const bool tabulatedInterval = useLookup && width >= 4. * widest / scale;
    const double normalization = 2. / (shape.lowSigma + shape.highSigma);
    const double lowScale = scale / shape.lowSigma, highScale = scale / shape.highSigma;
    const double lowFactor = normalization * shape.lowSigma * shape.lowSigma;
    const double highFactor = normalization * shape.highSigma * shape.highSigma;
    const double shift = straggling_shape::normalMeanAbs * (shape.lowSigma - shape.highSigma);
    const double inverseWidth = interval ? 1. / width : 0.;
    const auto tabulatedPrimitive = [&](double coordinate) {
        if (coordinate >= radius)
            return 0.;
        const auto index = static_cast<std::size_t>(coordinate);
        return std::lerp(primitive[index], primitive[index + 1], coordinate - index);
    };
    const double lowJoin = lower + shape.mode, highJoin = upper + shape.mode;
    const double start = lowJoin - responseExtent * shape.lowSigma;
    const double end = highJoin + responseExtent * shape.highSigma;
    auto index = channel_at(edges, start, linearSpacing);
    const auto depositBin = [&](double next, double &previous) {
        next = std::max(previous, next);
        counts[index++] += yield * (next - previous);
        previous = next;
    };
    if (!interval && useLookup) {
        const double midpoint = std::midpoint(lower, upper);
        const double lowMass = normalization * shape.lowSigma;
        const double highMass = normalization * shape.highSigma;
        const double lowErfScale = 1. / (shape.lowSigma * std::numbers::sqrt2);
        const double highErfScale = 1. / (shape.highSigma * std::numbers::sqrt2);
        const auto offset = [&](double edge) { return (edge - midpoint) - shape.mode; };
        const auto leftCdf = [&](double x) { return lowMass * (.5 * (1. + lookup_erf(x * lowErfScale))); };
        const auto rightCdf = [&](double x) { return 1. - highMass * (.5 * (1. + lookup_erf(-x * highErfScale))); };
        const double initial = offset(edges[index]);
        double previous = initial <= 0. ? leftCdf(initial) : rightCdf(initial);
        for (; index < counts.size() && edges[index] <= end;) {
            const double x = offset(edges[index + 1]);
            if (x > 0.)
                break;
            depositBin(leftCdf(x), previous);
        }
        while (index < counts.size() && edges[index] <= end)
            depositBin(rightCdf(offset(edges[index + 1])), previous);
        return;
    }
    if (!tabulatedInterval) {
        const auto cumulative = [&](double edge) {
            if (interval)
                return std::clamp((shape.cdf_integral(edge - lower) - shape.cdf_integral(edge - upper)) *
                                  inverseWidth, 0., 1.);
            const auto energy = edge - std::midpoint(lower, upper);
            return shape.cdf(energy);
        };
        double previous = cumulative(edges[index]);
        while (index < counts.size() && edges[index] <= end)
            depositBin(cumulative(edges[index + 1]), previous);
        return;
    }
    const auto left = [&](double edge) {
        const double coordinate = (lowJoin - edge) * lowScale;
        return std::clamp(lowFactor * inverseWidth *
                          (tabulatedPrimitive(coordinate) - tabulatedPrimitive(coordinate + width * lowScale)),
                          0., 1.);
    };
    const auto middle = [&](double edge) {
        const double x = edge - lowJoin;
        return std::clamp((x + shift + highFactor * tabulatedPrimitive(x * highScale) -
                           lowFactor * tabulatedPrimitive((highJoin - edge) * lowScale)) * inverseWidth, 0., 1.);
    };
    const auto right = [&](double edge) {
        const double coordinate = (edge - highJoin) * highScale;
        return std::clamp(1. + highFactor * inverseWidth *
                          (tabulatedPrimitive(coordinate + width * highScale) - tabulatedPrimitive(coordinate)),
                          0., 1.);
    };
    const auto cumulative = [&](double edge) {
        if (edge <= lowJoin)
            return left(edge);
        return edge < highJoin ? middle(edge) : right(edge);
    };
    double previous = cumulative(edges[index]);
    const auto region = [&](double limit, double activeSigma, const auto &evaluate) {
        if (linearSpacing > 0. && activeSigma >= 8. * linearSpacing) {
            // Only the widths used within this region constrain the block.
            while (index + 6 <= counts.size() && edges[index + 6] <= limit) {
                const double c0 = previous;
                const double c2 = std::max(c0, evaluate(edges[index + 2]));
                const double c4 = std::max(c2, evaluate(edges[index + 4]));
                const double c6 = std::max(c4, evaluate(edges[index + 6]));
                const auto pair = [&](std::size_t offset, double low, double center, double high) {
                    center = std::clamp(center, low, high);
                    counts[index + offset] += yield * (center - low);
                    counts[index + offset + 1] += yield * (high - center);
                };
                pair(0, c0, (5 * c0 + 15 * c2 - 5 * c4 + c6) / 16, c2);
                pair(2, c2, (-c0 + 9 * c2 + 9 * c4 - c6) / 16, c4);
                pair(4, c4, (c0 - 5 * c2 + 15 * c4 + 5 * c6) / 16, c6);
                previous = c6;
                index += 6;
            }
        }
        while (index < counts.size() && edges[index + 1] <= limit)
            depositBin(evaluate(edges[index + 1]), previous);
    };
    const auto crossJoin = [&](double join) {
        if (index < counts.size() && edges[index] < join)
            depositBin(cumulative(edges[index + 1]), previous);
    };
    region(lowJoin, shape.lowSigma, left);
    crossJoin(lowJoin);
    region(highJoin, std::min(shape.lowSigma, shape.highSigma), middle);
    crossJoin(highJoin);
    region(end, shape.highSigma, right);
    if (index < counts.size() && edges[index] <= end)
        depositBin(right(edges[index + 1]), previous);

}
} // namespace ibeamsim::detector_response
