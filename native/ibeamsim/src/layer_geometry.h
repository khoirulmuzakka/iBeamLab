#pragma once

#include <ibeamcore/sample.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace ibeamsim::layer_geometry {

inline bool rough(const ibeamcore::Layer &layer) {
    return layer.thickness > 0 && layer.roughness > 0;
}

inline bool porous(const ibeamcore::Layer &layer) {
    return layer.thickness > 0 && layer.porosityFraction > 0;
}

template <class Predicate>
bool any_layer(const ibeamcore::Sample &sample, Predicate predicate) {
    return std::ranges::any_of(sample.layers, predicate) ||
           std::ranges::any_of(sample.foils, [&](const auto &foil) {
               return std::ranges::any_of(foil.layers, predicate);
           });
}

// Integrated covariance of the solid indicator for overlapping spherical
// pores with Poisson-distributed centers. Divide by the solid fraction
// to express the variance per unit of solid areal path.
inline double pore_path_variance_rate(const ibeamcore::Layer &layer) {
    if (!porous(layer))
        return 0.;
    const double fraction = layer.porosityFraction;
    const double intensity = -std::log1p(-fraction);
    const auto covariance = [&](double x) {
        const double overlap = (1 - x) * (1 - x) * (1 + x / 2);
        return std::exp(-intensity * (1 - overlap)) * -std::expm1(-intensity * overlap);
    };
    constexpr int steps = 32;
    double sum = fraction;
    for (int i = 1; i < steps; ++i)
        sum += (i % 2 == 0 ? 2 : 4) * covariance(static_cast<double>(i) / steps);
    return 2 * layer.poreDiameter * sum / (3 * steps);
}

// Regularized lower gamma integral. Use the convergent series below the
// transition and a continued fraction for the complementary tail above it.
inline double gamma_cdf(double shape, double x) {
    if (x == 0)
        return 0.;
    const double scale = std::exp(shape * std::log(x) - x - std::lgamma(shape));
    constexpr double tolerance = 8 * std::numeric_limits<double>::epsilon();
    constexpr double tiny = 1e-300;
    if (x < shape + 1) {
        double term = 1 / shape;
        double sum = term;
        for (int i = 1; i <= 10000; ++i) {
            term *= x / (shape + i);
            sum += term;
            if (term <= sum * tolerance)
                return std::clamp(scale * sum, 0., 1.);
        }
    } else {
        double b = x + 1 - shape;
        double c = 1 / tiny;
        double d = 1 / b;
        double product = d;
        for (int i = 1; i <= 10000; ++i) {
            const double a = i * (shape - i);
            b += 2;
            d = b + a * d;
            c = b + a / c;
            if (std::abs(d) < tiny) d = std::copysign(tiny, d);
            if (std::abs(c) < tiny) c = std::copysign(tiny, c);
            d = 1 / d;
            const double factor = c * d;
            product *= factor;
            if (std::abs(factor - 1) <= tolerance)
                return std::clamp(1 - scale * product, 0., 1.);
        }
    }
    throw std::runtime_error("roughness thickness distribution did not converge");
}

inline std::vector<double> thickness_samples(const ibeamcore::Layer &layer, std::size_t count) {
    constexpr double fwhmToSigma = 1 / 2.3548200450309493;
    const double relativeSigma = (layer.roughness / layer.thickness) * fwhmToSigma;
    if (!(relativeSigma <= 100))
        throw std::invalid_argument("roughness exceeds the supported thickness distribution range");
    std::vector<double> values;
    values.reserve(count);
    double previousMoment = 0;
    for (std::size_t i = 1; i < count; ++i) {
        const double probability = static_cast<double>(i) / static_cast<double>(count);
        double moment;
        if (relativeSigma < 0.002) {
            // The narrow gamma distribution approaches a normal distribution.
            double lower = -10, upper = 10;
            for (int step = 0; step < 48; ++step) {
                const double middle = std::midpoint(lower, upper);
                if (std::erfc(-middle / std::numbers::sqrt2) / 2 < probability)
                    lower = middle;
                else
                    upper = middle;
            }
            const double z = std::midpoint(lower, upper);
            moment = probability - relativeSigma * std::exp(-z * z / 2) / std::sqrt(2 * std::numbers::pi);
        } else {
            const double shape = 1 / (relativeSigma * relativeSigma);
            // Search in log space so broad distributions can approach zero.
            double lower = -740, upper = std::log(shape + 20 * std::sqrt(shape) + 50);
            for (int step = 0; step < 56; ++step) {
                const double middle = std::midpoint(lower, upper);
                if (gamma_cdf(shape, std::exp(middle)) < probability)
                    lower = middle;
                else
                    upper = middle;
            }
            moment = gamma_cdf(shape + 1, std::exp(std::midpoint(lower, upper)));
        }
        // Conditional means preserve the nominal thickness after averaging.
        moment = std::max(previousMoment, moment);
        values.push_back((moment - previousMoment) * count * layer.thickness);
        previousMoment = moment;
    }
    values.push_back((1 - previousMoment) * count * layer.thickness);
    return values;
}

} // namespace ibeamsim::layer_geometry
