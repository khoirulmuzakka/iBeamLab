#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace ibeamtransport::straggling_shape {

inline constexpr double normalMeanAbs = 0.79788456080286535588;
inline constexpr double varianceCoefficient = 1. - 2. / std::numbers::pi;

struct TwoPieceNormal {
    double mode, lowSigma, highSigma;

    static TwoPieceNormal from_moments(double mean, double variance, double third) {
        const double sigma = std::sqrt(variance);
        if (!(sigma > 0.) || third == 0.)
            return {mean, sigma, sigma};
        // SIMNRA Eqs. 4.81–4.83, inverted with the exact cubic rather
        // than the small-asymmetry expansion. The family has a finite
        // attainable skewness; cap it before either half vanishes.
        const double skew = std::abs(third / variance / sigma);
        constexpr double cubic = 6. / std::numbers::pi - 2.;
        static const double limit = .999999 / std::sqrt(varianceCoefficient);
        static const double maximum = limit * (1. + cubic * limit * limit);
        const double target = std::min(skew / normalMeanAbs, maximum);
        double root = target;
        // The cubic is increasing and concave on the supported interval.
        // Starting from its linear inverse converges monotonically.
        for (int i = 0; i < 8; ++i) {
            const double square = root * root;
            const double correction = (target - root * (1. + cubic * square)) /
                                      (1. + 3. * cubic * square);
            root += correction;
            if (std::abs(correction) <= 1e-14)
                break;
        }
        const double d = std::copysign(std::min(root, limit), third);
        const double center = std::sqrt(1. + (.25 - varianceCoefficient) * d * d);
        return {mean - normalMeanAbs * sigma * d, sigma * (center - d / 2.), sigma * (center + d / 2.)};
    }

    double cdf(double energy, auto &&normalCdf) const {
        const double x = energy - mode;
        const double sum = lowSigma + highSigma;
        if (x <= 0.)
            return 2. * lowSigma / sum * normalCdf(x / lowSigma);
        return 1. - 2. * highSigma / sum * normalCdf(-x / highSigma);
    }

    double cdf(double energy) const {
        return cdf(energy, [](double z) { return .5 * std::erfc(-z / std::numbers::sqrt2); });
    }

    double cdf_integral(double energy, auto &&normalIntegral) const {
        const double x = energy - mode;
        const double sum = lowSigma + highSigma;
        if (x <= 0.)
            return 2. * lowSigma * lowSigma / sum * normalIntegral(x / lowSigma);
        return x + normalMeanAbs * (lowSigma - highSigma) +
               2. * highSigma * highSigma / sum * normalIntegral(-x / highSigma);
    }

    double cdf_integral(double energy) const {
        return cdf_integral(energy, [](double z) {
            return .5 * z * std::erfc(-z / std::numbers::sqrt2) +
                   std::exp(-.5 * z * z) / std::sqrt(2. * std::numbers::pi);
        });
    }
};

} // namespace ibeamtransport::straggling_shape
