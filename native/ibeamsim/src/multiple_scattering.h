#pragma once

#include <ibeamcore/isotopes.h>
#include <ibeamsim/engine.h>

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cstdint>
#include <limits>
#include <span>
#include <cmath>
#include <numbers>

namespace ibeamsim::multiple_scattering {

// Log HWHM at reduced thicknesses 2^(i/2 - 10).
// Amsel: Fourier inversion of Eqs. 24 and 44 with the Thomas-Fermi parameters.
// Szilagyi: DEPTH TAUFI.DAT, interpolated in its log-angle coordinates and
// converted from the tabulated projected FWHM to HWHM.
inline constexpr std::array amselLogWidth{
    -10.4507053, -9.894489432, -9.338820336, -8.783996851, -8.230472456,
    -7.678925089, -7.130347904, -6.58615567, -6.048289343, -5.519281694,
    -5.002227918, -4.500602509, -4.017899201, -3.557149846, -3.120462462,
    -2.70874079, -2.321673404, -1.957958696, -1.615648188, -1.292486538,
    -0.9861747134, -0.6945372385, -0.4156077702, -0.1476584869, 0.1108033892,
    0.3610552982, 0.6041851373, 0.84111773, 1.072639376, 1.29941954,
    1.522029459, 1.740957897, 1.956624332, 2.169389938, 2.379566792,
    2.587425368, 2.793200969, 2.997098943, 3.199299093, 3.399959362,
    3.599218925, 3.797200787, 3.994013991, 4.189755472, 4.384511645,
    4.578359755, 4.771369028
};
inline constexpr std::array szilagyiLogWidth{
    -10.68491057, -10.078519, -9.477718351, -8.883493964, -8.296963014,
    -7.719426409, -7.152198799, -6.596774419, -6.054723329, -5.527574439,
    -5.016870497, -4.524050723, -4.05034267, -3.596794297, -3.164033359,
    -2.752330096, -2.36163714, -1.991402901, -1.640851564, -1.30891828,
    -0.9941821385, -0.6951787311, -0.4104106792, -0.1381752667, 0.1229066915,
    0.3743028473, 0.6173787704, 0.8533010771, 1.083086464, 1.30775814,
    1.528023755, 1.744659817, 1.958238472, 2.169236431, 2.378111154,
    2.585217268, 2.790853648, 2.995268556, 3.198675119, 3.401243803,
    3.603122292, 3.804427935, 4.005262731, 4.206501962, 4.410064362,
    4.613626761, 4.81718916
};

inline double evaluate_width_squared(SmallAngleScatteringModel model, double thickness) {
    if (thickness <= 0.)
        return 0.;
    const auto &widths = model == SmallAngleScatteringModel::amsel ? amselLogWidth : szilagyiLogWidth;
    const double coordinate = 2. * (std::log2(thickness) + 10.);
    const auto lower = static_cast<std::size_t>(
        std::clamp(coordinate, 0., static_cast<double>(widths.size() - 2)));
    return std::exp(2. * std::lerp(widths[lower], widths[lower + 1], coordinate - lower));
}

inline double reduced_width_squared(SmallAngleScatteringModel model, double thickness) {
    constexpr int firstExponent = -10;
    constexpr int lastExponent = 12;
    constexpr std::size_t bins = 128;
    constexpr double split = std::numbers::sqrt2;
    constexpr auto count = lastExponent - firstExponent + 1;
    const auto tabulate = [](SmallAngleScatteringModel selection) {
        std::array<std::array<std::array<double, bins + 1>, 2>, count> values{};
        for (int exponent = firstExponent; exponent <= lastExponent; ++exponent) {
            for (std::size_t i = 0; i <= bins; ++i) {
                const double fraction = static_cast<double>(i) / bins;
                values[exponent - firstExponent][0][i] = evaluate_width_squared(
                    selection, std::ldexp(std::lerp(1., split, fraction), exponent));
                values[exponent - firstExponent][1][i] = evaluate_width_squared(
                    selection, std::ldexp(std::lerp(split, 2., fraction), exponent));
            }
        }
        return values;
    };
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == sizeof(std::uint64_t));
    if (!(thickness >= 0x1p-10 && thickness < 0x1p13))
        return evaluate_width_squared(model, thickness);
    static const auto amsel = tabulate(SmallAngleScatteringModel::amsel);
    static const auto szilagyi = tabulate(SmallAngleScatteringModel::szilagyi);
    constexpr std::uint64_t fractionMask = (std::uint64_t{1} << 52) - 1;
    const auto bits = std::bit_cast<std::uint64_t>(thickness);
    const auto exponent = static_cast<int>(bits >> 52) - 1023;
    const auto mantissa = std::bit_cast<double>((bits & fractionMask) | (std::uint64_t{1023} << 52));
    const bool upper = mantissa >= split;
    const double coordinate = upper ? (mantissa - split) * (bins / (2. - split))
                                   : (mantissa - 1.) * (bins / (split - 1.));
    const auto index = std::min(static_cast<std::size_t>(coordinate), bins - 1);
    const auto &tables = model == SmallAngleScatteringModel::amsel ? amsel : szilagyi;
    const auto &table = tables[exponent - firstExponent][upper];
    return std::lerp(table[index], table[index + 1], coordinate - index);
}

struct ElementCoefficient {
    int charge;
    double reducedDepthPerArealPath;
    double labVarianceScale;
};

inline std::vector<ElementCoefficient> material_coefficients(Ion ion, const ibeamcore::Layer &material) {
    constexpr double coulombKeVCm = 1.4399645478e-10;
    constexpr double bohrRadiusCm = 5.29177210544e-9;
    constexpr double hwhmToSigma = 1. / 1.1774100225154747;
    const double z1 = ion.atomicNumber;
    // The bare-ion limit applies to MeV protons and helium. For heavier
    // ions use the neutral-projectile Thomas-Fermi radius.
    const double screening = z1 <= 2 ? 0. : std::pow(z1, 2. / 3.);
    std::vector<ElementCoefficient> coefficients;
    for (const auto &species : material.species) {
        if (species.concentration == 0.)
            continue;
        const auto charge = ibeamcore::atomic_number(species.element);
        const double radius = 0.8853 * bohrRadiusCm /
                              std::sqrt(screening + std::pow(charge, 2. / 3.));
        const double scale = hwhmToSigma * 2. * coulombKeVCm * z1 * charge / radius;
        coefficients.push_back({charge, std::numbers::pi * radius * radius * 1e15 * species.concentration,
                                scale * scale});
    }
    return coefficients;
}

struct AngularPath {
    struct ElementState {
        double depth;
        double widthSquared;
    };
    std::array<ElementState, 119> elements;
    std::bitset<119> visited;

    void reset() { visited.reset(); }

    // Width increments depend on cumulative reduced path, independent of
    // the number of numerical steps used to traverse the material.
    double increment(SmallAngleScatteringModel model, std::span<const ElementCoefficient> coefficients,
                     double energySquared, double length, bool accumulate) {
        double variance = 0.;
        for (const auto &item : coefficients) {
            const auto charge = item.charge;
            const bool seen = visited[charge];
            const double end = (seen ? elements[charge].depth : 0.) +
                               item.reducedDepthPerArealPath * length;
            const double width = reduced_width_squared(model, end);
            variance += item.labVarianceScale * (width - (seen ? elements[charge].widthSquared : 0.));
            if (accumulate) {
                elements[charge] = {end, width};
                visited.set(charge);
            }
        }
        return variance / energySquared;
    }
};
struct Moments {
    double angleVariance = 0.; ///< Variance of either projected angular component.
    double energyVariance = 0.;
    double covariance = 0.; ///< Energy covariance with the projected normal direction.
    double angleSensitivity = 0.; ///< Final energy derivative for a constant incidence tilt.
    double energySensitivity = 1.; ///< Final energy derivative with respect to the initial energy.

    void advance(double angularIncrement, double segmentSensitivity, double energyScale) {
        const double propagated = energyScale * covariance;
        energyVariance = energyScale * energyScale * energyVariance +
                         2. * segmentSensitivity * propagated +
                         segmentSensitivity * segmentSensitivity * (angleVariance + angularIncrement / 3.);
        covariance = propagated + segmentSensitivity * (angleVariance + angularIncrement / 2.);
        angleVariance += angularIncrement;
        angleSensitivity = energyScale * angleSensitivity + segmentSensitivity;
        energySensitivity *= energyScale;
    }
};

// Projection of the scattering-angle gradient onto the material-normal
// tangent of one ray. Its full squared norm is one away from collinearity.
inline double angle_projection(double thisNormal, double otherNormal, double cosine, double sine) {
    const double tangent = std::sqrt(std::max(0., 1. - thisNormal * thisNormal));
    return tangent > 1e-10 && sine > 1e-10
        ? std::clamp((thisNormal * cosine - otherNormal) / (tangent * sine), -1., 1.) : 0.;
}

inline double normal_slope(double normalCosine) {
    return std::sqrt(std::max(0., 1. - normalCosine * normalCosine)) / normalCosine;
}

} // namespace ibeamsim::multiple_scattering
