#pragma once

#include "two_piece_normal.h"

#include <ibeamsim/cross_section.h>
#include <ibeamsim/r33.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>

namespace ibeamsim::reaction_moments {

struct WeightedReaction {
    double crossSection, energy, variance;
    double third = 0., fourth = 0.;
};

inline double density(double z) {
    return std::exp(-.5 * z * z) / std::sqrt(2. * std::numbers::pi);
}

// Five-node rules for the normalized Gaussian and half-Gaussian measures.
inline constexpr std::array normalNodes{0., -1.355626179974266, 1.355626179974266,
                                        -2.8569700138728056, 2.8569700138728056};
inline constexpr std::array normalWeights{8. / 15., .2220759220056126, .2220759220056126,
                                          .0112574113277207, .0112574113277207};
inline constexpr std::array halfNormalNodes{.14176381083524228, .6828020588868026, 1.500409626600604,
                                            2.516917481027523, 3.77561130386696};
inline constexpr std::array halfNormalWeights{.28029632692782624, .44269820221503053, .23855988461149932,
                                              .037514838915789585, .0009307473298542767};

inline double probability(double low, double high) {
    const double scale = 1. / std::numbers::sqrt2;
    if (low >= 0.)
        return .5 * (std::erfc(low * scale) - std::erfc(high * scale));
    if (high <= 0.)
        return .5 * (std::erfc(-high * scale) - std::erfc(-low * scale));
    return .5 * (std::erf(high * scale) - std::erf(low * scale));
}

inline void append_kinematic_thresholds(const ReactionChannel &channel, DetectedProduct detected,
                                        double cosine, std::vector<double> &knots) {
    if (channel.qKeV == 0.)
        return;
    const bool first = detected == DetectedProduct::first;
    const double a = (first ? channel.first : channel.second).massU;
    const double b = (first ? channel.second : channel.first).massU;
    const double m = channel.projectile.massU;
    const double total = a + b;
    const auto append = [&](double constant, double slope) {
        const double energy = slope != 0. ? -constant / slope : 0.;
        if (energy > 0. && std::isfinite(energy))
            knots.push_back(energy);
    };
    append(total * channel.qKeV, total - m);
    append(b * total * channel.qKeV, b * (total - m) - a * m * (1. - cosine * cosine));
    append(b * total * channel.qKeV, b * (total - m) - a * m);
}

enum class SegmentRule { generic, zero, affine, rutherford_ratio, rutherford, lab_table };

struct ReactionSegment {
    double lower, upper, valueAtLower, slope;
    SegmentRule rule;
    const LabCrossSectionTable *table = nullptr;
};

inline std::vector<ReactionSegment> compile_schedule(const DifferentialCrossSection &provider,
                                                     CrossSectionQuery query, unsigned branch,
                                                     std::span<const double> knots) {
    const auto *direct = dynamic_cast<const LabCrossSectionTable *>(&provider);
    const auto *r33 = dynamic_cast<const R33CrossSection *>(&provider);
    if (!direct && !r33)
        return {};
    std::vector<ReactionSegment> schedule;
    schedule.reserve(knots.size() + 1);
    const auto append = [&](double lower, double upper) {
        if (!(upper > lower))
            return;
        ReactionSegment segment{lower, upper, 0., 0., SegmentRule::generic};
        query.energyKeV = std::isfinite(upper) ? std::midpoint(lower, upper) : lower + 1.;
        const auto solutions = two_body(query.channel, query.detected, query.energyKeV, query.labCosine);
        query.branchCount = solutions.size;
        if (branch >= solutions.size || (direct && !direct->covers(query))) {
            segment.rule = SegmentRule::zero;
        } else {
            query.solution = solutions.values[branch];
            const auto region = r33 ? r33->weighting_region(query) : R33CrossSection::WeightingRegion{};
            const auto *table = region.mixture ? region.table : provider.linear_ordinate_table(query);
            if (table && std::isfinite(upper)) {
                if (table->units() == CrossSectionUnits::mb_per_sr)
                    segment.rule = SegmentRule::affine;
                else if (table->units() == CrossSectionUnits::rutherford_ratio && query.channel.elastic())
                    segment.rule = SegmentRule::rutherford_ratio;
                if (segment.rule != SegmentRule::generic) {
                    double factor = 1.;
                    if (region.mixture && segment.rule == SegmentRule::affine) {
                        auto unit = query;
                        unit.energyKeV = 1.;
                        unit.screening = RutherfordScreening::none;
                        unit.solution.energyKeV /= query.energyKeV;
                        factor = RutherfordCrossSection{}.mb_per_sr(unit) / region.mixtureRutherfordAtOne;
                    }
                    segment.valueAtLower = factor * table->tabulated_value(lower);
                    segment.slope = (factor * table->tabulated_value(upper) - segment.valueAtLower) / (upper - lower);
                }
            } else if (r33 && region.rutherford) {
                segment.rule = SegmentRule::rutherford;
            } else if (r33 && !region.table) {
                segment.rule = SegmentRule::zero;
            } else if (region.table && !region.mixture) {
                segment.rule = SegmentRule::lab_table;
                segment.table = region.table;
            }
        }
        schedule.push_back(segment);
    };
    double lower = 0.;
    for (double upper : knots) {
        if (upper <= lower || !std::isfinite(upper))
            continue;
        append(lower, upper);
        lower = upper;
    }
    append(lower, std::numeric_limits<double>::infinity());
    return schedule;
}

// The support describes the incident beam, independently of table coverage.
// The returned moments describe ions that react on the selected branch.
inline WeightedReaction integrate(const DifferentialCrossSection &provider, CrossSectionQuery query,
                                  unsigned branch, double variance, double lower, double upper,
                                  std::span<const double> knots, bool carryThird = false,
                                  std::span<const ReactionSegment> schedule = {}) {
    const double mean = query.energyKeV;
    const double sigma = std::sqrt(variance);
    const auto *directTable = dynamic_cast<const LabCrossSectionTable *>(&provider);
    const bool scheduled = dynamic_cast<const R33CrossSection *>(&provider) != nullptr;
    const auto elastic = query.channel.elastic();
    const auto unit = elastic ? two_body(query.channel, query.detected, 1., query.labCosine) : KinematicSolutions{};
    const auto at = [&](double energy) {
        auto point = query;
        const auto solutions = elastic ? unit : two_body(point.channel, point.detected, energy, point.labCosine);
        point.energyKeV = energy;
        point.branchCount = solutions.size;
        if (branch < solutions.size) {
            point.solution = solutions.values[branch];
            if (elastic)
                point.solution.energyKeV *= energy;
        }
        return point;
    };
    const auto value = [&](const CrossSectionQuery &point) {
        if (point.branchCount <= branch || (directTable && !directTable->covers(point)))
            return 0.;
        const double xs = provider.weighting_value(point);
        if (!std::isfinite(xs) || xs < 0.)
            throw std::domain_error("invalid differential cross section");
        return xs;
    };
    if (sigma == 0.)
        return {mean > 0. && mean >= lower && mean <= upper ? value(at(mean)) : 0., mean, 0.};
    if (lower <= 0. && mean - 8. * sigma <= 0.)
        throw std::domain_error("Gaussian weighting near zero energy requires a positive transport cutoff");
    const double low = std::max(lower, mean - 8. * sigma);
    const double high = std::min(upper, mean + 8. * sigma);
    if (high <= low || high - low <= 8. * std::numeric_limits<double>::epsilon() * mean)
        return {mean > 0. && mean >= lower && mean <= upper ? value(at(mean)) : 0., mean, 0.};

    double w0 = 0., w1 = 0., w2 = 0., w3 = 0.;
    const auto accumulate = [&](double z, double mass) {
        w0 += mass;
        w1 += mass * z;
        w2 += mass * z * z;
        if (carryThird)
            w3 += mass * z * z * z;
    };
    constexpr std::array nodes{.1834346424956498, .5255324099163290, .7966664774136267, .9602898564975363};
    constexpr std::array weights{.3626837833783620, .3137066458778873, .2223810344533745, .1012285362903763};
    constexpr double shortNode = .5773502691896258;
    auto firstKnot = std::upper_bound(knots.begin(), knots.end(), low);
    const bool fullLeft = low - mean <= -8. * sigma + 8. * std::numeric_limits<double>::epsilon() * mean;
    const bool fullRight = high - mean >= 8. * sigma - 8. * std::numeric_limits<double>::epsilon() * mean;
    const int half = carryThird && fullLeft && high == mean ? -1
                   : carryThird && fullRight && low == mean ? 1 : 0;
    if (elastic && (scheduled || dynamic_cast<const RutherfordCrossSection *>(&provider)) &&
        (firstKnot == knots.end() || *firstKnot >= high) &&
        (half != 0 || (low - mean <= -7.9 * sigma && high - mean >= 7.9 * sigma)) &&
        sigma < .03 * mean && !provider.linear_ordinate_table(at(std::midpoint(low, high)))) {
        if (half != 0) {
            // Five-point quadrature for the normalized half-normal measure.
            for (std::size_t i = 0; i < halfNormalNodes.size(); ++i) {
                const double z = half * halfNormalNodes[i];
                accumulate(z, halfNormalWeights[i] * value(at(std::fma(sigma, z, mean))));
            }
        } else {
            // Five-point normal quadrature on a smooth, untruncated interval.
            for (std::size_t i = 0; i < normalNodes.size(); ++i)
                accumulate(normalNodes[i], normalWeights[i] * value(at(std::fma(sigma, normalNodes[i], mean))));
        }
        if (!(w0 > 0.))
            return {0., mean, 0.};
        const double center = w1 / w0;
        return {w0, std::fma(sigma, center, mean),
                variance * std::max(0., w2 / w0 - center * center),
                carryThird ? variance * sigma * (w3 / w0 - 3. * center * w2 / w0 + 2. * center * center * center) : 0.};
    }
    double rutherfordAtOne = 0.;
    struct GaussianEndpoint {
        double z, pdf, tail;
    };
    const auto endpoint = [](double z) {
        return GaussianEndpoint{z, density(z), .5 * std::erfc(std::abs(z) / std::numbers::sqrt2)};
    };
    GaussianEndpoint previous{std::numeric_limits<double>::quiet_NaN(), 0., 0.};
    const auto integrateSegment = [&](double a, double b, const ReactionSegment *compiled = nullptr) {
        const double l = (a - mean) / sigma, u = (b - mean) / sigma;
        auto rule = compiled ? compiled->rule : SegmentRule::generic;
        if (rule == SegmentRule::zero)
            return;
        const LabCrossSectionTable *table = nullptr;
        if (rule == SegmentRule::generic) {
            const auto middle = at(std::midpoint(a, b));
            if (middle.branchCount <= branch || (directTable && !directTable->covers(middle)))
                return;
            table = provider.linear_ordinate_table(middle);
            if (table && table->units() == CrossSectionUnits::mb_per_sr)
                rule = SegmentRule::affine;
            else if (table && elastic && table->units() == CrossSectionUnits::rutherford_ratio)
                rule = SegmentRule::rutherford_ratio;
            else if (scheduled && !elastic && value(middle) == 0.)
                return;
        }
        const auto ordinate = [&](double energy) {
            if (table)
                return table->tabulated_value(energy);
            return std::fma(compiled->slope, energy - compiled->lower, compiled->valueAtLower);
        };
        if (rule == SegmentRule::rutherford_ratio) {
            if (rutherfordAtOne == 0.) {
                auto normalization = at(1.);
                normalization.screening = RutherfordScreening::none;
                rutherfordAtOne = RutherfordCrossSection{}.mb_per_sr(normalization);
            }
            const double ratioLow = ordinate(a), ratioHigh = ordinate(b);
            const auto node = [&](double z, double scale) {
                const double energy = std::clamp(std::fma(sigma, z, mean), a, b);
                const double ratio = std::lerp(ratioLow, ratioHigh, (energy - a) / (b - a));
                accumulate(z, scale * density(z) * ratio * rutherfordAtOne / (energy * energy));
            };
            const int panels = std::max(1, static_cast<int>(std::ceil((u - l) / 2.)));
            const double width = (u - l) / panels;
            for (int panel = 0; panel < panels; ++panel) {
                const double center = l + (panel + .5) * width, half = width / 2.;
                if (width <= .05) {
                    node(center - half * shortNode, half);
                    node(center + half * shortNode, half);
                } else {
                    for (std::size_t i = 0; i < nodes.size(); ++i) {
                        node(center - half * nodes[i], half * weights[i]);
                        node(center + half * nodes[i], half * weights[i]);
                    }
                }
            }
            return;
        }
        if (rule == SegmentRule::affine) {
            const double xsLow = ordinate(a), xsHigh = ordinate(b);
            if (u - l >= .05) {
                const auto aPoint = l == previous.z ? previous : endpoint(l);
                const auto bPoint = endpoint(u);
                previous = bPoint;
                const double left = aPoint.pdf, right = bPoint.pdf;
                const double m0 = l >= 0. ? aPoint.tail - bPoint.tail :
                                  u <= 0. ? bPoint.tail - aPoint.tail : probability(l, u);
                const double m1 = left - right;
                const double m2 = m0 + l * left - u * right;
                const double m3 = (l * l + 2.) * left - (u * u + 2.) * right;
                const double slope = (xsHigh - xsLow) / (u - l);
                const double intercept = xsLow - slope * l;
                w0 += intercept * m0 + slope * m1;
                w1 += intercept * m1 + slope * m2;
                w2 += intercept * m2 + slope * m3;
                if (carryThird) {
                    const double m4 = 3. * m2 + l * l * l * left - u * u * u * right;
                    w3 += intercept * m3 + slope * m4;
                }
                return;
            }
            // Integrate very narrow segments in local coordinates to avoid
            // subtracting nearly equal truncated moments.
            const double center = std::midpoint(l, u), half = (u - l) / 2.;
            for (double offset : {-shortNode, shortNode}) {
                const double z = center + half * offset;
                accumulate(z, half * density(z) * std::lerp(xsLow, xsHigh, (1. + offset) / 2.));
            }
            return;
        }
        // Nonlinear physical cross sections, such as a Rutherford ratio,
        // use quadrature on bounded panels inside each scheduled interval.
        const auto node = [&](double z, double scale) {
            const double energy = std::clamp(std::fma(sigma, z, mean), a, b);
            const auto point = at(energy);
            double xs;
            if (rule == SegmentRule::rutherford)
                xs = RutherfordCrossSection{}.weighting_value(point);
            else if (rule == SegmentRule::lab_table)
                xs = compiled->table->weighting_value(point);
            else
                xs = value(point);
            accumulate(z, scale * density(z) * xs);
        };
        if (u - l <= .05) {
            const double center = std::midpoint(l, u), half = (u - l) / 2.;
            for (double offset : {-shortNode, shortNode})
                node(center + half * offset, half);
            return;
        }
        const int panels = std::max(1, static_cast<int>(std::ceil((u - l) / 2.)));
        const double width = (u - l) / panels;
        for (int panel = 0; panel < panels; ++panel) {
            const double center = l + (panel + .5) * width, half = width / 2.;
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                node(center - half * nodes[i], half * weights[i]);
                node(center + half * nodes[i], half * weights[i]);
            }
        }
    };
    if (!schedule.empty()) {
        auto segment = std::lower_bound(schedule.begin(), schedule.end(), low,
            [](const ReactionSegment &item, double energy) { return item.upper <= energy; });
        for (; segment != schedule.end() && segment->lower < high; ++segment)
            integrateSegment(std::max(low, segment->lower), std::min(high, segment->upper), &*segment);
    } else {
        double a = low;
        for (auto k = firstKnot; k != knots.end() && *k < high; ++k) {
            integrateSegment(a, *k);
            a = *k;
        }
        integrateSegment(a, high);
    }
    if (!(w0 > 0.))
        return {0., mean, 0.};
    const double z = w1 / w0;
    return {w0 / probability((low - mean) / sigma, (high - mean) / sigma),
            std::clamp(std::fma(sigma, z, mean), low, high),
            variance * std::max(0., w2 / w0 - z * z),
            carryThird ? variance * sigma * (w3 / w0 - 3. * z * w2 / w0 + 2. * z * z * z) : 0.};
}

// A quadratic cross section on a smooth interval can be integrated using
// standardized moments, without quadrature over the incident distribution.
inline WeightedReaction local_quadratic(double energy, double variance, double third,
                                       double radius, double left, double center, double right,
                                       double cutoff, double incidentUpper) {
    if (!(variance > 0.))
        return {center, energy, 0.};
    const double sigma = std::sqrt(variance);
    const double scale = sigma / radius;
    const double linear = .5 * (right - left) * scale;
    const double quadratic = (.5 * (right + left) - center) * scale * scale;
    const auto shape = straggling_shape::TwoPieceNormal::from_moments(0., 1., third / variance / sigma);
    const double lower = (cutoff - energy) / sigma, upper = (incidentUpper - energy) / sigma;
    if (lower <= shape.mode && upper >= shape.mode &&
        (shape.mode - lower >= 8. * shape.lowSigma) &&
        (upper - shape.mode >= 8. * shape.highSigma)) {
        const double a = shape.lowSigma, b = shape.highSigma;
        const double shift = shape.mode, shift2 = shift * shift;
        const double a2 = a * a, b2 = b * b, a4 = a2 * a2, b4 = b2 * b2;
        const double raw2 = (a * a2 + b * b2) / (a + b);
        const double raw3 = 2. * straggling_shape::normalMeanAbs * (b4 - a4) / (a + b);
        const double raw4 = 3. * (a * a4 + b * b4) / (a + b);
        const double raw5 = 8. * straggling_shape::normalMeanAbs * (b2 * b4 - a2 * a4) / (a + b);
        const double m3 = raw3 + 3. * shift * raw2 - 2. * shift * shift2;
        const double m4 = raw4 + 4. * shift * raw3 + 6. * shift2 * raw2 - 3. * shift2 * shift2;
        const double m5 = raw5 + 5. * shift * raw4 + 10. * shift2 * raw3 +
                          10. * shift * shift2 * raw2 - 4. * shift * shift2 * shift2;
        const double rate = center + quadratic;
        if (!(rate > 0.))
            return {0., energy, 0.};
        const double mean = (linear + quadratic * m3) / rate;
        const double second = (center + linear * m3 + quadratic * m4) / rate;
        const double rawThird = (center * m3 + linear * m4 + quadratic * m5) / rate;
        return {rate, energy + sigma * mean, variance * std::max(0., second - mean * mean),
                variance * sigma * (rawThird - 3. * mean * second + 2. * mean * mean * mean)};
    }
    // Truncated standard-normal moments follow integration by parts.
    // Translate each half from its mode to the incident mean.
    std::array<double, 6> moments{};
    const auto half = [&](double width, double l, double u) {
        l = std::max(-8., (l - shape.mode) / width);
        u = std::min(8., (u - shape.mode) / width);
        if (!(l < u))
            return;
        std::array<double, 6> shifted{};
        shifted[0] = probability(l, u);
        const double a = density(l), b = density(u);
        shifted[1] = a - b;
        double lp = l, up = u;
        for (std::size_t k = 2; k < shifted.size(); ++k) {
            shifted[k] = (k - 1.) * shifted[k - 2] + lp * a - up * b;
            lp *= l;
            up *= u;
        }
        const double mass = 2. * width / (shape.lowSigma + shape.highSigma);
        // Multiply the polynomial (mode + width*z)^k by its linear base
        // between moments so the same recurrence serves both halves.
        std::array<double, 6> polynomial{1.};
        for (std::size_t k = 0; k < moments.size(); ++k) {
            double moment = 0.;
            for (std::size_t j = 0; j <= k; ++j)
                moment += polynomial[j] * shifted[j];
            moments[k] += mass * moment;
            if (k + 1 == moments.size())
                break;
            for (std::size_t j = k + 1; j > 0; --j)
                polynomial[j] = shape.mode * polynomial[j] + width * polynomial[j - 1];
            polynomial[0] *= shape.mode;
        }
    };
    half(shape.lowSigma, lower, std::min(upper, shape.mode));
    half(shape.highSigma, std::max(lower, shape.mode), upper);
    const double rate = center * moments[0] + linear * moments[1] + quadratic * moments[2];
    if (!(rate > 0. && moments[0] > 0.))
        return {0., energy, 0.};
    const double mean = (center * moments[1] + linear * moments[2] + quadratic * moments[3]) / rate;
    const double second = (center * moments[2] + linear * moments[3] + quadratic * moments[4]) / rate;
    const double rawThird = (center * moments[3] + linear * moments[4] + quadratic * moments[5]) / rate;
    return {rate / moments[0], energy + sigma * mean, variance * std::max(0., second - mean * mean),
            variance * sigma * (rawThird - 3. * mean * second + 2. * mean * mean * mean)};
}

// Integrate each half on its own standardized coordinate and combine
// raw moments about the incident mean before conditioning on reaction.
inline WeightedReaction combine_asymmetric(double mean, double variance, double third,
                                           double lower, double upper, auto &&evaluate) {
    if (!(variance > 0.) || third == 0.)
        return evaluate(mean, variance, lower, upper, 0);
    const auto shape = straggling_shape::TwoPieceNormal::from_moments(mean, variance, third);
    double support = 0., w0 = 0., w1 = 0., w2 = 0., w3 = 0.;
    static const double halfProbability = probability(0., 8.);
    const double normalization = 2. / (shape.lowSigma + shape.highSigma);
    const auto accumulate = [&](double sigma, double low, double high, int side) {
        const double extent = 8. * sigma;
        const bool fullHalf = side < 0 ? low <= shape.mode - extent && high == shape.mode
                                       : low == shape.mode && high >= shape.mode + extent;
        low = std::max(low, shape.mode - extent);
        high = std::min(high, shape.mode + extent);
        if (high <= low)
            return;
        const double mass = normalization * sigma *
            (fullHalf ? halfProbability : probability((low - shape.mode) / sigma, (high - shape.mode) / sigma));
        if (!(mass > 0.))
            return;
        support += mass;
        const auto half = evaluate(shape.mode, sigma * sigma, low, high, side);
        const double weight = mass * half.crossSection;
        const double offset = half.energy - mean;
        w0 += weight;
        w1 += weight * offset;
        w2 += weight * (half.variance + offset * offset);
        w3 += weight * (half.third + 3. * offset * half.variance + offset * offset * offset);
    };
    accumulate(shape.lowSigma, lower, std::min(upper, shape.mode), -1);
    accumulate(shape.highSigma, std::max(lower, shape.mode), upper, 1);
    if (!(w0 > 0.))
        return {0., mean, 0.};
    const double offset = w1 / w0;
    return {w0 / support, mean + offset, std::max(0., w2 / w0 - offset * offset),
            w3 / w0 - 3. * offset * w2 / w0 + 2. * offset * offset * offset};
}

inline WeightedReaction integrate_asymmetric(const DifferentialCrossSection &provider, CrossSectionQuery query,
                                             unsigned branch, double variance, double third,
                                             double lower, double upper, std::span<const double> knots,
                                             std::span<const ReactionSegment> schedule = {}) {
    return combine_asymmetric(query.energyKeV, variance, third, lower, upper,
        [&](double mode, double v, double low, double high, int) {
            query.energyKeV = mode;
            return integrate(provider, query, branch, v, low, high, knots, true, schedule);
        });
}

} // namespace ibeamsim::reaction_moments
