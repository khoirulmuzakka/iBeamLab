#pragma once

#include "cumulant_state.h"
#include "reaction_moments.h"
#include "rutherford_screening.h"

namespace ibeamsim::cumulant_reaction {

using cumulant_state::Cumulants;
using reaction_moments::WeightedReaction;

// Coefficients in z = (E - mean) / sigma.
inline std::optional<WeightedReaction> quadratic_standardized(Cumulants input, unsigned order, double sigma,
                                                              double center, double linear, double quadratic) {
    if (!(input.variance > 0.))
        return WeightedReaction{center, input.mean, 0.};
    const double skew = input.third / input.variance / sigma;
    const double excess = input.fourth / input.variance / input.variance;
    // The local closure sets cumulants above the retained order to zero.
    const std::array moments{1., 0., 1., skew, 3. + excess, 10. * skew,
                             15. + 15. * excess + 10. * skew * skew};
    const auto weighted = [&](std::size_t n) {
        return center * moments[n] + linear * moments[n + 1] + quadratic * moments[n + 2];
    };
    const double rate = weighted(0);
    if (!(rate > 0.) || !std::isfinite(rate))
        return std::nullopt;
    const double a = weighted(1) / rate;
    const double b = weighted(2) / rate;
    const double c = order >= 3 ? weighted(3) / rate : 0.;
    const double d = order >= 4 ? weighted(4) / rate : 0.;
    const double v = b - a * a;
    const double third = c - a * (3. * v + a * a);
    const double fourth = d - 4. * a * c - 3. * b * b + 12. * a * a * b - 6. * a * a * a * a;
    if (!(v > 0.) || !std::isfinite(v) || (order >= 4 &&
        (!std::isfinite(fourth) || v * (fourth + 2. * v * v) < third * third)))
        return std::nullopt;
    return WeightedReaction{rate, input.mean + sigma * a, input.variance * v,
        order >= 3 ? input.variance * sigma * third : 0.,
        order >= 4 ? input.variance * input.variance * fourth : 0.};
}

inline std::optional<WeightedReaction> quadratic(Cumulants input, unsigned order, double radius,
                                                 double left, double center, double right) {
    if (!(input.variance > 0.))
        return WeightedReaction{center, input.mean, 0.};
    const double sigma = std::sqrt(input.variance);
    const double scale = sigma / radius;
    return quadratic_standardized(input, order, sigma, center, .5 * (right - left) * scale,
        (.5 * (right + left) - center) * scale * scale);
}

inline bool within_nominal_tolerance(Cumulants input, const WeightedReaction &weighted,
                                     double nominal, unsigned order, double tolerance) {
    const double sigma = std::sqrt(input.variance);
    if (!(nominal > 0.) || !(sigma > 0.) ||
        !(std::abs(weighted.crossSection - nominal) <= tolerance * nominal) ||
        !(std::abs(weighted.energy - input.mean) <= tolerance * sigma) ||
        !(std::abs(weighted.variance - input.variance) <= tolerance * input.variance))
        return false;
    if (order >= 3 && !(std::abs(weighted.third - input.third) <= tolerance * input.variance * sigma))
        return false;
    return order < 4 || std::abs(weighted.fourth - input.fourth) <= tolerance * input.variance * input.variance;
}

// Sharp or clipped support requires a distribution closure. Integrate the
// weighted moments together, splitting the quadrature at cross-section knots.
struct WeightedResult {
    WeightedReaction incident;
    std::optional<Cumulants> outgoing;
};

constexpr std::array quadratureNodes{.1834346424956498, .5255324099163290, .7966664774136267, .9602898564975363};
constexpr std::array quadratureWeights{.3626837833783620, .3137066458778873, .2223810344533745, .1012285362903763};

inline void visit_normal_panels(double left, double right, const auto &visit) {
    const int panels = static_cast<int>(std::ceil((right - left) * .5));
    const double step = (right - left) / panels;
    const double half = step * .5;
    for (int panel = 0; panel < panels; ++panel) {
        const double midpoint = left + (panel + .5) * step;
        if (step < .1) {
            constexpr double shortNode = .5773502691896258;
            visit(midpoint - half * shortNode, half);
            visit(midpoint + half * shortNode, half);
        } else {
            for (std::size_t i = 0; i < quadratureNodes.size(); ++i) {
                visit(midpoint - half * quadratureNodes[i], half * quadratureWeights[i]);
                visit(midpoint + half * quadratureNodes[i], half * quadratureWeights[i]);
            }
        }
    }
}

struct WeightedNode {
    double z, mass;
};

struct Component {
    double center, width, weight, low, high;
};

struct ClippedRule {
    // At most eight two-sigma panels across the component support.
    std::array<WeightedNode, 64> nodes;
    std::size_t size = 0;
    double low = 0., high = 0., componentWeight = 0.;

    std::span<const WeightedNode> evaluate(double start, double stop, double weight) {
        if (size == 0 || low != start || high != stop || componentWeight != weight) {
            low = start;
            high = stop;
            componentWeight = weight;
            size = 0;
            visit_normal_panels(start, stop, [&](double z, double factor) {
                nodes[size++] = {z, weight * factor * reaction_moments::density(z)};
            });
        }
        return {nodes.data(), size};
    }
};

struct IncidentComponents {
    std::array<Component, 2> values{};
};

inline IncidentComponents reconstruct_incident(Cumulants input, unsigned order) {
    IncidentComponents result;
    if (!(input.variance > 0.))
        return result;
    const auto mixture = order >= 4 ? ibeamtransport::reconstruct(input) : ibeamtransport::GaussianMixture{};
    if (mixture.matchedHigherOrders) {
        for (std::size_t i = 0; i < mixture.weights.size(); ++i)
            result.values[i] = {mixture.centers[i], mixture.sigmas[i], mixture.weights[i], -8., 8.};
    } else if (input.third != 0.) {
        const auto shape = straggling_shape::TwoPieceNormal::from_moments(input.mean, input.variance, input.third);
        const double norm = 2. / (shape.lowSigma + shape.highSigma);
        result.values = {Component{shape.mode, shape.lowSigma, norm * shape.lowSigma, -8., 0.},
                         Component{shape.mode, shape.highSigma, norm * shape.highSigma, 0., 8.}};
    } else {
        result.values[0] = {input.mean, std::sqrt(input.variance), 1., -8., 8.};
    }
    return result;
}

struct GaussianEndpoint {
    double z, density, tail;
};

inline GaussianEndpoint gaussian_endpoint(double z) {
    return {z, reaction_moments::density(z), .5 * std::erfc(std::abs(z) / std::numbers::sqrt2)};
}

inline std::array<double, 10> truncated_normal_moments(GaussianEndpoint lo, GaussianEndpoint hi,
                                                       unsigned degree) {
    std::array<double, 10> moments{};
    moments[0] = lo.z >= 0. ? lo.tail - hi.tail :
                 hi.z <= 0. ? hi.tail - lo.tail : 1. - lo.tail - hi.tail;
    moments[1] = lo.density - hi.density;
    double left = lo.density, right = hi.density;
    for (unsigned j = 2; j <= degree; ++j) {
        left *= lo.z;
        right *= hi.z;
        moments[j] = (j - 1.) * moments[j - 2] + left - right;
    }
    return moments;
}

template <unsigned Order>
inline void add_affine_moments(cumulant_state::MixtureMoments<Order> &moments, double offset, double width,
                               const std::array<double, 10> &z, unsigned order) {
    const double d2 = offset * offset, s2 = width * width;
    moments.mass += z[0];
    moments.first += offset * z[0] + width * z[1];
    moments.second += d2 * z[0] + 2. * offset * width * z[1] + s2 * z[2];
    if constexpr (Order >= 3)
        if (order >= 3)
            moments.higher[0] += offset * d2 * z[0] + 3. * d2 * width * z[1] +
                             3. * offset * s2 * z[2] + width * s2 * z[3];
    if constexpr (Order >= 4)
        if (order >= 4)
            moments.higher[1] += d2 * d2 * z[0] + 4. * offset * d2 * width * z[1] +
                              6. * d2 * s2 * z[2] + 4. * offset * width * s2 * z[3] + s2 * s2 * z[4];
}

// Fit on a clipped interval in one Gaussian component's coordinates. The
// coefficients are converted to powers of z for truncated-normal integration.
inline std::optional<std::array<double, 5>> fit_coulomb_panel(double a, double b, auto &&value) {
    const double center = std::midpoint(a, b), half = (b - a) * .5;
    const double left = value(a), middle = value(center), right = value(b);
    const double q1 = value(center - .5 * half), q3 = value(center + .5 * half);
    const double fullEven = std::midpoint(left, right) - middle;
    const double fullOdd = (right - left) * .5;
    const double fourth = (fullEven - 4. * (std::midpoint(q1, q3) - middle)) / .75;
    const double third = (fullOdd - (q3 - q1)) / .75;
    const double first = fullOdd - third, second = fullEven - fourth;
    for (double x : {-.8, -.25, .25, .8}) {
        const double exact = value(center + x * half);
        const double fit = middle + x * (first + x * (second + x * (third + x * fourth)));
        if (!(fit >= 0.) || std::abs(fit - exact) > 2e-6 * exact)
            return std::nullopt;
    }

    std::array<double, 5> coefficients{fourth};
    const double shift = -center / half, scale = 1. / half;
    unsigned degree = 0;
    for (double term : {third, second, first, middle}) {
        for (unsigned j = ++degree; j > 0; --j)
            coefficients[j] = shift * coefficients[j] + scale * coefficients[j - 1];
        coefficients[0] = shift * coefficients[0] + term;
    }
    return coefficients;
}

// Coefficients of the first four powers of an energy-offset polynomial.
inline std::array<std::array<double, 9>, 4> polynomial_powers(std::array<double, 3> polynomial, unsigned order) {
    std::array<std::array<double, 9>, 4> powers{};
    std::copy(polynomial.begin(), polynomial.end(), powers[0].begin());
    for (unsigned n = 1; n < order; ++n)
        for (unsigned i = 0; i <= 2 * n; ++i)
            for (unsigned j = 0; j < polynomial.size(); ++j)
                powers[n][i + j] += powers[n - 1][i] * polynomial[j];
    return powers;
}

template <unsigned StorageOrder>
inline WeightedResult integrate_moments(const DifferentialCrossSection &provider, CrossSectionQuery query,
                                  unsigned branch, Cumulants input, unsigned requestedOrder, double lower,
                                  double upper, std::span<const double> knots,
                                  std::span<const reaction_moments::ReactionSegment> schedule,
                                  const rutherford_screening::Law &law, bool pureRutherford,
                                  const IncidentComponents &incident,
                                  std::array<ClippedRule, 2> *clipped,
                                  const KinematicSolutions *elasticUnit) {
    const unsigned order = StorageOrder == 2 ? 2 : requestedOrder;
    if constexpr (StorageOrder != 2)
        elasticUnit = nullptr;
    const auto evaluate = [&](double energy, const LabCrossSectionTable *table = nullptr) {
        query.energyKeV = energy;
        if (elasticUnit) {
            if (branch >= elasticUnit->size)
                return std::pair{0., 0.};
            query.solution = elasticUnit->values[branch];
            query.solution.energyKeV *= energy;
            query.branchCount = elasticUnit->size;
        } else {
            const auto solutions = two_body(query.channel, query.detected, energy, query.labCosine);
            if (branch >= solutions.size)
                return std::pair{0., 0.};
            query.solution = solutions.values[branch];
            query.branchCount = solutions.size;
        }
        const double value = StorageOrder == 2 && table ? table->mb_per_sr(query) : provider.mb_per_sr(query);
        if (!(value >= 0.) || !std::isfinite(value))
            throw std::domain_error("invalid differential cross section");
        return std::pair{value, query.solution.energyKeV};
    };
    if (upper <= lower)
        return {{0., input.mean, 0.}, {}};
    if (!(input.variance > 0.)) {
        const auto [rate, energy] = input.mean >= lower && input.mean <= upper ? evaluate(input.mean)
                                                                              : std::pair{0., 0.};
        return {{rate, input.mean, 0.}, rate > 0. ? std::optional{Cumulants{energy, 0., 0., 0.}} : std::nullopt};
    }

    const bool nonlinear = !query.channel.elastic();
    const double span = 12. * std::sqrt(input.variance);
    const double kinematicLow = std::max(lower, input.mean - span);
    const double kinematicHigh = std::min(upper, input.mean + span);
    const double midpointEnergy = std::midpoint(kinematicLow, kinematicHigh);
    const double halfRange = (kinematicHigh - kinematicLow) * .5;
    const auto productAt = [&](double energy) -> std::optional<double> {
        const auto solutions = two_body(query.channel, query.detected, energy, query.labCosine);
        if (branch >= solutions.size)
            return std::nullopt;
        return solutions.values[branch].energyKeV;
    };
    double intercept = 0., slope = 0., curvature = 0.;
    const auto approximateProduct = [&](double energy) {
        const double x = (energy - midpointEnergy) / halfRange;
        return intercept + x * (slope + x * curvature);
    };
    bool approximateKinematics = false;
    if (nonlinear && !schedule.empty() && halfRange > 0.) {
        const auto left = productAt(kinematicLow), middle = productAt(midpointEnergy), right = productAt(kinematicHigh);
        if (left && middle && right) {
            intercept = *middle;
            slope = (*right - *left) * .5;
            curvature = (*right + *left) * .5 - intercept;
            const auto matches = [&](double energy) {
                const auto actual = productAt(energy);
                return actual && std::abs(*actual - approximateProduct(energy)) <= .002;
            };
            approximateKinematics = matches(midpointEnergy - .5 * halfRange) &&
                                    matches(midpointEnergy + .5 * halfRange);
        }
    }

    cumulant_state::MixtureMoments<StorageOrder> moments, outgoing;
    double outgoingOrigin = approximateKinematics ? intercept : 0.;
    double support = 0.;
    const auto component = [&](const Component &part, ClippedRule *rule) {
        const double center = part.center, width = part.width, weight = part.weight;
        const double minZ = part.low, maxZ = part.high;
        if (!(weight > 0.) || !(width > 0.))
            return;
        const double start = std::max(minZ, (lower - center) / width);
        const double stop = std::min(maxZ, (upper - center) / width);
        if (!(stop > start))
            return;
        support += weight * reaction_moments::probability(start, stop);
        GaussianEndpoint last{std::numeric_limits<double>::quiet_NaN(), 0., 0.};
        std::array<std::array<double, 9>, 4> powers{};
        if (approximateKinematics) {
            const double x = (center - midpointEnergy) / halfRange, d = width / halfRange;
            powers = polynomial_powers({x * (slope + x * curvature), d * (slope + 2. * x * curvature),
                                       d * d * curvature}, order);
        }
        const auto interval = [&](double a, double b, const reaction_moments::ReactionSegment *segment) {
            if (!(b > a) || (segment && segment->rule == reaction_moments::SegmentRule::zero))
                return;
            const bool affine = segment && segment->rule == reaction_moments::SegmentRule::affine;
            const bool screened = law && (pureRutherford ||
                (segment && segment->rule == reaction_moments::SegmentRule::rutherford));
            const bool ratio = law && segment && segment->rule == reaction_moments::SegmentRule::rutherford_ratio;
            if (screened && law.screening == RutherfordScreening::lecuyer)
                a = std::max(a, (law.potential - center) / width);
            if (!(b > a))
                return;
            const bool localProduct = approximateKinematics &&
                center + width * a >= kinematicLow && center + width * b <= kinematicHigh;
            if (affine && b - a < .1 && (!nonlinear || localProduct)) {
                constexpr double shortNode = .5773502691896258;
                const double midpoint = std::midpoint(a, b), half = (b - a) * .5;
                for (double offset : {-shortNode, shortNode}) {
                    const double z = midpoint + half * offset;
                    const double energy = center + width * z;
                    const double crossSection = std::max(0., segment->valueAtLower + segment->slope *
                                                         (energy - segment->lower));
                    const double mass = weight * half * reaction_moments::density(z) * crossSection;
                    if (mass > 0.) {
                        moments.add(mass, energy - input.mean, 0., 0., 0., order >= 4);
                        if (nonlinear)
                            outgoing.add(mass, approximateProduct(energy) - outgoingOrigin, 0., 0., 0., order >= 4);
                    }
                }
                return;
            }
            const auto coulomb = [&](double z) {
                const double energy = center + width * z;
                if (ratio) {
                    const double ordinate = segment->valueAtLower + segment->slope * (energy - segment->lower);
                    return std::max(0., ordinate) * law.normalization / energy / energy;
                }
                return law(energy);
            };
            // On a whole Gaussian component, a Gaussian-measure rule avoids
            // evaluating the density or subdividing its tails.
            if ((screened || ratio) && a == minZ && b == maxZ &&
                width * (b - a) <= .5 * (center + width * a)) {
                const auto add = [&](double z, double mass) {
                    const double contribution = weight * mass * coulomb(z);
                    if (contribution > 0.)
                        moments.add(contribution, center + width * z - input.mean, 0., 0., 0., order >= 4);
                };
                if (a == 0. || b == 0.) {
                    const double sign = a < 0. ? -1. : 1.;
                    for (std::size_t n = 0; n < reaction_moments::halfNormalNodes.size(); ++n)
                        add(sign * reaction_moments::halfNormalNodes[n], .5 * reaction_moments::halfNormalWeights[n]);
                } else {
                    for (std::size_t n = 0; n < reaction_moments::normalNodes.size(); ++n)
                        add(reaction_moments::normalNodes[n], reaction_moments::normalWeights[n]);
                }
                return;
            }
            if (affine && b - a >= .1 && (!nonlinear || localProduct)) {
                const auto lo = last.z == a ? last : gaussian_endpoint(a);
                const auto hi = gaussian_endpoint(b);
                last = hi;
                const auto raw = truncated_normal_moments(lo, hi, (nonlinear ? 2 * order : order) + 1);
                const double xsSlope = segment->slope * width;
                const double xsAtZero = segment->valueAtLower + segment->slope * (center - segment->lower);
                std::array<double, 10> z{};
                for (unsigned n = 0; n <= (nonlinear ? 2 * order : order); ++n)
                    z[n] = weight * (xsAtZero * raw[n] + xsSlope * raw[n + 1]);
                if (z[0] > 0.) {
                    add_affine_moments(moments, center - input.mean, width, z, order);
                    if (nonlinear) {
                        auto sum = [&](unsigned n) {
                            double value = 0.;
                            for (unsigned j = 0; j <= 2 * n; ++j)
                                value += z[j] * powers[n - 1][j];
                            return value;
                        };
                        outgoing.mass += z[0];
                        outgoing.first += sum(1);
                        outgoing.second += sum(2);
                        if constexpr (StorageOrder >= 3)
                            if (order >= 3)
                                outgoing.higher[0] += sum(3);
                        if constexpr (StorageOrder >= 4)
                            if (order >= 4)
                                outgoing.higher[1] += sum(4);
                    }
                    return;
                }
            }
            const auto *labTable = StorageOrder == 2 && segment &&
                segment->rule == reaction_moments::SegmentRule::lab_table ? segment->table : nullptr;
            const auto node = [&](double z, double factor) {
                const double energy = std::clamp(center + width * z, center + width * a, center + width * b);
                double crossSection, productEnergy = 0.;
                if (affine) {
                    crossSection = std::max(0., segment->valueAtLower + segment->slope * (energy - segment->lower));
                    if (nonlinear) {
                        if (approximateKinematics && energy >= kinematicLow && energy <= kinematicHigh) {
                            productEnergy = approximateProduct(energy);
                        } else {
                            const auto actual = productAt(energy);
                            if (!actual)
                                return;
                            productEnergy = *actual;
                        }
                    }
                } else if (screened || ratio) {
                    crossSection = coulomb(z);
                } else {
                    // A shared endpoint can select a different table in the provider.
                    const auto *table = labTable &&
                        energy > segment->lower && energy < segment->upper ? labTable : nullptr;
                    const auto value = evaluate(energy, table);
                    crossSection = value.first;
                    productEnergy = value.second;
                }
                const double mass = (StorageOrder == 2 ? factor : weight * factor * reaction_moments::density(z)) *
                                    crossSection;
                if (!(mass > 0.))
                    return;
                moments.add(mass, energy - input.mean, 0., 0., 0., order >= 4);
                if (nonlinear) {
                    if (outgoing.mass == 0. && !approximateKinematics)
                        outgoingOrigin = productEnergy;
                    outgoing.add(mass, productEnergy - outgoingOrigin, 0., 0., 0., order >= 4);
                }
            };
            const auto visit = [&](double left, double right) {
                if constexpr (StorageOrder == 2) {
                    if (rule && left == start && right == stop) {
                        for (const auto &[z, mass] : rule->evaluate(start, stop, weight))
                            node(z, mass);
                    } else {
                        visit_normal_panels(left, right, [&](double z, double factor) {
                            node(z, weight * factor * reaction_moments::density(z));
                        });
                    }
                } else {
                    visit_normal_panels(left, right, node);
                }
            };
            const auto integrate_coulomb = [&](double left, double right) {
                if (right - left >= 4. && width * (right - left) <= .18 * (center + width * left)) {
                    if (const auto fit = fit_coulomb_panel(left, right, coulomb)) {
                        const auto lo = last.z == left ? last : gaussian_endpoint(left);
                        const auto hi = gaussian_endpoint(right);
                        last = hi;
                        const auto raw = truncated_normal_moments(lo, hi, order + 4);
                        std::array<double, 10> z{};
                        for (unsigned n = 0; n <= order; ++n)
                            for (unsigned j = 0; j < fit->size(); ++j)
                                z[n] += weight * (*fit)[j] * raw[n + j];
                        if (z[0] > 0.) {
                            add_affine_moments(moments, center - input.mean, width, z, order);
                            return;
                        }
                    }
                }
                if (rule && left == start && right == stop) {
                    for (const auto &[z, mass] : rule->evaluate(start, stop, weight))
                        moments.add(mass * coulomb(z), center + width * z - input.mean,
                                    0., 0., 0., order >= 4);
                } else {
                    visit(left, right);
                }
            };
            if (ratio && b - a < 4.) {
                // The ratio ordinate is linear within this interval. Use a
                // shorter rule when both the Gaussian and inverse-square
                // factors vary slowly across it.
                const auto accumulate = [&](double z, double factor) {
                    const double energy = center + width * z;
                    const double ordinate = segment->valueAtLower +
                                            segment->slope * (energy - segment->lower);
                    const double inverseEnergy = 1. / energy;
                    const double rate = std::max(0., ordinate) * law.normalization *
                                        inverseEnergy * inverseEnergy;
                    const double mass = weight * factor * reaction_moments::density(z) * rate;
                    moments.add(mass, energy - input.mean, 0., 0., 0., order >= 4);
                };
                const double spanZ = b - a;
                const double half = .5 * spanZ;
                const double mid = std::midpoint(a, b);
                const double lowEnergy = center + width * a;
                if (spanZ >= .1 && spanZ <= .75 &&
                    spanZ * std::max(std::abs(a), std::abs(b)) <= 2. &&
                    spanZ * width <= .05 * lowEnergy) {
                    constexpr double inner = .3399810435848563, outer = .8611363115940526;
                    constexpr double innerWeight = .6521451548625461, outerWeight = .3478548451374539;
                    accumulate(mid - half * inner, half * innerWeight);
                    accumulate(mid + half * inner, half * innerWeight);
                    accumulate(mid - half * outer, half * outerWeight);
                    accumulate(mid + half * outer, half * outerWeight);
                } else {
                    visit_normal_panels(a, b, accumulate);
                }
            } else if (screened || ratio) {
                integrate_coulomb(a, b);
            } else {
                visit(a, b);
            }
        };
        if (!schedule.empty()) {
            const double lowEnergy = center + width * start;
            const double highEnergy = center + width * stop;
            auto segment = std::lower_bound(schedule.begin(), schedule.end(), lowEnergy,
                [](const auto &item, double energy) { return item.upper <= energy; });
            for (; segment != schedule.end() && segment->lower < highEnergy; ++segment)
                interval(std::max(start, (segment->lower - center) / width),
                         std::min(stop, (segment->upper - center) / width), &*segment);
        } else {
            auto knot = std::upper_bound(knots.begin(), knots.end(), center + width * start);
            double a = start;
            for (; knot != knots.end() && *knot < center + width * stop; ++knot) {
                const double b = (*knot - center) / width;
                interval(a, b, nullptr);
                a = b;
            }
            interval(a, stop, nullptr);
        }
    };
    for (std::size_t i = 0; i < incident.values.size(); ++i)
        component(incident.values[i], clipped ? &(*clipped)[i] : nullptr);
    if (!(moments.mass > 0.) || !(support > 0.))
        return {{0., input.mean, 0.}, {}};
    const auto out = moments.cumulants(input.mean, order >= 4);
    auto product = nonlinear ? std::optional{outgoing.cumulants(outgoingOrigin, order >= 4)} : std::nullopt;
    if (product && order < 3)
        product->third = 0.;
    return {{moments.mass / support, out.mean, out.variance, order >= 3 ? out.third : 0., out.fourth}, product};
}

inline WeightedResult integrate(const DifferentialCrossSection &provider, CrossSectionQuery query,
                                unsigned branch, Cumulants input, unsigned order, double lower, double upper,
                                std::span<const double> knots, std::span<const reaction_moments::ReactionSegment> schedule,
                                const rutherford_screening::Law &law, bool pureRutherford,
                                const IncidentComponents &incident, std::array<ClippedRule, 2> *clipped = nullptr,
                                const KinematicSolutions *elasticUnit = nullptr) {
    if (order == 2)
        return integrate_moments<2>(provider, query, branch, input, order, lower, upper, knots, schedule,
                                    law, pureRutherford, incident, clipped, elasticUnit);
    return integrate_moments<4>(provider, query, branch, input, order, lower, upper, knots, schedule,
                                law, pureRutherford, incident, clipped, elasticUnit);
}

} // namespace ibeamsim::cumulant_reaction
