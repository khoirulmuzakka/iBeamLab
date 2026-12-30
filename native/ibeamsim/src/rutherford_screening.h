#pragma once

#include <ibeamsim/cross_section.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace ibeamsim::rutherford_screening {

inline double andersen_potential(double z1, double z2) {
    return .04873 * z1 * z2 * std::sqrt(std::pow(z1, 2. / 3.) + std::pow(z2, 2. / 3.));
}

inline double lecuyer_potential(double z1, double z2) {
    return .04873 * z1 * std::pow(z2, 4. / 3.);
}

// Cross section as a function of lab energy for a fixed elastic branch.
struct Law {
    double normalization = 0., potential = 0., angularTerm = 0.;
    RutherfordScreening screening = RutherfordScreening::universal;

    explicit operator bool() const {
        return screening != RutherfordScreening::universal;
    }

    double operator()(double energy) const {
        const double relative = potential / energy;
        if (screening == RutherfordScreening::andersen) {
            const double factor = (1. + relative * .5) / (1. + relative + relative * relative * angularTerm);
            return normalization / energy / energy * factor * factor;
        }
        const double factor = screening == RutherfordScreening::lecuyer ? std::max(0., 1. - relative) : 1.;
        return normalization / energy / energy * factor;
    }

    // Derivatives of log(sigma) in the relative energy coordinate dE/E.
    std::pair<double, double> log_derivatives(double energy) const {
        const double r = potential / energy;
        if (screening == RutherfordScreening::andersen) {
            const double a = 1. / (1. + .5 * r);
            const double b = 1. / (1. + r + angularTerm * r * r);
            const double c = (2. + r) * b;
            return {2. * (a - c), 2. * (c * c - a * a - 2. * b)};
        }
        if (screening == RutherfordScreening::lecuyer) {
            const double a = 1. / (1. - r);
            return {a - 3., 3. - a * a};
        }
        return {-2., 2.};
    }
};

struct QuadraticInterval {
    double origin = 0., radius = 0.;
    double value = 0., linear = 0., quadratic = 0.;

    bool covers(double mean, double extent) const {
        return radius > 0. && std::abs(mean - origin) + extent <= radius;
    }

    static QuadraticInterval fit(const Law &law, double origin, double radius) {
        if (law.screening == RutherfordScreening::lecuyer && origin - radius <= law.potential)
            return {};
        const double left = law(origin - radius), middle = law(origin), right = law(origin + radius);
        const double linear = .5 * (right - left);
        const double quadratic = .5 * (right + left) - middle;
        // Check the interior of both halves. Endpoints and center are fit nodes.
        for (const double x : {-.75, -.5, -.25, .25, .5, .75}) {
            const double exact = law(origin + x * radius);
            if (!(exact > 0.) || std::abs(middle + x * (linear + x * quadratic) - exact) > .00025 * exact)
                return {};
        }
        return {origin, radius, middle, linear, quadratic};
    }
};

inline Law compile(CrossSectionQuery unit) {
    const auto screening = unit.screening;
    if (screening == RutherfordScreening::universal)
        return {};
    const double orientation = unit.detected == DetectedProduct::first ? 1. : -1.;
    const double sineSquared = (1. - orientation * unit.solution.detectedCmCosine) * .5;
    if (!(sineSquared > 0.))
        return {};
    unit.screening = RutherfordScreening::none;
    const double normalization = RutherfordCrossSection{}.mb_per_sr(unit);
    if (screening == RutherfordScreening::none)
        return {normalization, 0., 0., screening};
    const auto &channel = unit.channel;
    const double toLab = (channel.projectile.massU + channel.target.massU) / channel.target.massU;
    const auto z1 = channel.projectile.atomicNumber, z2 = channel.target.atomicNumber;
    if (screening == RutherfordScreening::lecuyer && unit.detected == DetectedProduct::first)
        return {normalization, toLab * lecuyer_potential(z1, z2), 0., screening};
    return {normalization, toLab * andersen_potential(z1, z2), .25 / sineSquared, RutherfordScreening::andersen};
}

} // namespace ibeamsim::rutherford_screening
