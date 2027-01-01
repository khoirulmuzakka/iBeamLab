#include <ibeamtransport/runge_kutta.h>
#include <ibeamtransport/two_piece_normal.h>

#include <stdexcept>

namespace ibeamtransport {
namespace {

constexpr std::array<std::array<double, 6>, 6> stages{{
    {},
    {1. / 5},
    {3. / 40, 9. / 40},
    {3. / 10, -9. / 10, 6. / 5},
    {-11. / 54, 5. / 2, -70. / 27, 35. / 27},
    {1631. / 55296, 175. / 512, 575. / 13824, 44275. / 110592, 253. / 4096}
}};
constexpr std::array fifth{37. / 378, 0., 250. / 621, 125. / 594, 0., 512. / 1771};
constexpr std::array fourth{2825. / 27648, 0., 18575. / 48384, 13525. / 55296, 277. / 14336, 1. / 4};

void validate(double thickness, RungeKuttaOptions options) {
    if (!(thickness >= 0.) || !std::isfinite(thickness) ||
        !(options.relativeTolerance > 0.) || !std::isfinite(options.relativeTolerance) ||
        !(options.absoluteTolerance > 0.) || !std::isfinite(options.absoluteTolerance) ||
        !(options.minimumEnergy >= 0.) || !std::isfinite(options.minimumEnergy))
        throw std::invalid_argument("invalid Runge–Kutta transport controls");
}

template <std::size_t N>
bool integrate(std::array<double, N> &state, double thickness, auto derivative, auto alive,
               RungeKuttaOptions options) {
    double position = 0., step = thickness;
    while (position < thickness) {
        step = std::min(step, thickness - position);
        if (!(position + step > position))
            throw std::runtime_error("Runge–Kutta step underflow");
        std::array<std::array<double, N>, 6> slopes;
        slopes[0] = derivative(state);
        for (std::size_t stage = 1; stage < slopes.size(); ++stage) {
            std::array<double, N> trial = state;
            for (std::size_t previous = 0; previous < stage; ++previous) {
                const double factor = step * stages[stage][previous];
                for (std::size_t component = 0; component < N; ++component)
                    trial[component] += factor * slopes[previous][component];
            }
            slopes[stage] = derivative(trial);
        }
        std::array<double, N> next;
        double error = 0.;
        for (std::size_t component = 0; component < N; ++component) {
            double change = 0., difference = 0.;
            for (std::size_t stage = 0; stage < slopes.size(); ++stage) {
                change += fifth[stage] * slopes[stage][component];
                difference += (fifth[stage] - fourth[stage]) * slopes[stage][component];
            }
            next[component] = state[component] + step * change;
            const double scale = options.absoluteTolerance + options.relativeTolerance *
                std::max(std::abs(state[component]), std::abs(next[component]));
            if (!std::isfinite(next[component]) || !std::isfinite(difference))
                throw std::domain_error("nonfinite Runge–Kutta state");
            error = std::max(error, std::abs(step * difference) / scale);
        }
        if (error <= 1.) {
            if (!alive(next))
                return false;
            state = next;
            position += step;
        }
        if (position < thickness)
            step *= std::clamp(.9 * std::pow(error, -.2), .2, 5.);
    }
    return true;
}

} // namespace

std::optional<Cumulants> propagate_cumulants_rk(Cumulants input, double thickness,
    unsigned order, const DifferentiableMomentRates &rates, RungeKuttaOptions options) {
    validate(thickness, options);
    if (order > 1 || !(input.variance >= 0.) || !std::isfinite(input.variance) ||
        !std::isfinite(input.mean) || !std::isfinite(input.third) || !std::isfinite(input.fourth))
        throw std::invalid_argument("invalid input for low-order cumulant integration");
    if (input.mean <= options.minimumEnergy)
        return std::nullopt;
    const auto alive = [&](const auto &state) { return state[0] > options.minimumEnergy; };
    if (order == 0) {
        std::array state{input.mean, input.variance};
        const auto rhs = [&](const std::array<double, 2> &s) {
            const auto local = rates(std::max(s[0], options.minimumEnergy));
            return std::array{-local.rates.stopping, local.rates.higher[0] - 2. * local.stoppingSlope * s[1]};
        };
        if (!integrate(state, thickness, rhs, alive, options))
            return std::nullopt;
        return Cumulants{state[0], state[1], 0., 0.};
    }
    std::array state{input.mean, input.variance, input.third, input.fourth, 0., 0., 0.};
    const auto rhs = [&](const std::array<double, 7> &s) {
        const auto local = rates(std::max(s[0], options.minimumEnergy));
        const auto [e, v, t, f, m1, v1, t1] = s;
        const double a = local.stoppingSlope, b = local.stoppingCurvature;
        return std::array{-local.rates.stopping, local.rates.higher[0] - 2. * a * v,
            local.rates.higher[1] - 3. * a * t, local.rates.higher[2] - 4. * a * f,
            -a * m1 - .5 * b * v, -2. * a * v1 - b * t,
            -3. * a * t1 + 3. * local.varianceSlope * v - 1.5 * b * (f + 2. * v * v)};
    };
    if (!integrate(state, thickness, rhs, alive, options))
        return std::nullopt;
    return Cumulants{state[0] + state[4], state[1] + state[5], state[2] + state[6], 0.};
}

std::optional<HalfMaximumPoints> propagate_three_point_rk(HalfMaximumPoints input, double thickness,
    const MomentRates &rates, double maximumEnergyLossKeV, RungeKuttaOptions options) {
    validate(thickness, options);
    if (!(input.lower <= input.mode && input.mode <= input.upper) || !std::isfinite(input.upper) ||
        !std::isfinite(input.lower) || !(maximumEnergyLossKeV > 0.) || !std::isfinite(maximumEnergyLossKeV))
        throw std::invalid_argument("invalid three-point transport input");
    constexpr double halfMaximum = 1.1774100225154747;
    constexpr double cubic = 6. / std::numbers::pi - 2.;
    using straggling_shape::normalMeanAbs;
    std::array state{input.lower, input.mode, input.upper, 0., 0.};
    const auto alive = [&](const auto &s) { return s[0] > options.minimumEnergy; };
    if (!alive(state))
        return std::nullopt;
    const auto rhs = [&](const std::array<double, 5> &s) {
        const auto center = rates(std::max(s[1], options.minimumEnergy));
        return std::array{-rates(std::max(s[0], options.minimumEnergy)).stopping, -center.stopping,
            -rates(std::max(s[2], options.minimumEnergy)).stopping, center.higher[0], center.higher[1]};
    };
    double position = 0.;
    while (position < thickness) {
        const double stopping = rates(state[1]).stopping;
        if (!(stopping > 0.) || !std::isfinite(stopping))
            throw std::domain_error("invalid stopping power for three-point transport");
        const double step = std::min(thickness - position, maximumEnergyLossKeV / stopping);
        if (!(position + step > position))
            throw std::runtime_error("three-point source step underflow");
        if (!integrate(state, step, rhs, alive, options))
            return std::nullopt;
        const double left = (state[1] - state[0]) / halfMaximum;
        const double right = (state[2] - state[1]) / halfMaximum;
        const double difference = right - left;
        const double mean = state[1] + normalMeanAbs * difference;
        const double variance = left * right + straggling_shape::varianceCoefficient * difference * difference;
        const double third = normalMeanAbs * difference * (variance + cubic * difference * difference);
        if (state[3] != 0. || state[4] != 0.) {
            const auto shape = straggling_shape::TwoPieceNormal::from_moments(
                mean, variance + state[3], third + state[4]);
            state = {shape.mode - halfMaximum * shape.lowSigma, shape.mode,
                     shape.mode + halfMaximum * shape.highSigma, 0., 0.};
            if (!alive(state))
                return std::nullopt;
        }
        position += step;
    }
    return HalfMaximumPoints{state[0], state[1], state[2]};
}

} // namespace ibeamtransport
