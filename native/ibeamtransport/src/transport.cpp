#include <ibeamtransport/transport.h>

#include <limits>
#include <numbers>
#include <stdexcept>

namespace ibeamtransport {
namespace {

void validate_grid(EnergyGrid grid) {
    if (!(grid.minimum >= 0) || !(grid.spacing > 0) || !grid.intervals ||
        !std::isfinite(grid.minimum + grid.spacing * grid.intervals))
        throw std::invalid_argument("invalid reference energy grid");
}

void validate_path(double thickness) {
    if (!(thickness >= 0) || !std::isfinite(thickness))
        throw std::invalid_argument("invalid path thickness");
}

void load_kernel(const CollisionKernel &kernel, double energy, std::vector<Collision> &collisions) {
    collisions.clear();
    kernel(energy, collisions);
    for (const auto &[loss, rate, stops] : collisions)
        if (!(loss > 0 && loss <= energy && rate >= 0 && std::isfinite(rate)) || (stops && loss != energy))
            throw std::domain_error("invalid collision quadrature");
}

void append_range(TransportTable &table, double power) {
    if (!(power > 0) || !std::isfinite(power))
        throw std::domain_error("cumulative transport requires positive finite stopping");
    const double next = table.ranges.empty() ? 0. : table.ranges.back() +
        table.spacing * .5 * (1. / table.stoppingPowers.back() + 1. / power);
    if (!std::isfinite(next) || (!table.ranges.empty() && next <= table.ranges.back()))
        throw std::domain_error("invalid cumulative range");
    table.ranges.push_back(next);
    table.stoppingPowers.push_back(power);
}

struct Segment {
    RangePoint start, end;
    double energy, firstPower, lastPower;
};

std::optional<Segment> segment(EnergyGrid grid, const TransportTable &table,
                               double reference, double thickness) {
    validate_path(thickness);
    if (!(reference >= grid.minimum && reference <= grid.minimum + grid.spacing * grid.intervals))
        throw std::out_of_range("reference energy is outside the transport table");
    const auto start = range_point(table, grid.minimum, reference);
    const double remaining = interpolate(table.ranges, start) - thickness;
    if (thickness && remaining <= 0.)
        return std::nullopt;
    const auto end = thickness ? inverse_range(table, remaining, start.index) : start;
    return Segment{start, end, thickness ? range_energy(table, grid.minimum, end) : reference,
                   interpolate(table.stoppingPowers, start), interpolate(table.stoppingPowers, end)};
}

} // namespace

Rates collision_rates(std::span<const Collision> collisions) {
    Rates result{};
    for (const auto &[loss, rate, stops] : collisions) {
        const double first = loss * rate;
        const double second = loss * first;
        result.stopping += first;
        result.higher[0] += second;
        result.higher[1] -= loss * second;
        result.higher[2] += loss * loss * second;
    }
    return result;
}

double GaussianMixture::cdf(double energy) const {
    double sum = 0.;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const double delta = energy - centers[i];
        sum += weights[i] * (sigmas[i] ? .5 * std::erfc(-delta / (sigmas[i] * std::numbers::sqrt2))
                                   : static_cast<double>(delta >= 0.));
    }
    return sum;
}

static GaussianMixture common_width_mixture(double mean, double sigma, double skew, double d) {
    const double offset = skew / d;
    const double root = std::hypot(offset, 2. * std::sqrt(d));
    const double major = .5 * std::abs(offset) + .5 * root;
    const double minor = d / major;
    const double first = skew < 0. ? -major : -minor;
    const double second = skew < 0. ? minor : major;
    const double width = sigma * std::sqrt(1. - d);
    return {{width, width}, {mean + sigma * first, mean + sigma * second},
            {second / root, -first / root}, true};
}

GaussianMixture reconstruct_third_order(double mean, double variance, double third) {
    if (!(variance >= 0.) || !std::isfinite(variance) || !std::isfinite(mean) || !std::isfinite(third))
        throw std::domain_error("invalid energy cumulants");
    const double sigma = std::sqrt(variance);
    if (sigma == 0. || third == 0.)
        return {{sigma, sigma}, {mean, mean}, {1., 0.}, third == 0.};
    const double skew = third / variance / sigma;
    if (!std::isfinite(skew) || std::abs(skew) > std::numeric_limits<double>::max() * .25)
        return {{sigma, sigma}, {mean, mean}, {1., 0.}, false};
    // At small skew this gives zero fourth cumulant. Capping the separation
    // variance retains a nonzero component width for larger skew.
    const double scale = std::cbrt(std::abs(skew));
    const double d = std::min(.5, std::cbrt(.5) * scale * scale);
    if (!(d > 0.))
        return {{sigma, sigma}, {mean, mean}, {1., 0.}, false};
    const auto mixture = common_width_mixture(mean, sigma, skew, d);
    return std::isfinite(mixture.centers[0]) && std::isfinite(mixture.centers[1])
        ? mixture : GaussianMixture{{sigma, sigma}, {mean, mean}, {1., 0.}, false};
}

GaussianMixture reconstruct(Cumulants c) {
    if (!(c.variance >= 0) || !std::isfinite(c.variance) || !std::isfinite(c.mean) ||
        !std::isfinite(c.third) || !std::isfinite(c.fourth))
        throw std::domain_error("invalid energy cumulants");
    const double sigma = std::sqrt(c.variance);
    GaussianMixture gaussian{{sigma, sigma}, {c.mean, c.mean}, {1., 0.}, c.third == 0. && c.fourth == 0.};
    if (gaussian.matchedHigherOrders || sigma == 0.)
        return gaussian;
    const double skew = c.third / c.variance / sigma;
    const double excess = c.fourth / c.variance / c.variance;
    const double skewSquared = skew * skew;
    if (!std::isfinite(excess) || !std::isfinite(skewSquared) || !(excess > skewSquared - 2.))
        return gaussian;
    if (c.third == 0. && excess > 0.) {
        // Match the variance and fourth cumulant with two centered normals.
        // Use equal weights for mild excess. For heavier tails, fix the
        // narrow variance at half the total and reduce the broad weight.
        const double spread = excess / 3.;
        const double narrow = std::min(.5, std::sqrt(spread));
        const double broad = spread / narrow;
        const double broadWeight = narrow / (narrow + broad);
        const double narrowSigma = sigma * std::sqrt(1. - narrow);
        const double broadSigma = sigma * std::sqrt(1. + broad);
        if (broadWeight > 0. && std::isfinite(broadSigma))
            return {{narrowSigma, broadSigma}, {c.mean, c.mean}, {1. - broadWeight, broadWeight}, true};
        return gaussian;
    }
    if (skewSquared == 0. && excess >= 0.)
        return gaussian;

    double low = 0., high = 1.;
    for (int i = 0; i < 53; ++i) {
        const double d = (low + high) * .5;
        if (d * (2. * d * d + excess) < skewSquared)
            low = d;
        else
            high = d;
    }
    return common_width_mixture(c.mean, sigma, skew, (low + high) * .5);
}

CumulantTable::CumulantTable(EnergyGrid grid, const MomentRates &rates, CumulantModel model) : grid_(grid) {
    validate_grid(grid);
    range_.spacing = grid.spacing;
    range_.ranges.reserve(grid.intervals + 1);
    range_.stoppingPowers.reserve(grid.intervals + 1);
    for (auto &integral : integrals_)
        integral.reserve(grid.intervals + 1);
    const bool corrected = model == CumulantModel::weak_noise;
    if (model != CumulantModel::local && !corrected)
        throw std::invalid_argument("invalid cumulant model");
    if (corrected && grid.intervals < 3)
        throw std::invalid_argument("weak-noise correction requires at least four energy nodes");
    std::vector<double> varianceRates;
    if (corrected)
        varianceRates.reserve(grid.intervals + 1);
    std::array<double, 3> previous{};
    for (std::size_t node = 0; node <= grid.intervals; ++node) {
        const auto rate = rates(grid.minimum + grid.spacing * node);
        append_range(range_, rate.stopping);
        if (corrected)
            varianceRates.push_back(rate.higher[0]);
        double divisor = rate.stopping * rate.stopping;
        for (std::size_t k = 0; k < integrals_.size(); ++k) {
            divisor *= rate.stopping;
            const double value = rate.higher[k] / divisor;
            auto &integral = integrals_[k];
            const double next = node ? integral.back() + grid.spacing * .5 * (previous[k] + value) : 0.;
            if (!std::isfinite(value) || !std::isfinite(next) ||
                (k != 1 && rate.higher[k] < 0.))
                throw std::domain_error("invalid cumulant rate or integral");
            integral.push_back(next);
            previous[k] = value;
        }
    }
    if (corrected)
        corrections_ = build_weak_noise_integrals(grid.spacing, range_.stoppingPowers, varianceRates, integrals_[0]);
}

template <bool withThird>
void fill_weak_noise_integrals(WeakNoiseIntegrals &result, double h, std::span<const double> power,
    std::span<const double> varianceRates, std::span<const double> j2) {
    for (auto &integral : result)
        integral.clear();
    if (power.size() < 4)
        return;
    constexpr std::size_t terms = withThird ? 5 : 2;
    for (std::size_t k = 0; k < terms; ++k)
        result[k].reserve(power.size());
    const auto last = power.size() - 1;
    std::array<double, terms> prior{};
    for (std::size_t i = 0; i <= last; ++i) {
        double curvature, gradient = 0.;
        if (i == 0) {
            curvature = (2. * power[0] - 5. * power[1] + 4. * power[2] - power[3]) / h / h;
            if constexpr (withThird)
                gradient = (-3. * varianceRates[0] + 4. * varianceRates[1] - varianceRates[2]) / (2. * h);
        } else if (i == last) {
            curvature = (2. * power[i] - 5. * power[i - 1] + 4. * power[i - 2] - power[i - 3]) / h / h;
            if constexpr (withThird)
                gradient = (3. * varianceRates[i] - 4. * varianceRates[i - 1] + varianceRates[i - 2]) / (2. * h);
        } else {
            curvature = ((power[i + 1] - power[i]) - (power[i] - power[i - 1])) / h / h;
            if constexpr (withThird)
                gradient = (varianceRates[i + 1] - varianceRates[i - 1]) / (2. * h);
        }
        // For the leading variance, V/S^2 = a - J2(E), with a fixed
        // by the segment input. Integrate the coefficients of that polynomial.
        const double j = j2[i];
        std::array<double, terms> values{curvature, curvature * j};
        if constexpr (withThird) {
            const double g = gradient / power[i] / power[i];
            values = {curvature, curvature * j, curvature * j * j, g, g * j};
        }
        for (std::size_t k = 0; k < values.size(); ++k) {
            auto &integral = result[k];
            const double next = i ? integral.back() + .5 * h * (prior[k] + values[k]) : 0.;
            if (!std::isfinite(values[k]) || !std::isfinite(next))
                throw std::domain_error("invalid weak-noise integral");
            integral.push_back(next);
        }
        prior = values;
    }
}

void build_weak_noise_integrals(WeakNoiseIntegrals &output, double h, std::span<const double> power,
    std::span<const double> varianceRates, std::span<const double> j2, bool withThird) {
    if (withThird)
        fill_weak_noise_integrals<true>(output, h, power, varianceRates, j2);
    else
        fill_weak_noise_integrals<false>(output, h, power, varianceRates, j2);
}

WeakNoiseIntegrals build_weak_noise_integrals(double h, std::span<const double> power,
    std::span<const double> varianceRates, std::span<const double> j2) {
    WeakNoiseIntegrals result;
    fill_weak_noise_integrals<true>(result, h, power, varianceRates, j2);
    return result;
}

std::optional<Cumulants> CumulantTable::propagate(Cumulants input, double thickness) const {
    const auto path = segment(grid_, range_, input.mean, thickness);
    if (!path)
        return std::nullopt;
    const double ratio = path->lastPower / path->firstPower;
    const double power2 = path->lastPower * path->lastPower;
    const double ratio2 = ratio * ratio;
    Cumulants result{path->energy,
        ratio2 * input.variance + power2 * integral_difference(integrals_[0], path->start, path->end),
        ratio2 * ratio * input.third + power2 * path->lastPower *
            integral_difference(integrals_[1], path->start, path->end),
        ratio2 * ratio2 * input.fourth + power2 * power2 *
            integral_difference(integrals_[2], path->start, path->end)};
    if (!corrections_[0].empty() && thickness) {
        const auto correction = weak_noise_correction(corrections_, integrals_[0], path->start, path->end,
            input.variance / path->firstPower / path->firstPower, path->lastPower, true);
        result.mean += correction.mean;
        result.third += correction.third;
    }
    return result;
}

std::size_t CumulantTable::storage_bytes() const {
    std::size_t nodes = range_.ranges.capacity() + range_.stoppingPowers.capacity();
    for (const auto &integral : integrals_)
        nodes += integral.capacity();
    for (const auto &integral : corrections_)
        nodes += integral.capacity();
    return nodes * sizeof(double);
}

FullEnergyBins::FullEnergyBins(double spacing, std::size_t bins, const CollisionKernel &kernel) {
    if (!(spacing > 0) || !bins || !std::isfinite(spacing * bins))
        throw std::invalid_argument("invalid physical energy bins");
    offsets_.reserve(bins + 1);
    hold_.resize(bins);
    std::vector<Collision> collisions;
    std::vector<Transition> row;
    for (std::size_t i = 0; i < bins; ++i) {
        offsets_.push_back(transitions_.size());
        const double energy = (i + .5) * spacing;
        load_kernel(kernel, energy, collisions);
        row.clear();
        const auto add = [&](std::size_t steps, double rate) {
            if (steps && rate > 0.)
                row.push_back({steps > i ? bins : i - steps, rate});
        };
        for (const auto &[loss, rate, stops] : collisions) {
            if (stops) {
                add(i + 1, rate);
                continue;
            }
            const double cells = loss / spacing;
            const auto lower = static_cast<std::size_t>(cells);
            const double fraction = cells - lower;
            add(lower, rate * (1. - fraction));
            add(lower + 1, rate * fraction);
        }
        std::sort(row.begin(), row.end(), [](auto a, auto b) { return a.destination < b.destination; });
        double total = 0.;
        for (const auto entry : row) {
            total += entry.probability;
            if (transitions_.size() > offsets_.back() && transitions_.back().destination == entry.destination)
                transitions_.back().probability += entry.probability;
            else
                transitions_.push_back(entry);
        }
        if (!std::isfinite(total))
            throw std::domain_error("invalid total collision rate");
        hold_[i] = total;
        rate_ = std::max(rate_, total);
    }
    offsets_.push_back(transitions_.size());
    if (rate_) {
        for (double &total : hold_)
            total = 1. - total / rate_;
        for (auto &entry : transitions_)
            entry.probability /= rate_;
    }
}

std::vector<double> FullEnergyBins::propagate(std::span<const double> input, double thickness,
                                              double tolerance) const {
    validate_path(thickness);
    if (input.size() != offsets_.size() || !(tolerance > 0. && tolerance < 1.) ||
        std::any_of(input.begin(), input.end(), [](double m) { return !(m >= 0.) || !std::isfinite(m); }))
        throw std::invalid_argument("invalid reference input masses or tolerance");
    std::vector<double> current(input.begin(), input.end());
    const double exposure = rate_ * thickness;
    if (!exposure)
        return current;
    const double count = std::ceil(exposure / 32.);
    if (!(count < static_cast<double>(std::numeric_limits<std::size_t>::max())))
        throw std::overflow_error("uniformization step count overflow");
    const auto steps = static_cast<std::size_t>(count);
    const double mean = exposure / count;
    const double tailTolerance = tolerance / count;
    std::vector<double> term(current.size()), next(current.size());
    const auto bins = hold_.size();
    for (std::size_t step = 0; step < steps; ++step) {
        std::copy(current.begin(), current.end(), term.begin());
        double weight = std::exp(-mean);
        for (double &mass : current)
            mass *= weight;
        for (std::size_t order = 1; ; ++order) {
            weight *= mean / order;
            if (order > mean && weight / (1. - mean / (order + 1.)) <= tailTolerance)
                break;
            for (std::size_t i = 0; i < bins; ++i)
                next[i] = hold_[i] * term[i];
            next[bins] = term[bins];
            for (std::size_t i = 0; i < bins; ++i) {
                const double mass = term[i];
                if (mass == 0.)
                    continue;
                for (std::size_t j = offsets_[i]; j < offsets_[i + 1]; ++j)
                    next[transitions_[j].destination] += mass * transitions_[j].probability;
            }
            for (std::size_t i = 0; i < current.size(); ++i)
                current[i] += weight * next[i];
            term.swap(next);
        }
    }
    return current;
}

std::size_t FullEnergyBins::storage_bytes() const {
    return offsets_.capacity() * sizeof(std::size_t) + transitions_.capacity() * sizeof(Transition) +
           hold_.capacity() * sizeof(double);
}

} // namespace ibeamtransport
