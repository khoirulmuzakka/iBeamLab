#include <ibeamtransport/transport.h>

#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace ibeamtransport {
namespace {

using Monomial = std::vector<std::size_t>;
using Series = std::vector<double>;
using Polynomial = std::map<Monomial, Series>;

double binomial(unsigned n, unsigned k) {
    double value = 1.;
    for (unsigned i = 1; i <= k; ++i)
        value *= static_cast<double>(n - k + i) / i;
    return value;
}

void add_product(Polynomial &result, const Polynomial &left, const Polynomial &right, double scale) {
    for (const auto &[a, x] : left) {
        for (const auto &[b, y] : right) {
            Monomial key;
            key.reserve(a.size() + b.size());
            std::merge(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(key));
            auto &values = result.try_emplace(std::move(key), x.size(), 0.).first->second;
            for (std::size_t i = 0; i < values.size(); ++i)
                values[i] += scale * x[i] * y[i];
        }
    }
}

// Lagrange weights for the Taylor coefficient of degree derivative on a
// uniform stencil. Subtract the center to differentiate constant rates exactly.
Series taylor(std::span<const double> data, double spacing, unsigned derivative) {
    if (derivative == 0)
        return Series(data.begin(), data.end());
    const std::size_t width = std::min(data.size(), std::max<std::size_t>(5, derivative + 3 + derivative % 2));
    std::vector<std::vector<long double>> weights(width, std::vector<long double>(width));
    for (std::size_t center = 0; center < width; ++center) {
        for (std::size_t j = 0; j < width; ++j) {
            std::vector<long double> product(derivative + 1);
            product[0] = 1.;
            for (std::size_t i = 0; i < width; ++i) {
                if (i == j)
                    continue;
                const auto offset = static_cast<long double>(i) - center;
                const auto divisor = static_cast<long double>(j) - i;
                for (std::size_t k = derivative; k > 0; --k)
                    product[k] = (product[k - 1] - offset * product[k]) / divisor;
                product[0] *= -offset / divisor;
            }
            weights[center][j] = product[derivative] / std::pow(static_cast<long double>(spacing), derivative);
        }
    }
    Series result(data.size());
    for (std::size_t i = 0; i < data.size(); ++i) {
        const auto start = std::min(i > width / 2 ? i - width / 2 : 0, data.size() - width);
        const auto &row = weights[i - start];
        long double derivativeValue = 0., roundingScale = 0.;
        for (std::size_t j = 0; j < width; ++j) {
            derivativeValue += row[j] * (data[start + j] - data[i]);
            roundingScale += std::abs(row[j]) * std::max(std::abs(data[start + j]), std::abs(data[i]));
        }
        if (std::abs(derivativeValue) > 8. * std::numeric_limits<double>::epsilon() * roundingScale)
            result[i] = static_cast<double>(derivativeValue);
    }
    return result;
}

struct Equation {
    unsigned cumulant;
    unsigned order;
    Polynomial integrals;
};

double integer_power(double value, unsigned exponent) {
    if (exponent <= 4) {
        const double square = value * value;
        switch (exponent) {
        case 1: return value;
        case 2: return square;
        case 3: return square * value;
        case 4: return square * square;
        }
    }
    return std::pow(value, exponent);
}

} // namespace

struct CumulantPerturbationTable::Data {
    EnergyGrid grid;
    unsigned retainedCumulants;
    TransportTable range;
    std::vector<Equation> equations;

    void evaluate(std::span<const double> input, RangePoint a, RangePoint b, std::span<double> output) const {
        std::array<double, 32> local;
        std::vector<double> dynamic;
        if (equations.size() > local.size())
            dynamic.resize(equations.size());
        auto constants = dynamic.empty() ? std::span<double>(local).first(equations.size()) : std::span<double>(dynamic);
        const double initialPower = interpolate(range.stoppingPowers, a);
        const double finalPower = interpolate(range.stoppingPowers, b);
        std::array<double, 8> localResult{};
        std::vector<double> dynamicResult;
        if (output.size() > localResult.size())
            dynamicResult.resize(output.size());
        auto resultValues = dynamicResult.empty()
            ? std::span<double>(localResult).first(output.size()) : std::span<double>(dynamicResult);
        resultValues[0] = range_energy(range, grid.minimum, b);
        for (std::size_t q = 0; q < equations.size(); ++q) {
            const auto &equation = equations[q];
            const unsigned n = equation.cumulant;
            const double initial = n >= 2 && equation.order == 0 && n <= input.size() ? input[n - 1] : 0.;
            double constant = initial ? initial / integer_power(initialPower, n) : 0.;
            double result = constant;
            for (const auto &[factors, integral] : equation.integrals) {
                double product = 1.;
                for (auto factor : factors)
                    product *= constants[factor];
                constant += product * interpolate(integral, a);
                result += product * integral_difference(integral, a, b);
            }
            constants[q] = constant;
            if (n <= retainedCumulants && n <= output.size())
                resultValues[n - 1] += result * integer_power(finalPower, n);
        }
        std::ranges::copy(resultValues, output.begin());
    }
};

CumulantPerturbationTable::CumulantPerturbationTable(EnergyGrid grid, unsigned order,
    unsigned retainedCumulants, const PerturbationRates &rates) {
    if (!std::isfinite(grid.minimum) || !(grid.spacing > 0.) || !std::isfinite(grid.spacing) ||
        !std::isfinite(grid.minimum + grid.spacing * grid.intervals) || !grid.intervals ||
        order >= grid.intervals || order > std::numeric_limits<unsigned>::max() - 3)
        throw std::invalid_argument("perturbation grid needs at least order + 2 energy nodes");
    if (retainedCumulants < 2 || retainedCumulants >= std::numeric_limits<unsigned>::max() - order)
        throw std::invalid_argument("invalid retained cumulant count");
    const unsigned highest = retainedCumulants + order;
    auto data = std::make_shared<Data>();
    data->retainedCumulants = retainedCumulants;
    data->grid = grid;
    auto &range = data->range;
    range.spacing = grid.spacing;
    const auto nodes = grid.intervals + 1;
    range.ranges.resize(nodes);
    range.stoppingPowers.resize(nodes);
    std::vector<Series> localRates(highest + 1, Series(nodes));
    Series rateBuffer(highest - 1);
    for (std::size_t i = 0; i < nodes; ++i) {
        const double stopping = rates(grid.minimum + i * grid.spacing, rateBuffer);
        if (!(stopping > 0.) || !std::isfinite(stopping) ||
            !std::ranges::all_of(rateBuffer, [](double rate) { return std::isfinite(rate); }) ||
            rateBuffer.front() < 0.)
            throw std::domain_error("invalid perturbation stopping or moment rate");
        range.stoppingPowers[i] = stopping;
        localRates[1][i] = -stopping;
        for (unsigned n = 2; n <= highest; ++n)
            localRates[n][i] = rateBuffer[n - 2];
        if (i) {
            range.ranges[i] = range.ranges[i - 1] + grid.spacing / 2 *
                (1. / stopping + 1. / range.stoppingPowers[i - 1]);
            if (!std::isfinite(range.ranges[i]) || range.ranges[i] <= range.ranges[i - 1])
                throw std::domain_error("invalid cumulative perturbation range");
        }
    }

    std::map<std::pair<unsigned, unsigned>, Series> derivatives;
    const auto derivative = [&](unsigned j, unsigned r) -> const Series & {
        const auto key = std::pair{j, r};
        const auto entry = derivatives.find(key);
        if (entry != derivatives.end())
            return entry->second;
        return derivatives.emplace(key, taylor(localRates[j], grid.spacing, r)).first->second;
    };
    std::map<std::pair<unsigned, unsigned>, Polynomial> cumulants;
    std::map<std::tuple<unsigned, unsigned, unsigned>, Polynomial> couplings;
    const auto coupling = [&](auto &&self, unsigned m, unsigned r, unsigned k) -> const Polynomial & {
        const auto [it, inserted] = couplings.try_emplace({m, r, k});
        auto &polynomial = it->second;
        if (!inserted)
            return polynomial;
        if (r == 0) {
            if (m == 0 && k == 0)
                polynomial.emplace(Monomial{}, Series(nodes, 1.));
            return polynomial;
        }
        // Differentiate exp[K(t+s)-K(t)] once in s and apply Leibniz.
        for (unsigned j = 1; j <= r; ++j) {
            for (unsigned l = 0; l <= m; ++l) {
                for (unsigned p = 0; p <= k; ++p) {
                    const auto a = cumulants.find({j + l, p});
                    if (a != cumulants.end())
                        add_product(polynomial, a->second, self(self, m - l, r - j, k - p),
                                    binomial(r - 1, j - 1) * binomial(m, l));
                }
            }
        }
        return polynomial;
    };

    for (unsigned k = 0; k <= order; ++k) {
        for (unsigned n = (k == 0 ? 2 : 1); n <= highest - k; ++n) {
            auto &equation = data->equations.emplace_back(Equation{n, k, {}});
            const auto source = [&](unsigned j, unsigned r, unsigned coefficient) {
                const auto &rate = derivative(j, r);
                if (std::ranges::all_of(rate, [](double value) { return value == 0.; }))
                    return;
                const auto &q = coupling(coupling, n - j, r, coefficient);
                if (q.empty())
                    return;
                const double factor = binomial(n, j);
                for (const auto &[key, term] : q) {
                    auto &values = equation.integrals.try_emplace(key, nodes, 0.).first->second;
                    for (std::size_t i = 0; i < nodes; ++i)
                        values[i] += factor * rate[i] * term[i];
                }
            };
            for (unsigned r = 2; r <= k + 1; ++r)
                source(1, r, k - r + 1);
            if (k == 0)
                source(n, 0, 0);
            else
                for (unsigned j = 2; j <= n; ++j)
                    for (unsigned r = 1; r <= k; ++r)
                        source(j, r, k - r);

            auto &expanded = cumulants[{n, k}];
            auto &scale = expanded.try_emplace(Monomial{data->equations.size() - 1}, nodes, 0.).first->second;
            for (std::size_t i = 0; i < nodes; ++i)
                scale[i] = integer_power(range.stoppingPowers[i], n);
            std::erase_if(equation.integrals, [](const auto &entry) {
                return std::ranges::all_of(entry.second, [](double value) { return value == 0.; });
            });
            for (auto &[key, values] : equation.integrals) {
                auto &coefficients = expanded.try_emplace(key, nodes, 0.).first->second;
                double previous = 0.;
                for (std::size_t i = 0; i < nodes; ++i) {
                    const double integrand = values[i] / (scale[i] * range.stoppingPowers[i]);
                    values[i] = i ? values[i - 1] + grid.spacing / 2 * (previous + integrand) : 0.;
                    if (!std::isfinite(values[i]))
                        throw std::overflow_error("nonfinite perturbation coefficient integral");
                    previous = integrand;
                    coefficients[i] = -values[i] * scale[i];
                }
            }
        }
        couplings.clear();
    }
    data_ = std::move(data);
}

bool CumulantPerturbationTable::propagate(std::span<const double> input, double thickness,
                                         std::span<double> output) const {
    if (input.empty() || output.empty() || !(thickness >= 0.) || !std::isfinite(thickness))
        throw std::invalid_argument("invalid perturbation transport request");
    const auto &d = *data_;
    const double energy = input.front();
    if (!(energy >= d.grid.minimum && energy <= d.grid.minimum + d.grid.spacing * d.grid.intervals))
        throw std::out_of_range("perturbation entrance energy is outside the grid");
    const auto a = range_point(d.range, d.grid.minimum, energy);
    if (!thickness) {
        for (std::size_t i = 0; i < output.size(); ++i)
            output[i] = i < d.retainedCumulants && i < input.size() ? input[i] : 0.;
        return true;
    }
    const double remaining = interpolate(d.range.ranges, a) - thickness;
    if (remaining <= 0.)
        return false;
    d.evaluate(input, a, inverse_range(d.range, remaining, a.index), output);
    return true;
}

std::optional<Cumulants> CumulantPerturbationTable::propagate(Cumulants input, double thickness) const {
    const std::array values{input.mean, input.variance, input.third, input.fourth};
    std::array<double, 4> output;
    if (!propagate(values, thickness, output))
        return std::nullopt;
    return Cumulants{output[0], output[1], output[2], output[3]};
}

Cumulants CumulantPerturbationTable::between(Cumulants input, double exitReferenceEnergy) const {
    const auto &d = *data_;
    if (!(exitReferenceEnergy >= d.grid.minimum && input.mean >= exitReferenceEnergy &&
          input.mean <= d.grid.minimum + d.grid.spacing * d.grid.intervals))
        throw std::out_of_range("perturbation endpoints are outside the grid");
    if (input.mean == exitReferenceEnergy)
        return {input.mean, input.variance, d.retainedCumulants >= 3 ? input.third : 0.,
                d.retainedCumulants >= 4 ? input.fourth : 0.};
    const std::array values{input.mean, input.variance, input.third, input.fourth};
    std::array<double, 4> output;
    d.evaluate(values, range_point(d.range, d.grid.minimum, input.mean),
               range_point(d.range, d.grid.minimum, exitReferenceEnergy), output);
    return {output[0], output[1], output[2], output[3]};
}

CumulantPerturbationTable::PreparedEntrance CumulantPerturbationTable::prepare(Cumulants input) const {
    const auto &d = *data_;
    if (!(input.mean >= d.grid.minimum && input.mean <= d.grid.minimum + d.grid.spacing * d.grid.intervals))
        throw std::out_of_range("perturbation entrance energy is outside the grid");
    PreparedEntrance prepared;
    prepared.owner_ = data_;
    prepared.input_ = input;
    prepared.point_ = range_point(d.range, d.grid.minimum, input.mean);
    prepared.normalized_.reserve(d.equations.size());
    std::vector<double> constants;
    constants.reserve(d.equations.size());
    const double power = interpolate(d.range.stoppingPowers, prepared.point_);
    const std::array values{input.mean, input.variance, input.third, input.fourth};
    for (const auto &equation : d.equations) {
        const auto n = equation.cumulant;
        const double initial = n >= 2 && n <= values.size() && equation.order == 0 ? values[n - 1] : 0.;
        double constant = initial ? initial / integer_power(power, n) : 0.;
        prepared.normalized_.push_back(constant);
        for (const auto &[factors, integral] : equation.integrals) {
            double product = 1.;
            for (auto factor : factors)
                product *= constants[factor];
            prepared.products_.push_back(product);
            constant += product * interpolate(integral, prepared.point_);
        }
        constants.push_back(constant);
    }
    return prepared;
}

Cumulants CumulantPerturbationTable::between(const PreparedEntrance &input, double exitReferenceEnergy) const {
    const auto &d = *data_;
    if (input.owner_.get() != &d || !(exitReferenceEnergy >= d.grid.minimum &&
                                     input.input_.mean >= exitReferenceEnergy))
        throw std::invalid_argument("invalid prepared perturbation endpoints");
    if (exitReferenceEnergy == input.input_.mean)
        return between(input.input_, exitReferenceEnergy);
    const auto exit = range_point(d.range, d.grid.minimum, exitReferenceEnergy);
    const double power = interpolate(d.range.stoppingPowers, exit);
    const std::array powers{power, power * power, power * power * power, (power * power) * (power * power)};
    std::array<double, 4> output{exitReferenceEnergy};
    std::size_t product = 0;
    std::size_t index = 0;
    for (const auto &equation : d.equations) {
        double value = input.normalized_[index++];
        const auto n = equation.cumulant;
        if (n > d.retainedCumulants || n > output.size()) {
            product += equation.integrals.size();
            continue;
        }
        for (const auto &[factors, integral] : equation.integrals)
            value += input.products_[product++] * integral_difference(integral, input.point_, exit);
        output[n - 1] += value * powers[n - 1];
    }
    return {output[0], output[1], output[2], output[3]};
}

std::size_t CumulantPerturbationTable::storage_bytes() const {
    std::size_t bytes = (data_->range.ranges.capacity() + data_->range.stoppingPowers.capacity()) * sizeof(double);
    for (const auto &equation : data_->equations)
        for (const auto &[key, values] : equation.integrals)
            bytes += key.capacity() * sizeof(std::size_t) + values.capacity() * sizeof(double);
    return bytes;
}

} // namespace ibeamtransport
