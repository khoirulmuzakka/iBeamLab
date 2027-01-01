#include <ibeamtransport/transport.h>
#include <ibeamtransport/runge_kutta.h>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>

using namespace ibeamtransport;

namespace {

using Clock = std::chrono::steady_clock;
constexpr double mean = 100.;
constexpr double width = 1.6;
constexpr double energyLimit = 160.;
constexpr double channelWidth = .5;
constexpr std::size_t channelCount = 320;

void kernel(double energy, std::vector<Collision> &out) {
    const double e = energy / 100.;
    out = {{std::min(.5, energy), .45 + .9 * e * e, energy <= .5},
           {std::min(2., energy), .09 + .24 * e, energy <= 2.},
           {std::min(6., energy), .012 + .05 * e * e, energy <= 6.}};
}

double gaussian_cdf(double energy, double center) {
    return .5 * std::erfc((center - energy) / (std::sqrt(2.) * width));
}

double input_cdf(double energy) {
    return .8 * gaussian_cdf(energy, mean - .75) + .2 * gaussian_cdf(energy, mean + 3.);
}

constexpr Cumulants inputMoments{mean, width * width + 2.25, 5.0625, 1.265625};

std::vector<double> reference_input(double spacing) {
    const auto count = static_cast<std::size_t>(energyLimit / spacing);
    std::vector<double> result(count + 1);
    for (std::size_t i = 0; i < count; ++i)
        result[i] = input_cdf((i + 1) * spacing) - input_cdf(i * spacing);
    result.back() = input_cdf(0.);
    return result;
}

struct Result {
    std::array<double, channelCount> cdf{};
    double mean = 0.;
    double variance = 0.;
    double third = 0.;
    double mass = 0.;
    double stopped = 0.;
    double belowZero = 0.;
};

Result measure(std::span<const double> masses, double first, double spacing, double stopped = 0.) {
    Result result;
    result.stopped = stopped;
    result.mass = stopped;
    double second = 0.;
    double thirdRaw = 0.;
    for (std::size_t i = 0; i < masses.size(); ++i) {
        const double point = first + i * spacing;
        result.mass += masses[i];
        result.belowZero += masses[i] * std::clamp(.5 - point / spacing, 0., 1.);
        result.mean += point * masses[i];
        second += point * point * masses[i];
        thirdRaw += point * point * point * masses[i];
    }
    result.variance = second - result.mean * result.mean;
    result.third = thirdRaw - result.mean * (3. * result.variance + result.mean * result.mean);
    std::size_t i = 0;
    double cumulative = stopped;
    for (std::size_t channel = 0; channel < channelCount; ++channel) {
        const double edge = (channel + 1) * channelWidth;
        const double offset = (edge - first) / spacing + .5;
        while (i < masses.size() && i + 1 <= offset)
            cumulative += masses[i++];
        result.cdf[channel] = cumulative + (i < masses.size()
            ? std::max(0., offset - i) * masses[i] : 0.);
    }
    return result;
}

Result measure(Cumulants moments) {
    const auto mixture = reconstruct(moments);
    Result result;
    result.mean = moments.mean;
    result.variance = moments.variance;
    result.third = moments.third;
    result.mass = 1.;
    result.belowZero = mixture.cdf(0.);
    for (std::size_t i = 0; i < channelCount; ++i)
        result.cdf[i] = mixture.cdf((i + 1) * channelWidth);
    return result;
}

Result measure_reference(std::span<const double> masses, double spacing) {
    return measure(masses.first(masses.size() - 1), .5 * spacing, spacing, masses.back());
}

struct Errors {
    double cdf = 0.;
    double wasserstein = 0.;
    double channelTotalVariation = 0.;
};

Errors compare(const Result &actual, const Result &reference) {
    Errors errors;
    double last = 0.;
    for (std::size_t i = 0; i < channelCount; ++i) {
        const double delta = actual.cdf[i] - reference.cdf[i];
        errors.cdf = std::max(errors.cdf, std::abs(delta));
        errors.wasserstein += channelWidth * std::abs(delta);
        errors.channelTotalVariation += .5 * std::abs(delta - last);
        last = delta;
    }
    return errors;
}

template<class F>
double time_us(std::size_t count, F operation, double &checksum) {
    checksum += operation();
    const auto start = Clock::now();
    for (std::size_t i = 0; i < count; ++i)
        checksum += operation();
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / count;
}

template<class F>
auto build(std::string_view name, F operation) {
    const auto start = Clock::now();
    auto table = operation();
    const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::cout << name << " build_ms=" << elapsed << " bytes=" << table.storage_bytes() << '\n';
    return table;
}

void row(std::string_view name, const Result &actual, const Result &reference, double transport,
         double channels) {
    const auto error = compare(actual, reference);
    const double outside = actual.stopped + actual.belowZero;
    const double referenceOutside = reference.stopped + reference.belowZero;
    // For reduced methods this diagnostic treats the endpoint tail as lost.
    // It does not impose an absorbing boundary during transport.
    double conditionalError = 0.;
    const double surviving = actual.mass - outside;
    const double referenceSurviving = reference.mass - referenceOutside;
    if (surviving > 0. && referenceSurviving > 0.) {
        for (std::size_t i = 0; i < channelCount; ++i) {
            const double a = (actual.cdf[i] - outside) / surviving;
            const double b = (reference.cdf[i] - referenceOutside) / referenceSurviving;
            conditionalError = std::max(conditionalError, std::abs(a - b));
        }
    } else {
        conditionalError = std::numeric_limits<double>::quiet_NaN();
    }
    std::cout << name << " transport_us=" << transport << " channels_us=" << channels
              << " positive_energy_cdf_max=" << conditionalError
              << " positive_energy_mass_error=" << surviving - referenceSurviving
              << " cdf_max=" << error.cdf << " channel_tv=" << error.channelTotalVariation
              << " wasserstein_keV=" << error.wasserstein
              << " mean_error_keV=" << actual.mean - reference.mean
              << " variance_error_keV2=" << actual.variance - reference.variance
              << " third_error_keV3=" << actual.third - reference.third
              << " mass=" << actual.mass << " stopped=" << actual.stopped
              << " below_zero=" << actual.belowZero << '\n';
}

void check(bool condition, const char *why) {
    if (!condition)
        throw std::runtime_error(why);
}

void analytic_checks() {
    const MomentRates constantRates = [](double) { return Rates{2., {4., 0., 0.}}; };
    const DifferentiableMomentRates constantDerivatives = [&](double energy) {
        return DifferentiableRates{constantRates(energy), 0., 0., 0.};
    };
    for (unsigned order : {0u, 1u}) {
        const auto result = propagate_cumulants_rk({50., 0., 0., 0.}, 3., order, constantDerivatives).value();
        check(std::abs(result.mean - 44.) < 1e-12 && std::abs(result.variance - 12.) < 1e-12 &&
              result.third == 0., "Cash–Karp cumulants with constant rates");
    }
    const auto points = propagate_three_point_rk({50., 50., 50.}, 3., constantRates).value();
    const double half = std::sqrt(24. * std::log(2.));
    check(std::abs(points.mode - 44.) < 1e-12 && std::abs(points.lower - 44. + half) < 1e-12 &&
          std::abs(points.upper - 44. - half) < 1e-12, "three-point Gaussian broadening with constant rates");

    // With constant drift and affine diffusion, the exact hierarchy has
    // C_n' = n(n-1) b C_(n-1)/2 for n >= 3.
    constexpr double slope = .1, initialEnergy = 30., thickness = 10.;
    const CumulantPerturbationTable hierarchy({5., .02, 1500}, 6, 8,
        [](double energy, std::span<double> rates) {
            std::ranges::fill(rates, 0.);
            rates[0] = 2. + slope * energy;
            return 1.;
        });
    std::array<double, 8> higherMoments{initialEnergy};
    check(hierarchy.propagate(higherMoments, thickness, higherMoments), "higher-order perturbation query");
    check(std::abs(higherMoments[0] - 20.) < 1e-10, "perturbation reference energy");
    double leading = 2. + slope * initialEnergy, next = -slope / 2.;
    for (unsigned n = 2; n <= higherMoments.size(); ++n) {
        const double expected = leading * std::pow(thickness, n - 1) + next * std::pow(thickness, n);
        check(std::abs(higherMoments[n - 1] / expected - 1.) < 1e-4, "affine diffusion cumulant hierarchy");
        leading *= (n + 1) * slope / 2.;
        next *= n * slope / 2.;
    }
    const CumulantPerturbationTable nonlinearVariance({5., .02, 1500}, 2, 4,
        [](double energy, std::span<double> rates) {
            std::ranges::fill(rates, 0.);
            rates[0] = .01 * energy * energy;
            return 1.;
        });
    const Cumulants entrance{30., 0., 0., 0.};
    const auto nonlinear = nonlinearVariance.propagate(entrance, 10.).value();
    const auto prepared = nonlinearVariance.between(nonlinearVariance.prepare(entrance), 20.);
    const double leadingVariance = .01 * (9000. - 3000. + 1000. / 3.);
    const double varianceCorrection = .0001 * (45000. - 10000. + 10000. / 12.);
    check(std::abs(nonlinear.variance - leadingVariance - varianceCorrection) < 1e-4 &&
          std::abs(nonlinear.variance - prepared.variance) < 1e-10 &&
          std::abs(nonlinear.fourth - prepared.fourth) < 1e-8, "second-order variance and prepared endpoints");

    // Independently integrate the manuscript's first-order equations in depth.
    constexpr EnergyGrid firstGrid{5., .0125, 2400};
    const auto firstRates = [](double energy, std::span<double> g) {
        g[0] = .25 + .002 * energy;
        g[1] = -.001 * energy;
        g[2] = .0005 * energy;
        return .7 + .0007 * energy * energy;
    };
    const CumulantPerturbationTable generalFirst(firstGrid, 1, 3, firstRates);
    const CumulantPerturbationTable leadingFirst(firstGrid, 0, 3,
        [&](double energy, std::span<double> g) {
            std::array<double, 3> rates{};
            const double stopping = firstRates(energy, rates);
            std::copy_n(rates.begin(), g.size(), g.begin());
            return stopping;
        });
    const auto derivative = [&](const std::array<double, 7> &state) {
        const auto [e, v, t, f, mean1, v1, t1] = state;
        std::array<double, 3> g{};
        const double stopping = firstRates(e, g);
        const double slope = .0014 * e;
        return std::array{
            -stopping, -2. * slope * v + g[0], -3. * slope * t + g[1], -4. * slope * f + g[2],
            -slope * mean1 - .0007 * v,
            -2. * slope * v1 - .0014 * t,
            -3. * slope * t1 + .006 * v - .0021 * (f + 2. * v * v)
        };
    };
    constexpr Cumulants entry{30., .75, .3, .12};
    constexpr double path = 3.2;
    std::array<double, 7> integrated{entry.mean, entry.variance, entry.third, entry.fourth};
    constexpr int steps = 400;
    constexpr double h = path / steps;
    const auto advance = [](auto state, const auto &slope, double step) {
        for (std::size_t i = 0; i < state.size(); ++i)
            state[i] += step * slope[i];
        return state;
    };
    for (int step = 0; step < steps; ++step) {
        const auto k1 = derivative(integrated);
        const auto k2 = derivative(advance(integrated, k1, h / 2.));
        const auto k3 = derivative(advance(integrated, k2, h / 2.));
        const auto k4 = derivative(advance(integrated, k3, h));
        for (std::size_t i = 0; i < integrated.size(); ++i)
            integrated[i] += h / 6. * (k1[i] + 2. * k2[i] + 2. * k3[i] + k4[i]);
    }
    const auto generalResult = generalFirst.propagate(entry, path).value();
    const auto leadingResult = leadingFirst.propagate(entry, path).value();
    const auto firstPrepared = generalFirst.between(generalFirst.prepare(entry), integrated[0]);
    const auto firstBetween = generalFirst.between(entry, integrated[0]);
    check(std::abs(generalResult.mean - integrated[0] - integrated[4]) < 1e-6 &&
          std::abs(generalResult.variance - integrated[1] - integrated[5]) < 1e-6 &&
          std::abs(generalResult.third - integrated[2] - integrated[6]) < 1e-6 &&
          generalResult.fourth == 0. && leadingResult.fourth == 0. &&
          std::abs(leadingResult.third - integrated[2]) < 1e-6 &&
          std::abs(firstPrepared.third - firstBetween.third) < 1e-12,
          "operator expansion reproduces directly integrated cumulants with independent K and N");

    const CumulantPerturbationTable jumps({5., .25, 120}, 0, 8, [](double, std::span<double> rates) {
        double rate = .25;
        for (auto &moment : rates) {
            moment = rate;
            rate *= -.5;
        }
        return 1.;
    });
    const std::array mono{30.};
    check(jumps.propagate(mono, 10., higherMoments), "higher-order jump rates");
    for (unsigned n = 2; n <= higherMoments.size(); ++n)
        check(std::abs(higherMoments[n - 1] - 2.5 * std::pow(-.5, n - 2)) < 1e-10,
              "constant signed jump rates integrate exactly");

    const CollisionKernel constant = [](double energy, std::vector<Collision> &out) {
        out = {{std::min(1., energy), 2., energy <= 1.}};
    };
    const MomentRates rates = [](double) { return Rates{2., {2., -2., 2.}}; };
    const EnergyGrid energy{2., .25, 100};
    const CumulantTable cumulants(energy, rates);
    const auto moments = cumulants.propagate({15., 0., 0., 0.}, 1.);
    check(moments && moments->mean == 13. && moments->variance == 2. &&
          moments->third == -2. && moments->fourth == 2., "constant-rate cumulants");
    check(!cumulants.propagate({15., 0., 0., 0.}, 7.), "cumulative lower boundary");
    const CumulantTable correctedConstant(energy, rates, CumulantModel::weak_noise);
    const auto correctedMoments = correctedConstant.propagate({15., 0., 0., 0.}, 1.);
    check(correctedMoments && correctedMoments->third == moments->third &&
          correctedMoments->mean == moments->mean, "constant-rate correction vanishes");
    const CumulantTable gradient({2., .025, 1000}, [](double e) { return Rates{2., {e, 0., 0.}}; },
                                 CumulantModel::weak_noise);
    const auto gradientMoments = gradient.propagate({15., 4., 0., 0.}, 1.);
    check(gradientMoments && std::abs(gradientMoments->third - 33.5) < .001 &&
          std::abs(gradientMoments->variance - 18.) < 1e-10, "linear variance-rate correction");
    const FullEnergyBins full(.25, 100, constant);
    std::vector<double> initial(101);
    initial[60] = 1.;
    const auto direct = full.propagate(initial, 1.);
    check(std::abs(direct[60] - std::exp(-2.)) < 1e-12 &&
          std::abs(direct[56] - 2. * std::exp(-2.)) < 1e-12, "full compound Poisson mass");
    const auto stopped = full.propagate(initial, 40.);
    check(stopped.back() > .999999 && full.propagate(initial, 0.) == initial,
          "absorption and zero-thickness identity");
    const auto shape = reconstruct(*moments);
    check(shape.matchedHigherOrders && shape.weights[0] > 0. && shape.weights[1] > 0. &&
          shape.sigmas[0] > 0., "positive cumulant reconstruction");
}

void run(bool checksOnly) {
    analytic_checks();
    if (checksOnly)
        return;

    constexpr EnergyGrid energy{8., .25, 480};
    constexpr EnergyGrid fineEnergy{8., .125, 960};
    constexpr double coarseSpacing = .0625;
    constexpr double referenceSpacing = .03125;
    constexpr double fineSpacing = .015625;
    const auto makeReference = [](double spacing) {
        return FullEnergyBins(spacing, static_cast<std::size_t>(energyLimit / spacing), kernel);
    };
    std::vector<Collision> collisions;
    const auto rates = [&](double energyAtNode) {
        kernel(energyAtNode, collisions);
        return collision_rates(collisions);
    };
    const auto coarse = makeReference(coarseSpacing);
    const auto full = build("full", [&] { return makeReference(referenceSpacing); });
    const auto fine = makeReference(fineSpacing);
    const auto cumulant = build("cumulant", [&] { return CumulantTable(energy, rates); });
    const auto corrected = build("weak_noise", [&] { return CumulantTable(energy, rates, CumulantModel::weak_noise); });
    const CumulantTable fineCorrected(fineEnergy, rates, CumulantModel::weak_noise);
    const CumulantTable fineCumulant(fineEnergy, rates);
    const auto coarseInput = reference_input(coarseSpacing);
    const auto fullInput = reference_input(referenceSpacing);
    const auto fineInput = reference_input(fineSpacing);
    double checksum = 0.;
    for (const double thickness : {.2, 72., 100.}) {
        const auto referenceMass = fine.propagate(fineInput, thickness, 1e-14);
        const auto reference = measure_reference(referenceMass, fineSpacing);
        check(std::abs(reference.mass - 1.) < 3e-13, "reference probability conservation");
        const auto mediumMass = full.propagate(fullInput, thickness);
        const auto medium = measure_reference(mediumMass, referenceSpacing);
        const auto coarseResult = measure_reference(coarse.propagate(coarseInput, thickness), coarseSpacing);
        const auto toleranceCheck = measure_reference(full.propagate(fullInput, thickness, 1e-14), referenceSpacing);
        const auto convergence = compare(medium, reference);
        check(convergence.cdf < 3e-5, "reference grid convergence");
        std::cout << "\nthickness=" << thickness << " reference_mean_keV=" << reference.mean
                  << " reference_variance_keV2=" << reference.variance << " reference_stopped=" << reference.stopped
                  << " coarse_cdf_delta=" << compare(coarseResult, medium).cdf
                  << " medium_cdf_delta=" << convergence.cdf
                  << " tolerance_cdf_delta=" << compare(medium, toleranceCheck).cdf << '\n';
        const auto fullTime = time_us(60, [&] { return full.propagate(fullInput, thickness)[1600]; }, checksum);
        const auto fullChannels = time_us(600, [&] { return measure_reference(mediumMass, referenceSpacing).cdf[200]; }, checksum);
        row("full", medium, reference, fullTime, fullChannels);

        const auto moments = cumulant.propagate(inputMoments, thickness).value();
        const auto cumulantTime = time_us(100000, [&] {
            return cumulant.propagate(inputMoments, thickness).value().variance;
        }, checksum);
        const auto cumulantChannels = time_us(1200, [&] { return measure(moments).cdf[200]; }, checksum);
        const auto actual = measure(moments);
        row("cumulant", actual, reference, cumulantTime, cumulantChannels);
        std::cout << "  refined_cdf_error="
                  << compare(measure(fineCumulant.propagate(inputMoments, thickness).value()), reference).cdf
                  << " grid_cdf_delta="
                  << compare(actual, measure(fineCumulant.propagate(inputMoments, thickness).value())).cdf << '\n';
        const auto correctedMoments = corrected.propagate(inputMoments, thickness).value();
        const auto correctedResult = measure(correctedMoments);
        const auto correctedTime = time_us(100000, [&] {
            return corrected.propagate(inputMoments, thickness).value().third;
        }, checksum);
        const auto correctedChannels = time_us(1200, [&] { return measure(correctedMoments).cdf[200]; }, checksum);
        row("weak_noise", correctedResult, reference, correctedTime, correctedChannels);
        std::cout << "  corrected_grid_cdf_delta="
                  << compare(correctedResult, measure(fineCorrected.propagate(inputMoments, thickness).value())).cdf
                  << " mean_correction_keV=" << correctedMoments.mean - moments.mean
                  << " third_correction_keV3=" << correctedMoments.third - moments.third
                  << " matched_higher_orders=" << reconstruct(correctedMoments).matchedHigherOrders << '\n';
    }
    std::cout << "checksum=" << checksum << '\n';
}

} // namespace

int main(int argc, char **argv) {
    try {
        std::cout << std::setprecision(8);
        run(argc > 1 && std::string_view(argv[1]) == "--check");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
