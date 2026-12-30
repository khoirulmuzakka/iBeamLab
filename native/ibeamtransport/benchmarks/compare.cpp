#include <ibeamtransport/transport.h>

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
