#include "spectrum_fixture.h"

#include <ibeamsim/engine.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace ibeamsim;
using namespace ibeamsim::test_fixture;
using Clock = std::chrono::steady_clock;

struct Workload {
    std::string_view name;
    ibeamcore::Experiment experiment;
    CalculationSettings settings;
};

Workload workload(bool resonance) {
    auto experiment = copper(2200.);
    experiment.setup.measurements.front().detector.calibrationLinear = 1.;
    auto &layer = experiment.sample.layers.front();
    auto settings = CalculationSettings{};
    const auto proton = ion("1H");
    settings.stopping.electronic = std::make_shared<ElementalStoppingPower>(
        std::vector<ElementStoppingTable>{{proton, "Cu", {{0., {.70, 0.}}, {4000., {.70, 0.}}}},
                                         {proton, "Ni", {{0., {.53, 0.}}, {4000., {.53, 0.}}}}},
        "assembly benchmark stopping");
    settings.transport.incident.mode = StepMode::fixed;
    settings.transport.incident.fixedEnergyLossKeV = .25;
    settings.straggling.model = StragglingModel::bohr;
    if (resonance) {
        layer.species = {{"Cu", 1., {{63, 1.}}}};
        const auto copper63 = ion("Cu", 63);
        settings.crossSection.provider = std::make_shared<LabCrossSectionTable>(
            ReactionChannel{proton, copper63, proton, copper63}, DetectedProduct::first, 150.,
            std::vector<CrossSectionPoint>{{10., 4.}, {2196., 4.}, {2200., 2000.}, {2204., 4.}, {4000., 4.}},
            "sharp resonance");
        settings.crossSection.weighting = CrossSectionWeighting::gaussian_lookup;
    } else {
        layer.species = {{"Cu", .7, {}}, {"Ni", .3, {}}};
    }
    return {resonance ? "sharp resonance" : "thick smooth", std::move(experiment), std::move(settings)};
}

struct Run {
    ibeamcore::simulation::Result result;
    double milliseconds;
};

Run run(const Workload &work, SpectrumAssembly assembly, double groupWidth, bool elemental, unsigned repeats) {
    auto settings = work.settings;
    settings.detectorResponse.assembly = assembly;
    settings.detectorResponse.groupWidthKeV = groupWidth;
    IBeamEngine engine(settings, 1);
    const auto evaluate = [&] {
        auto result = engine.simulate_batch(std::span(&work.experiment, 1), elemental);
        if (result.front().failure)
            throw std::runtime_error(result.front().failure->message);
        return std::move(result.front());
    };
    auto result = evaluate();
    std::vector<double> times;
    for (unsigned i = 0; i < repeats; ++i) {
        const auto start = Clock::now();
        result = evaluate();
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }
    std::sort(times.begin(), times.end());
    return {std::move(result), times[times.size() / 2]};
}

double relative_l1(const ibeamcore::Counts &result, const ibeamcore::Counts &reference) {
    double difference = 0.;
    const auto count = std::max(result.size(), reference.size());
    for (std::size_t channel = 0; channel < count; ++channel) {
        const double a = channel < result.size() ? result[channel] : 0.;
        const double b = channel < reference.size() ? reference[channel] : 0.;
        difference += std::abs(a - b);
    }
    return difference / total(reference);
}

void compare(const Workload &work, bool checkOnly, bool elemental) {
    const unsigned repeats = checkOnly ? 1 : 15;
    const auto individual = run(work, SpectrumAssembly::individual, 2., elemental, repeats);
    const auto batched = run(work, SpectrumAssembly::batched, 2., elemental, repeats);
    const auto &reference = individual.result.spectra.front().counts;
    if (reference != batched.result.spectra.front().counts ||
        individual.result.elemental_spectra.size() != batched.result.elemental_spectra.size())
        throw std::runtime_error("batched assembly changed individual results");
    for (std::size_t i = 0; i < individual.result.elemental_spectra.size(); ++i)
        if (individual.result.elemental_spectra[i].counts != batched.result.elemental_spectra[i].counts)
            throw std::runtime_error("batched assembly changed elemental results");
    std::cout << work.name << " elemental=" << elemental << "\n  individual " << individual.milliseconds
              << " ms\n  batched " << batched.milliseconds << " ms, exact equality\n";
    for (double width : {2., 8., 16.}) {
        const auto grouped = run(work, SpectrumAssembly::grouped, width, elemental, repeats);
        const auto &counts = grouped.result.spectra.front().counts;
        double worstElement = 0.;
        for (std::size_t i = 0; i < grouped.result.elemental_spectra.size(); ++i)
            worstElement = std::max(worstElement, relative_l1(grouped.result.elemental_spectra[i].counts,
                individual.result.elemental_spectra[i].counts));
        const double error = relative_l1(counts, reference);
        const double areaError = (total(counts) - total(reference)) / total(reference);
        if (!std::isfinite(error) || !std::isfinite(worstElement) ||
            (width == 2. && (error >= .01 || worstElement >= .01 || std::abs(areaError) >= .001)))
            throw std::runtime_error("grouped spectrum exceeded the benchmark error budget");
        std::cout << "  grouped " << width << " keV " << grouped.milliseconds
                  << " ms, L1=" << 100. * error << "%, area=" << 100. * areaError
                  << "%, worst elemental L1=" << 100. * worstElement << "%\n";
    }
}

void check_fwhm_scaling() {
    auto work = workload(false);
    for (double resolution : {0., 10., 20., 30.}) {
        work.experiment.setup.measurements.front().detector.resolution = resolution;
        const auto automatic = run(work, SpectrumAssembly::grouped, 0., false, 1);
        const auto explicitWidth = run(work, resolution > 0. ? SpectrumAssembly::grouped : SpectrumAssembly::individual,
                                       .4 * resolution, false, 1);
        if (automatic.result.spectra.front().counts != explicitWidth.result.spectra.front().counts)
            throw std::runtime_error("automatic group width did not match detector FWHM scaling");
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        const bool checkOnly = argc > 1 && std::string_view(argv[1]) == "--check";
        for (bool resonance : {false, true}) {
            auto work = workload(resonance);
            compare(work, checkOnly, true);
            if (checkOnly && resonance) {
                work.settings.straggling.distribution = StragglingDistribution::asymmetric_gaussian;
                compare(work, true, true);
            } else if (!checkOnly) {
                compare(work, false, false);
            }
        }
        if (checkOnly)
            check_fwhm_scaling();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
