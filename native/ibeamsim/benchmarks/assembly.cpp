#include "spectrum_fixture.h"
#include "../src/cumulant_reaction.h"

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

Run run(const Workload &work, SpectrumAssembly assembly, double groupWidth, bool elemental, unsigned repeats,
        unsigned cumulantOrder = 0, SpectrumReconstruction reconstruction = SpectrumReconstruction::gaussian,
        double reactionSamplingTolerance = 0.) {
    auto settings = work.settings;
    settings.detectorResponse.assembly = assembly;
    settings.detectorResponse.groupWidthKeV = groupWidth;
    if (cumulantOrder)
        settings.transport.retainedCumulants = cumulantOrder;
    settings.detectorResponse.reconstruction = reconstruction;
    settings.crossSection.reactionSamplingTolerance = reactionSamplingTolerance;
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

void check_elemental_capture() {
    auto work = workload(false);
    auto &acquisition = work.experiment.setup.measurements.front().acquisition;
    acquisition.realTime = 100.;
    acquisition.liveTime = 90.;
    for (bool pileup : {false, true}) {
        if (pileup)
            work.settings.pileup.resolvingTimeS = 450e-9;
        else
            work.settings.pileup.resolvingTimeS.reset();
        for (auto assembly : {SpectrumAssembly::batched, SpectrumAssembly::grouped}) {
            const auto plain = run(work, assembly, 8., false, 1, 4, SpectrumReconstruction::gaussian_mixture);
            const auto capture = run(work, assembly, 8., true, 1, 4, SpectrumReconstruction::gaussian_mixture);
            const auto &totalCounts = plain.result.spectra.front().counts;
            if (totalCounts != capture.result.spectra.front().counts || capture.result.elemental_spectra.size() != 2)
                throw std::runtime_error("elemental capture changed the total detector spectrum");
            if (!pileup) {
                ibeamcore::Counts sum(totalCounts.size());
                for (const auto &element : capture.result.elemental_spectra) {
                    if (element.counts.size() != sum.size())
                        throw std::runtime_error("elemental spectrum did not share the total detector grid");
                    for (std::size_t channel = 0; channel < sum.size(); ++channel)
                        sum[channel] += element.counts[channel];
                }
                if (relative_l1(sum, totalCounts) > 1e-12)
                    throw std::runtime_error("elemental spectra did not sum to the pre-pileup total");
            }
        }
    }
}

void compare(const Workload &work, bool checkOnly, bool elemental) {
    const unsigned repeats = checkOnly ? 1 : 15;
    const auto batched = run(work, SpectrumAssembly::batched, 2., elemental, repeats);
    const auto &reference = batched.result.spectra.front().counts;
    std::cout << work.name << " elemental=" << elemental << "\n  batched " << batched.milliseconds << " ms\n";
    for (double width : {2., 8., 16.}) {
        const auto grouped = run(work, SpectrumAssembly::grouped, width, elemental, repeats);
        const auto &counts = grouped.result.spectra.front().counts;
        double worstElement = 0.;
        for (std::size_t i = 0; i < grouped.result.elemental_spectra.size(); ++i)
            worstElement = std::max(worstElement, relative_l1(grouped.result.elemental_spectra[i].counts,
                batched.result.elemental_spectra[i].counts));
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

void check_adaptive_sampling() {
    for (bool resonance : {false, true}) {
        auto work = workload(resonance);
        work.settings.crossSection.weighting = CrossSectionWeighting::gaussian_lookup;
        const auto reference = run(work, SpectrumAssembly::grouped, 0., false, 1, 3,
                                   SpectrumReconstruction::two_piece_normal);
        const auto adaptive = run(work, SpectrumAssembly::grouped, 0., false, 1, 3,
                                  SpectrumReconstruction::two_piece_normal, .005);
        const auto &expected = reference.result.spectra.front().counts;
        const auto &actual = adaptive.result.spectra.front().counts;
        const double error = relative_l1(actual, expected);
        if (resonance ? actual != expected : !(error > 0. && error < .01))
            throw std::runtime_error("adaptive depth sampling changed the spectrum outside its fixture budget");
    }
}

void check_fwhm_scaling() {
    auto work = workload(false);
    for (double resolution : {0., 10., 20., 30.}) {
        work.experiment.setup.measurements.front().detector.resolution = resolution;
        const auto automatic = run(work, SpectrumAssembly::grouped, 0., false, 1);
        const auto explicitWidth = run(work, resolution > 0. ? SpectrumAssembly::grouped : SpectrumAssembly::batched,
                                       .4 * resolution, false, 1);
        if (automatic.result.spectra.front().counts != explicitWidth.result.spectra.front().counts)
            throw std::runtime_error("automatic group width did not match detector FWHM scaling");
    }
}

void check_rutherford_quadratic_reuse() {
    auto work = workload(false);
    work.settings.crossSection.weighting = CrossSectionWeighting::gaussian_analytic;
    for (const auto screening : {RutherfordScreening::andersen, RutherfordScreening::lecuyer}) {
        work.settings.crossSection.rutherfordScreening = screening;
        work.settings.crossSection.reuseRutherfordQuadratics = false;
        const auto reference = run(work, SpectrumAssembly::grouped, 0., false, 1, 2);
        work.settings.crossSection.reuseRutherfordQuadratics = true;
        const auto reused = run(work, SpectrumAssembly::grouped, 0., false, 1, 2);
        const double error = relative_l1(reused.result.spectra.front().counts,
                                         reference.result.spectra.front().counts);
        if (!(error > 0. && error < .001))
            throw std::runtime_error("screened Rutherford interval reuse exceeded the fixture error budget");
    }
}

void compare_width_classes(const Workload &work, bool checkOnly) {
    const unsigned repeats = checkOnly ? 1 : 7;
    const auto reference = run(work, SpectrumAssembly::batched, 0., false, repeats);
    auto configured = work;
    for (unsigned classes : {1u, 2u, 3u}) {
        configured.settings.detectorResponse.groupWidthClassesPerOctave = classes;
        const auto grouped = run(configured, SpectrumAssembly::grouped, 0., false, repeats);
        const double error = relative_l1(grouped.result.spectra.front().counts,
                                         reference.result.spectra.front().counts);
        if (!(error >= 0. && error < .01))
            throw std::runtime_error("width classes exceeded the grouped assembly error budget");
        std::cout << work.name << " classes/octave=" << classes << ' ' << grouped.milliseconds
                  << " ms, batched L1=" << 100. * error << "%\n";
    }
}

void compare_cumulant_pipeline(const Workload &work, bool checkOnly) {
    const unsigned repeats = checkOnly ? 1 : 7;
    const auto reference = run(work, SpectrumAssembly::batched, 0., false, repeats, 4);
    for (unsigned order : {2u, 3u, 4u}) {
        const auto shape = order == 4 ? SpectrumReconstruction::gaussian_mixture : SpectrumReconstruction::gaussian;
        const auto result = run(work, SpectrumAssembly::grouped, 0., false, repeats, order, shape);
        const auto &counts = result.result.spectra.front().counts;
        const double difference = relative_l1(counts, reference.result.spectra.front().counts);
        if (!(total(counts) > 0.) || !std::isfinite(difference) || difference > .01)
            throw std::runtime_error("cumulant-first pipeline produced an invalid spectrum");
        std::cout << "  cumulant order " << order << ' ' << result.milliseconds << " ms, order-4 batched L1="
                  << 100. * difference << "%\n";
    }
}

void check_cumulant_algebra() {
    // For z ~ N(0,1) and sigma(z) = 1 + z + z^2, the weighted
    // standardized raw moments are (1, 1/2, 2, 3/2, 9).
    const auto weighted = cumulant_reaction::quadratic({100., 1., 0., 0.}, 4, 1., 1., 1., 3.);
    if (!weighted || weighted->crossSection != 2. || weighted->energy != 100.5 ||
        weighted->variance != 1.75 || weighted->third != -1.25 || weighted->fourth != -.375)
        throw std::runtime_error("quadratic weighting did not preserve the analytic cumulants");
    const cumulant_state::Cumulants incident{100., 1., 0., 0.};
    const reaction_moments::WeightedReaction slightlyWeighted{1.001, 100.001, 1.001, .001, .001};
    if (!cumulant_reaction::within_nominal_tolerance(incident, slightlyWeighted, 1., 4, .002) ||
        cumulant_reaction::within_nominal_tolerance(incident, slightlyWeighted, 1., 4, .0005))
        throw std::runtime_error("nominal weighting tolerance did not check changes to the reaction cumulants");

    cumulant_state::MixtureMoments moments;
    moments.add(.75, -1., 2., 0., 0.);
    moments.add(.25, 3., 2., 0., 0.);
    const auto combined = moments.cumulants(100.);
    const auto shape = ibeamtransport::reconstruct(combined);
    if (combined.mean != 100. || combined.variance != 5. || combined.third != 6. ||
        combined.fourth != -6. || !shape.matchedHigherOrders ||
        !(shape.weights[0] > 0. && shape.weights[1] > 0.))
        throw std::runtime_error("cumulant pooling and Gaussian-mixture reconstruction failed");

    for (double fourth : {.25, 4., 30.}) {
        const auto mixture = ibeamtransport::reconstruct({100., 2., 0., fourth});
        cumulant_state::MixtureMoments<4> recovered;
        for (std::size_t i = 0; i < mixture.weights.size(); ++i)
            recovered.add(mixture.weights[i], mixture.centers[i] - 100.,
                          mixture.sigmas[i] * mixture.sigmas[i], 0., 0.);
        const auto result = recovered.cumulants(100.);
        if (!mixture.matchedHigherOrders || mixture.sigmas[0] >= mixture.sigmas[1] ||
            result.mean != 100. || result.third != 0. || std::abs(result.variance - 2.) > 1e-12 ||
            std::abs(result.fourth - fourth) > 1e-12)
            throw std::runtime_error("centered Gaussian mixture did not match positive fourth cumulant");
    }

    for (double skew : {-3., -.2, 0., .2, 3.}) {
        const auto mixture = ibeamtransport::reconstruct_third_order(100., 1., skew);
        cumulant_state::MixtureMoments check;
        for (std::size_t i = 0; i < mixture.weights.size(); ++i)
            check.add(mixture.weights[i], mixture.centers[i] - 100., mixture.sigmas[i] * mixture.sigmas[i], 0., 0.);
        const auto recovered = check.cumulants(100.);
        if (!mixture.matchedHigherOrders || std::abs(recovered.mean - 100.) > 1e-12 ||
            std::abs(recovered.variance - 1.) > 1e-12 || std::abs(recovered.third - skew) > 1e-12)
            throw std::runtime_error("three-moment Gaussian mixture did not recover its input");
    }
}

void check_reaction_kernels() {
    const auto proton = ion("1H"), copper63 = ion("Cu", 63);
    const ReactionChannel reaction{proton, copper63, proton, copper63};
    constexpr double labCosine = -.8660254037844386;
    for (const auto detected : {DetectedProduct::first, DetectedProduct::second}) {
        const double cosine = detected == DetectedProduct::first ? labCosine : -labCosine;
        const auto unit = two_body(reaction, detected, 1., cosine);
        if (unit.size == 0)
            throw std::runtime_error("screened Rutherford fixture has no elastic branch");
        for (const auto screening : {RutherfordScreening::none, RutherfordScreening::lecuyer,
                                     RutherfordScreening::andersen}) {
            const CrossSectionQuery query{reaction, detected, 1., cosine, unit.values[0], unit.size, screening};
            const auto law = rutherford_screening::compile(query);
            for (double energy : {10., 50., 500., 2000.}) {
                auto at = query;
                at.energyKeV = energy;
                at.solution.energyKeV *= energy;
                const double reference = RutherfordCrossSection{}.mb_per_sr(at);
                if (!law || std::abs(law(energy) - reference) > 1e-12 * std::max(1., reference))
                    throw std::runtime_error("compiled screened Rutherford cross section disagrees with direct evaluation");
                constexpr double h = .0005;
                const double left = law(energy * (1. - h)), right = law(energy * (1. + h));
                if (left > 0. && right > 0. && reference > 0.) {
                    const auto [slope, curvature] = law.log_derivatives(energy);
                    const double a = std::log(left / reference), b = std::log(right / reference);
                    if (std::abs(slope - (b - a) / (2. * h)) > 1e-5 ||
                        std::abs(curvature - (a + b) / (h * h)) > 2e-5)
                        throw std::runtime_error("screened Rutherford derivatives disagreed with finite differences");
                }
            }
        }
    }

    const LabCrossSectionTable table(reaction, DetectedProduct::first, 150.,
        {{920., 2.}, {985., 3.}, {1005., 8.}, {1080., 4.}}, "affine reaction test");
    const CrossSectionQuery query{reaction, DetectedProduct::first, 1000., labCosine, {}};
    const std::array knots{920., 985., 1005., 1080.};
    const auto schedule = reaction_moments::compile_schedule(table, query, 0, knots);
    const cumulant_state::Cumulants initial{1000., 100., 0., 0.};
    const auto incident = cumulant_reaction::reconstruct_incident(initial, 4);
    const auto weighted = cumulant_reaction::integrate(table, query, 0, initial, 4, 950., 1040.,
                                                       knots, schedule, {}, false, incident).incident;
    const auto quadrature = cumulant_reaction::integrate(table, query, 0, initial, 4, 950., 1040.,
                                                         knots, {}, {}, false, incident).incident;
    if (std::abs(weighted.crossSection - quadrature.crossSection) > 1e-8 ||
        std::abs(weighted.energy - quadrature.energy) > 1e-8 ||
        std::abs(weighted.variance - quadrature.variance) > 1e-6 ||
        std::abs(weighted.third - quadrature.third) > 1e-5 ||
        std::abs(weighted.fourth - quadrature.fourth) > 1e-4)
        throw std::runtime_error("analytic affine normal moments disagree with quadrature");

    const RutherfordCrossSection rutherford;
    for (const auto screening : {RutherfordScreening::none, RutherfordScreening::lecuyer,
                                 RutherfordScreening::andersen}) {
        const auto elastic = two_body(reaction, DetectedProduct::first, 1., labCosine);
        const CrossSectionQuery screenedQuery{reaction, DetectedProduct::first, 1., labCosine,
                                              elastic.values[0], elastic.size, screening};
        const auto law = rutherford_screening::compile(screenedQuery);
        const std::array breakpoint{law.potential};
        for (const auto [input, low, high] : {
                 std::tuple{cumulant_state::Cumulants{1200., 120., -100., 50.}, 1192., 1204.},
                 std::tuple{cumulant_state::Cumulants{1200., 120., -100., 50.}, 1000., 1400.},
                 std::tuple{cumulant_state::Cumulants{30., 20., -8., 2.}, 10., 32.},
                 std::tuple{cumulant_state::Cumulants{8., 4., 0., 0.}, 2., 10.}}) {
            const auto beam = cumulant_reaction::reconstruct_incident(input, 4);
            std::array<cumulant_reaction::ClippedRule, 2> rules;
            const auto a = cumulant_reaction::integrate(rutherford, screenedQuery, 0, input, 4, low, high,
                                                         breakpoint, {}, law, true, beam, &rules).incident;
            const auto b = cumulant_reaction::integrate(rutherford, screenedQuery, 0, input, 4, low, high,
                                                         breakpoint, {}, {}, false, beam).incident;
            const double sigma = std::sqrt(input.variance);
            if (!(b.crossSection > 0.) || std::abs(a.crossSection / b.crossSection - 1.) > 2e-6 ||
                std::abs(a.energy - b.energy) > 2e-6 * sigma ||
                std::abs(a.variance - b.variance) > 2e-6 * input.variance ||
                std::abs(a.third - b.third) > 5e-6 * input.variance * sigma ||
                std::abs(a.fourth - b.fourth) > 1e-5 * input.variance * input.variance)
                throw std::runtime_error("screened Coulomb moment integration disagrees with direct quadrature");
            const auto reused = cumulant_reaction::integrate(rutherford, screenedQuery, 0, input, 4, low, high,
                                                              breakpoint, {}, law, true, beam, &rules).incident;
            if (reused.crossSection != a.crossSection || reused.energy != a.energy || reused.fourth != a.fourth)
                throw std::runtime_error("reusing screened quadrature changed reaction moments");
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        const bool checkOnly = argc > 1 && std::string_view(argv[1]) == "--check";
        for (bool resonance : {false, true}) {
            auto work = workload(resonance);
            compare_cumulant_pipeline(work, checkOnly);
            compare_width_classes(work, checkOnly);
            compare(work, checkOnly, true);
            if (!checkOnly) {
                compare(work, false, false);
            }
        }
        if (checkOnly) {
            check_elemental_capture();
            check_cumulant_algebra();
            check_reaction_kernels();
            check_adaptive_sampling();
            check_rutherford_quadratic_reuse();
            check_fwhm_scaling();
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
