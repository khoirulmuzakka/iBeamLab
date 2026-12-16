#include "spectrum_fixture.h"
#include <ibeamsim/engine.h>
#ifdef IBEAMSIM_TEST_IBEAMLAB
#include <ibeamfit/fit.h>
#endif
#include <ibeamcore/processing/pileup.h>

#include <cmath>
#include <iostream>

namespace sim = ibeamsim;

namespace {
using namespace ibeamsim::test_fixture;
using Simulator = sim::IBeamEngine;

void require(bool condition, const char *description) {
    if (!condition)
        throw std::runtime_error(description);
}

void tests() {
    auto experiment = copper();
    auto &measurement = experiment.setup.measurements[0];
    const auto h = sim::ion("1H"), cu = sim::ion("Cu", 63);
    experiment.sample.layers[0].species[0].isotopes = {{63, 1}};
    measurement.detector.geometry = {};
    sim::CalculationSettings settings;
    settings.channels = 1200;
    settings.useGaussianLookup = false;
    Simulator simulator(settings, 4);
    ibeamcore::simulation::Result r;
    simulator.simulate(experiment, r);
    const auto &counts = r.spectra[0].counts;
    const double ratio = (cu.massU - h.massU) / (cu.massU + h.massU);
    const double k = ratio * ratio;
    require(std::abs(centroid(counts, measurement.detector) - k * measurement.beam.energy) < 1e-8,
            "RBS edge energy");
    const double amplitude = 1439.96455 * cu.atomicNumber / (4 * measurement.beam.energy);
    const double expected = 10 * amplitude * amplitude *
                            std::pow(1 - std::pow(h.massU / cu.massU, 2), 2);
    require(std::abs(total(counts) - expected) < expected * 1e-10, "RBS absolute yield");

    auto lookupSettings = settings;
    lookupSettings.useGaussianLookup = true;
    Simulator lookup(lookupSettings);
    auto broadened = experiment;
    broadened.setup.measurements[0].beam.spread = 5;
    broadened.setup.measurements[0].detector.calibrationQuadratic = 0.0002;
    ibeamcore::simulation::Result lookupResult, exactResult;
    lookup.simulate(broadened, lookupResult);
    simulator.simulate(broadened, exactResult);
    auto automatic = settings;
    automatic.channels = 0;
    automatic.batchKernel = sim::BatchKernel::packed;
    Simulator automaticSimulator(automatic);
    auto lowerEnergy = broadened;
    lowerEnergy.setup.measurements[0].beam.energy -= 400;
    const std::array candidates{broadened, lowerEnergy};
    const auto sized = automaticSimulator.simulate_batch(candidates);
    require(!sized[0].failure && !sized[1].failure, "automatic channel sizing succeeds");
    const auto &automaticCounts = sized[0].spectra[0].counts;
    require(automaticCounts.size() < exactResult.spectra[0].counts.size() &&
            sized[1].spectra[0].counts.size() < automaticCounts.size(),
            "automatic channel count follows the detected energy");
    require(std::equal(automaticCounts.begin(), automaticCounts.end(), exactResult.spectra[0].counts.begin()) &&
            total(automaticCounts) == total(exactResult.spectra[0].counts),
            "automatic sizing preserves the channels and yield of a fixed spectrum");
    double detectorDifference = 0;
    for (std::size_t i = 0; i < exactResult.spectra[0].counts.size(); ++i)
        detectorDifference += std::abs(lookupResult.spectra[0].counts[i] -
                                       exactResult.spectra[0].counts[i]);
    require(detectorDifference < total(exactResult.spectra[0].counts) * 1e-6,
            "Gaussian lookup agrees with analytic detector response");

    sim::CalculationSettings pileup = settings;
    pileup.measurements = {{"RBS", sim::DetectedProduct::first, {}, 1e-6}};
    measurement.acquisition.realTime = 100;
    measurement.acquisition.liveTime = 90;
    Simulator pileupSimulator(pileup);
    ibeamcore::simulation::Result piled;
    pileupSimulator.simulate(experiment, piled);
    ibeamcore::Counts expectedPileup(2 * counts.size() - 1);
    ibeamcore::processing::PileupWorkspace pileupWork;
    ibeamcore::processing::apply_pileup(counts, expectedPileup, 100, 90, 1e-6, pileupWork);
    require(piled.spectra[0].counts == expectedPileup, "inference pileup parity");

    sim::CalculationSettings tabulated = settings;
    tabulated.measurements = {{"RBS", sim::DetectedProduct::first,
        std::make_shared<sim::LabCrossSectionTable>(
            sim::ReactionChannel{h, cu, h, cu}, sim::DetectedProduct::first, 180,
            std::vector<sim::CrossSectionPoint>{{2000, 10}, {4000, 30}}, "fixture")}};
    Simulator tableSimulator(tabulated);
    ibeamcore::simulation::Result table;
    tableSimulator.simulate(experiment, table);
    require(std::abs(total(table.spectra[0].counts) - 19.74) < 1e-9, "tabulated absolute yield");
    require(std::abs(centroid(table.spectra[0].counts, measurement.detector) -
                     centroid(counts, measurement.detector)) < 1e-9, "tabulated kinematics");

    std::vector<ibeamcore::Experiment> inputs(32, experiment);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        inputs[i].sample.layers.front().thickness += static_cast<double>(i);
        inputs[i].setup.measurements.front().beam.energy += static_cast<double>(i);
    }
    inputs[3].setup.measurements.clear();
    auto outputs = simulator.simulate_batch(inputs);
    require(outputs[3].failure.has_value(), "batch candidate failure");
    const auto *storage = outputs[0].spectra[0].counts.data();
    simulator.simulate_batch(inputs, outputs);
    require(storage == outputs[0].spectra[0].counts.data(), "batch output capacity reuse");
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (i == 3)
            continue;
        simulator.simulate(inputs[i], r);
        require(outputs[i].spectra[0].counts == r.spectra[0].counts, "ordered batch spectrum");
    }
    simulator.request_stop();
    simulator.simulate_batch(inputs, outputs);
    require(outputs[0].failure.has_value() && total(outputs[0].spectra[0].counts) == 0,
            "cancelled batch clears previously computed data");

#ifdef IBEAMSIM_TEST_IBEAMLAB
    if (ibeamfit::arrde_available()) {
        namespace fit = ibeamfit;
        auto backend = std::make_shared<Simulator>(settings, 4);
        ibeamcore::simulation::Result expectedSpectrum;
        backend->simulate(experiment, expectedSpectrum);
        fit::Problem problem;
        problem.initial_sample = experiment.sample;
        problem.initial_sample.layers[0].thickness = 1.1;
        problem.data.setup = experiment.setup;
        problem.data.setup.measurements[0].detector.calibrationOffset += 1;
        problem.data.spectra = {{"RBS", expectedSpectrum.spectra[0].counts, {}, {}, {}}};
        problem.parameters = {
            {"thickness", ibeamcore::LayerThickness{0}, {0.5, 1.5}, {}},
            {"offset", ibeamcore::CalibrationOffset{"RBS"}, {-18, -10}, {}},
        };
        auto predictor = std::make_shared<fit::SimulatorPredictor>(*backend);
        fit::Objective objective(std::move(problem), predictor);
        fit::Options options{1000, 20, 42, false};
        options.algorithm = "DE";
        const auto best = fit::fit(objective, options);
        require(std::abs(best.experiment.sample.layers[0].thickness - 1) < 0.005 &&
                std::abs(best.experiment.setup.measurements[0].detector.calibrationOffset + 14.18)
                    < 0.05, "native DE recovers thickness and calibration");
    }

#endif
    measurement.detector.geometry = {0, 150, 30};
    const auto recoil = sim::two_body({h, cu, h, cu}, sim::DetectedProduct::second,
                                     measurement.beam.energy, std::sqrt(3.) / 2);
    const double recoilK = 3 * h.massU * cu.massU / std::pow(h.massU + cu.massU, 2);
    require(recoil.size == 1 &&
            std::abs(recoil.values[0].energyKeV - measurement.beam.energy * recoilK) < 1e-9,
            "ERDA recoil energy");

    settings.measurements = {{"RBS", sim::DetectedProduct::second}};
    settings.stopping = std::make_shared<sim::ElementalStoppingPower>(
        std::vector<sim::ElementStoppingTable>{{h, "Cu", {{0, {0, 0}}, {4000, {0, 0}}}},
            {cu, "Cu", {{0, {1, 0}}, {4000, {1, 0}}}}}, "constant fixture");
    const sim::CompoundStoppingPower compound(
        {{cu, {{"Cu", 1, {{63, 1}}}}, {{100, {2, 1}}, {200, {4, 3}}}}},
        "compound fixture", settings.stopping);
    const auto atMidpoint = compound.evaluate(cu, experiment.sample.layers[0], 150);
    require(atMidpoint.electronic == 3 && atMidpoint.nuclear == 2, "compound stopping interpolation");
    require(compound.evaluate(h, experiment.sample.layers[0], 150).electronic == 0,
            "explicit compound fallback");
    Simulator erda(settings);
    erda.simulate(experiment, r);
    const auto reference = centroid(r.spectra[0].counts, measurement.detector);
    const auto yield = total(r.spectra[0].counts);
    const double recoilAngleCosine = std::sqrt(3.) / 2;
    const double cmEnergy = measurement.beam.energy * cu.massU / (h.massU + cu.massU);
    const double recoilAmplitude = 1439.96455 * cu.atomicNumber / (4 * cmEnergy);
    const double expectedRecoilYield = 40 * recoilAmplitude * recoilAmplitude /
                                       std::pow(recoilAngleCosine, 3);
    require(std::abs(yield - expectedRecoilYield) < expectedRecoilYield * 1e-10,
            "ERDA absolute yield");
    experiment.sample.foils = {{"RBS", {{20, 0, 0, 0, {{"Cu", 1, {}}}}}, 0}};
    erda.simulate(experiment, r);
    require(std::abs(centroid(r.spectra[0].counts, measurement.detector) - reference + 20) < 1e-8,
            "ERDA foil loss");
    require(std::abs(total(r.spectra[0].counts) - yield) < 1e-8, "foil preserves transmitted yield");
    experiment.sample.foils[0].layers[0].thickness = 200;
    erda.simulate(experiment, r);
    require(total(r.spectra[0].counts) == 0, "foil stops recoils");

    experiment = copper(400);
    settings.measurements.clear();
    settings.stopping = std::make_shared<sim::ElementalStoppingPower>(
        std::vector<sim::ElementStoppingTable>{
            {h, "Cu", {{0, {0.5, 0}}, {4000, {0.5, 0}}}},
            {h, "Ni", {{0, {0.8, 0}}, {4000, {0.8, 0}}}},
        },
        "constant stopping fixture");
    auto stepwiseSettings = settings;
    stepwiseSettings.useRangeTransport = false;
    stepwiseSettings.batchKernel = sim::BatchKernel::packed;
    std::vector<ibeamcore::Experiment> rangeCandidates(12, experiment);
    for (std::size_t i = 0; i < rangeCandidates.size(); ++i) {
        rangeCandidates[i].setup.measurements[0].beam.energy += static_cast<double>(i);
        if (i % 3 == 2)
            rangeCandidates[i].sample.layers[0].species = {{"Cu", 0.8, {}}, {"Ni", 0.2, {}}};
    }
    Simulator parallel(stepwiseSettings, 4);
    auto rangeSettings = stepwiseSettings;
    rangeSettings.useRangeTransport = true;
    Simulator reusable(rangeSettings, 4);
    Simulator serialRanges(rangeSettings);
    const auto ranged = reusable.simulate_batch(rangeCandidates);
    const auto stepped = parallel.simulate_batch(rangeCandidates);
    for (std::size_t i = 0; i < rangeCandidates.size(); ++i) {
        serialRanges.simulate(rangeCandidates[i], r);
        require(!ranged[i].failure && !stepped[i].failure &&
                r.spectra[0].counts == ranged[i].spectra[0].counts,
                "range caching preserves parallel results as compositions and energies vary");
        const auto &expectedCounts = stepped[i].spectra[0].counts;
        double error = 0;
        for (std::size_t j = 0; j < expectedCounts.size(); ++j)
            error += std::abs(r.spectra[0].counts[j] - expectedCounts[j]);
        require(error < total(expectedCounts) * 1e-10,
                "range cache invalidates when mixture composition changes");
    }

    auto stragglingSettings = rangeSettings;
    stragglingSettings.straggling = sim::StragglingModel::bohr;
    auto directStragglingSettings = stragglingSettings;
    directStragglingSettings.useRangeTransport = false;
    auto scalarStragglingSettings = directStragglingSettings;
    scalarStragglingSettings.batchKernel = sim::BatchKernel::candidate;
    Simulator scalarStraggling(scalarStragglingSettings, 4);
    Simulator directStraggling(directStragglingSettings, 4);
    Simulator packedStraggling(stragglingSettings, 4);
    const auto scalar = scalarStraggling.simulate_batch(rangeCandidates);
    const auto direct = directStraggling.simulate_batch(rangeCandidates);
    const auto packed = packedStraggling.simulate_batch(rangeCandidates);
    for (std::size_t i = 0; i < scalar.size(); ++i) {
        require(!scalar[i].failure && !direct[i].failure && !packed[i].failure,
                "all straggling batch kernels complete");
        const auto &reference = scalar[i].spectra[0].counts;
        require(direct[i].spectra[0].counts == reference, "packed direct transport preserves scalar bins");
        double error = 0;
        for (std::size_t j = 0; j < reference.size(); ++j)
            error += std::abs(packed[i].spectra[0].counts[j] - reference[j]);
        require(error < total(reference) * 1e-8, "range variance preserves constant stopping spectra");
    }
}
} // namespace

int main() {
    try {
        tests();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
