#include <ibeamsim/engine.h>
#include <simnra/simulator.h>
#include "spectrum_fixture.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace sim = ibeamsim;

namespace {
using namespace ibeamsim::test_fixture;
using Simulator = sim::IBeamEngine;

ibeamcore::Experiment nmc() {
    auto experiment = copper();
    experiment.sample.layers.clear();
    const std::array ratios{
        std::array{1. / 3, 1. / 3, 1. / 3},
        std::array{0.4, 0.3, 0.3},
        std::array{0.5, 0.3, 0.2},
        std::array{0.6, 0.2, 0.2},
        std::array{0.8, 0.1, 0.1},
    };
    for (const auto &[ni, mn, co] : ratios)
        experiment.sample.layers.push_back({20000, 0, 0, 0,
            {{"Li", 0.25, {}}, {"O", 0.5, {}}, {"Ni", 0.25 * ni, {}},
             {"Mn", 0.25 * mn, {}}, {"Co", 0.25 * co, {}}}});
    return experiment;
}

void benchmark(const std::filesystem::path &reference, const std::filesystem::path &stopping,
               bool layered, bool varyComposition) {
    using Clock = std::chrono::steady_clock;
    if (layered && stopping.empty())
        throw std::invalid_argument("the NMC benchmark requires stopping tables");
    const auto x = layered ? nmc() : copper(stopping.empty() ? 1 : 5000);
    std::vector<ibeamcore::Experiment> population(120, x);
    for (std::size_t i = 0; i < population.size(); ++i) {
        if (!layered)
            population[i].sample.layers[0].thickness += static_cast<double>(i) / 120;
        if (varyComposition) {
            const double shift = static_cast<double>(i) / 12000;
            for (auto &layer : population[i].sample.layers) {
                layer.species[2].concentration += shift; // Ni
                layer.species[4].concentration -= shift; // Co
            }
        }
        population[i].setup.measurements[0].beam.energy += static_cast<double>(i) / 12;
    }
    simnra::Config config;
    config.methods = {{"RBS", reference, "1H"}};
    simnra::Simulator simnra(config);
    const auto baseline = simnra.simulate_batch(std::span(population).first(1));
    if (baseline.empty() || baseline[0].failure)
        throw std::runtime_error(baseline.empty() ? "SIMNRA cancelled" : baseline[0].failure->message);
    const auto &referenceCounts = baseline[0].spectra[0].counts;
    sim::CalculationSettings settings;
    settings.channels = referenceCounts.size();
    if (!stopping.empty()) {
        std::ifstream file(stopping);
        std::map<std::string, std::vector<sim::StoppingPoint>> points;
        std::string element;
        double energy, electronic;
        while (file >> element >> energy >> electronic)
            points[element].push_back({energy, {electronic, 0}});
        if (!file.eof() || points.empty())
            throw std::runtime_error("invalid stopping table");
        std::vector<sim::ElementStoppingTable> tables;
        for (auto &[symbol, values] : points)
            tables.push_back({sim::ion("1H"), symbol, std::move(values)});
        settings.stopping.electronic = std::make_shared<sim::ElementalStoppingPower>(
            std::move(tables), "SIMNRA StoppingInElement");
    }
    Simulator serial(settings);
    const auto calculated = serial.simulate_batch(std::span(population).first(1));
    if (calculated[0].failure)
        throw std::runtime_error(calculated[0].failure->message);
    const auto &nativeCounts = calculated[0].spectra[0].counts;
    double l1 = 0, worst = 0;
    for (std::size_t i = 0; i < referenceCounts.size(); ++i) {
        const double difference = std::abs(referenceCounts[i] - nativeCounts[i]);
        l1 += difference;
        worst = std::max(worst, difference);
    }
    const auto &detector = x.setup.measurements[0].detector;
    std::cout << "channels=" << settings.channels
              << " SIMNRA_yield=" << total(referenceCounts)
              << " native_yield=" << total(nativeCounts)
              << " SIMNRA_centroid_keV=" << centroid(referenceCounts, detector)
              << " native_centroid_keV=" << centroid(nativeCounts, detector)
              << " relative_L1=" << l1 / total(referenceCounts)
              << " max_channel_difference=" << worst << std::endl;
    auto edgeSettings = settings;
    edgeSettings.measurements = {{"RBS", sim::DetectedProduct::first, {}, {},
                                 sim::CalibrationConvention::channel_lower_edges}};
    Simulator edgeSimulator(edgeSettings);
    ibeamcore::simulation::Result shiftedResult;
    edgeSimulator.simulate(x, shiftedResult);
    double shiftedL1 = 0;
    for (std::size_t i = 0; i < referenceCounts.size(); ++i)
        shiftedL1 += std::abs(referenceCounts[i] - shiftedResult.spectra[0].counts[i]);
    std::cout << "lower_edge_calibration_relative_L1=" << shiftedL1 / total(referenceCounts)
              << std::endl;
    if (layered) {
        auto exactSettings = settings;
        exactSettings.detectorResponse.evaluation = sim::GaussianEvaluation::analytic;
        Simulator exact(exactSettings);
        ibeamcore::simulation::Result exactResult;
        exact.simulate(x, exactResult);
        double detectorL1 = 0;
        for (std::size_t i = 0; i < nativeCounts.size(); ++i)
            detectorL1 += std::abs(nativeCounts[i] - exactResult.spectra[0].counts[i]);
        std::cout << "native_gaussian_lookup_vs_exact_relative_L1="
                  << detectorL1 / total(nativeCounts) << std::endl;
        auto legacySettings = settings;
        legacySettings.transport.outgoing.mode = sim::StepMode::fixed;
        legacySettings.detectorResponse.evaluation = sim::GaussianEvaluation::analytic;
        Simulator legacy(legacySettings);
        ibeamcore::simulation::Result legacyResult;
        legacy.simulate(x, legacyResult);
        double transportL1 = 0;
        for (std::size_t i = 0; i < referenceCounts.size(); ++i)
            transportL1 += std::abs(exactResult.spectra[0].counts[i] -
                                    legacyResult.spectra[0].counts[i]);
        std::cout << "native_range_vs_stepwise_relative_L1=" << transportL1 / total(nativeCounts)
                  << std::endl;
        edgeSettings.transport.incident.adaptiveMaxEnergyLossKeV /= 2;
        edgeSettings.transport.outgoing.adaptiveMaxEnergyLossKeV /= 2;
        Simulator refined(edgeSettings);
        ibeamcore::simulation::Result refinedResult;
        refined.simulate(x, refinedResult);
        double stepL1 = 0;
        for (std::size_t i = 0; i < referenceCounts.size(); ++i)
            stepL1 += std::abs(shiftedResult.spectra[0].counts[i] -
                               refinedResult.spectra[0].counts[i]);
        std::cout << "native_1_vs_2_keV_step_relative_L1=" << stepL1 / total(nativeCounts)
                  << std::endl;
    }
    auto time = [](ibeamcore::simulation::Simulator &backend, std::span<const ibeamcore::Experiment> inputs,
                   std::size_t repeats) {
        std::vector<ibeamcore::simulation::Result> outputs(inputs.size());
        const auto start = Clock::now();
        for (std::size_t i = 0; i < repeats; ++i) {
            backend.simulate_batch(inputs, outputs);
            for (const auto &result : outputs)
                if (result.failure)
                    throw std::runtime_error(result.failure->message);
        }
        return inputs.size() * repeats / std::chrono::duration<double>(Clock::now() - start).count();
    };
    const auto serialInputs = std::span(population).first(layered ? 24 : population.size());
    const double simnraRate = time(simnra, serialInputs, layered ? 2 : 10);
    const double serialRate = time(serial, serialInputs, layered ? 2 : stopping.empty() ? 500 : 100);
    std::cout << "SIMNRA_1_worker_spectra_per_s=" << simnraRate
              << " native_1_worker_spectra_per_s=" << serialRate << std::endl;
    if (layered) {
        auto exactSettings = settings;
        exactSettings.detectorResponse.evaluation = sim::GaussianEvaluation::analytic;
        Simulator exact(exactSettings);
        std::cout << "native_exact_gaussian_1_worker_spectra_per_s=" << time(exact, serialInputs, 2)
                  << std::endl;
    }
    const std::size_t repeats = layered ? 1 : stopping.empty() ? 300 : 60;
    for (const std::size_t cap : {12, 24, 120}) {
        auto executor = std::make_shared<sim::BatchExecutor>(cap);
        const auto start = Clock::now();
        std::vector<std::future<double>> fits;
        for (std::size_t fit = 0; fit < 12; ++fit)
            fits.emplace_back(std::async(std::launch::async, [&] {
                Simulator simulator(settings, 10, executor);
                return time(simulator, population, repeats);
            }));
        for (auto &fit : fits)
            fit.get();
        std::cout << "native_12_fits_10_per_fit_cap_" << cap << "_spectra_per_s="
                  << 12 * repeats * population.size() /
                         std::chrono::duration<double>(Clock::now() - start).count() << std::endl;
    }
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS memory{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)))
        std::cout << "benchmark_process_peak_working_set_MiB="
                  << memory.PeakWorkingSetSize / (1024. * 1024.) << std::endl;
#endif
}
}

int main(int argc, char **argv) {
    try {
        if (argc < 2) {
            std::cerr << "Usage: ibeamsim_benchmark <reference.xnra> [stopping-table] [copper|nmc] [--vary-composition]\n";
            return 1;
        }
        benchmark(std::filesystem::absolute(argv[1]), argc > 2 ? argv[2] : "",
                  argc > 3 && std::string_view(argv[3]) == "nmc",
                  argc > 4 && std::string_view(argv[4]) == "--vary-composition");
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
