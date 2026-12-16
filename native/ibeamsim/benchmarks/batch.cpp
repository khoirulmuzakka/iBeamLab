#include <ibeamcore/isotopes.h>
#include <ibeamsim/engine.h>
#include "spectrum_fixture.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <latch>
#include <limits>

namespace {
using namespace ibeamsim;

std::vector<ElementStoppingTable> load_stopping(const std::filesystem::path &directory) {
    std::vector<ElementStoppingTable> tables;
    for (const auto *element : {"Li", "O", "Ni", "Mn", "Co"}) {
        const auto z = ibeamcore::atomic_number(element);
        const auto file = directory / ("SRIM2003_1_1_" + std::to_string(z) + ".dat");
        std::ifstream input(file);
        std::string line;
        while (std::getline(input, line) && !line.starts_with("Energy(keV)"))
            ;
        ElementStoppingTable table{ion("1H"), element, {}};
        for (double energy, electronic, nuclear; input >> energy >> electronic >> nuclear;)
            table.points.push_back({energy, {electronic / 1000, nuclear / 1000}});
        if (table.points.empty())
            throw std::runtime_error("missing stopping data in " + file.string());
        tables.push_back(std::move(table));
    }
    return tables;
}

std::vector<ibeamcore::Experiment> population(std::size_t count) {
    using ibeamsim::test_fixture::copper;
    auto sample = copper();
    sample.sample.layers.clear();
    for (const auto [ni, mn, co] : std::array{
             std::array{1. / 3, 1. / 3, 1. / 3}, std::array{0.4, 0.3, 0.3},
             std::array{0.5, 0.3, 0.2}, std::array{0.6, 0.2, 0.2}, std::array{0.8, 0.1, 0.1}})
        sample.sample.layers.push_back({20000, 0, 0, 0,
            {{"Li", 0.25, {}}, {"O", 0.5, {}}, {"Ni", 0.25 * ni, {}},
             {"Mn", 0.25 * mn, {}}, {"Co", 0.25 * co, {}}}});
    std::vector<ibeamcore::Experiment> result(count, sample);
    for (std::size_t i = 0; i < result.size(); ++i) {
        auto &candidate = result[i];
        candidate.setup.measurements[0].beam.energy += 10. * i / count;
        for (auto &layer : candidate.sample.layers) {
            const double shift = 0.005 * i / count;
            layer.species[2].concentration += shift;
            layer.species[4].concentration -= shift;
        }
    }
    return result;
}
}

int main(int argc, char **argv) {
    try {
        if (argc < 7 || argc > 9)
            throw std::invalid_argument("usage: ibeamsim_batch_benchmark STOPPING_DIR none|bohr "
                                        "candidate|packed|packed-direct WORKERS CANDIDATES COUNTS_FILE "
                                        "[PARALLEL_BATCHES] [CHANNELS]");
        const std::string mode = argv[3];
        const auto threads = std::stoul(argv[4]);
        const auto count = std::stoul(argv[5]);
        const auto parallel = argc >= 8 ? std::stoul(argv[7]) : 1;
        if (count == 0 || parallel == 0)
            throw std::invalid_argument("candidate and parallel batch counts must be positive");
        auto inputs = population(count);
        CalculationSettings settings;
#ifdef IBEAMSIM_BASELINE
        settings.channels = argc == 9 ? std::stoul(argv[8]) : 10000;
#else
        settings.channels = argc == 9 ? std::stoul(argv[8]) : 0;
#endif
        settings.stopping = std::make_shared<ElementalStoppingPower>(load_stopping(argv[1]), "SRIM2003");
        settings.straggling = std::string_view(argv[2]) == "bohr" ? StragglingModel::bohr : StragglingModel::none;
#ifndef IBEAMSIM_BASELINE
        if (mode != "candidate" && mode != "packed" && mode != "packed-direct")
            throw std::invalid_argument("unknown batch kernel");
        settings.batchKernel = mode == "candidate" ? BatchKernel::candidate : BatchKernel::packed;
        settings.useRangeTransport = mode != "packed-direct";
#endif
        std::vector<std::unique_ptr<IBeamEngine>> engines;
        std::vector<std::vector<ibeamcore::simulation::Result>> batches(
            parallel, std::vector<ibeamcore::simulation::Result>(count));
        for (std::size_t i = 0; i < parallel; ++i)
            engines.push_back(std::make_unique<IBeamEngine>(settings, threads));

        std::latch ready(parallel), startSignal(1);
        std::vector<std::future<void>> tasks;
        tasks.reserve(parallel);
        try {
            for (std::size_t i = 0; i < parallel; ++i) {
                tasks.push_back(std::async(std::launch::async, [&, i] {
                    ready.count_down();
                    startSignal.wait();
                    engines[i]->simulate_batch(inputs, batches[i]);
                }));
            }
        } catch (...) {
            startSignal.count_down();
            throw;
        }
        ready.wait();
        const auto start = std::chrono::steady_clock::now();
        startSignal.count_down();
        for (auto &task : tasks)
            task.get();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::ofstream output(argv[6], std::ios::binary);
        if (!output)
            throw std::runtime_error("cannot open counts output");
        std::size_t minimumChannels = std::numeric_limits<std::size_t>::max(), maximumChannels = 0;
        for (std::size_t batch = 0; batch < batches.size(); ++batch) {
            for (std::size_t i = 0; i < count; ++i) {
                const auto &result = batches[batch][i];
                if (result.failure)
                    throw std::runtime_error(result.failure->message);
                const auto &counts = result.spectra.at(0).counts;
                minimumChannels = std::min(minimumChannels, counts.size());
                maximumChannels = std::max(maximumChannels, counts.size());
                if (batch == 0)
                    output.write(reinterpret_cast<const char *>(counts.data()),
                                 static_cast<std::streamsize>(counts.size() * sizeof(double)));
                else if (counts != batches[0][i].spectra.at(0).counts)
                    throw std::runtime_error("parallel batches produced different spectra");
            }
        }
        std::cout << std::setprecision(6) << argv[2] << ' ' << mode << ' ' << threads << " workers, "
                  << parallel << " batches, " << parallel * count << " spectra, "
                  << seconds << " s, " << parallel * count / seconds << " spectra/s, channels "
                  << minimumChannels << '-' << maximumChannels << '\n';
        return output ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
