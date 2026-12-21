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
    for (const auto *element : {"Li", "O", "Ni", "Mn", "Co", "Al"}) {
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

std::vector<ibeamcore::Experiment> population(std::size_t count, std::string_view workload) {
    using ibeamsim::test_fixture::copper;
    auto sample = copper();
    sample.sample.layers.clear();
    for (const auto [ni, mn, co] : std::array{
             std::array{1. / 3, 1. / 3, 1. / 3}, std::array{0.4, 0.3, 0.3},
             std::array{0.5, 0.3, 0.2}, std::array{0.6, 0.2, 0.2}, std::array{0.8, 0.1, 0.1}})
        sample.sample.layers.push_back({20000, 0, 0, 0,
            {{"Li", 0.25, {}}, {"O", 0.5, {}}, {"Ni", 0.25 * ni, {}},
             {"Mn", 0.25 * mn, {}}, {"Co", 0.25 * co, {}}}});
    if (workload == "thin" || workload == "substrate") {
        sample.sample.layers.resize(1);
        sample.sample.layers.front().thickness = 5000.;
        if (workload == "substrate")
            sample.sample.layers.push_back({500000., 0, 0, 0, {{"Al", 1., {}}}});
    } else if (workload == "repeated") {
        sample.sample.layers.resize(1);
        const auto layer = sample.sample.layers.front();
        sample.sample.layers.resize(24, layer);
    } else if (workload != "nmc") {
        throw std::invalid_argument("unknown benchmark workload");
    }
    std::vector<ibeamcore::Experiment> result(count, sample);
    for (std::size_t i = 0; i < result.size(); ++i) {
        auto &candidate = result[i];
        candidate.setup.measurements[0].beam.energy += 10. * i / count;
        for (auto &layer : candidate.sample.layers) {
            if (workload != "nmc") {
                if (layer.species.size() > 1)
                    layer.thickness *= 1. + 0.15 * i / count;
                continue;
            }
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
        if (argc < 7 || argc > 12)
            throw std::invalid_argument("usage: ibeamsim_batch_benchmark builtin|SRIM2003_TABLE_DIR none|bohr|chu|chu_yang "
                                        "adaptive|fixed WORKERS CANDIDATES COUNTS_FILE "
                                        "[PARALLEL_BATCHES] [CHANNELS] [STEP_KEV] "
                                        "[nmc|thin|substrate|repeated] [REPEATS]");
        const std::string mode = argv[3];
        const auto threads = std::stoul(argv[4]);
        const auto count = std::stoul(argv[5]);
        const auto parallel = argc >= 8 ? std::stoul(argv[7]) : 1;
        const std::string_view workload = argc >= 11 ? argv[10] : "nmc";
        const auto repeats = argc >= 12 ? std::stoul(argv[11]) : 1;
        if (count == 0 || parallel == 0 || repeats == 0)
            throw std::invalid_argument("candidate, parallel batch, and repeat counts must be positive");
        auto inputs = population(count, workload);
        CalculationSettings settings;
        settings.channels = argc >= 9 ? std::stoul(argv[8]) : 0;
        if (std::string_view(argv[1]) == "builtin")
            settings.stopping.electronic = published_stopping_power(PublishedStoppingModel::ziegler_biersack);
        else
            settings.stopping.electronic = std::make_shared<ElementalStoppingPower>(load_stopping(argv[1]), "SRIM2003");
        const std::string_view straggling = argv[2];
        if (straggling == "bohr")
            settings.straggling.model = StragglingModel::bohr;
        else if (straggling == "chu")
            settings.straggling.model = StragglingModel::chu;
        else if (straggling == "chu_yang")
            settings.straggling.model = StragglingModel::chu_yang;
        else if (straggling != "none")
            throw std::invalid_argument("unknown straggling model");
        if (mode != "adaptive" && mode != "fixed")
            throw std::invalid_argument("unknown outgoing step mode");
        settings.transport.outgoing.mode = mode == "fixed" ? StepMode::fixed : StepMode::adaptive;
        if (argc >= 10 && std::string_view(argv[9]) != "default") {
            const auto step = std::stod(argv[9]);
            settings.transport.incident.mode = settings.transport.outgoing.mode;
            settings.transport.incident.fixedEnergyLossKeV = step;
            settings.transport.outgoing.fixedEnergyLossKeV = step;
            settings.transport.incident.adaptiveMaxEnergyLossKeV = step;
            settings.transport.outgoing.adaptiveMaxEnergyLossKeV = step;
        }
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
                    for (std::size_t repeat = 0; repeat < repeats; ++repeat)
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
                  << workload << ", " << parallel << " batches, " << parallel * count * repeats << " spectra, "
                  << seconds << " s, " << parallel * count * repeats / seconds << " spectra/s, channels "
                  << minimumChannels << '-' << maximumChannels << '\n';
        return output ? 0 : 1;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
