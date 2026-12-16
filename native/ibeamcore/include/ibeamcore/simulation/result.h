#pragma once
#include <functional>
#include <ibeamcore/spectrum.h>
#include <optional>

namespace ibeamcore::simulation {
/** @brief Simulation failure, optionally identifying the affected measurement. */
struct Failure {
    std::string measurement;
    std::string message;
};

struct ElementSpectrum {
    std::string measurement, element;
    ibeamcore::Counts counts;
};

/** @brief Labelled spectra from one experiment, or a failure diagnostic. */
struct Result {
    std::vector<ibeamcore::Spectrum> spectra;
    std::optional<Failure> failure;
    std::vector<ElementSpectrum> elemental_spectra;
};

/** @brief Batch callback receiving completed and total experiment counts. */
using Progress = std::function<void(std::size_t completed, std::size_t total)>;
} // namespace ibeamcore::simulation
