#pragma once
#include <functional>
#include <ibeamcore/spectrum.h>
#include <optional>
#include <string_view>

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

enum class DiagnosticSeverity { information, warning, error };
struct Diagnostic {
    DiagnosticSeverity severity;
    std::string code;
    std::string message;
};

/** @brief Labelled spectra from one experiment, or a failure diagnostic. */
struct Result {
    std::vector<ibeamcore::Spectrum> spectra;
    std::optional<Failure> failure;
    std::vector<ElementSpectrum> elemental_spectra; ///< Detector-channel contributions before pileup.
    std::vector<double> probed_depths; ///< Normal areal depth in 10^15 atoms/cm^2, in spectra order.
    std::vector<Diagnostic> diagnostics; ///< Model assumptions and input diagnostics.

    [[nodiscard]] const ElementSpectrum *get_elemental_spectrum(
        std::string_view measurement, std::string_view element) const noexcept {
        for (const auto &spectrum : elemental_spectra)
            if (spectrum.measurement == measurement && spectrum.element == element)
                return &spectrum;
        return nullptr;
    }
};

/** @brief Batch callback receiving completed and total experiment counts. */
using Progress = std::function<void(std::size_t completed, std::size_t total)>;
} // namespace ibeamcore::simulation
