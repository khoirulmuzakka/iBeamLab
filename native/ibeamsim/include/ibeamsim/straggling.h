#pragma once

#include <array>
#include <filesystem>
#include <ibeamcore/sample.h>
#include <ibeamsim/kinematics.h>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ibeamsim {
enum class StragglingModel { none, bohr, chu, chu_yang };
enum class NuclearStragglingModel { none, bohr };

/** @brief Immutable elemental data for the Chu and solid-target Chu–Yang models. */
class IBEAMLAB_API StragglingCorrections {
public:
    static StragglingCorrections load_chu(const std::filesystem::path &chuTable);
    static StragglingCorrections load_chu_yang(const std::filesystem::path &yangCoefficients,
                                              const std::filesystem::path &fermiCoefficients);
    /** @brief Resolve and share the correction data shipped with the native library. */
    static std::shared_ptr<const StragglingCorrections> load_internal(StragglingModel);

    StragglingModel model() const noexcept { return model_; }
    /** @brief Correction to the Bohr variance for a single elemental constituent. */
    double factor(Ion, int targetAtomicNumber, double energyKeV) const;
    /** @brief Statistical variance per 10^15 atoms/cm² of material. */
    double variance_rate(Ion, const ibeamcore::Layer &, double energyKeV) const;
    const std::string &provenance() const noexcept { return source_; }

private:
    explicit StragglingCorrections(StragglingModel model) : model_(model) {}

    struct Element {
        std::vector<double> chu;
        std::optional<std::array<double, 4>> yang;
        double fermiVelocity = 0;
    };
    StragglingModel model_;
    std::vector<double> energies_;
    std::array<Element, 100> elements_;
    std::string source_;
};
}
