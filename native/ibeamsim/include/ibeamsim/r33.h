#pragma once

#include <filesystem>
#include <ibeamsim/cross_section.h>
#include <optional>

namespace ibeamsim {
struct R33Selection {
    std::filesystem::path file;
    std::optional<double> minimumKeV, maximumKeV;
    std::optional<Ion> projectile, target;
    std::optional<double> labAngleDegrees;
    std::optional<bool> elastic;
    std::string reaction; ///< R33 reaction label shared by the channel's files.
};

/** @brief Load isotope-specific elastic and two-body reaction R33 tables.
 *
 * Each file supplies one projectile, target isotope, and fixed laboratory angle.
 * The loader accepts energy distributions in mb/sr or ratios to Rutherford.
 * Files for the same channel and angle may cover disjoint energy ranges.
 * Rutherford is used for uncovered elastic collisions unless explicit
 * default_rbs intervals are supplied for that channel. Uncovered nonelastic
 * channels contribute zero. When adjacent
 * tables share an endpoint, the table starting at that energy takes precedence.
 */
class IBEAMLAB_API R33CrossSection final : public DifferentialCrossSection {
public:
    explicit R33CrossSection(const std::vector<std::filesystem::path> &files);
    explicit R33CrossSection(const std::vector<R33Selection> &selections);
    double mb_per_sr(const CrossSectionQuery &) const override;
    void append_energy_boundaries(const ReactionChannel &, DetectedProduct, double,
                                  std::vector<double> &) const override;
    void append_reactions(Ion, Ion, DetectedProduct, double,
                          std::vector<ReactionChannel> &) const override;
    std::string provenance() const override;

private:
    struct Entry {
        ReactionChannel channel;
        double cosine;
        double minimumKeV;
        double maximumKeV;
        double selectedMinimumKeV;
        double selectedMaximumKeV;
        std::optional<LabCrossSectionTable> table;

        bool matches(const ReactionChannel &, DetectedProduct, double) const;
    };
    std::vector<Entry> tables_;
};
}
