#pragma once

#include <filesystem>
#include <ibeamcore/sample.h>
#include <ibeamsim/cross_section.h>
#include <optional>
#include <map>
#include <tuple>

namespace ibeamsim {
struct R33Selection {
    std::filesystem::path file;
    std::optional<double> minimumKeV, maximumKeV;
    std::optional<Ion> projectile, target;
    std::optional<double> labAngleDegrees;
    std::optional<bool> elastic;
    std::string reaction; ///< R33 reaction label shared by the channel's files.
    bool useDetectorAngle = false; ///< Use the tabulated values at the selected detector angle.
    bool assumeIsotropicCM = false; ///< Opt into converting an angle-integrated two-body table.
};

enum class R33DataKind { differential, natural_elastic, estimated_enriched_elastic, total };

/** @brief Load differential R33 tables and explicitly enabled two-body totals.
 *
 * Each file supplies one projectile, target isotope, and fixed laboratory angle.
 * The loader accepts differential data in mb/sr or ratios to Rutherford.
 * Natural elastic data supply a shared Rutherford correction as a fallback.
 * Angle-integrated two-body data require assumeIsotropicCM and are converted
 * with the corresponding lab Jacobian at evaluation time.
 * Elastic data with a Natural composition use natural-isotope abundances and
 * the Rutherford correction without an enrichment warning. Elastic data
 * marked "Enriched up to 99%" use an estimated 99% isotope composition, with
 * the remaining abundance distributed by natural isotope ratios and reported
 * as an approximation warning.
 * Files for the same channel and angle may cover disjoint energy ranges.
 * Rutherford is used for uncovered elastic collisions unless explicit
 * default_rbs intervals are supplied for that channel. Uncovered nonelastic
 * channels contribute zero. When adjacent
 * tables share an endpoint, the table starting at that energy takes precedence.
 */
class IBEAMLAB_API R33CrossSection final : public DifferentialCrossSection {
public:
    struct WeightingRegion {
        const LabCrossSectionTable *table = nullptr;
        bool mixture = false;
        bool rutherford = false;
        double mixtureRutherfordAtOne = 0.;
    };

    /** @brief Resolve the active table or fallback inside a weighting interval. */
    WeightingRegion weighting_region(const CrossSectionQuery &) const;
    explicit R33CrossSection(const std::vector<std::filesystem::path> &files);
    explicit R33CrossSection(const std::vector<R33Selection> &selections);
    double mb_per_sr(const CrossSectionQuery &) const override;
    double mean_mb_per_sr(const CrossSectionQuery &, double lowerKeV, double upperKeV) const override;
    double ordered_mb_per_sr(const CrossSectionQuery &, double lowerKeV, double upperKeV,
                             CrossSectionCursor &) const override;
    void append_energy_boundaries(const ReactionChannel &, DetectedProduct, double,
                                  std::vector<double> &) const override;
    void append_weighting_knots(const ReactionChannel &, DetectedProduct, double,
                                std::vector<double> &) const override;
    const LabCrossSectionTable *linear_ordinate_table(const CrossSectionQuery &) const override;
    double weighting_value(const CrossSectionQuery &) const override;
    void append_step_intervals(const ReactionChannel &, DetectedProduct, double,
                               std::vector<CrossSectionStepInterval> &) const override;
    void append_reactions(Ion, Ion, DetectedProduct, double,
                          std::vector<ReactionChannel> &) const override;
    bool has_reaction_coverage(Ion, Ion, DetectedProduct, double, double, double) const override;
    void append_diagnostics(Ion, const ibeamcore::Species &, DetectedProduct, double,
                            double, double, std::vector<CrossSectionDiagnostic> &) const override;
    bool has_approximations() const noexcept override { return hasApproximations_; }
    std::string provenance() const override;

private:
    double evaluate(const CrossSectionQuery &, double, double, CrossSectionCursor *, bool weighting = false) const;
    struct Entry {
        ReactionChannel channel;
        double cosine;
        double minimumKeV;
        double maximumKeV;
        double selectedMinimumKeV;
        double selectedMaximumKeV;
        std::optional<LabCrossSectionTable> table;
        R33DataKind kind = R33DataKind::differential;
        CrossSectionUnits units = CrossSectionUnits::mb_per_sr;
        std::string reaction;
        std::string source;
        std::string naturalElement;
        std::vector<ibeamcore::Isotope> composition;
        int enrichedMassNumber = 0;
        double mixtureRutherfordAtOne = 0.;
        double sourceAngle = 0.;

        bool matches(const ReactionChannel &, DetectedProduct, double) const;
        std::string description() const;
    };
    using EntranceKey = std::array<int, 4>;
    using ChannelKey = std::tuple<EntranceKey, std::array<int, 4>, double>;
    static EntranceKey entrance_key(Ion projectile, Ion target);
    static ChannelKey channel_key(const ReactionChannel &);
    std::vector<Entry> tables_;
    std::map<EntranceKey, std::vector<std::size_t>> entrances_;
    std::map<ChannelKey, std::vector<std::size_t>> channels_;
    std::map<EntranceKey, std::vector<std::size_t>> mixtures_;
    bool hasApproximations_ = false;
};

struct R33Metadata {
    ReactionChannel channel;
    std::string reaction;
    double labAngleDegrees;
    double minimumKeV;
    double maximumKeV;
    int publicationYear = 0; ///< Zero when the source does not identify a year.
    R33DataKind kind = R33DataKind::differential;
    std::string naturalElement;
    int enrichedMassNumber = 0;
};

/// Read the channel, angle and usable energy interval of a supported R33 table.
IBEAMLAB_API R33Metadata inspect_r33(const std::filesystem::path &file);
/// Normalize particle aliases and elastic ground-state notation while preserving reaction branches.
IBEAMLAB_API std::string canonical_r33_reaction(std::string_view reaction);
}
