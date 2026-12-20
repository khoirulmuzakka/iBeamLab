#pragma once
/** @file cross_section.h
 * @brief Analytic and tabulated differential cross sections.
 */
#include <ibeamsim/kinematics.h>
#include <ibeamcore/simulation/result.h>
#include <string>
#include <vector>

namespace ibeamcore { struct Species; }

namespace ibeamsim {
enum class RutherfordScreening { none, lecuyer, andersen, universal };

/** @brief Collision state for one kinematic branch at the detector angle. */
struct CrossSectionQuery {
    ReactionChannel channel;
    DetectedProduct detected;
    double energyKeV; ///< Local projectile energy in the laboratory frame, in keV.
    double labCosine; ///< Cosine of the detected product's laboratory angle.
    KinematicSolution solution;
    unsigned branchCount = 0; ///< Number of computed branches, or zero if unspecified.
    RutherfordScreening screening = RutherfordScreening::none; ///< Applies to analytic Rutherford yields.
};

/** @brief Incident-energy interval that requires finer sampling. */
struct CrossSectionStepInterval {
    double minimumKeV, maximumKeV, stepKeV;
    double fractionalChange = 1.;
};

using DiagnosticSeverity = ibeamcore::simulation::DiagnosticSeverity;
using CrossSectionDiagnostic = ibeamcore::simulation::Diagnostic;

class LabCrossSectionTable;

/** @brief Caller-owned bracket hints for one ordered reaction stream. */
class CrossSectionCursor {
    friend class LabCrossSectionTable;
    const LabCrossSectionTable *table_ = nullptr;
    std::size_t lower_ = 0, upper_ = 0, point_ = 0;

    void select(const LabCrossSectionTable *table) {
        if (table_ != table) {
            table_ = table;
            lower_ = upper_ = point_ = 0;
        }
    }
};

/** @brief Laboratory-frame differential cross section in millibarns per steradian.
 * Each value is for the supplied kinematic branch. Implementations must support
 * concurrent, read-only evaluation when shared by simulation workers.
 */
class IBEAMLAB_API DifferentialCrossSection {
public:
    virtual ~DifferentialCrossSection() = default;
    /** @brief Evaluate the differential cross section at the local projectile energy. */
    virtual double mb_per_sr(const CrossSectionQuery &) const = 0;
    /** @brief Average across an incident brick. Custom providers may use the midpoint. */
    virtual double mean_mb_per_sr(const CrossSectionQuery &query, double, double) const {
        return mb_per_sr(query);
    }
    /** @brief Evaluate an ordered stream using hints owned by the caller.
     * Equal limits request a point value. Hints never affect the result.
     */
    virtual double ordered_mb_per_sr(const CrossSectionQuery &query, double lowerKeV,
                                     double upperKeV, CrossSectionCursor &) const {
        return lowerKeV == upperKeV ? mb_per_sr(query) : mean_mb_per_sr(query, lowerKeV, upperKeV);
    }
    /** @brief Append incoming energies where provider coverage starts or ends. */
    virtual void append_energy_boundaries(const ReactionChannel &, DetectedProduct, double,
                                          std::vector<double> &) const {}
    /** @brief Breakpoints for integration over the incident energy distribution. */
    virtual void append_weighting_knots(const ReactionChannel &channel, DetectedProduct detected,
                                        double cosine, std::vector<double> &knots) const {
        append_energy_boundaries(channel, detected, cosine, knots);
    }
    /** @brief Selected table for an absolute cross section or Rutherford ratio. */
    virtual const LabCrossSectionTable *linear_ordinate_table(const CrossSectionQuery &) const { return nullptr; }
    /** @brief Point evaluation for numerical integration over an energy distribution. */
    virtual double weighting_value(const CrossSectionQuery &query) const { return mb_per_sr(query); }
    /** @brief Append precomputed finer-sampling intervals for this channel. */
    virtual void append_step_intervals(const ReactionChannel &, DetectedProduct, double,
                                       std::vector<CrossSectionStepInterval> &) const {}
    /** @brief Append distinct tabulated nonelastic channels for a detected product and angle. */
    virtual void append_reactions(Ion, Ion, DetectedProduct, double,
                                  std::vector<ReactionChannel> &) const {}
    virtual bool has_reaction_coverage(Ion, Ion, DetectedProduct, double, double, double) const;
    virtual void append_diagnostics(Ion, const ibeamcore::Species &, DetectedProduct, double,
                                    double, double, std::vector<CrossSectionDiagnostic> &) const {}
    virtual bool has_approximations() const noexcept { return false; }
    /** @brief Identify the model or source dataset used to produce the result. */
    virtual std::string provenance() const = 0;
};

/** @brief Rutherford cross section with optional screening and branch-specific lab conversion. */
class IBEAMLAB_API RutherfordCrossSection final : public DifferentialCrossSection {
public:
    double mb_per_sr(const CrossSectionQuery &) const override;
    double weighting_value(const CrossSectionQuery &) const override;
    double mean_mb_per_sr(const CrossSectionQuery &, double lowerKeV, double upperKeV) const override;
    double ordered_mb_per_sr(const CrossSectionQuery &query, double lowerKeV, double upperKeV,
                             CrossSectionCursor &) const override {
        return lowerKeV == upperKeV ? mb_per_sr(query) : mean_mb_per_sr(query, lowerKeV, upperKeV);
    }
    std::string provenance() const override;
};

/** @brief Tabulated projectile energy and laboratory differential cross section. */
struct CrossSectionPoint {
    double energyKeV;
    double mbPerSr; ///< Table value, or a dimensionless ratio when requested.
};

enum class CrossSectionUnits { mb_per_sr, rutherford_ratio, total_isotropic_cm };

/** @brief Linearly interpolated differential data for a fixed channel and lab angle.
 *
 * Points must be ordered by strictly increasing projectile energy. The table
 * covers only the declared detected product, angle, and energy interval.
 * It requires a unique kinematic branch, and its values are already in the
 * laboratory frame.
 */
class IBEAMLAB_API LabCrossSectionTable final : public DifferentialCrossSection {
public:
    LabCrossSectionTable(ReactionChannel, DetectedProduct, double labAngleDegrees,
                         std::vector<CrossSectionPoint>, std::string source,
                         CrossSectionUnits units = CrossSectionUnits::mb_per_sr);
    double mb_per_sr(const CrossSectionQuery &) const override;
    double mean_mb_per_sr(const CrossSectionQuery &, double lowerKeV, double upperKeV) const override;
    double ordered_mb_per_sr(const CrossSectionQuery &, double lowerKeV, double upperKeV,
                             CrossSectionCursor &) const override;
    double ordered_tabulated_value(double energyKeV, CrossSectionCursor &) const;
    void append_weighting_knots(const ReactionChannel &, DetectedProduct, double,
                                std::vector<double> &) const override;
    const LabCrossSectionTable *linear_ordinate_table(const CrossSectionQuery &) const override;
    void append_knots(double lowerKeV, double upperKeV, std::vector<double> &) const;
    bool covers(const CrossSectionQuery &) const;
    CrossSectionUnits units() const noexcept { return units_; }
    double tabulated_value(double energyKeV) const;
    std::string provenance() const override;
    void append_step_intervals(const ReactionChannel &, DetectedProduct, double,
                               std::vector<CrossSectionStepInterval> &) const override;
private:
    ReactionChannel channel_;
    DetectedProduct detected_;
    double cosine_;
    std::vector<CrossSectionPoint> points_;
    std::vector<CrossSectionStepInterval> stepIntervals_;
    std::vector<double> cumulativeArea_;
    std::size_t knot_at_or_above(double energy, std::size_t *hint) const;
    double area_to(double, std::size_t *hint) const;
    double tabulated_value(double, std::size_t *hint) const;
    double evaluate(const CrossSectionQuery &, double, double, CrossSectionCursor *) const;
    double segment_area(double low, double high, double value, double slope) const;
    std::string source_;
    CrossSectionUnits units_;
};
}
