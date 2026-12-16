#pragma once
/** @file cross_section.h
 * @brief Analytic and tabulated differential cross sections.
 */
#include <ibeamsim/kinematics.h>
#include <string>
#include <vector>

namespace ibeamsim {
/** @brief Collision state for one kinematic branch at the detector angle. */
struct CrossSectionQuery {
    ReactionChannel channel;
    DetectedProduct detected;
    double energyKeV; ///< Local projectile energy in the laboratory frame, in keV.
    double labCosine; ///< Cosine of the detected product's laboratory angle.
    KinematicSolution solution;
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
    /** @brief Append incoming energies where provider coverage starts or ends. */
    virtual void append_energy_boundaries(const ReactionChannel &, DetectedProduct, double,
                                          std::vector<double> &) const {}
    /** @brief Append distinct tabulated nonelastic channels for a detected product and angle. */
    virtual void append_reactions(Ion, Ion, DetectedProduct, double,
                                  std::vector<ReactionChannel> &) const {}
    /** @brief Identify the model or source dataset used to produce the result. */
    virtual std::string provenance() const = 0;
};

/** @brief Unscreened Rutherford cross section with branch-specific lab conversion. */
class IBEAMLAB_API RutherfordCrossSection final : public DifferentialCrossSection {
public:
    double mb_per_sr(const CrossSectionQuery &) const override;
    std::string provenance() const override;
};

/** @brief Tabulated projectile energy and laboratory differential cross section. */
struct CrossSectionPoint {
    double energyKeV;
    double mbPerSr; ///< Table value, or a dimensionless ratio when requested.
};

enum class CrossSectionUnits { mb_per_sr, rutherford_ratio };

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
    std::string provenance() const override;
private:
    ReactionChannel channel_;
    DetectedProduct detected_;
    double cosine_;
    std::vector<CrossSectionPoint> points_;
    std::string source_;
    CrossSectionUnits units_;
};
}
