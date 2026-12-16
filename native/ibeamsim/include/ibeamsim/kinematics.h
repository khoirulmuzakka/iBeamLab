#pragma once
/** @file kinematics.h
 * @brief Isotope identities and nonrelativistic two-body collision kinematics.
 */
#include <array>
#include <ibeamcore/export.h>
#include <string_view>

namespace ibeamsim {
/** @brief Isotope identity and mass from the shared iBeamLab database. */
struct Ion {
    int atomicNumber;
    int massNumber;
    double massU; ///< Atomic mass in unified atomic mass units.
    bool operator==(const Ion &) const = default;
};

/** @brief Resolve an element symbol and isotope mass number. */
IBEAMLAB_API Ion ion(std::string_view element, int massNumber);
/** @brief Resolve a beam identifier such as 4He. Also accepts H, D and T. */
IBEAMLAB_API Ion ion(std::string_view beamParticle);

/** @brief Select which outgoing particle the detector observes. */
enum class DetectedProduct { first, second };

/** @brief Entrance and exit species for a two-body collision with a stationary target.
 * Elastic scattering uses the projectile and target as the first and second
 * products, respectively, and has zero Q-value.
 */
struct ReactionChannel {
    Ion projectile, target, first, second;
    double qKeV = 0; ///< Reaction energy in keV. Positive values release energy.
    bool operator==(const ReactionChannel &) const = default;
    bool elastic() const noexcept {
        return qKeV == 0 && first == projectile && second == target;
    }
};

/** @brief One physical solution for the detected product at a given lab angle. */
struct KinematicSolution {
    double energyKeV; ///< Outgoing kinetic energy in the laboratory frame.
    double detectedCmCosine; ///< Center-of-mass angle cosine of the detected product.
    double solidAngleJacobian; ///< Absolute dOmega_CM/dOmega_lab for this branch.
    double energyDerivative = 0; ///< dE_out/dE_in at fixed laboratory angle.
};

/** @brief Up to two physical branches. Only the first size entries are valid. */
struct KinematicSolutions {
    std::array<KinematicSolution, 2> values{};
    unsigned size = 0;
    auto begin() const { return values.begin(); }
    auto end() const { return values.begin() + size; }
};

/** @brief Solve for the detected product at a specified laboratory direction.
 * @param energyKeV Incoming projectile kinetic energy in the laboratory frame.
 * @param labCosine Cosine of the angle between the beam and the detected trajectory.
 * @return All positive-energy branches at the requested angle, or an empty range
 * if the angle or reaction threshold is kinematically inaccessible.
 * @throws std::domain_error If a physical branch lies on a singular turning point.
 */
IBEAMLAB_API KinematicSolutions two_body(const ReactionChannel &, DetectedProduct,
                                         double energyKeV, double labCosine);
}
