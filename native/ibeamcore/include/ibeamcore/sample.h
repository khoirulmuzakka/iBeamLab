#pragma once

/**
 * @file sample.h
 * @brief Dependency-light physical sample and experimental setup value types.
 *
 * These types form the shared scientific data contract used by simulators,
 * dataset generation, and native consumers.
 */

#include <cstdint>
#include <ibeamcore/export.h>
#include <string>
#include <vector>

namespace ibeamcore {

/** @brief Isotopic composition entry for a chemical species. */
struct Isotope {
    std::int32_t massNumber{0}; ///< Positive mass number; zero is invalid.
    double fraction{1.0};
    bool operator==(const Isotope &) const = default;
};

/** @brief Element and atomic concentration fraction, optionally with isotope fractions.
 * Species fractions in a layer sum to one. An empty isotope list uses
 * iBeamLab's natural composition; explicit isotope fractions also sum to one.
 */
struct Species {
    std::string element;
    double concentration{0.0};
    std::vector<Isotope> isotopes;
    bool operator==(const Species &) const = default;
};

/** @brief Ordered sample layer with areal thickness and composition. */
struct Layer {
    double thickness{0.0}; // 1e15 atoms/cm^2
    double roughness{0.0}; ///< Layer-thickness spread, Gaussian-equivalent FWHM in 10^15 atoms/cm^2.
    double porosityFraction{0.0}; ///< Pore volume fraction.
    double poreDiameter{0.0}; ///< Pore diameter expressed using the solid matrix density, in 10^15 atoms/cm^2.
    std::vector<Species> species;
    bool operator==(const Layer &) const = default;
};

struct DetectorFoil {
    std::string measurement;
    std::vector<Layer> layers;
    double incidenceAngle{0.0}; // Degrees from foil normal.
};

/** @brief Surface-to-depth ordered stack of sample layers. */
struct IBEAMLAB_API Sample {
    std::vector<Layer> layers;
    std::vector<DetectorFoil> foils;
    /** @brief Validates layer dimensions, species, and normalized compositions. */
    void validate() const;
};

} // namespace ibeamcore
