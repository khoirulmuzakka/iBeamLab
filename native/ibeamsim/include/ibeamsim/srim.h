#pragma once
#include <ibeamsim/engine.h>
#include <filesystem>

namespace ibeamsim {
/** Generate and cache SRIM elemental tables, then return an in-memory provider.
 *
 * The installation is read-only. This preparation runs on Windows before simulation
 * or fitting workers start. An optional beam-energy bound covers varied candidates.
 */
IBEAMLAB_API std::shared_ptr<const StoppingPowerProvider> srim_stopping_power(
    const std::filesystem::path &installation, const ibeamcore::Experiment &,
    const CalculationSettings &, double maximumBeamEnergyKeV = 0);
}
