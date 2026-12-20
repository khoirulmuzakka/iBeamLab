#pragma once
/** @file stopping_power.h
 * @brief Stopping-power providers for ion transport through target layers and foils.
 */
#include <ibeamsim/kinematics.h>
#include <ibeamcore/sample.h>
#include <memory>
#include <span>
#include <string>

namespace ibeamsim {
/** @brief Energy loss per unit areal density, in keV per 10^15 atoms/cm^2. */
struct StoppingPower {
    double electronic = 0;
    double nuclear = 0;
};

/** @brief Electronic and nuclear stopping for an ion in a specified material.
 *
 * Providers must support concurrent read-only evaluation. The simulator controls
 * which terms contribute to transport. For a fixed ion and energy, the
 * result may depend on composition and porosity. Layer thickness and
 * surface roughness affect the traversal geometry outside this provider.
 */
class IBEAMLAB_API StoppingPowerProvider {
public:
    virtual ~StoppingPowerProvider() = default;
    /** @brief Evaluate stopping power at the ion's local kinetic energy in keV.
     * @throws std::out_of_range Missing coverage for the ion, material, or energy.
     */
    virtual StoppingPower evaluate(Ion, const ibeamcore::Layer &, double energyKeV) const = 0;
    /** @brief Evaluate a nondecreasing uniform energy grid into caller-owned storage. */
    virtual void evaluate_grid(Ion, const ibeamcore::Layer &, double originKeV,
                               double spacingKeV, std::span<StoppingPower>, std::size_t offset = 0) const;
    virtual std::string provenance() const = 0;
};

enum class PublishedStoppingModel { andersen_ziegler, ziegler_biersack, zb_kkk };

/// Built-in light-ion stopping from the installed coefficient and optional KKK tables.
IBEAMLAB_API std::shared_ptr<const StoppingPowerProvider> published_stopping_power(PublishedStoppingModel);

/** @brief A tabulated energy and its stopping-power components. */
struct StoppingPoint {
    double energyKeV;
    StoppingPower power;
};

/** @brief Stopping data for one incident isotope in a pure target element. */
struct ElementStoppingTable {
    Ion ion;
    std::string element;
    std::vector<StoppingPoint> points; ///< Strictly increasing kinetic energies.
};

/** @brief Combine elemental stopping powers by atomic fraction.
 *
 * Each elemental table is linearly interpolated within its energy coverage.
 * Supply normalized stopping units when constructing the provider.
 */
class IBEAMLAB_API ElementalStoppingPower final : public StoppingPowerProvider {
public:
    ElementalStoppingPower(std::vector<ElementStoppingTable>, std::string source);
    StoppingPower evaluate(Ion, const ibeamcore::Layer &, double energyKeV) const override;
    void evaluate_grid(Ion, const ibeamcore::Layer &, double originKeV,
                       double spacingKeV, std::span<StoppingPower>, std::size_t offset = 0) const override;
    std::string provenance() const override;
private:
    struct GridCache;
    std::vector<ElementStoppingTable> tables_;
    std::shared_ptr<GridCache> gridCache_;
    std::string source_;
};

/** @brief Stopping data for one ion and a fixed elemental and isotopic composition. */
struct CompoundStoppingTable {
    Ion ion;
    std::vector<ibeamcore::Species> composition;
    std::vector<StoppingPoint> points; ///< Strictly increasing kinetic energies.
};

/** @brief Interpolate a compound stopping table for its declared composition.
 *
 * A configured fallback provider can supply stopping values for other materials,
 * including compositions varied during fitting. A matching compound table still
 * enforces its own energy coverage.
 */
class IBEAMLAB_API CompoundStoppingPower final : public StoppingPowerProvider {
public:
    CompoundStoppingPower(std::vector<CompoundStoppingTable>, std::string source,
                          std::shared_ptr<const StoppingPowerProvider> fallback = {});
    StoppingPower evaluate(Ion, const ibeamcore::Layer &, double energyKeV) const override;
    std::string provenance() const override;
private:
    std::vector<CompoundStoppingTable> tables_;
    std::string source_;
    std::shared_ptr<const StoppingPowerProvider> fallback_;
};
}
