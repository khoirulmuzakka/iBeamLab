#pragma once
#include <filesystem>
#include <ibeamcore/simulation/simulator.h>
#include <memory>
namespace simnra {
/** @brief Bind one measurement label and particle to a SIMNRA reference file.
 * The reference supplies geometry and cross-section choices. Measurements may
 * use different particles and energies; particle changes require a matching reference.
 */
struct Method {
    std::string measurement;
    std::filesystem::path reference;
    std::string particle;
};
/** @brief Reference mappings and COM worker configuration for the SIMNRA backend. */
struct Config {
    std::vector<Method> methods;
    std::size_t workers = 1;
    bool multithreaded_apartment = true;
    /// Opt into SIMNRA's faster algorithm; its numerical results can differ.
    bool fast_calculation = false;
    // Disable for diagnostics that compare rebuilding against cached updates.
    bool reuse_target_topology = true;
    bool capture_elemental = false; ///< Expensive optional per-element diagnostics.
};
/** @brief Windows COM backend requiring a locally installed, licensed SIMNRA.
 * Worker sessions retain reference settings and reuse compatible layer topology.
 * When rebuilding, new layers are appended before old layers are removed to
 * preserve cross-section choices. Calls on one instance must be serialized.
 */
class IBEAMLAB_API Simulator final : public ibeamcore::simulation::Simulator {
  public:
    explicit Simulator(Config);
    ~Simulator() override;
    void simulate(const ibeamcore::Experiment &, ibeamcore::simulation::Result &) override;
    std::vector<ibeamcore::simulation::Result> simulate_batch(std::span<const ibeamcore::Experiment>, ibeamcore::simulation::Progress = {}) override;
    std::string provenance() const override;
    ibeamcore::simulation::Capabilities capabilities() const noexcept override;
    /** Export a freshly evaluated single measurement on a dedicated COM thread.
     * Refuses overwrite; optional measured counts are written as spectrum 1. */
    void export_project(const ibeamcore::Experiment &, const std::filesystem::path &,
                        std::span<const double> measured = {});
    /** @brief Release backend sessions explicitly; destruction also releases them. */
    void close() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace simnra
