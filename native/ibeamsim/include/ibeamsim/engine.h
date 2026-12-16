#pragma once
/** @file engine.h
 * @brief Native single-scattering spectrum simulation and batch execution.
 */
#include <ibeamsim/cross_section.h>
#include <ibeamcore/simulation/simulator.h>
#include <ibeamsim/stopping_power.h>
#include <ibeamsim/straggling.h>
#include <memory>

namespace ibeamsim {
/** @brief Location assigned to an integer channel by the energy calibration. */
enum class CalibrationConvention {
    channel_centers,     ///< Channel i spans polynomial indices i - 0.5 to i + 0.5.
    channel_lower_edges ///< Channel i spans polynomial indices i to i + 1.
};

enum class BatchKernel { automatic, packed, candidate };

/** @brief Physics and detector-response overrides for one measurement. */
struct MeasurementCalculation {
    std::string measurement; ///< Exact label in the experimental setup.
    DetectedProduct detected = DetectedProduct::first; ///< Scattered projectile or target recoil.
    std::shared_ptr<const DifferentialCrossSection> crossSection; ///< Empty uses the calculation-wide provider.
    std::optional<double> pileupResolvingTime; ///< Pair-sum resolving time in seconds. Empty disables pileup.
    CalibrationConvention calibration = CalibrationConvention::channel_centers;
};

/** @brief Models and numerical controls shared by the simulator's measurements. */
struct CalculationSettings {
    /// Omitted labels use the defaults from MeasurementCalculation.
    std::vector<MeasurementCalculation> measurements;
    /// Empty selects zero energy loss for ideal thin-layer calculations. Detector foils require a provider.
    std::shared_ptr<const StoppingPowerProvider> stopping;
    std::size_t channels = 0; ///< Zero sizes to the simulated range. Pair-sum output has 2N - 1 channels.
    double cutoffKeV = 1; ///< Terminate transport and discard outgoing particles at or below this energy.
    double incidentStepKeV = 2; ///< Maximum nominal energy loss per incident brick.
    double outgoingStepKeV = 2; ///< Maximum nominal energy loss per direct outgoing step.
    bool nuclearStopping = false; ///< Include the provider's nuclear energy-loss term.
    bool useRangeTransport = true; ///< Reuse range integrals for outgoing projectiles in thick target layers.
    bool useGaussianLookup = true; ///< Interpolate the Gaussian integral. False uses the analytic error function.
    /// Shared by all measurements and batch workers, unless overridden by a measurement.
    /// Empty selects unscreened Rutherford.
    std::shared_ptr<const DifferentialCrossSection> crossSection;
    StragglingModel straggling = StragglingModel::none;
    /// Required for `chu` and `chu_yang`. Shared read-only by batch workers.
    std::shared_ptr<const StragglingCorrections> stragglingCorrections;
    bool includeElastic = true; ///< Include the elastic spectrum alongside configured reactions.
    BatchKernel batchKernel = BatchKernel::automatic; ///< Use packed transport for straggling with range tables.
};

/** @brief Persistent worker pool that can be shared by independent simulators. */
class IBEAMLAB_API BatchExecutor {
public:
    /** @param workers Total number of worker threads shared across submitted batches. Must be positive. */
    explicit BatchExecutor(std::size_t workers);
    ~BatchExecutor();
    BatchExecutor(const BatchExecutor &) = delete;
    BatchExecutor &operator=(const BatchExecutor &) = delete;
private:
    friend class IBeamEngine;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/** @brief Predict RBS, ERDA, and tabulated two-body reaction spectra for planar samples.
 *
 * Uses nonrelativistic two-body kinematics and single collisions at the
 * nominal detector angle, and isotope-resolved target composition. The calculation
 * includes incoming and outgoing stopping and optional detector foil transport.
 * The Gaussian response combines detector resolution with the propagated beam
 * width and optional electronic straggling. Counts are integrated over channels.
 *
 * Calls on one simulator instance must be serialized by the caller. Separate
 * instances can share a BatchExecutor and immutable cross-section and stopping
 * providers. Cancellation is cooperative and scoped to the simulator instance.
 */
class IBEAMLAB_API IBeamEngine final : public ibeamcore::simulation::Simulator {
public:
    /** @brief Configure the physical models and batch concurrency.
     * @param batchWorkers Maximum number of workers assigned to a batch.
     * @param executor Optional shared pool. When omitted, multiple batch workers
     * create a private pool and a single worker executes on the calling thread.
     */
    explicit IBeamEngine(CalculationSettings, std::size_t batchWorkers = 1,
                            std::shared_ptr<BatchExecutor> executor = {});
    /** @brief Simulate one experiment, reusing the supplied result storage. */
    void simulate(const ibeamcore::Experiment &, ibeamcore::simulation::Result &) override;
    /** @brief Return an owning result for every input, in input order. */
    std::vector<ibeamcore::simulation::Result> simulate_batch(
        std::span<const ibeamcore::Experiment>, ibeamcore::simulation::Progress = {}) override;
    /** @brief Simulate a batch directly into caller-owned result slots.
     *
     * The spans must have equal lengths and remain valid until the call returns.
     * Candidate i writes only to output i. Candidate failures and cancellation
     * are reported in the corresponding result slots. Progress callbacks run
     * serially on an executing thread and receive a completed-candidate count.
     */
    void simulate_batch(std::span<const ibeamcore::Experiment>, std::span<ibeamcore::simulation::Result>,
                        ibeamcore::simulation::Progress = {}) override;
    /** @brief Return the selected models, data sources and numerical settings. */
    std::string provenance() const override;
private:
    CalculationSettings settings_;
    std::size_t batchWorkers_;
    std::shared_ptr<BatchExecutor> executor_;
    RutherfordCrossSection rutherford_;
};
}
