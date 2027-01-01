#pragma once
/** @file engine.h
 * @brief Native single-scattering spectrum simulation and batch execution.
 */
#include <ibeamsim/cross_section.h>
#include <ibeamcore/simulation/simulator.h>
#include <ibeamsim/stopping_power.h>
#include <ibeamsim/straggling.h>
#include <algorithm>
#include <memory>

namespace ibeamsim {
/** @brief Location assigned to an integer channel by the energy calibration. */
enum class CalibrationConvention {
    channel_centers,     ///< Channel i spans polynomial indices i - 0.5 to i + 0.5.
    channel_lower_edges ///< Channel i spans polynomial indices i to i + 1.
};


enum class StepMode { adaptive, fixed };
enum class NuclearStoppingModel { none, tabulated, universal };
enum class GaussianEvaluation { lookup, analytic };
enum class SpectrumAssembly { batched, grouped };
enum class SpectrumReconstruction { gaussian = 1, two_piece_normal, gaussian_mixture };
enum class MicroscopicThirdRate { free_electron, zero };

struct StepSettings {
    StepMode mode = StepMode::adaptive;
    double adaptiveMaxEnergyLossKeV = 12; ///< Nominal energy-loss cap in adaptive mode.
    double fixedEnergyLossKeV = 2; ///< Fixed-mode energy loss per brick or transport grid step.

    double energy_loss_kev() const {
        return mode == StepMode::adaptive ? adaptiveMaxEnergyLossKeV : fixedEnergyLossKeV;
    }
};

struct TransportSettings {
    static constexpr unsigned defaultCumulantPerturbationOrder = 0;
    double cutoffKeV = 10; ///< Minimum energy for incident and outgoing transport.
    StepSettings incident; ///< Selects the collision brick widths.
    StepSettings outgoing{StepMode::adaptive, 32, 2}; ///< Selects ejectile transport through the sample and foil.
    unsigned cumulantPerturbationOrder = defaultCumulantPerturbationOrder;
    unsigned retainedCumulants = 0; ///< Zero selects the count from the detector reconstruction.
    MicroscopicThirdRate microscopicThirdRate = MicroscopicThirdRate::free_electron;
};

struct StoppingSettings {
    std::shared_ptr<const StoppingPowerProvider> electronic; ///< Empty means zero stopping.
    NuclearStoppingModel nuclear = NuclearStoppingModel::none;
};

struct StragglingSettings {
    StragglingModel model = StragglingModel::none; ///< Electronic energy-loss straggling.
    NuclearStragglingModel nuclearModel = NuclearStragglingModel::none; ///< Additional elastic nuclear variance.
    std::shared_ptr<const StragglingCorrections> corrections;
    std::optional<bool> geometrical; ///< Empty enables the model when a finite aperture is specified.
};

enum class SmallAngleScatteringModel { none, amsel, szilagyi };

struct ScatteringSettings {
    SmallAngleScatteringModel smallAngleModel = SmallAngleScatteringModel::none;
    bool dual = false;
};

struct DetectorResponseSettings {
    GaussianEvaluation evaluation = GaussianEvaluation::lookup;
    SpectrumAssembly assembly = SpectrumAssembly::grouped;
    SpectrumReconstruction reconstruction = SpectrumReconstruction::gaussian;
    double groupWidthKeV = 0.; ///< Absolute override. Zero uses the detector FWHM.
    double groupWidthFwhmFraction = .4; ///< Group width as a fraction of the detector FWHM.
    unsigned groupWidthClassesPerOctave = 1; ///< Split each factor-of-two width band into 1 to 3 classes.
};

struct PileupSettings {
    std::optional<double> resolvingTimeS = 4.5e-7; ///< Empty disables pair-sum pileup.
    std::optional<double> pulseRiseTimeS; ///< Selects parabolic pulse integration when supplied.
    bool rejectOverlaps = true; ///< Apply the resolving time as a delay limit in the parabolic model.
    bool applyLiveTimeCorrection = true; ///< Apply the acquisition live fraction in the parabolic model.
};

enum class CrossSectionWeighting { fast, gaussian_analytic, gaussian_lookup };

struct CrossSectionSettings {
    std::shared_ptr<const DifferentialCrossSection> provider; ///< Empty selects Rutherford.
    RutherfordScreening rutherfordScreening = RutherfordScreening::none;
    bool includeElastic = true;
    CrossSectionWeighting weighting = CrossSectionWeighting::fast;
    std::optional<bool> smoothWeighting; ///< Defaults to enabled for Gaussian Lookup.
    bool compileWeightingSchedule = true; ///< Pre-resolve tabulated weighting segments.
    bool interpolateSmoothOutgoing = true; ///< Reuse face transport for smooth weighted intervals.
    double weightingTolerance = 0.; ///< Opt-in normalized tolerance for nominal screened-Rutherford weighting.
    bool reuseRutherfordQuadratics = true; ///< Reuse validated screened-Rutherford polynomials across nearby depth samples.
    double reactionSamplingTolerance = 0.; ///< Opt-in embedded error tolerance for elastic reaction sampling.
};

enum class ApertureShape { circular, rectangular };
enum class DetectorPosition { ibm, cornell, general };

struct DetectorAcceptance {
    ApertureShape beamShape = ApertureShape::circular;
    ApertureShape apertureShape = ApertureShape::circular;
    DetectorPosition position = DetectorPosition::ibm;
    double beamWidthMm = 0., beamHeightMm = 0.;
    double apertureWidthMm = 0., apertureHeightMm = 0.;
    double distanceMm = 30.;
};

/** @brief Physics and detector-response overrides for one measurement. */
struct MeasurementCalculation {
    std::string measurement; ///< Exact label in the experimental setup.
    DetectedProduct detected = DetectedProduct::first; ///< Scattered projectile or target recoil.
    std::shared_ptr<const DifferentialCrossSection> crossSection; ///< Empty uses the calculation-wide provider.
    std::optional<double> pileupResolvingTime; ///< Pair-sum resolving time in seconds. Empty disables pileup.
    CalibrationConvention calibration = CalibrationConvention::channel_centers;
    DetectorAcceptance acceptance;
};

/** @brief Models and numerical controls shared by the simulator's measurements. */
struct CalculationSettings {
    /// Omitted labels use the defaults from MeasurementCalculation.
    std::vector<MeasurementCalculation> measurements;
    TransportSettings transport;
    StoppingSettings stopping;
    StragglingSettings straggling;
    ScatteringSettings scattering;
    DetectorResponseSettings detectorResponse;
    PileupSettings pileup;
    CrossSectionSettings crossSection;
    std::size_t channels = 0; ///< Zero sizes to the simulated range.
    bool requireCrossSectionCoverage = false; ///< Reject active isotopes lacking a usable reaction when elastic is disabled.

    unsigned spectrum_cumulant_order() const {
        if (transport.retainedCumulants)
            return transport.retainedCumulants;
        switch (detectorResponse.reconstruction) {
        case SpectrumReconstruction::two_piece_normal: return 3;
        case SpectrumReconstruction::gaussian_mixture: return 4;
        default: return 2;
        }
    }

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

struct SurfaceEdge {
    std::string label;
    double energyKeV;
    int massNumber = 0;
    bool showForElement = true;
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
 * Single-experiment runs report advisory cross-section diagnostics. For
 * multi-candidate fits, use preflight() to inspect assumptions separately.
 */
class IBEAMLAB_API IBeamEngine final : public ibeamcore::simulation::Simulator {
public:
    /** @brief Configure the physical models and batch concurrency.
     * @param batchWorkers Maximum number of workers assigned to a batch.
     * @param executor Optional shared pool. When omitted, multiple batch workers
     * create a private pool and a single worker executes on the calling thread.
     */
    explicit IBeamEngine(CalculationSettings = {},
                            std::size_t batchWorkers = 1,
                            std::shared_ptr<BatchExecutor> executor = {});
    /// Nominal detector energies for the sample elements placed at the entrance surface.
    std::vector<SurfaceEdge> surface_edges(const ibeamcore::Experiment &) const;
    /// Validate cross-section coverage and report assumptions for the current sample and setup.
    std::vector<CrossSectionDiagnostic> preflight(const ibeamcore::Experiment &) const;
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
    /** @brief Return ordered results, optionally retaining pre-pileup element contributions. */
    std::vector<ibeamcore::simulation::Result> simulate_batch(
        std::span<const ibeamcore::Experiment>, bool save_elemental_spectra);
    /** @brief Write ordered results and optional element contributions into caller-owned slots. */
    void simulate_batch(std::span<const ibeamcore::Experiment>, std::span<ibeamcore::simulation::Result>,
                        bool save_elemental_spectra, ibeamcore::simulation::Progress);
    /** @brief Return the selected models, data sources and numerical settings. */
    std::string provenance() const override;
private:
    bool reportCrossSectionDiagnostics_ = false;
    std::vector<CrossSectionDiagnostic> cross_section_diagnostics(const ibeamcore::Experiment &,
                                                                  bool advisory) const;
    void simulate_candidate(const ibeamcore::Experiment &, ibeamcore::simulation::Result &,
                            bool saveElemental, bool advisoryDiagnostics);
    void simulate_flat_candidate(const ibeamcore::Experiment &, ibeamcore::simulation::Result &,
                                 bool saveElemental, bool porous, bool deferPileup);
    CalculationSettings settings_;
    std::size_t batchWorkers_;
    std::shared_ptr<BatchExecutor> executor_;
    RutherfordCrossSection rutherford_;
};
}
