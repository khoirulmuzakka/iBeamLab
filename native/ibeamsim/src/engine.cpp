#include "cumulant_reaction.h"
#include "detector_response.h"
#include "layer_geometry.h"
#include "multiple_scattering.h"
#include "particle_transport.h"
#include "reaction_lookup.h"
#include "reaction_sampling.h"

#include <ibeamsim/engine.h>
#include <ibeamcore/isotopes.h>
#include <ibeamcore/processing/pileup.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <future>
#include <list>
#include <mutex>
#include <numbers>
#include <numeric>
#include <set>
#include <random>
#include <thread>
#include <unordered_set>
#include <utility>

namespace ibeamsim {
struct BatchExecutor::Impl {
    std::mutex mutex;
    std::condition_variable ready;
    std::list<std::packaged_task<void()>> jobs;
    std::vector<std::jthread> workers;
    bool closing = false;

    explicit Impl(std::size_t count) {
        try {
            for (std::size_t i = 0; i < count; ++i)
                workers.emplace_back([this] { work(); });
        } catch (...) {
            close();
            throw;
        }
    }

    ~Impl() { close(); }

    void close() {
        {
            std::lock_guard lock(mutex);
            closing = true;
        }
        ready.notify_all();
        workers.clear();
    }

    void work() {
        for (;;) {
            std::packaged_task<void()> job;
            {
                std::unique_lock lock(mutex);
                ready.wait(lock, [&] { return closing || !jobs.empty(); });
                if (jobs.empty())
                    return;
                job = std::move(jobs.front());
                jobs.pop_front();
            }
            job();
        }
    }
};

BatchExecutor::BatchExecutor(std::size_t workers) {
    if (workers == 0)
        throw std::invalid_argument("batch executor requires workers");
    impl_ = std::make_unique<Impl>(workers);
}

BatchExecutor::~BatchExecutor() = default;

namespace {
constexpr double degrees = std::numbers::pi / 180;
constexpr double fwhmToSigma = 1 / 2.3548200450309493;
struct FaceArrival {
    double energy = 0;
    double variance = 0;
    double third = 0., fourth = 0.;
};

struct SharedFace {
    std::size_t brick = 0;
    FaceArrival arrival;
};

struct WeightingPlan {
    const reaction_moments::SmoothRegion *region = nullptr;
    bool rutherford = false;
    bool operator==(const WeightingPlan &) const = default;
};

struct WeightedFace {
    std::size_t brick = 0;
    double rate = 0.;
    FaceArrival arrival;
    WeightingPlan plan{};
    bool fromIntegration = false;
    bool fromSmooth = false;
};

struct NativeWeightTrial {
    WeightingPlan plan{};
    std::array<std::optional<reaction_moments::WeightedReaction>, 3> reactions;
    std::array<std::optional<FaceArrival>, 3> arrivals;
    bool active = false;
};

struct TargetIsotope {
    ReactionChannel channel;
    double fraction;
    bool elastic;
    KinematicSolutions atOneKeV;
    std::array<rutherford_screening::Law, 2> rutherfordLaw{};
    mutable std::array<rutherford_screening::QuadraticInterval, 2> rutherfordQuadratics{};
    std::array<double, 2> angularDerivativePerKeV{};
    std::array<double, 2> acceptanceDerivativePerKeV{};
    ibeamcore::Counts *elementCounts = nullptr;
    mutable std::array<SharedFace, 2> rearFaces{};
    mutable CrossSectionCursor crossSectionCursor{};
    std::vector<double> weightingKnots{};
    std::array<reaction_moments::ScheduleCache::Surface *, 2> weightingLookup{};
    mutable std::array<WeightedFace, 2> weightedRearFaces{};
    bool adaptiveSampling = false;
    bool directRutherford = false;
};

using namespace ibeamtransport;
using namespace particle_transport;

struct MaterialPhysics {
    std::vector<ibeamcore::Species> composition;
    double porosity, poreDiameter;

    bool matches(const ibeamcore::Layer &layer) const {
        return porosity == layer.porosityFraction && poreDiameter == layer.poreDiameter &&
               composition == layer.species;
    }
};

struct MaterialTransport {
    Ion ion;
    MaterialPhysics material;
    TransportTable table;
};

struct ProductRanges {
    Ion ion;
    std::size_t steps;
    std::vector<TransportTable *> layers, foil;
    std::vector<double> exitThresholds;
};

struct ExitMaterialRun {
    std::size_t layer;
    double thickness;
};

struct ExitMaterialPath {
    struct LayerLocation {
        std::size_t run;
        double depth;
    };
    std::vector<ExitMaterialRun> runs;
    std::vector<LayerLocation> locations;

    void prepare(std::span<const ibeamcore::Layer> layers) {
        runs.clear();
        locations.clear();
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto &layer = layers[i];
            if (!runs.empty()) {
                const auto &first = layers[runs.back().layer];
                if (first.species == layer.species &&
                    first.porosityFraction == layer.porosityFraction &&
                    first.poreDiameter == layer.poreDiameter) {
                    locations.push_back({runs.size() - 1, runs.back().thickness});
                    runs.back().thickness += layer.thickness;
                    continue;
                }
            }
            locations.push_back({runs.size(), 0.});
            runs.push_back({i, layer.thickness});
        }
    }

    bool combined() const { return runs.size() < locations.size(); }
};

struct DetectorContribution {
    ibeamcore::Counts *destination;
    double mean, variance, yield, third, fourth = 0.;
};

struct DetectorElementShare {
    ibeamcore::Counts *destination;
    double yield;
};

struct DetectorGroupKey {
    double energyBin;
    int widthClass;
    bool operator==(const DetectorGroupKey &) const = default;
};

struct DetectorGroupHash {
    std::size_t operator()(const DetectorGroupKey &key) const {
        return std::hash<double>{}(key.energyBin) ^
               (std::hash<int>{}(key.widthClass) << 2);
    }
};

template <unsigned Order>
struct DetectorGroup {
    DetectorContribution initial;
    double center;
    cumulant_state::MixtureMoments<Order> moments;
    bool mixed = false;
};

// Keep group slots in worker-local storage across spectra. Node allocation
// for each occupied group is expensive when many workers assemble at once.
class DetectorGroupIndex {
    static constexpr std::size_t empty = std::numeric_limits<std::size_t>::max();
    struct Slot {
        DetectorGroupKey key{};
        std::size_t index = empty;
    };
    std::vector<Slot> slots_;
    std::size_t sparseSize_ = 0;
    // Use direct indexing for the common energy and width range. Keep
    // storage bounded per worker and use the sparse index outside it.
    static constexpr std::size_t energyBins = 1024, widthClasses = 12;
    static constexpr auto slabSize = energyBins * widthClasses;
    std::vector<std::uint32_t> dense_;
    std::vector<std::size_t> occupied_;


    Slot &slot_for(const DetectorGroupKey &key) {
        const auto mask = slots_.size() - 1;
        auto index = DetectorGroupHash{}(key) & mask;
        while (slots_[index].index != empty && slots_[index].key != key)
            index = (index + 1) & mask;
        return slots_[index];
    }

public:
    void clear() {
        for (const auto i : occupied_)
            dense_[i] = 0;
        occupied_.clear();
        sparseSize_ = 0;
        for (auto &slot : slots_)
            slot.index = empty;
    }

    std::size_t find_or_add(const DetectorGroupKey &key, std::size_t next) {
        if (key.widthClass >= 0 &&
            key.widthClass < widthClasses && key.energyBin >= 0. && key.energyBin < energyBins &&
            next < std::numeric_limits<std::uint32_t>::max()) {
            const auto i = key.widthClass * energyBins +
                           static_cast<std::size_t>(key.energyBin);
            if (i >= dense_.size())
                dense_.resize(slabSize);
            if (auto &index = dense_[i]; index == 0) {
                occupied_.push_back(i);
                index = static_cast<std::uint32_t>(next + 1);
                return next;
            } else {
                return index - 1;
            }
        }
        if (sparseSize_ >= slots_.size() / 2) {
            std::vector<Slot> larger(std::max(std::size_t{64}, slots_.size() * 2));
            slots_.swap(larger);
            for (const auto &slot : larger)
                if (slot.index != empty)
                    slot_for(slot.key) = slot;
        }
        auto &slot = slot_for(key);
        if (slot.index == empty) {
            slot = {key, next};
            ++sparseSize_;
        }
        return slot.index;
    }
};

struct Workspace {
    std::vector<DetectorContribution> detectorBatch;
    DetectorGroupIndex detectorGroupIndex;
    std::vector<std::vector<DetectorElementShare>> detectorElementShares;
    std::vector<DetectorGroup<2>> detectorGroups2;
    std::vector<DetectorGroup<3>> detectorGroups3;
    std::vector<DetectorGroup<4>> detectorGroups4;
    std::vector<double> edges, pileup, crossSectionBoundaries;
    std::vector<CrossSectionStepInterval> crossSectionIntervals;
    std::vector<double> crossSectionStepCaps;
    std::vector<TargetIsotope> isotopes;
    std::vector<ReactionChannel> channels;
    std::list<MaterialTransport> transportTables;
    std::list<MaterialTransport> recycledTables;
    ExitMaterialPath exitMaterialPath;
    std::vector<TransportTable *> incidentTables;
    std::deque<ProductRanges> productRanges;
    ProductRanges *recentProductRanges = nullptr;
    std::weak_ptr<const StoppingPowerProvider> rangeProvider;
    std::weak_ptr<const StragglingCorrections> rangeCorrections;
    bool rangeHasThird = false, rangeHasFourth = false;
    std::optional<unsigned> rangePerturbationOrder;
    double rangeCutoff = 0, rangeStep = 0;
    bool rangeNuclear = false;
    bool rangeHasVariance = false, rangeHasSkew = false;
    StragglingModel rangeStraggling = StragglingModel::none;
    NuclearStragglingModel rangeNuclearStraggling = NuclearStragglingModel::none;
    ibeamcore::processing::PileupWorkspace pileupWork;
    ibeamcore::processing::ParabolicPileupWorkspace parabolicPileupWork;
    reaction_moments::ScheduleCache reactionLookup;
};

TransportTable *material_table(Workspace &work, Ion ion, const ibeamcore::Layer &material) {
    auto &tables = work.transportTables;
    const auto found = std::find_if(tables.begin(), tables.end(), [&](const MaterialTransport &entry) {
        return entry.ion == ion && entry.material.matches(material);
    });
    if (found != tables.end()) {
        tables.splice(tables.begin(), tables, found);
        return &tables.front().table;
    }
    if (!work.recycledTables.empty()) {
        tables.splice(tables.begin(), work.recycledTables, work.recycledTables.begin());
        auto &entry = tables.front();
        entry.ion = ion;
        entry.material.composition = material.species;
        entry.material.porosity = material.porosityFraction;
        entry.material.poreDiameter = material.poreDiameter;
        auto &table = entry.table;
        table.hasVariance = false;
        table.failedSteps = 0;
        table.maximumEnergy = 0.;
        table.spacing = 0.;
        table.ranges.clear();
        table.stoppingPowers.clear();
        table.varianceIntegral.clear();
        table.thirdIntegral.clear();
        table.fourthIntegral.clear();
        table.perturbation.reset();
        return &table;
    }
    tables.push_front({ion, {material.species, material.porosityFraction, material.poreDiameter}, {}});
    return &tables.front().table;
}

const char *straggling_name(StragglingModel model) {
    switch (model) {
    case StragglingModel::none: return "none";
    case StragglingModel::bohr: return "bohr";
    case StragglingModel::chu: return "chu";
    case StragglingModel::chu_yang: return "chu_yang";
    }
    throw std::invalid_argument("invalid straggling model");
}

struct ScatteringGeometry {
    double inProjection = 0, outProjection = 0, outSlope = 0;
    double cosine = 0, sine = 0;
    using Materials = std::vector<std::vector<multiple_scattering::ElementCoefficient>>;
    struct Ray {
        std::size_t layer = 0, sequence = 0;
        double position = 0.;
        std::vector<double> angularWidths;
    };
    struct IonPaths {
        Materials materials;
        std::array<Ray, 3> rays;
    };
    std::map<int, IonPaths> mixtures;
    IonPaths *recentPaths = nullptr;
    int recentCharge = 0;
    multiple_scattering::AngularPath exitAngles;

    IonPaths &paths(Ion moving, std::span<const ibeamcore::Layer> layers) {
        if (recentPaths && recentCharge == moving.atomicNumber)
            return *recentPaths;
        auto [entry, inserted] = mixtures.try_emplace(moving.atomicNumber);
        auto &result = entry->second;
        if (inserted) {
            result.materials.reserve(layers.size());
            for (const auto &layer : layers)
                result.materials.push_back(multiple_scattering::material_coefficients(moving, layer));
        }
        recentCharge = moving.atomicNumber;
        recentPaths = &result;
        return result;
    }

    std::span<const double> ray_widths(SmallAngleScatteringModel model, Ion moving,
                                       std::span<const ibeamcore::Layer> layers, std::size_t layer,
                                       std::size_t sequence, std::size_t face, double position, double cosOut) {
        auto &geometry = paths(moving, layers);
        auto &ray = geometry.rays[face];
        if (ray.layer != layer || ray.sequence != sequence || ray.position != position) {
            ray.angularWidths.resize(layers.size());
            exitAngles.reset();
            const auto update = [&](std::size_t i, double distance) {
                ray.angularWidths[i] = distance > 0.
                    ? exitAngles.increment(model, geometry.materials[i], 1., distance, true) : 0.;
            };
            if (cosOut > 0) {
                update(layer, position / cosOut);
                for (auto i = layer; i > 0; --i)
                    update(i - 1, layers[i - 1].thickness / cosOut);
            } else {
                update(layer, (layers[layer].thickness - position) / -cosOut);
                for (auto i = layer + 1; i < layers.size(); ++i)
                    update(i, layers[i].thickness / -cosOut);
            }
            ray.layer = layer;
            ray.sequence = sequence;
            ray.position = position;
        }
        return ray.angularWidths;
    }

    double angular_derivative(const ReactionChannel &channel, DetectedProduct detected,
                              double incidentEnergy, double ejectileEnergy) const {
        if (sine == 0.)
            return 0.;
        const bool first = detected == DetectedProduct::first;
        const double ejectileMass = (first ? channel.first : channel.second).massU;
        const double totalMass = channel.first.massU + channel.second.massU;
        const double incomingMomentum = std::sqrt(2 * channel.projectile.massU * incidentEnergy);
        const double outgoingMomentum = std::sqrt(2 * ejectileMass * ejectileEnergy);
        // Differentiate the two-body energy balance along the selected branch.
        // The signed radial momentum distinguishes the two roots.
        const double radialMomentum = outgoingMomentum - incomingMomentum * ejectileMass / totalMass * cosine;
        if (radialMomentum == 0.)
            throw std::domain_error("kinematic turning point requires finite detector acceptance");
        return -incomingMomentum * outgoingMomentum * outgoingMomentum * sine /
               (totalMass * radialMomentum);
    }
};

struct AngularAcceptance {
    double beta, polarSigma, transverseSigma;
    double polarCosineDerivative, transverseCosineDerivative;
    double exitSlope;
    bool usePerturbedRays;
};

double energy_per_scattering_cosine(const ReactionChannel &channel, DetectedProduct detected,
                                    double cosine, double incident, double energy) {
    const double mass = (detected == DetectedProduct::first ? channel.first : channel.second).massU;
    const double total = channel.first.massU + channel.second.massU;
    const double p = std::sqrt(2. * channel.projectile.massU * incident);
    const double q = std::sqrt(2. * mass * energy);
    const double radial = q - p * mass / total * cosine;
    return radial != 0. ? p * q * q / (total * radial) : std::numeric_limits<double>::quiet_NaN();
}

std::optional<AngularAcceptance> angular_acceptance(const DetectorAcceptance &data,
                                                    const ibeamcore::Geometry &geometry) {
    for (double size : {data.beamWidthMm, data.beamHeightMm, data.apertureWidthMm, data.apertureHeightMm})
        if (!(size >= 0.) || !std::isfinite(size))
            throw std::invalid_argument("detector geometry dimensions must be finite and nonnegative");
    const auto height = [](ApertureShape shape, double width, double value) {
        return shape == ApertureShape::circular ? width : value;
    };
    const double apertureHeight = height(data.apertureShape, data.apertureWidthMm, data.apertureHeightMm);
    if (!(data.apertureWidthMm > 0. && apertureHeight > 0.))
        return std::nullopt;
    if (!(data.distanceMm > 0.) || !std::isfinite(data.distanceMm))
        throw std::invalid_argument("detector aperture distance must be finite and positive");

    const double alpha = geometry.incidenceAngle * degrees, beta = geometry.exitAngle * degrees;
    const double theta = geometry.scatteringAngle * degrees;
    const double cosAlpha = std::cos(alpha), cosBeta = std::cos(beta);
    const double sinBeta = std::sin(beta), sinTheta = std::sin(theta);
    const auto shapeSigma = [](ApertureShape shape) {
        // Standard deviation of one coordinate on a uniform disc or rectangle.
        return shape == ApertureShape::circular ? .25 : 1. / std::sqrt(12.);
    };
    const double beam = shapeSigma(data.beamShape) / data.distanceMm;
    const double aperture = shapeSigma(data.apertureShape) / data.distanceMm;
    const double polar = std::hypot(aperture * data.apertureWidthMm,
                                   beam * data.beamWidthMm * cosBeta / cosAlpha);
    const double transverse = std::hypot(aperture * apertureHeight,
        beam * height(data.beamShape, data.beamWidthMm, data.beamHeightMm));
    const double projection = cosBeta * std::cos(theta) + cosAlpha;
    double derivative = std::copysign(sinTheta, projection);
    if (data.position == DetectorPosition::cornell)
        derivative = sinBeta / cosAlpha;
    else if (data.position == DetectorPosition::general && std::abs(sinBeta) > 1e-10)
        derivative = projection / sinBeta;
    derivative = std::clamp(derivative, -sinTheta, sinTheta);
    const double orthogonal = std::sqrt(std::max(0., sinTheta * sinTheta - derivative * derivative));
    if (polar >= std::abs(beta - std::numbers::pi / 2.))
        throw std::invalid_argument("detector acceptance crosses grazing exit; reduce the aperture or move the detector");
    const double slope = -std::tan(beta);
    const bool wide = std::max(polar, transverse) > .075 || std::abs(polar * slope) > .12;
    return AngularAcceptance{beta, polar, transverse, derivative, orthogonal, slope, wide};
}

struct CollisionPath {
    const ibeamcore::Experiment &experiment;
    const ibeamcore::DetectorFoil *foil;
    const DifferentialCrossSection &crossSection;
    DetectedProduct detected;
    RutherfordScreening screening;
    double cosOut, cosLab, detectorSigma, incidentUpper;
    ScatteringGeometry *scattering;
    ibeamcore::Spectrum &output;
    Workspace &work;
    const ibeamcore::Detector &calibration;
    bool straggle, asymmetric, pureRutherford;
    std::size_t rangeSteps;
    double rangeSpacing;
    double detectorGroupWidth;
    double detectorGroupVariance;
    int detectorGroupOctave;
    const ExitMaterialPath *materialPath;
    std::optional<AngularAcceptance> acceptance;
};

void flush_detector(const IBeamEngine &simulator, const CalculationSettings &settings, const CollisionPath &path);

struct BrickFace {
    double depth;
    double energy;
    double variance;
    double third, fourth;
};

struct ReactionPiece {
    BrickFace front, rear;
    std::array<multiple_scattering::Moments, 3> scattering;
};

enum class ReactionSelection { all, adaptive, original };

struct Brick {
    const CollisionPath *path;
    std::size_t layer;
    BrickFace front, rear;
    double exposure;
    bool averageCrossSection;
    std::size_t sequence;
    const std::array<multiple_scattering::Moments, 3> *incidentScattering;
    std::span<const ReactionPiece> pieces{};
    ReactionSelection selection = ReactionSelection::all;

    const ReactionPiece &piece_at(double depth) const {
        const auto piece = std::lower_bound(pieces.begin(), pieces.end(), depth,
            [](const ReactionPiece &item, double position) { return item.rear.depth < position; });
        return piece == pieces.end() ? pieces.back() : *piece;
    }

    BrickFace state_at(double fraction) const {
        const double depth = std::lerp(front.depth, rear.depth, fraction);
        if (pieces.empty())
            return {depth, std::lerp(front.energy, rear.energy, fraction),
                    std::lerp(front.variance, rear.variance, fraction),
                    std::lerp(front.third, rear.third, fraction), std::lerp(front.fourth, rear.fourth, fraction)};
        const auto &piece = piece_at(depth);
        const auto &a = piece.front;
        const auto &b = piece.rear;
        const double position = std::clamp((depth - a.depth) / (b.depth - a.depth), 0., 1.);
        return {depth, std::lerp(a.energy, b.energy, position), std::lerp(a.variance, b.variance, position),
                std::lerp(a.third, b.third, position), std::lerp(a.fourth, b.fourth, position)};
    }

    double center_energy() const { return pieces.empty() ? std::midpoint(front.energy, rear.energy) : energy_at(.5); }
    double energy_at(double fraction) const {
        return pieces.empty() ? std::lerp(front.energy, rear.energy, fraction) : state_at(fraction).energy;
    }

    multiple_scattering::Moments scattering_at(double fraction) const {
        const auto *faces = incidentScattering;
        if (!pieces.empty()) {
            const double depth = std::lerp(front.depth, rear.depth, fraction);
            const auto &piece = piece_at(depth);
            faces = &piece.scattering;
            fraction = std::clamp((depth - piece.front.depth) / (piece.rear.depth - piece.front.depth), 0., 1.);
        }
        const unsigned left = fraction < .5 ? 0 : 1;
        const double blend = 2. * fraction - left;
        const auto &a = (*faces)[left], &b = (*faces)[left + 1];
        return {std::lerp(a.angleVariance, b.angleVariance, blend),
                std::lerp(a.energyVariance, b.energyVariance, blend),
                std::lerp(a.covariance, b.covariance, blend),
                std::lerp(a.angleSensitivity, b.angleSensitivity, blend),
                std::lerp(a.energySensitivity, b.energySensitivity, blend)};
    }
};

void apply_measurement_pileup(const CalculationSettings &settings,
                              const ibeamcore::Measurement &measurement,
                              ibeamcore::Counts &counts, Workspace &work) {
    auto time = settings.pileup.resolvingTimeS;
    for (const auto &option : settings.measurements)
        if (option.measurement == measurement.label && option.pileupResolvingTime)
            time = option.pileupResolvingTime;
    if (settings.pileup.pulseRiseTimeS) {
        work.pileup.resize(2 * counts.size());
        const auto &acquisition = measurement.acquisition;
        ibeamcore::processing::apply_parabolic_pileup(counts, work.pileup, acquisition.realTime,
            settings.pileup.applyLiveTimeCorrection ? acquisition.liveTime : acquisition.realTime,
            *settings.pileup.pulseRiseTimeS, settings.pileup.rejectOverlaps ? time : std::nullopt,
            work.parabolicPileupWork);
        work.pileup.swap(counts);
    } else if (time && (measurement.acquisition.realTime != 0. || measurement.acquisition.liveTime != 0.)) {
        work.pileup.resize(2 * counts.size() - 1);
        ibeamcore::processing::apply_pileup(counts, work.pileup, measurement.acquisition.realTime,
                                          measurement.acquisition.liveTime, *time, work.pileupWork);
        work.pileup.swap(counts);
    }
}

template <bool porous, bool scatter>
void simulate_measurement(const IBeamEngine &simulator, const CalculationSettings &settings,
               const DifferentialCrossSection &defaultCrossSection, const ibeamcore::Experiment &experiment,
               const ibeamcore::Measurement &measurement, ibeamcore::Spectrum &output, Workspace &work,
               ibeamcore::simulation::Result &result, double &probedDepth,
               bool saveElemental, bool deferPileup, auto &&renderBrick) {
    if (simulator.stopped())
        throw std::runtime_error("simulation cancelled");
    const auto configuration = std::find_if(settings.measurements.begin(), settings.measurements.end(),
        [&](const auto &item) { return item.measurement == measurement.label; });
    const auto detected = configuration == settings.measurements.end()
                              ? DetectedProduct::first : configuration->detected;
    const auto &crossSectionOwner =
        configuration != settings.measurements.end() && configuration->crossSection
            ? configuration->crossSection : settings.crossSection.provider;
    const DifferentialCrossSection &crossSection = crossSectionOwner ? *crossSectionOwner : defaultCrossSection;
    const bool asymmetric = settings.spectrum_cumulant_order() >= 3;
    const bool electronicSkew = has_electronic_skew(settings);
    const bool lookupWeighting = settings.crossSection.weighting == CrossSectionWeighting::gaussian_lookup;
    const bool accurateWeighting = settings.crossSection.weighting != CrossSectionWeighting::fast;
    const bool smoothWeighting = settings.crossSection.smoothWeighting.value_or(lookupWeighting);
    const bool pureRutherford = settings.crossSection.rutherfordScreening != RutherfordScreening::universal &&
                                dynamic_cast<const RutherfordCrossSection *>(&crossSection);
    const bool rutherfordFallback = pureRutherford || dynamic_cast<const R33CrossSection *>(&crossSection);
    const bool prepareWeighting = accurateWeighting && !pureRutherford &&
        (settings.crossSection.compileWeightingSchedule || smoothWeighting);
    if (prepareWeighting)
        work.reactionLookup.prepare(crossSectionOwner);
    const auto foil = std::find_if(experiment.sample.foils.begin(), experiment.sample.foils.end(),
        [&](const auto &item) { return item.measurement == measurement.label; });
    if (foil != experiment.sample.foils.end() && !settings.stopping.electronic)
        throw std::invalid_argument("detector foil requires stopping power");

    const auto projectile = ion(measurement.beam.particle);
    const double exposure = measurement.acquisition.effective_particles_sr();
    const auto &geometry = measurement.detector.geometry;
    const double cosIn = std::cos(geometry.incidenceAngle * degrees);
    const double cosOut = std::cos(geometry.exitAngle * degrees);
    const double cosLab = std::cos(geometry.scatteringAngle * degrees);
    if (std::abs(cosOut) < 1e-12)
        throw std::invalid_argument("grazing exit through planar layers");
    output.measurement = measurement.label;
    output.counts.resize(std::max(std::size_t{1}, settings.channels));
    std::fill(output.counts.begin(), output.counts.end(), 0);
    work.edges.resize(output.counts.size() + 1);
    auto calibration = measurement.detector;
    if (configuration != settings.measurements.end() &&
        configuration->calibration == CalibrationConvention::channel_lower_edges) {
        calibration.calibrationOffset += calibration.calibrationLinear / 2 +
                                         calibration.calibrationQuadratic / 4;
        calibration.calibrationLinear += calibration.calibrationQuadratic;
    }
    ibeamcore::channel_edges(calibration, work.edges);

    double energy = measurement.beam.energy;
    const bool accurate = accurateWeighting;
    const bool straggle = has_straggling(settings) || porous || measurement.beam.spread > 0.;
    const double incidentUpper = measurement.beam.spread == 0.
        ? measurement.beam.energy : std::numeric_limits<double>::infinity();
    const double beamSigma = fwhmToSigma * measurement.beam.spread;
    const double detectorSigma = fwhmToSigma * measurement.detector.resolution;
    double incomingVariance = beamSigma * beamSigma;
    double incomingThird = 0., incomingFourth = 0.;
    const auto &layers = experiment.sample.layers;
    const auto firstElement = result.elemental_spectra.size();
    if (saveElemental) {
        for (const auto &layer : layers) {
            if (layer.thickness == 0)
                continue;
            for (const auto &species : layer.species)
                if (species.concentration > 0 &&
                    !result.get_elemental_spectrum(measurement.label, species.element))
                    result.elemental_spectra.push_back({measurement.label, species.element, {}});
        }
    }
    auto elements = std::span(result.elemental_spectra).subspan(firstElement);
    work.detectorBatch.clear();
    work.detectorGroupIndex.clear();
    work.detectorElementShares.clear();
    work.detectorGroups2.clear();
    work.detectorGroups3.clear();
    work.detectorGroups4.clear();
    double completedDepth = 0;
    const auto scatteringModel = settings.scattering.smallAngleModel;
    std::optional<multiple_scattering::AngularPath> incidentAngles;
    std::optional<ScatteringGeometry> scatteringGeometry;
    if constexpr (scatter) {
        incidentAngles.emplace();
        scatteringGeometry.emplace();
        auto &scatteringPath = *scatteringGeometry;
        scatteringPath.cosine = cosLab;
        scatteringPath.sine = std::sqrt(std::max(0., 1. - cosLab * cosLab));
        scatteringPath.inProjection =
            multiple_scattering::angle_projection(cosIn, -cosOut, cosLab, scatteringPath.sine);
        scatteringPath.outProjection =
            multiple_scattering::angle_projection(-cosOut, cosIn, cosLab, scatteringPath.sine);
        scatteringPath.outSlope = multiple_scattering::normal_slope(-cosOut);
    }
    multiple_scattering::Moments incidentScattering;
    const double incidentSlope = scatter ? multiple_scattering::normal_slope(cosIn) : 0.;
    const bool varianceRanges = straggle && settings.transport.cutoffKeV > 0;
    const bool reuseRanges = settings.stopping.electronic && (!straggle || varianceRanges);
    // Variance uses the integral of G/S^3, which can vary more rapidly than 1/S.
    const double rangeSpacing = std::min({straggle ? 4. : 8., settings.transport.incident.energy_loss_kev(),
                                          settings.transport.outgoing.energy_loss_kev()});
    std::size_t rangeSteps = 0;
    if (reuseRanges) {
        const auto perturbationOrder = straggle
            ? std::optional{settings.transport.cumulantPerturbationOrder} : std::nullopt;
        const double gridSteps = std::ceil((energy - settings.transport.cutoffKeV) / rangeSpacing);
        if (gridSteps >= 1 && gridSteps <= 65536)
            rangeSteps = static_cast<std::size_t>(gridSteps);
        if (rangeSteps && perturbationOrder && *perturbationOrder >= 65536)
            throw std::invalid_argument("cumulant perturbation order exceeds the available transport grid");
        if (rangeSteps && perturbationOrder)
            rangeSteps = std::max(rangeSteps, static_cast<std::size_t>(*perturbationOrder) + 1);
        const auto sameOwner = [](const auto &a, const auto &b) {
            return !a.owner_before(b) && !b.owner_before(a);
        };
        const bool sameProvider = sameOwner(work.rangeProvider, settings.stopping.electronic);
        const bool sameCorrections = sameOwner(work.rangeCorrections, settings.straggling.corrections);
        const bool samePhysics = sameProvider &&
            work.rangePerturbationOrder == perturbationOrder &&
            work.rangeHasThird == asymmetric &&
            work.rangeHasFourth == carries_fourth(settings) &&
            work.rangeCutoff == settings.transport.cutoffKeV &&
            work.rangeStep == rangeSpacing && work.rangeHasVariance == straggle && work.rangeHasSkew == electronicSkew && work.rangeNuclear == (settings.stopping.nuclear == NuclearStoppingModel::tabulated) &&
            work.rangeStraggling == settings.straggling.model &&
            work.rangeNuclearStraggling == settings.straggling.nuclearModel &&
            sameCorrections;
        work.productRanges.clear();
        work.recentProductRanges = nullptr;
        work.incidentTables.clear();
        if (!samePhysics) {
            work.transportTables.clear();
            work.recycledTables.clear();
        }
        // Keep recently used material tables between candidates. During a
        // measurement the table addresses stay valid for all product plans.
        while (work.transportTables.size() > 32) {
            if (work.recycledTables.size() < 8)
                work.recycledTables.splice(work.recycledTables.begin(), work.transportTables,
                                           std::prev(work.transportTables.end()));
            else
                work.transportTables.pop_back();
        }
        work.incidentTables.resize(layers.size());
        if (!sameProvider)
            work.rangeProvider = settings.stopping.electronic;
        work.rangePerturbationOrder = perturbationOrder;
        work.rangeHasThird = asymmetric;
        work.rangeHasFourth = carries_fourth(settings);
        work.rangeCutoff = settings.transport.cutoffKeV;
        work.rangeStep = rangeSpacing;
        work.rangeHasVariance = straggle;
        work.rangeHasSkew = electronicSkew;
        work.rangeNuclear = settings.stopping.nuclear == NuclearStoppingModel::tabulated;
        work.rangeStraggling = settings.straggling.model;
        work.rangeNuclearStraggling = settings.straggling.nuclearModel;
        if (!sameCorrections)
            work.rangeCorrections = settings.straggling.corrections;
    }
    const ExitMaterialPath *materialPath = nullptr;
    if constexpr (!scatter) {
        if (rangeSteps && layers.size() > 1) {
            work.exitMaterialPath.prepare(layers);
            if (work.exitMaterialPath.combined())
                materialPath = &work.exitMaterialPath;
        }
    }
    const auto acceptance = settings.straggling.geometrical.value_or(true) &&
                            configuration != settings.measurements.end()
        ? angular_acceptance(configuration->acceptance, geometry) : std::nullopt;
    const auto &response = settings.detectorResponse;
    const double detectorGroupWidth = response.groupWidthKeV > 0. ? response.groupWidthKeV
        : response.groupWidthFwhmFraction * measurement.detector.resolution;
    // An elastic projectile cannot enter any foil above the incident upper
    // bound. A single foil that stops that bound excludes the entire branch.
    bool foilStopsElastic = false;
    if (rangeSteps && settings.crossSection.includeElastic && detected == DetectedProduct::first &&
        foil != experiment.sample.foils.end() && std::isfinite(incidentUpper)) {
        const double cutoff = settings.transport.cutoffKeV;
        const double cosine = std::cos(foil->incidenceAngle * degrees);
        for (const auto &filter : foil->layers) {
            if (!(filter.thickness > 0.) || !(cosine > 0.))
                continue;
            auto *table = material_table(work, projectile, filter);
            if (incidentUpper > table->maximumEnergy)
                build_ranges(*table, simulator, settings, projectile, filter, rangeSteps, rangeSpacing, straggle);
            if (!table->ranges.empty() && incidentUpper <= table->maximumEnergy &&
                filter.thickness / cosine >= interpolate(table->ranges, range_point(*table, cutoff, incidentUpper))) {
                foilStopsElastic = true;
                break;
            }
        }
    }
    const CollisionPath path{experiment, foil == experiment.sample.foils.end() ? nullptr : &*foil,
                             crossSection, detected, settings.crossSection.rutherfordScreening,
                             cosOut, cosLab, detectorSigma, incidentUpper, scatter ? &*scatteringGeometry : nullptr, output, work, calibration,
                             straggle, asymmetric, pureRutherford, rangeSteps, rangeSpacing, detectorGroupWidth,
                             detectorGroupWidth * detectorGroupWidth,
                             detectorGroupWidth > 0. ? std::ilogb(detectorGroupWidth) : 0, materialPath, acceptance};
    for (std::size_t i = 0; i < layers.size() && energy > settings.transport.cutoffKeV; ++i) {
        const auto &layer = layers[i];
        const auto coefficients = [&]() -> std::span<const multiple_scattering::ElementCoefficient> {
            if constexpr (scatter)
                return scatteringGeometry->paths(projectile, layers).materials[i];
            return {};
        }();
        if (layer.thickness == 0)
            continue;
        work.isotopes.clear();
        work.crossSectionBoundaries.clear();
        const bool adaptive = settings.transport.incident.mode == StepMode::adaptive;
        work.crossSectionIntervals.clear();
        double maximumK = 0;
        bool nonelastic = false;
        const double incomingRate = constant_variance_rate(settings, layer, projectile);
        const double thirdRate = electronicSkew ? electronic_third_loss_per_energy(layer, projectile) : 0.;
        const double poreRate = porous ? layer_geometry::pore_path_variance_rate(layer) : 0.;
        const auto addPoreVariance = [&](double energyKeV, double pathLength) {
            if (poreRate == 0.)
                return 0.;
            const double power = stopping(settings, projectile, layer, energyKeV);
            return power * power * poreRate * pathLength;
        };
        for (const auto &species : layer.species) {
            if (species.concentration == 0)
                continue;
            ibeamcore::Counts *elementCounts = nullptr;
            if (saveElemental) {
                const auto element = std::find_if(elements.begin(), elements.end(),
                    [&](const auto &item) { return item.element == species.element; });
                elementCounts = &element->counts;
            }
            for (const auto &isotope : ibeamcore::resolved_isotopes(species)) {
                if (isotope.fraction == 0)
                    continue;
                const auto particle = ion(species.element, isotope.massNumber);
                work.channels.clear();
                if (settings.crossSection.includeElastic)
                    work.channels.push_back({projectile, particle, projectile, particle});
                crossSection.append_reactions(projectile, particle, detected, cosLab, work.channels);
                for (const auto &channel : work.channels) {
                    // Elastic branch energies scale linearly with incoming energy.
                    TargetIsotope target{channel, species.concentration * isotope.fraction,
                                         channel.elastic(), {}, {}};
                    target.elementCounts = elementCounts;
                    if (target.elastic && foilStopsElastic)
                        continue;
                    if (target.elastic)
                        target.atOneKeV = two_body(channel, detected, 1, cosLab);
                    const auto boundaryCount = work.crossSectionBoundaries.size();
                    crossSection.append_energy_boundaries(channel, detected, cosLab,
                                                          work.crossSectionBoundaries);
                    target.directRutherford = target.elastic && rutherfordFallback &&
                        boundaryCount == work.crossSectionBoundaries.size();
                    if (adaptive) {
                        crossSection.append_step_intervals(channel, detected, cosLab,
                                                           work.crossSectionIntervals);
                        nonelastic |= !target.elastic;
                    }
                    for (unsigned j = 0; j < target.atOneKeV.size; ++j) {
                        maximumK = std::max(maximumK, target.atOneKeV.values[j].energyKeV);
                        if (accurateWeighting || target.directRutherford)
                            target.rutherfordLaw[j] = rutherford_screening::compile(
                                {channel, detected, 1., cosLab, target.atOneKeV.values[j], target.atOneKeV.size, path.screening});
                        if constexpr (scatter)
                            target.angularDerivativePerKeV[j] =
                                scatteringGeometry->angular_derivative(channel, detected, 1., target.atOneKeV.values[j].energyKeV);
                        if (path.acceptance && !path.acceptance->usePerturbedRays)
                            target.acceptanceDerivativePerKeV[j] = energy_per_scattering_cosine(
                                channel, detected, cosLab, 1., target.atOneKeV.values[j].energyKeV);
                    }
                    if (prepareWeighting) {
                        const CrossSectionQuery query{channel, detected, 0., cosLab, {}, 0, path.screening};
                        const auto branches = target.elastic ? target.atOneKeV.size : (cosLab <= 0. ? 1u : 2u);
                        for (unsigned branch = 0; branch < branches; ++branch)
                            target.weightingLookup[branch] = &work.reactionLookup.surface(
                                query, branch, settings.transport.cutoffKeV, crossSection,
                                settings.crossSection.compileWeightingSchedule,smoothWeighting);
                    } else if (accurate && !pureRutherford) {
                        auto &knots = target.weightingKnots;
                        crossSection.append_weighting_knots(channel, detected, cosLab, knots);
                        reaction_moments::append_kinematic_thresholds(channel, detected, cosLab, knots);
                        std::sort(knots.begin(), knots.end());
                        knots.erase(std::unique(knots.begin(), knots.end()), knots.end());
                    }
                    if (settings.crossSection.reactionSamplingTolerance > 0. && target.elastic &&
                        target.atOneKeV.size > 0) {
                        target.adaptiveSampling = path.pureRutherford;
                        if (!target.adaptiveSampling) {
                            target.adaptiveSampling = true;
                            for (unsigned branch = 0; branch < target.atOneKeV.size; ++branch) {
                                const auto *surface = target.weightingLookup[branch];
                                if (!surface || surface->schedule.empty() ||
                                    !std::ranges::all_of(surface->schedule, [](const auto &segment) {
                                        using Rule = reaction_moments::SegmentRule;
                                        return segment.rule == Rule::rutherford || segment.rule == Rule::zero;
                                    })) {
                                    target.adaptiveSampling = false;
                                    break;
                                }
                            }
                        }
                    }
                    work.isotopes.push_back(std::move(target));
                }
            }
        }
        const bool integrateCrossSection = adaptive;
        if (integrateCrossSection)
            std::erase_if(work.crossSectionIntervals, [](const CrossSectionStepInterval &interval) {
                return interval.fractionalChange < 0.20;
            });
        for (const auto &interval : work.crossSectionIntervals) {
            work.crossSectionBoundaries.push_back(interval.minimumKeV);
            work.crossSectionBoundaries.push_back(interval.maximumKeV);
        }
        const double nominalStep = settings.transport.incident.energy_loss_kev();
        auto &boundaries = work.crossSectionBoundaries;
        std::sort(boundaries.begin(), boundaries.end());
        boundaries.erase(std::unique(boundaries.begin(), boundaries.end()), boundaries.end());
        auto &caps = work.crossSectionStepCaps;
        if (!work.crossSectionIntervals.empty()) {
            caps.assign(boundaries.size(), std::numeric_limits<double>::infinity());
            for (const auto &interval : work.crossSectionIntervals) {
                const auto first = std::upper_bound(boundaries.begin(), boundaries.end(), interval.minimumKeV);
                const auto last = std::upper_bound(first, boundaries.end(), interval.maximumKeV);
                for (auto it = first; it != last; ++it) {
                    const auto index = static_cast<std::size_t>(it - boundaries.begin());
                    caps[index] = std::min(caps[index], interval.stepKeV);
                }
            }
        } else {
            caps.clear();
        }
        const double exitGeometryRatio = cosIn / cosOut;
        // Retain depth sampling when a thin layer spans less than the nominal energy step.
        const double maxBrickPath = adaptive
            ? layer.thickness / (8 * cosIn) : layer.thickness / cosIn;
        std::size_t sequence = 0;
        auto next = std::lower_bound(boundaries.begin(), boundaries.end(), energy);
        double depth = 0;
        double incomingPower = stopping(settings, projectile, layer, energy);
        TransportTable *table = nullptr;
        if (rangeSteps) {
            auto *&slot = work.incidentTables[i];
            if (!slot)
                slot = material_table(work, projectile, layer);
            if (energy > slot->maximumEnergy)
                build_ranges(*slot, simulator, settings, projectile, layer, rangeSteps, rangeSpacing, straggle);
            if (!slot->ranges.empty() && energy <= slot->maximumEnergy)
                table = slot;
        }
        // Keep the layer-entry form of q to avoid subtracting two cumulative
        // integrals when the layer is thin.
        const double cutoff = settings.transport.cutoffKeV;
        const auto entry = table ? range_point(*table, cutoff, energy) : RangePoint{};
        const auto perturbation = table ? table->perturbation : nullptr;
        const auto preparedEntrance = perturbation
            ? std::optional{perturbation->prepare({energy, incomingVariance, incomingThird, incomingFourth})}
            : std::nullopt;
        const double normalizedEntryVariance = [&] {
            if (!table || !straggle)
                return 0.;
            const double power = interpolate(table->stoppingPowers, entry);
            return incomingVariance / (power * power);
        }();
        const double normalizedEntryThird = table && asymmetric
            ? incomingThird / cube(interpolate(table->stoppingPowers, entry)) : 0.;
        const double fourthRate = carries_fourth(settings) && electronicSkew
            ? electronic_fourth_loss_per_energy_squared(layer, projectile) : 0.;
        const double normalizedEntryFourth = [&] {
            if (!table || table->fourthIntegral.empty())
                return 0.;
            const double power = interpolate(table->stoppingPowers, entry);
            return incomingFourth / (power * power * power * power);
        }();
        const bool adaptiveReactions = table && accurate && cosOut > 0. && !path.foil &&
            detected == DetectedProduct::first && detectorSigma > 0. &&
            settings.crossSection.reactionSamplingTolerance > 0. &&
            std::ranges::any_of(work.isotopes, &TargetIsotope::adaptiveSampling);
        const bool hasOriginal = adaptiveReactions && std::ranges::any_of(work.isotopes,
            [](const TargetIsotope &target) { return !target.adaptiveSampling; });
        std::array<ReactionPiece, 8> pending;
        std::size_t pendingCount = 0, elasticSequence = 0;
        double pendingExposure = 0.;
        const auto flushReactions = [&] {
            if (pendingCount == 0)
                return;
            renderBrick(Brick{&path, i, pending.front().front, pending[pendingCount - 1].rear, pendingExposure,
                integrateCrossSection, ++elasticSequence, scatter ? &pending.front().scattering : nullptr,
                pendingCount > 1 ? std::span<const ReactionPiece>(pending.data(), pendingCount)
                                 : std::span<const ReactionPiece>{}, ReactionSelection::adaptive});
            pendingCount = 0;
            pendingExposure = 0.;
        };
        double faceEnergy = energy;
        for (; depth < layer.thickness && energy > settings.transport.cutoffKeV;) {
            if (simulator.stopped())
                throw std::runtime_error("simulation cancelled");
            double stepKeV = nominalStep;
            if (adaptive) {
                // Approximate dE_det/dE_in using elastic kinematics and the
                // ratio of outgoing to incoming path lengths in this layer.
                const double k = nonelastic ? std::max(maximumK, 1.) : maximumK;
                const double slope = k + std::abs(exitGeometryRatio);
                const double sigma = std::sqrt(detectorSigma * detectorSigma +
                                               k * k * incomingVariance);
                stepKeV = sigma > 0
                    ? std::min(settings.transport.incident.energy_loss_kev(), sigma / (fwhmToSigma * slope) * 0.9)
                    : std::min(settings.transport.incident.energy_loss_kev(), 2.);
            }
            while (next != boundaries.begin() && *(next - 1) >= energy)
                --next;
            if (adaptive) {
                // Rutherford rises as E^-2 at low energy.
                stepKeV = std::min(stepKeV, energy * 0.025);
                if (!caps.empty() && next != boundaries.end())
                    stepKeV = std::min(stepKeV, caps[static_cast<std::size_t>(next - boundaries.begin())]);
            }
            const double remainingPath = (layer.thickness - depth) / cosIn;
            const double power = incomingPower;
            double boundary = settings.transport.cutoffKeV;
            if (next != boundaries.begin())
                boundary = std::max(boundary, *(next - 1));
            double distance, end;
            RangePoint final{};
            if (table) {
                const auto initial = range_point(*table, cutoff, energy);
                end = std::max(boundary, energy - stepKeV);
                final = range_point(*table, cutoff, end);
                distance = integral_difference(table->ranges, initial, final);
                const double limit = std::min(maxBrickPath, remainingPath);
                if (distance > limit) {
                    distance = limit;
                    const double remainingRange = std::max(0., interpolate(table->ranges, initial) - distance);
                    final = inverse_range(*table, remainingRange, initial.index);
                    end = range_energy(*table, cutoff, final);
                }
            } else {
                distance = step_width(stepKeV, energy, power, std::min(maxBrickPath, remainingPath));
                const auto energy_after = [&](double path) {
                    return advance(settings, projectile, layer, energy, power, path);
                };
                end = energy_after(distance);
                if (boundary > end) {
                    // End the brick at the cutoff or the nearest cross-section boundary.
                    double lo = 0., hi = distance, top = energy, bottom = end;
                    for (int iteration = 0; iteration < 60; ++iteration) {
                        // Use the bracketed secant on the smooth stopping curve,
                        // then retain a full bisection fallback for difficult brackets.
                        distance = iteration >= 12 ? std::midpoint(lo, hi)
                            : std::lerp(lo, hi, (top - boundary) / (top - bottom));
                        const double trial = energy_after(distance);
                        if (std::abs(trial - boundary) <= 1e-10)
                            break;
                        if (trial > boundary) {
                            lo = distance;
                            top = trial;
                        } else {
                            hi = distance;
                            bottom = trial;
                        }
                    }
                    end = boundary;
                }
            }
            const double width = cosIn * distance;
            if (depth + width == depth)
                throw std::runtime_error("incoming transport step is too small");
            const double endDepth = std::min(layer.thickness, depth + width);
            const bool aboveCutoff = end > settings.transport.cutoffKeV;
            double endVariance = incomingVariance;
            double endThird = incomingThird, endFourth = incomingFourth;
            double endFaceEnergy = end;
            if (table && straggle) {
                incomingPower = interpolate(table->stoppingPowers, final);
                endVariance = incomingPower * incomingPower *
                    (normalizedEntryVariance + std::max(0., integral_difference(table->varianceIntegral, entry, final)));
                if (asymmetric)
                    endThird = cube(incomingPower) *
                        (normalizedEntryThird - (table->thirdIntegral.empty()
                            ? 0. : integral_difference(table->thirdIntegral, entry, final)));
                if (!table->fourthIntegral.empty()) {
                    const double power2 = incomingPower * incomingPower;
                    endFourth = power2 * power2 *
                        (normalizedEntryFourth + integral_difference(table->fourthIntegral, entry, final));
                }
                if (aboveCutoff && preparedEntrance) {
                    const auto moments = perturbation->between(*preparedEntrance, end);
                    if (usable_perturbation(moments)) {
                        endVariance = moments.variance;
                        endThird = moments.third;
                        endFourth = moments.fourth;
                        endFaceEnergy = std::clamp(moments.mean, cutoff, faceEnergy);
                    }
                }
            } else if (!table && aboveCutoff) {
                if (endDepth < layer.thickness || (straggle && power > 0.))
                    incomingPower = stopping(settings, projectile, layer, end);
                if (straggle)
                    endVariance = propagated_variance(settings, projectile, layer, incomingVariance,
                        power, energy, end, distance, incomingRate, incomingPower) + addPoreVariance(end, distance);
                if (asymmetric)
                    endThird = propagate_third(incomingThird, thirdRate, energy, end, distance, power, incomingPower);
                if (carries_fourth(settings)) {
                    const double ratio = power > 0. ? incomingPower / power : 1.;
                    const double mid = std::midpoint(energy, end);
                    endFourth = ratio * ratio * ratio * ratio * incomingFourth + fourthRate * mid * mid * distance;
                }
            }

            std::array<multiple_scattering::Moments, 3> faceScattering;
            if constexpr (scatter) {
                faceScattering[0] = incidentScattering;
                faceScattering[1] = incidentScattering;
                const auto advanceScattering = [&](multiple_scattering::Moments &moments,
                                                   double destination, double pathLength, bool accumulate) {
                    const double increment = incidentAngles->increment(scatteringModel,
                        coefficients, energy * destination, pathLength, accumulate);
                    if (incidentSlope == 0.) {
                        // At normal incidence the path length has no first-order angle derivative.
                        moments.angleVariance += increment;
                    } else {
                        const double finalPower = stopping(settings, projectile, layer, destination);
                        moments.advance(increment, finalPower * pathLength * incidentSlope,
                                        power > 0 ? finalPower / power : 1.);
                    }
                };
                advanceScattering(faceScattering[1], std::midpoint(energy, end), distance / 2, false);
                if (end > 0.)
                    advanceScattering(incidentScattering, end, distance, true);
                faceScattering[2] = incidentScattering;
            }
            const BrickFace front{depth, faceEnergy, incomingVariance, incomingThird, incomingFourth};
            const BrickFace rear{endDepth, endFaceEnergy, endVariance, endThird, endFourth};
            ++sequence;
            if (!adaptiveReactions || hasOriginal)
                renderBrick(Brick{&path, i, front, rear, exposure * distance, integrateCrossSection, sequence,
                    scatter ? &faceScattering : nullptr, {},
                    adaptiveReactions ? ReactionSelection::original : ReactionSelection::all});
            if (adaptiveReactions) {
                const bool sharp = !caps.empty() && next != boundaries.end() &&
                                   std::isfinite(caps[static_cast<std::size_t>(next - boundaries.begin())]);
                if (sharp)
                    flushReactions();
                pending[pendingCount++] = {front, rear, faceScattering};
                pendingExposure += exposure * distance;
                if (sharp || pendingCount == pending.size() || end <= boundary)
                    flushReactions();
            }

            depth = endDepth;
            incomingVariance = endVariance;
            incomingThird = endThird;
            incomingFourth = endFourth;
            faceEnergy = endFaceEnergy;
            energy = end;
        }
        flushReactions();
        energy = faceEnergy;
        completedDepth += depth;
    }
    flush_detector(simulator, settings, path);
    probedDepth = completedDepth;
    for (auto &element : elements) {
        element.counts.resize(output.counts.size());
    }
    if (!deferPileup)
        apply_measurement_pileup(settings, measurement, output.counts, work);
}

struct Ejectile {
    const Brick *brick;
    const TargetIsotope *target;
    KinematicSolution solution;
    unsigned branch;
    double xs = 0;
};

double brick_cross_section(const Brick &brick, const TargetIsotope &target, const CrossSectionQuery &query) {
    const auto &provider = brick.path->crossSection;
    return brick.averageCrossSection && brick.front.energy > brick.rear.energy
        ? provider.ordered_mb_per_sr(query, brick.rear.energy, brick.front.energy, target.crossSectionCursor)
        : provider.ordered_mb_per_sr(query, query.energyKeV, query.energyKeV, target.crossSectionCursor);
}

void visit_ejectiles(const Brick &brick, auto &&visit) {
    const auto &path = *brick.path;
    for (const auto &target : path.work.isotopes) {
        const auto solutions = target.elastic ? target.atOneKeV :
            two_body(target.channel, path.detected, brick.center_energy(), path.cosLab);
        for (unsigned branch = 0; branch < solutions.size; ++branch) {
            const auto solution = solutions.values[branch];
            const double xs = target.elastic ? 0. : brick_cross_section(brick, target,
                {target.channel, path.detected, brick.center_energy(), path.cosLab, solution, solutions.size, path.screening});
            if (!target.elastic && xs == 0)
                continue;
            visit(Ejectile{&brick, &target, solution, branch, xs});
        }
    }
}

double ejectile_cross_section(const Ejectile &job) {
    double xs = job.xs;
    if (job.target->elastic) {
        const auto &path = *job.brick->path;
        const auto &brick = *job.brick;
        const double center = brick.center_energy();
        const auto &law = job.target->rutherfordLaw[job.branch];
        if (job.target->directRutherford && law) {
            const double lo = brick.rear.energy, hi = brick.front.energy;
            if (!brick.averageCrossSection || !(hi > lo && lo > 0.)) {
                xs = law(center);
            } else if (law.screening == RutherfordScreening::none) {
                xs = law.normalization / lo / hi;
            } else {
                const double midpoint = std::midpoint(lo, hi);
                const double offset = (hi - lo) * std::sqrt(3. / 5.) / 2.;
                xs = (5. * (law(midpoint - offset) + law(midpoint + offset)) + 8. * law(midpoint)) / 18.;
            }
        } else {
            auto solution = job.solution;
            solution.energyKeV *= center;
            xs = brick_cross_section(brick, *job.target, {job.target->channel, path.detected, center,
                                        path.cosLab, solution, job.target->atOneKeV.size, path.screening});
        }
    }
    if (!(xs >= 0) || !std::isfinite(xs))
        throw std::domain_error("invalid differential cross section");
    return xs;
}

ProductRanges *outgoing_ranges(const CollisionPath &path, const CalculationSettings &settings,
                               Ion moving, double energy) {
    const double cutoff = settings.transport.cutoffKeV;
    if (!path.rangeSteps || energy <= cutoff)
        return nullptr;
    auto &products = path.work.productRanges;
    auto *product = path.work.recentProductRanges;
    if (!product || product->ion != moving) {
        const auto found = std::find_if(products.begin(), products.end(), [&](const ProductRanges &entry) {
            return entry.ion == moving;
        });
        product = found == products.end() ? nullptr : &*found;
    }
    std::size_t required = product ? product->steps : path.rangeSteps;
    if (energy > cutoff + static_cast<double>(required) * path.rangeSpacing) {
        const double span = std::ceil((energy - cutoff) / 128) * 128;
        const double gridSteps = std::ceil(span / path.rangeSpacing);
        if (gridSteps > 65536)
            return nullptr;
        required = static_cast<std::size_t>(gridSteps);
    }
    if (!product) {
        const auto size = path.experiment.sample.layers.size();
        products.push_back({moving, required, std::vector<TransportTable *>(size),
                            std::vector<TransportTable *>(path.foil ? path.foil->layers.size() : 0), {}});
        product = &products.back();
    }
    product->steps = required;
    path.work.recentProductRanges = product;
    return product;
}

TransportTable *planned_table(Workspace &work, TransportTable *&slot, Ion ion, const ibeamcore::Layer &material) {
    if (!slot)
        slot = material_table(work, ion, material);
    return slot;
}

// Required energy at the far side of the partial collision layer. Build this
// only for products that actually straddle the detector cutoff.
std::optional<double> exit_threshold(ProductRanges &plan, const CollisionPath &path,
                                     std::size_t layer, double cutoff) {
    const auto &layers = path.experiment.sample.layers;
    if (plan.exitThresholds.empty()) {
        double energy = cutoff;
        const auto prepend = [&](const TransportTable *table, double distance) {
            if (distance == 0.)
                return true;
            if (!table || table->ranges.empty() || energy > table->maximumEnergy)
                return false;
            const auto initial = range_point(*table, cutoff, energy);
            const double required = interpolate(table->ranges, initial) + distance;
            if (required > table->ranges.back())
                return false;
            energy = range_energy(*table, cutoff, inverse_range(*table, required, table->ranges.size() - 2));
            return true;
        };
        if (path.foil) {
            const double cosine = std::cos(path.foil->incidenceAngle * degrees);
            for (std::size_t i = plan.foil.size(); i-- > 0;)
                if (!prepend(plan.foil[i], path.foil->layers[i].thickness / cosine))
                    return std::nullopt;
        }
        plan.exitThresholds.assign(layers.size(), std::numeric_limits<double>::quiet_NaN());
        const double cosine = std::abs(path.cosOut);
        for (std::size_t n = 0; n < layers.size(); ++n) {
            const auto i = path.cosOut > 0. ? n : layers.size() - 1 - n;
            plan.exitThresholds[i] = energy;
            if (!prepend(plan.layers[i], layers[i].thickness / cosine))
                break;
        }
    }
    const double threshold = plan.exitThresholds[layer];
    if (std::isfinite(threshold))
        return threshold;
    return std::nullopt;
}

struct RaySensitivity {
    double energy = 1.;
    double beta = 0.;

    void advance(double scale, double pathDerivative) {
        energy *= scale;
        beta = scale * beta + pathDerivative;
    }
};

template <bool scatter = false>
void transport_ejectile(const IBeamEngine &simulator, const CalculationSettings &settings,
                        const Ejectile &job, double position, double &energy, double *variance,
                        multiple_scattering::Moments *scattering = nullptr,
                        std::size_t face = 0, double *third = nullptr,
                        std::optional<double> exitCosine = std::nullopt,
                        RaySensitivity *acceptance = nullptr, double *fourth = nullptr) {
    if (!settings.stopping.electronic)
        return;
    const auto &path = *job.brick->path;
    const double cosOut = exitCosine.value_or(path.cosOut);
    const auto &channel = job.target->channel;
    const auto moving = path.detected == DetectedProduct::first ? channel.first : channel.second;
    auto *outgoingVariance = path.straggle ? variance : nullptr;
    const auto &layers = path.experiment.sample.layers;
    const auto i = job.brick->layer;
    auto *plan = outgoing_ranges(path, settings, moving, energy);
    std::span<const double> angularWidths;
    if constexpr (scatter)
        angularWidths = path.scattering->ray_widths(settings.scattering.smallAngleModel, moving, layers, i,
                                                    job.brick->sequence, face, position, cosOut);
    const auto sensitivity = [&](const SegmentPowers &powers, const ibeamcore::Layer &material,
                                 double initialEnergy) {
        const double initial = powers.available ? powers.initial :
            stopping(settings, moving, material, initialEnergy);
        const double final = powers.available ? powers.final : stopping(settings, moving, material, energy);
        return std::pair{initial > 0. ? final / initial : 1., final};
    };
    auto through = [&](std::size_t index, double distance) {
        const double initialEnergy = energy;
        SegmentPowers powers;
        const auto &material = layers[index];
        auto *table = plan ? planned_table(path.work, plan->layers[index], moving, material) : nullptr;
        energy = transport<scatter>(simulator, settings, moving, material, energy, distance,
                                    table, plan ? plan->steps : 0, path.rangeSpacing, outgoingVariance,
                                    path.straggle, (scatter || acceptance) ? &powers : nullptr,
                                    path.straggle ? third : nullptr, path.straggle ? fourth : nullptr);
        if constexpr (scatter) {
            if (distance > 0. && energy > settings.transport.cutoffKeV) {
                const auto [scale, final] = sensitivity(powers, material, initialEnergy);
                const double increment = angularWidths[index] / (initialEnergy * energy);
                scattering->advance(increment, final * distance * path.scattering->outSlope, scale);
            }
        } else if (acceptance && distance > 0. && energy > settings.transport.cutoffKeV) {
            const auto [scale, final] = sensitivity(powers, material, initialEnergy);
            acceptance->advance(scale, final * distance * path.acceptance->exitSlope);
        }
    };
    if (path.materialPath) {
        // A homogeneous run has one exact range translation. Crossing its
        // internal layer boundaries requires no additional inversion.
        const auto &runs = path.materialPath->runs;
        const auto [run, offset] = path.materialPath->locations[i];
        const auto &current = runs[run];
        const double depth = offset + position;
        const double cosine = std::abs(cosOut);
        if (cosOut > 0.) {
            through(current.layer, depth / cosine);
            for (auto j = run; j > 0 && energy > settings.transport.cutoffKeV; --j)
                through(runs[j - 1].layer, runs[j - 1].thickness / cosine);
        } else {
            through(current.layer, (current.thickness - depth) / cosine);
            for (auto j = run + 1; j < runs.size() && energy > settings.transport.cutoffKeV; ++j)
                through(runs[j].layer, runs[j].thickness / cosine);
        }
    } else if (cosOut > 0) {
        through(i, position / cosOut);
        for (auto j = i; j > 0 && energy > settings.transport.cutoffKeV; --j)
            through(j - 1, layers[j - 1].thickness / cosOut);
    } else {
        through(i, (layers[i].thickness - position) / -cosOut);
        for (auto j = i + 1; j < layers.size() && energy > settings.transport.cutoffKeV; ++j)
            through(j, layers[j].thickness / -cosOut);
    }
    if (path.foil) {
        for (std::size_t index = 0; index < path.foil->layers.size(); ++index) {
            const auto &filter = path.foil->layers[index];
            if (energy <= settings.transport.cutoffKeV)
                break;
            const double initialEnergy = energy;
            auto *table = plan ? planned_table(path.work, plan->foil[index], moving, filter) : nullptr;
            SegmentPowers powers;
            energy = transport<scatter>(simulator, settings, moving, filter, energy,
                               filter.thickness / std::cos(path.foil->incidenceAngle * degrees),
                               table, plan ? plan->steps : 0, path.rangeSpacing, outgoingVariance, path.straggle,
                               (scatter || acceptance) ? &powers : nullptr, path.straggle ? third : nullptr, path.straggle ? fourth : nullptr);
            if constexpr (scatter) {
                if (energy > settings.transport.cutoffKeV)
                    scattering->advance(0., 0., sensitivity(powers, filter, initialEnergy).first);
            } else if (acceptance && filter.thickness > 0. && energy > settings.transport.cutoffKeV) {
                acceptance->advance(sensitivity(powers, filter, initialEnergy).first, 0.);
            }
        }
    }
}

double scattering_variance(const Ejectile &job, const multiple_scattering::Moments &incoming,
                           const multiple_scattering::Moments &outgoing,
                           double incidentEnergy, double ejectileEnergy, double energyDerivative) {
    const auto &path = *job.brick->path;
    const auto &geometry = *path.scattering;
    const double angularDerivative = job.target->elastic
        ? job.target->angularDerivativePerKeV[job.branch] * incidentEnergy
        : geometry.angular_derivative(job.target->channel, path.detected, incidentEnergy, ejectileEnergy);
    energyDerivative *= outgoing.energySensitivity;
    const double angleDerivative = outgoing.energySensitivity * angularDerivative;
    const double inVariance = energyDerivative * energyDerivative * incoming.energyVariance +
        angleDerivative * angleDerivative * incoming.angleVariance +
        2. * energyDerivative * angleDerivative * geometry.inProjection * incoming.covariance;

    // The departure angle shifts so that the ejectile arrives along the
    // fixed detector direction. The same kicks change the path length.
    const double tilt = outgoing.angleSensitivity;
    const double outVariance = outgoing.energyVariance +
        outgoing.angleVariance * (tilt * tilt + angleDerivative * angleDerivative +
                                  2. * tilt * angleDerivative * geometry.outProjection) -
        2. * outgoing.covariance * (tilt + angleDerivative * geometry.outProjection);
    const double variance = inVariance + outVariance;
    if (!std::isfinite(variance))
        throw std::domain_error("nonfinite multiple-scattering variance");
    return std::max(0., variance);
}

std::optional<KinematicSolution> brick_kinematics(const Ejectile &job, double incident) {
    if (job.target->elastic) {
        auto solution = job.solution;
        solution.energyKeV *= incident;
        return solution;
    }
    const auto &path = *job.brick->path;
    const auto solutions = two_body(job.target->channel, path.detected, incident, path.cosLab);
    if (job.branch >= solutions.size)
        return std::nullopt;
    return solutions.values[job.branch];
}

double geometrical_variance(const IBeamEngine &simulator, const CalculationSettings &settings,
                            const Ejectile &job, double position, double incident) {
    const auto &path = *job.brick->path;
    const auto &geometry = *path.acceptance;
    const auto ray = [&](double cosine, double exitCosine) -> std::optional<double> {
        const auto solutions = two_body(job.target->channel, path.detected, incident,
                                        std::clamp(cosine, -1., 1.));
        if (job.branch >= solutions.size)
            return std::nullopt;
        double energy = solutions.values[job.branch].energyKeV;
        transport_ejectile(simulator, settings, job, position, energy, nullptr,
                           nullptr, 0, nullptr, exitCosine);
        if (energy <= settings.transport.cutoffKeV)
            return std::nullopt;
        return energy;
    };
    const auto variance = [&](double angle, double derivative, bool polar) {
        if (angle == 0. || (!polar && derivative == 0.))
            return 0.;
        const double center = path.cosLab * std::cos(angle);
        const double offset = derivative * std::sin(angle);
        const auto a = ray(center - offset, polar ? std::cos(geometry.beta - angle) : path.cosOut);
        const auto b = ray(center + offset, polar ? std::cos(geometry.beta + angle) : path.cosOut);
        if (!a || !b)
            return 0.;
        const double half = (*b - *a) * .5;
        return half * half;
    };
    return variance(geometry.polarSigma, geometry.polarCosineDerivative, true) +
           variance(geometry.transverseSigma, geometry.transverseCosineDerivative, false);
}

template <bool scatter = false>
FaceArrival transport_brick_position(const IBeamEngine &simulator, const CalculationSettings &settings,
                                     const Ejectile &job, double fraction, bool propagateVariance,
                                     const reaction_moments::WeightedReaction *conditioned = nullptr,
                                     const cumulant_state::Cumulants *product = nullptr) {
    const auto &brick = *job.brick;
    const auto incomingState = brick.state_at(fraction);
    const double position = incomingState.depth;
    const double incident = conditioned ? conditioned->energy : incomingState.energy;
    const auto solution = brick_kinematics(job, incident);
    if (!solution && !product)
        return {settings.transport.cutoffKeV, 0.};
    double energy = product ? product->mean : solution->energyKeV;
    const double derivative = solution ? solution->energyDerivative : 0.;
    double variance = propagateVariance
        ? derivative * derivative * (conditioned ? conditioned->variance
            : incomingState.variance) : 0.;
    const auto &path = *brick.path;
    double third = path.asymmetric && propagateVariance
        ? cube(derivative) * (conditioned ? conditioned->third
            : incomingState.third) : 0.;
    auto *thirdState = path.asymmetric && propagateVariance ? &third : nullptr;
    const double scale2 = derivative * derivative;
    double fourth = propagateVariance && carries_fourth(settings) ? scale2 * scale2 *
        (conditioned ? conditioned->fourth : incomingState.fourth) : 0.;
    auto *fourthState = propagateVariance && carries_fourth(settings) ? &fourth : nullptr;
    if (product && propagateVariance) {
        variance = product->variance;
        third = product->third;
        fourth = product->fourth;
    }
    const double kinematicSlope = path.acceptance && !path.acceptance->usePerturbedRays
        ? (job.target->elastic ? job.target->acceptanceDerivativePerKeV[job.branch] * incident
                               : energy_per_scattering_cosine(job.target->channel, path.detected,
                                                              path.cosLab, incident, energy))
        : 0.;
    const auto angular = [&](double energyScale, double exitSlope) {
        if (!path.acceptance || energy <= settings.transport.cutoffKeV)
            return 0.;
        const auto &geometry = *path.acceptance;
        if (geometry.usePerturbedRays || !std::isfinite(kinematicSlope))
            return geometrical_variance(simulator, settings, job, position, incident);
        // dE_f = (S_f/S_i)dE_i - S_f dL. Use the same angle perturbation
        // for the kinematic change and the outgoing path-length change.
        const double polar = (energyScale * kinematicSlope * geometry.polarCosineDerivative + exitSlope) *
                             geometry.polarSigma;
        const double transverse = energyScale * kinematicSlope * geometry.transverseCosineDerivative *
                                  geometry.transverseSigma;
        return polar * polar + transverse * transverse;
    };
    if constexpr (scatter) {
        const double ejectileEnergy = energy;
        multiple_scattering::Moments outgoing;
        const std::size_t sample = fraction == 0. ? 0 : fraction == 1. ? 2 : 1;
        transport_ejectile<true>(simulator, settings, job, position, energy,
                                 propagateVariance ? &variance : nullptr, &outgoing, sample, thirdState,
                                 std::nullopt, nullptr, fourthState);
        double spread = 0.;
        if (energy > settings.transport.cutoffKeV) {
            const auto incoming = brick.scattering_at(fraction);
            spread = scattering_variance(job, incoming, outgoing, incident, ejectileEnergy, derivative);
        }
        const double angularVariance = spread + angular(outgoing.energySensitivity, outgoing.angleSensitivity);
        return FaceArrival{energy, variance + angularVariance, third, fourth};
    } else {
        RaySensitivity sensitivity;
        transport_ejectile(simulator, settings, job, position, energy, propagateVariance ? &variance : nullptr,
                           nullptr, 0, thirdState, std::nullopt,
                           path.acceptance && !path.acceptance->usePerturbedRays ? &sensitivity : nullptr, fourthState);
        const double angularVariance = angular(sensitivity.energy, sensitivity.beta);
        return FaceArrival{energy, variance + angularVariance, third, fourth};
    }
}

double visible_brick_yield(const Ejectile &job, double surviving, double crossing) {
    const auto &brick = *job.brick;
    const auto &path = *brick.path;
    const double incidentHigh = brick.energy_at(std::min(surviving, crossing));
    const double incidentLow = brick.energy_at(std::max(surviving, crossing));
    const double incident = std::midpoint(incidentLow, incidentHigh);
    const auto solutions = two_body(job.target->channel, path.detected, incident, path.cosLab);
    if (job.branch >= solutions.size)
        return 0.;
    const CrossSectionQuery query{job.target->channel, path.detected, incident, path.cosLab,
                                  solutions.values[job.branch], solutions.size, path.screening};
    const double xs = incidentHigh > incidentLow
        ? path.crossSection.mean_mb_per_sr(query, incidentLow, incidentHigh)
        : path.crossSection.mb_per_sr(query);
    if (!(xs >= 0) || !std::isfinite(xs))
        throw std::domain_error("invalid differential cross section");
    return brick.exposure * std::abs(crossing - surviving) * job.target->fraction * xs * 1e-12;
}

void deposit_detector(const CalculationSettings &settings, const CollisionPath &path,
                      const DetectorContribution &contribution,
                      std::span<const DetectorElementShare> shares = {}) {
    const auto [destination, mean, variance, yield, third, fourth] = contribution;
    const auto &response = settings.detectorResponse;
    const double detectedVariance = variance + path.detectorSigma * path.detectorSigma;
    const double sigma = std::sqrt(detectedVariance);
    const bool useMixture = response.reconstruction == SpectrumReconstruction::gaussian_mixture &&
                            sigma > 0. && (third != 0. || fourth != 0.);
    const auto mixture = useMixture
        ? (carries_fourth(settings) ? ibeamtransport::reconstruct({0., detectedVariance, third, fourth})
                                  : ibeamtransport::reconstruct_third_order(0., detectedVariance, third))
        : ibeamtransport::GaussianMixture{};
    const bool mixtureMatched = useMixture && mixture.matchedHigherOrders;
    const bool skewed = !mixtureMatched && response.reconstruction != SpectrumReconstruction::gaussian &&
                        sigma > 0. && third != 0.;
    const auto shape = skewed ? straggling_shape::TwoPieceNormal::from_moments(0., detectedVariance, third)
                              : straggling_shape::TwoPieceNormal{};
    if (settings.channels == 0) {
        const double responseUpper = mean + (mixtureMatched
            ? std::max(mixture.centers[0] + detector_response::responseExtent * mixture.sigmas[0],
                       mixture.centers[1] + detector_response::responseExtent * mixture.sigmas[1])
            : skewed ? shape.mode + detector_response::responseExtent * shape.highSigma
                     : detector_response::responseExtent * sigma);
        if (!std::isfinite(responseUpper))
            throw std::domain_error("nonfinite detector response extent");
        auto &edges = path.work.edges;
        if (edges.back() <= responseUpper) {
            do {
                const double edge = ibeamcore::channel_edge(path.calibration, edges.size());
                if (!std::isfinite(edge) || edge <= edges.back())
                    throw std::out_of_range("calibration is not increasing over the simulated energy range");
                edges.push_back(edge);
            } while (edges.back() <= responseUpper);
            path.output.counts.resize(edges.size() - 1);
        }
    }
    const double linearSpacing = path.calibration.calibrationQuadratic == 0
        ? path.calibration.calibrationLinear : 0.;
    const auto render = [&](ibeamcore::Counts &counts, double mass) {
        if (counts.size() != path.output.counts.size())
            counts.resize(path.output.counts.size());
        const bool lookup = response.evaluation == GaussianEvaluation::lookup;
        if (mixtureMatched) {
            for (std::size_t component = 0; component < mixture.weights.size(); ++component)
                if (mixture.weights[component] > 0.)
                    detector_response::accumulate(path.work.edges, counts, mean + mixture.centers[component],
                        mean + mixture.centers[component], mixture.sigmas[component],
                        mass * mixture.weights[component], lookup, linearSpacing);
        } else if (skewed)
            detector_response::accumulate_asymmetric(path.work.edges, counts, mean, mean, shape, mass,
                                                     lookup, linearSpacing);
        else
            detector_response::accumulate(path.work.edges, counts, mean, mean, sigma, mass,
                                          lookup, linearSpacing);
    };
    render(path.output.counts, yield);
    if (destination)
        render(*destination, yield);
    for (const auto &share : shares)
        render(*share.destination, share.yield);
}

void deposit_ejectile(const CalculationSettings &settings, const Ejectile &job,
                      double mean, double variance, double yield, double third = 0., double fourth = 0.) {
    if (yield == 0.)
        return;
    const auto &path = *job.brick->path;
    const DetectorContribution contribution{job.target->elementCounts, mean, variance, yield, third, fourth};
    const auto &response = settings.detectorResponse;
    if (response.assembly != SpectrumAssembly::grouped) {
        path.work.detectorBatch.push_back(contribution);
        return;
    }
    const double groupWidth = path.detectorGroupWidth;
    if (groupWidth == 0.) {
        path.work.detectorBatch.push_back(contribution);
        return;
    }

    const double detectedVariance = variance + path.detectorSigma * path.detectorSigma;
    const double energyBin = std::floor(mean / groupWidth);
    if (yield < 0. || detectedVariance < path.detectorGroupVariance || !(detectedVariance > 0.) ||
        !std::isfinite(energyBin) || !std::isfinite(detectedVariance)) {
        path.work.detectorBatch.push_back(contribution);
        return;
    }
    const int varianceExponent = std::ilogb(detectedVariance);
    const int widthOctave = varianceExponent >> 1;
    const auto slices = response.groupWidthClassesPerOctave;
    int widthClass = (widthOctave - path.detectorGroupOctave) * static_cast<int>(slices);
    if (slices == 2) {
        widthClass += (varianceExponent & 1);
    } else if (slices == 3) {
        const double scaled = std::scalbn(detectedVariance, -2 * widthOctave);
        widthClass += (scaled >= 1.5874010519681994) + (scaled >= 2.5198420997897464);
    }
    // An elemental breakdown must use exactly the same response groups as
    // the total. Attribute each group by the yields of its contributors.
    const DetectorGroupKey key{energyBin, widthClass};
    const auto add = [&](auto &groups) {
        const auto index = path.work.detectorGroupIndex.find_or_add(key, groups.size());
        const bool inserted = index == groups.size();
        if (inserted)
            groups.push_back({{nullptr, mean, variance, yield, third, fourth}, (energyBin + .5) * groupWidth});
        if (contribution.destination) {
            auto &elementShares = path.work.detectorElementShares;
            if (index >= elementShares.size())
                elementShares.resize(index + 1);
            auto &shares = elementShares[index];
            const auto found = std::ranges::find(shares, contribution.destination, &DetectorElementShare::destination);
            if (found != shares.end())
                found->yield += yield;
            else
                shares.push_back({contribution.destination, yield});
        }
        auto &group = groups[index];
        group.mixed = !inserted;
        group.moments.add(yield, mean - group.center, variance, third, fourth);
    };
    switch (settings.spectrum_cumulant_order()) {
    case 2: add(path.work.detectorGroups2); break;
    case 3: add(path.work.detectorGroups3); break;
    case 4: add(path.work.detectorGroups4); break;
    }
}

void flush_detector(const IBeamEngine &simulator, const CalculationSettings &settings, const CollisionPath &path) {
    std::size_t index = 0;
    for (const auto &contribution : path.work.detectorBatch) {
        if ((index++ % 256 == 0) && simulator.stopped())
            throw std::runtime_error("simulation cancelled");
        deposit_detector(settings, path, contribution);
    }
    const auto flush = [&](const auto &groups) {
        const auto shares = std::span(path.work.detectorElementShares);
        for (std::size_t slot = 0; slot < groups.size(); ++slot) {
            const auto &group = groups[slot];
            const auto elementShares = slot < shares.size()
                ? std::span<const DetectorElementShare>(shares[slot]) : std::span<const DetectorElementShare>{};
            if ((index++ % 256 == 0) && simulator.stopped())
                throw std::runtime_error("simulation cancelled");
            if (!group.mixed) {
                deposit_detector(settings, path, group.initial, elementShares);
                continue;
            }
            const auto moments = group.moments.cumulants(group.center);
            deposit_detector(settings, path, {group.initial.destination, moments.mean, moments.variance,
                group.moments.mass, moments.third, moments.fourth}, elementShares);
        }
    };
    flush(path.work.detectorGroups2);
    flush(path.work.detectorGroups3);
    flush(path.work.detectorGroups4);
}

template <bool scatter>
void render_ejectile(const IBeamEngine &simulator, const CalculationSettings &settings,
                     const Ejectile &job, double yield) {
    if (yield == 0)
        return;
    const auto &path = *job.brick->path;
    double intrinsicVariance = 0.;
    auto &rear = job.target->rearFaces[job.branch];
    // Targets are rebuilt per layer. A gap means this branch did not render the shared face.
    const bool faceVariance = path.straggle;
    const auto front = rear.brick != 0 && rear.brick == job.brick->sequence - 1
        ? rear.arrival : transport_brick_position<scatter>(simulator, settings, job, 0., faceVariance);
    const auto back = transport_brick_position<scatter>(simulator, settings, job, 1., faceVariance);
    rear = {job.brick->sequence, back};
    double lower = std::min(front.energy, back.energy);
    const double upper = std::max(front.energy, back.energy);
    if (upper <= settings.transport.cutoffKeV)
        return;
    double third = std::midpoint(front.third, back.third);
    double fourth = std::midpoint(front.fourth, back.fourth);
    if (lower <= settings.transport.cutoffKeV) {
        const double surviving = front.energy > settings.transport.cutoffKeV ? 0. : 1.;
        double inside = surviving, outside = 1. - surviving;
        const auto &brick = *job.brick;
        const auto moving = path.detected == DetectedProduct::first
            ? job.target->channel.first : job.target->channel.second;
        const double cutoff = settings.transport.cutoffKeV;
        auto *plan = outgoing_ranges(path, settings, moving, job.solution.energyKeV *
                                     (job.target->elastic ? brick.front.energy : 1.));
        const auto threshold = plan && !path.materialPath
            ? exit_threshold(*plan, path, brick.layer, cutoff) : std::nullopt;
        const auto *table = plan ? plan->layers[brick.layer] : nullptr;
        const auto survives = [&](double fraction) {
            if (threshold && table && !table->ranges.empty() && *threshold <= table->maximumEnergy) {
                const auto solution = brick_kinematics(job, brick.energy_at(fraction));
                if (!solution || solution->energyKeV <= *threshold)
                    return false;
                if (solution->energyKeV <= table->maximumEnergy) {
                    const auto high = range_point(*table, cutoff, solution->energyKeV);
                    const auto low = range_point(*table, cutoff, *threshold);
                    const auto &layer = path.experiment.sample.layers[brick.layer];
                    const double depth = std::lerp(brick.front.depth, brick.rear.depth, fraction);
                    const double distance = path.cosOut > 0. ? depth / path.cosOut
                        : (layer.thickness - depth) / -path.cosOut;
                    return integral_difference(table->ranges, high, low) > distance;
                }
            }
            return transport_brick_position(simulator, settings, job, fraction, false).energy > cutoff;
        };
        for (int iteration = 0; iteration < 16; ++iteration) {
            const double position = std::midpoint(inside, outside);
            if (survives(position))
                inside = position;
            else
                outside = position;
        }
        const double crossing = std::midpoint(inside, outside);
        yield = visible_brick_yield(job, surviving, crossing);
        lower = settings.transport.cutoffKeV;
        if (path.straggle || scatter || path.acceptance) {
            const auto center = transport_brick_position<scatter>(simulator, settings, job,
                std::midpoint(surviving, crossing), path.straggle);
            third = center.third;
            fourth = center.fourth;
            intrinsicVariance = center.variance;
        }
    } else {
        intrinsicVariance = std::midpoint(front.variance, back.variance);
    }

    const double mean = std::midpoint(lower, upper);
    const double width = upper - lower;
    const double width2 = width * width;
    deposit_ejectile(settings, job, mean, intrinsicVariance + width2 / 12., yield,
                    third, carries_fourth(settings) ? fourth - width2 * width2 / 120. : 0.);
}

void deposit_cumulant_segment(const CalculationSettings &settings, const Ejectile &job,
                              const FaceArrival &front, const FaceArrival &center, const FaceArrival &back,
                              double frontYield, double centerYield, double backYield) {
    const double origin = centerYield > 0. ? center.energy : frontYield > 0. ? front.energy : back.energy;
    const auto deposit = [&]<unsigned Order>() {
        cumulant_state::MixtureMoments<Order> moments;
        const auto add = [&](const FaceArrival &face, double yield) {
            if (yield > 0.)
                moments.add(yield, face.energy - origin, face.variance, face.third, face.fourth);
        };
        add(front, frontYield);
        add(center, centerYield);
        add(back, backYield);
        if (moments.mass > 0.) {
            const auto state = moments.cumulants(origin);
            deposit_ejectile(settings, job, state.mean, state.variance, moments.mass, state.third, state.fourth);
        }
    };
    switch (settings.spectrum_cumulant_order()) {
    case 2: deposit.template operator()<2>(); break;
    case 3: deposit.template operator()<3>(); break;
    case 4: deposit.template operator()<4>(); break;
    }
}

bool uses_rutherford(const CollisionPath &path, const Ejectile &job,
                     std::span<const reaction_moments::ReactionSegment> schedule, double low, double high) {
    if (!job.target->elastic || !job.target->rutherfordLaw[job.branch])
        return false;
    if (path.pureRutherford)
        return true;
    const auto segment = std::lower_bound(schedule.begin(), schedule.end(), low,
        [](const auto &item, double energy) { return item.upper <= energy; });
    return segment != schedule.end() && segment->rule == reaction_moments::SegmentRule::rutherford &&
           high < segment->upper;
}

std::optional<reaction_moments::WeightedReaction> weight_rutherford(
    const CollisionPath &path, const Ejectile &job, cumulant_state::Cumulants input,
    unsigned order, double cutoff, const CrossSectionSettings &settings) {
    const double sigma = std::sqrt(std::max(0., input.variance));
    const double extent = 8. * sigma;
    if (extent > .3 * input.mean || input.mean - extent <= cutoff || input.mean + extent > path.incidentUpper)
        return std::nullopt;
    const auto &law = job.target->rutherfordLaw[job.branch];
    const double tolerance = settings.weightingTolerance;
    if (settings.reuseRutherfordQuadratics && tolerance == 0. && sigma > 0. &&
        law.screening != RutherfordScreening::none) {
        auto &fit = job.target->rutherfordQuadratics[job.branch];
        if (!fit.covers(input.mean, extent)) {
            const double radius = std::max(.04 * input.mean, extent + .0125 * input.mean);
            if (radius <= .075 * input.mean) {
                const auto next = rutherford_screening::QuadraticInterval::fit(law, input.mean, radius);
                if (next.radius > 0.)
                    fit = next;
            }
        }
        if (fit.covers(input.mean, extent)) {
            const double shift = (input.mean - fit.origin) / fit.radius;
            const double scale = sigma / fit.radius;
            if (auto weighted = cumulant_reaction::quadratic_standardized(input, order, sigma,
                fit.value + shift * (fit.linear + shift * fit.quadratic),
                scale * (fit.linear + 2. * shift * fit.quadratic), scale * scale * fit.quadratic))
                return weighted;
        }
    }
    const double center = law(input.mean);
    if (tolerance > 0. && sigma > 0. && center > 0. && extent <= .125 * input.mean &&
        (law.screening != RutherfordScreening::lecuyer || input.mean - extent > 1.25 * law.potential)) {
        // Use a margin on the estimated change so truncation of the local
        // expansion does not consume the entire requested tolerance.
        const auto [slope, curvature] = law.log_derivatives(input.mean);
        const double relative = sigma / input.mean;
        const double linear = slope * relative;
        const double quadratic = .5 * (curvature + slope * slope) * relative * relative;
        const auto estimate = cumulant_reaction::quadratic(input, order, sigma,
            center * (1. - linear + quadratic), center, center * (1. + linear + quadratic));
        if (estimate && cumulant_reaction::within_nominal_tolerance(input, *estimate, center, order, .5 * tolerance))
            return reaction_moments::WeightedReaction{center, input.mean, input.variance, input.third, input.fourth};
    }
    if (law.screening == RutherfordScreening::none && extent <= .15 * input.mean)
        return cumulant_reaction::quadratic(input, order, input.mean, 6. * center, center, 2. * center);
    if (sigma == 0.)
        return reaction_moments::WeightedReaction{center, input.mean, 0.};
    const double radius = 4. * sigma;
    const double left = law(input.mean - radius), right = law(input.mean + radius);
    const double slope = .5 * (right - left);
    const double curvature = .5 * (right + left) - center;
    for (double x : {-1.5, -.5, .5, 1.5}) {
        const double exact = law(input.mean + x * radius);
        if (std::abs(center + x * (slope + x * curvature) - exact) > .00075 * exact)
            return std::nullopt;
    }
    return cumulant_reaction::quadratic(input, order, radius, left, center, right);
}

template <bool scatter>
bool render_smooth_weighted_brick(const IBeamEngine &simulator, const CalculationSettings &settings,
                                  const Ejectile &job, NativeWeightTrial *trial) {
    const auto &brick = *job.brick;
    const auto &path = *brick.path;
    const auto &target = *job.target;
    const auto *surface = target.weightingLookup[job.branch];
    const auto order = settings.spectrum_cumulant_order();
    const auto schedule = surface ? std::span<const reaction_moments::ReactionSegment>(surface->schedule)
                                  : std::span<const reaction_moments::ReactionSegment>{};
    const double cutoff = settings.transport.cutoffKeV;
    const double low = brick.rear.energy, high = brick.front.energy;
    const double frontExtent = 8. * std::sqrt(brick.front.variance);
    const double backExtent = 8. * std::sqrt(brick.rear.variance);
    const double centerExtent = 8. * std::sqrt(std::midpoint(brick.front.variance, brick.rear.variance));
    const double margin = std::max({frontExtent, backExtent, centerExtent}) + .02 * centerExtent;
    if (low - margin <= cutoff || high + margin > path.incidentUpper)
        return false;
    const bool rutherford = uses_rutherford(path, job, schedule, low - margin, high + margin);
    const reaction_moments::SmoothRegion *region = nullptr;
    if (!rutherford) {
        if (!surface || surface->smoothRegions.empty())
            return false;
        const auto candidate = std::upper_bound(surface->smoothRegions.begin(), surface->smoothRegions.end(), high + margin,
            [](double energy, const reaction_moments::SmoothRegion &item) { return energy < item.upper; });
        if (candidate == surface->smoothRegions.end() || candidate->lower >= low - margin)
            return false;
        region = &*candidate;
    }

    const auto evaluate = [&](double position) {
        const double energy = brick.energy_at(position);
        const double variance = std::lerp(brick.front.variance, brick.rear.variance, position);
        const double third = path.asymmetric ? std::lerp(brick.front.third, brick.rear.third, position) : 0.;
        const double fourth = std::lerp(brick.front.fourth, brick.rear.fourth, position);
        const cumulant_state::Cumulants state{energy, variance, third, fourth};
        const auto result = rutherford ? weight_rutherford(path, job, state, order, cutoff, settings.crossSection)
            : cumulant_reaction::quadratic(state, order, region->radius, region->at(energy - region->radius),
                region->at(energy), region->at(energy + region->radius));
        return result.value_or(reaction_moments::WeightedReaction{0., energy, 0.});
    };
    const WeightingPlan plan{region, rutherford};
    auto &rear = target.weightedRearFaces[job.branch];
    const bool reuse = rear.brick != 0 && rear.brick == brick.sequence - 1 &&
                       rear.plan == plan && !rear.fromIntegration;
    const auto front = reuse ? reaction_moments::WeightedReaction{rear.rate, 0., 0.} : evaluate(0.);
    const auto back = evaluate(1.);
    const auto center = evaluate(.5);
    if (trial) {
        trial->active = true;
        trial->plan = plan;
        if (reuse)
            trial->arrivals[0] = rear.arrival;
        trial->reactions = {front, center, back};
    }
    const double minimum = std::min({front.crossSection, center.crossSection, back.crossSection});
    const double maximum = std::max({front.crossSection, center.crossSection, back.crossSection});
    if (!(minimum > 0.) || maximum - minimum > .12 * maximum)
        return false;
    const auto arrivalFront = reuse ? rear.arrival :
        transport_brick_position<scatter>(simulator, settings, job, 0., true, &front);
    const auto arrivalBack = transport_brick_position<scatter>(simulator, settings, job, 1., true, &back);
    if (trial) {
        trial->arrivals[0] = arrivalFront;
        trial->arrivals[2] = arrivalBack;
    }
    const double lower = std::min(arrivalFront.energy, arrivalBack.energy);
    const double upper = std::max(arrivalFront.energy, arrivalBack.energy);
    const double variance = std::midpoint(arrivalFront.variance, arrivalBack.variance);
    if (lower <= cutoff + std::max(2. * (upper - lower), 5. * std::sqrt(variance)) ||
        upper - lower > .08 * lower)
        return false;
    FaceArrival middle{std::midpoint(arrivalFront.energy, arrivalBack.energy),
        std::midpoint(arrivalFront.variance, arrivalBack.variance),
        std::midpoint(arrivalFront.third, arrivalBack.third), std::midpoint(arrivalFront.fourth, arrivalBack.fourth)};
    if (!settings.crossSection.interpolateSmoothOutgoing) {
        const auto midpoint = transport_brick_position<scatter>(simulator, settings, job, .5, true, &center);
        if (trial)
            trial->arrivals[1] = midpoint;
        if (midpoint.energy <= cutoff ||
            std::abs(midpoint.energy - std::midpoint(lower, upper)) >
                std::max(.05, .1 * std::sqrt(midpoint.variance +
                                             path.detectorSigma * path.detectorSigma)))
            return false;
        middle = midpoint;
    }
    rear = {brick.sequence, back.crossSection, arrivalBack, plan, false, true};
    const double scale = brick.exposure * target.fraction / 6e12;
    deposit_cumulant_segment(settings, job, arrivalFront, middle, arrivalBack,
                             scale * front.crossSection, 4. * scale * center.crossSection, scale * back.crossSection);
    return true;
}

WeightingPlan point_weighting_plan(const CollisionPath &path, const Ejectile &job,
                                   std::span<const reaction_moments::ReactionSegment> schedule,
                                   double incident, double variance, double cutoff) {
    const double extent = 8. * std::sqrt(std::max(0., variance));
    if (uses_rutherford(path, job, schedule, incident - extent, incident + extent))
        return {nullptr, true};
    const auto *surface = job.target->weightingLookup[job.branch];
    if (!surface || incident - extent <= cutoff || incident + extent > path.incidentUpper)
        return {};
    const auto region = std::upper_bound(surface->smoothRegions.begin(), surface->smoothRegions.end(),
        incident + extent, [](double energy, const reaction_moments::SmoothRegion &item) { return energy < item.upper; });
    if (region != surface->smoothRegions.end() && region->lower < incident - extent)
        return {&*region, false};
    return {};
}

template <bool scatter>
void render_weighted_brick(const IBeamEngine &simulator, const CalculationSettings &settings,
                           const Brick &brick) {
    const auto &path = *brick.path;
    const double cutoff = settings.transport.cutoffKeV;
    struct Sample {
        double rate;
        FaceArrival arrival;
    };
    std::array<std::optional<BrickFace>, 5> depthStates;
    std::array<std::optional<cumulant_reaction::IncidentComponents>, 5> depthShapes;
    std::array<std::array<cumulant_reaction::ClippedRule, 2>, 5> depthRules;
    for (const auto &target : path.work.isotopes) {
        if ((brick.selection == ReactionSelection::adaptive && !target.adaptiveSampling) ||
            (brick.selection == ReactionSelection::original && target.adaptiveSampling))
            continue;
        const auto branches = target.elastic ? target.atOneKeV.size : (path.cosLab <= 0. ? 1u : 2u);
        const auto *lookup = target.weightingLookup[0];
        const auto knots = lookup ? lookup->knots : std::span<const double>(target.weightingKnots);
        if (!target.elastic && lookup && !lookup->boundaries.empty()) {
            // The complete incident support misses the tabulated reaction.
            const double extent = (path.asymmetric ? 16. : 8.) *
                                  std::sqrt(std::max(brick.front.variance, brick.rear.variance));
            if (brick.front.energy + extent < lookup->boundaries.front() ||
                brick.rear.energy - extent > lookup->boundaries.back())
                continue;
        }
        for (unsigned branch = 0; branch < branches; ++branch) {
            Ejectile job{&brick, &target, target.elastic ? target.atOneKeV.values[branch] : KinematicSolution{}, branch};
            const auto order = settings.spectrum_cumulant_order();
            NativeWeightTrial trial;
            if (brick.pieces.empty() && render_smooth_weighted_brick<scatter>(simulator, settings, job,
                                                                             &trial))
                continue;
            auto &rear = target.weightedRearFaces[branch];
            WeightedFace nextRear;
            auto *surface = target.weightingLookup[branch];
            const auto schedule = surface ? std::span<const reaction_moments::ReactionSegment>(surface->schedule)
                                          : std::span<const reaction_moments::ReactionSegment>{};
            const auto sample = [&](double position) -> Sample {
                const bool sharedFace = position == 0. && rear.brick != 0 &&
                                        rear.brick == brick.sequence - 1;
                if (sharedFace && !rear.fromSmooth)
                    return {rear.rate, rear.arrival};
                const double coordinate = 4. * position;
                const auto index = static_cast<std::size_t>(coordinate);
                const bool standardPosition = coordinate == static_cast<double>(index);
                BrickFace input;
                if (standardPosition) {
                    if (!depthStates[index])
                        depthStates[index] = brick.state_at(position);
                    input = *depthStates[index];
                } else {
                    input = brick.state_at(position);
                }
                const double incident = input.energy, variance = input.variance;
                const CrossSectionQuery query{target.channel, path.detected, incident, path.cosLab, {}, 0, path.screening};
                const auto plan = point_weighting_plan(path, job, schedule, incident, variance, cutoff);
                if (sharedFace && rear.plan == plan)
                    return {rear.rate, rear.arrival};
                const bool trialPosition = standardPosition && index % 2 == 0;
                const auto trialIndex = index / 2;
                const bool reuseTrial = trialPosition && trial.active && trial.plan == plan &&
                                       trial.reactions[trialIndex]->crossSection > 0.;
                std::optional<cumulant_state::Cumulants> product;
                bool fromIntegration = false;
                const auto collision = [&] {
                    if (reuseTrial)
                        return *trial.reactions[trialIndex];
                    const double third = path.asymmetric ? input.third : 0.;
                    const double fourth = input.fourth;
                    const cumulant_state::Cumulants state{incident, variance, third, fourth};
                    if (plan.rutherford) {
                            if (const auto weighted = weight_rutherford(path, job, state, order, cutoff,
                                                                       settings.crossSection))
                            return *weighted;
                    } else if (const auto *region = plan.region) {
                        if (const auto weighted = cumulant_reaction::quadratic(state, order, region->radius,
                            region->at(incident - region->radius), region->at(incident),
                            region->at(incident + region->radius)))
                            return *weighted;
                    }
                    fromIntegration = true;
                    cumulant_reaction::IncidentComponents intermediate;
                    auto *shape = &intermediate;
                    std::array<cumulant_reaction::ClippedRule, 2> *rules = nullptr;
                    if (standardPosition) {
                        auto &cached = depthShapes[index];
                        if (!cached)
                            cached = cumulant_reaction::reconstruct_incident(state, order);
                        shape = &*cached;
                        rules = &depthRules[index];
                    } else {
                        intermediate = cumulant_reaction::reconstruct_incident(state, order);
                    }
                    const auto weighted = cumulant_reaction::integrate(path.crossSection, query, branch, state,
                        order, cutoff, path.incidentUpper, knots, schedule, job.target->rutherfordLaw[branch],
                        path.pureRutherford, *shape, rules, target.elastic ? &target.atOneKeV : nullptr);
                    product = weighted.outgoing;
                    return weighted.incident;
                }();
                Sample result{};
                if (collision.crossSection != 0.) {
                    result.arrival = reuseTrial && trial.arrivals[trialIndex] ? *trial.arrivals[trialIndex] :
                        transport_brick_position<scatter>(simulator, settings, job, position, true,
                            &collision, product ? &*product : nullptr);
                    result.rate = result.arrival.energy > cutoff ? collision.crossSection : 0.;
                }
                if (position == 1.)
                    nextRear = {brick.sequence, result.rate, result.arrival, plan, fromIntegration};
                return result;
            };
            const double scale = brick.exposure * target.fraction * 1e-12;
            const auto sigma = [&](const Sample &point) {
                return std::sqrt(point.arrival.variance +
                                 path.detectorSigma * path.detectorSigma);
            };
            const auto segment = [&](auto &&self, double lo, double hi, const Sample &front,
                                     const Sample &back, unsigned depth) -> void {
                const double middle = std::midpoint(lo, hi);
                const auto center = sample(middle);
                const double peak = std::max({front.rate, center.rate, back.rate});
                const double minimum = std::min({front.rate, center.rate, back.rate});
                const double upperEnergy = brick.energy_at(lo), lowerEnergy = brick.energy_at(hi);
                const auto knot = std::upper_bound(knots.begin(), knots.end(), lowerEnergy);
                const double incidentSigma = std::sqrt(std::lerp(brick.front.variance, brick.rear.variance, middle));
                const bool unresolved = knot != knots.end() && *knot < upperEnergy &&
                    upperEnergy - lowerEnergy > std::max(.05, 2. * incidentSigma);
                const bool bend = minimum > 0. &&
                    std::abs(center.arrival.energy - std::midpoint(front.arrival.energy, back.arrival.energy)) >
                    std::max(.05, .1 * sigma(center));
                if (depth < 6 && (peak - minimum > .12 * peak || bend || unresolved)) {
                    self(self, lo, middle, front, center, depth + 1);
                    self(self, middle, hi, center, back, depth + 1);
                    return;
                }
                if (peak == 0.)
                    return;
                const double measure = scale * (hi - lo) / 6.;
                deposit_cumulant_segment(settings, job, front.arrival, center.arrival, back.arrival,
                    measure * front.rate, 4. * measure * center.rate, measure * back.rate);
            };
            const auto front = sample(0.);
            const auto back = sample(1.);
            rear = nextRear;
            if (!brick.pieces.empty()) {
                const auto refine = [&](auto &&self, double lo, double hi, const Sample &a,
                                        const Sample &m, const Sample &b, unsigned depth) -> void {
                    if (simulator.stopped())
                        throw std::runtime_error("simulation cancelled");
                    const double mid = std::midpoint(lo, hi);
                    const auto q1 = sample(std::midpoint(lo, mid)), q3 = sample(std::midpoint(mid, hi));
                    const std::array<const Sample *, 5> points{&a, &q1, &m, &q3, &b};
                    const auto rates = std::ranges::minmax_element(points, {}, [](const Sample *p) { return p->rate; });
                    if ((*rates.max)->rate == 0.)
                        return;
                    const bool crossesSupport = (*rates.min)->rate == 0.;
                    const double origin = m.rate > 0. ? m.arrival.energy : (*rates.max)->arrival.energy;
                    cumulant_state::MixtureMoments coarse, fine;
                    const auto accumulate = [&](auto &moments, const Sample &p, double weight) {
                        if (p.rate > 0.)
                            moments.add(weight * p.rate, p.arrival.energy - origin,
                                        p.arrival.variance,
                                        p.arrival.third, p.arrival.fourth, order >= 4);
                    };
                    accumulate(coarse, a, 2.);
                    accumulate(coarse, m, 8.);
                    accumulate(coarse, b, 2.);
                    constexpr std::array weights{1., 4., 2., 4., 1.};
                    for (std::size_t n = 0; n < points.size(); ++n)
                        accumulate(fine, *points[n], weights[n]);
                    const bool tooWide = !crossesSupport &&
                        std::max(std::abs(a.arrival.energy - m.arrival.energy),
                                 std::abs(m.arrival.energy - b.arrival.energy)) > 2.5 * sigma(m);
                    if (depth < 8 && (crossesSupport || tooWide ||
                        !reaction_sampling::within_tolerance(coarse, fine, origin, path.detectorSigma,
                            order, settings.crossSection.reactionSamplingTolerance))) {
                        self(self, lo, mid, a, q1, m, depth + 1);
                        self(self, mid, hi, m, q3, b, depth + 1);
                        return;
                    }
                    const double measure = scale * (hi - lo) / 12.;
                    deposit_cumulant_segment(settings, job, a.arrival, q1.arrival, m.arrival,
                        measure * a.rate, 4. * measure * q1.rate, measure * m.rate);
                    deposit_cumulant_segment(settings, job, m.arrival, q3.arrival, b.arrival,
                        measure * m.rate, 4. * measure * q3.rate, measure * b.rate);
                };
                const auto middle = sample(.5);
                refine(refine, 0., 1., front, middle, back, 0);
                continue;
            }
            segment(segment, 0., 1., front, back, 0);
        }
    }
}

void prepare_candidate(const CalculationSettings &settings, const ibeamcore::Experiment &experiment,
                       ibeamcore::simulation::Result &output) {
    output.failure.reset();
    output.elemental_spectra.clear();
    output.probed_depths.clear();
    experiment.validate();
    for (const auto &foil : experiment.sample.foils)
        ibeamcore::find_measurement(experiment, foil.measurement);
    for (const auto &item : settings.measurements)
        ibeamcore::find_measurement(experiment, item.measurement);
    output.spectra.resize(experiment.setup.measurements.size());
    output.probed_depths.assign(output.spectra.size(), 0.);
}

void fail_candidate(ibeamcore::simulation::Result &output, const std::exception &error) {
    output.failure = ibeamcore::simulation::Failure{"", error.what()};
    output.elemental_spectra.clear();
    output.probed_depths.clear();
    for (auto &spectrum : output.spectra)
        std::fill(spectrum.counts.begin(), spectrum.counts.end(), 0);
}

}

std::vector<SurfaceEdge> IBeamEngine::surface_edges(const ibeamcore::Experiment &experiment) const {
    experiment.validate();
    const auto &measurement = experiment.setup.measurements.front();
    const auto config = std::find_if(settings_.measurements.begin(), settings_.measurements.end(),
        [&](const auto &item) { return item.measurement == measurement.label; });
    const auto detected = config == settings_.measurements.end() ? DetectedProduct::first : config->detected;
    const auto &provider = config != settings_.measurements.end() && config->crossSection
        ? config->crossSection : settings_.crossSection.provider;
    const auto foil = std::find_if(experiment.sample.foils.begin(), experiment.sample.foils.end(),
        [&](const auto &item) { return item.measurement == measurement.label; });
    const double incident = measurement.beam.energy;
    const double cosine = std::cos(measurement.detector.geometry.scatteringAngle * degrees);
    const auto projectile = ion(measurement.beam.particle);
    const auto cutoff = settings_.transport.cutoffKeV;
    std::map<std::string, std::map<int, double>> elements;
    for (const auto &layer : experiment.sample.layers) {
        if (layer.thickness <= 0.)
            continue;
        for (const auto &species : layer.species)
            if (species.concentration > 0.) {
                auto [element, firstLayer] = elements.try_emplace(species.element);
                for (const auto &isotope : ibeamcore::resolved_isotopes(species))
                    if (isotope.fraction > 0.)
                        element->second.try_emplace(isotope.massNumber, firstLayer ? isotope.fraction : 0.);
            }
    }

    std::vector<SurfaceEdge> edges;
    const auto detectorEnergy = [&](Ion moving, double energy) {
        if (foil != experiment.sample.foils.end()) {
            const double projection = std::cos(foil->incidenceAngle * degrees);
            for (const auto &layer : foil->layers)
                energy = transport(*this, settings_, moving, layer, energy, layer.thickness / projection,
                                   nullptr, 0, 0., nullptr, false);
        }
        return energy;
    };
    for (const auto &[symbol, isotopes] : elements) {
        const auto elasticLabel = symbol + (detected == DetectedProduct::first ? "-RBS" : "-ERDA");
        double elasticFraction = -1.;
        std::optional<std::size_t> dominant;
        for (const auto &[mass, fraction] : isotopes) {
            const auto target = ion(symbol, mass);
            if (settings_.crossSection.includeElastic) {
                const auto solutions = two_body({projectile, target, projectile, target}, detected, incident, cosine);
                double elasticEdge = 0.;
                for (unsigned branch = 0; branch < solutions.size; ++branch) {
                    const double energy = detectorEnergy(detected == DetectedProduct::first ? projectile : target,
                                                        solutions.values[branch].energyKeV);
                    elasticEdge = std::max(elasticEdge, energy);
                }
                if (elasticEdge > cutoff) {
                    if (!dominant || fraction > elasticFraction ||
                        (fraction == elasticFraction && elasticEdge > edges[*dominant].energyKeV)) {
                        dominant = edges.size();
                        elasticFraction = fraction;
                    }
                    edges.push_back({elasticLabel, elasticEdge, mass, false});
                }
            }
            if (!provider)
                continue;
            std::vector<ReactionChannel> channels;
            provider->append_reactions(projectile, target, detected, cosine, channels);
            for (const auto &channel : channels) {
                if (channel.elastic())
                    continue;
                const auto solutions = two_body(channel, detected, incident, cosine);
                for (unsigned branch = 0; branch < solutions.size; ++branch) {
                    const auto &solution = solutions.values[branch];
                    const CrossSectionQuery query{channel, detected, incident, cosine, solution, solutions.size,
                                                  settings_.crossSection.rutherfordScreening};
                    if (!(provider->mb_per_sr(query) > 0.))
                        continue;
                    const double energy = detectorEnergy(
                        detected == DetectedProduct::first ? channel.first : channel.second, solution.energyKeV);
                    if (energy > cutoff)
                        edges.push_back({symbol + "-NRA", energy, mass});
                }
            }
        }
        if (dominant)
            edges[*dominant].showForElement = true;
    }
    return edges;
}

IBeamEngine::IBeamEngine(CalculationSettings settings, std::size_t workers,
                               std::shared_ptr<BatchExecutor> executor)
    : settings_(std::move(settings)), batchWorkers_(workers), executor_(std::move(executor)) {
    reportCrossSectionDiagnostics_=settings_.requireCrossSectionCoverage ||
        (settings_.crossSection.provider && settings_.crossSection.provider->has_approximations()) ||
        std::any_of(settings_.measurements.begin(),settings_.measurements.end(),[](const auto &measurement) {
            return measurement.crossSection && measurement.crossSection->has_approximations();
        });
    const auto validSteps = [](const StepSettings &steps) {
        return (steps.mode == StepMode::adaptive || steps.mode == StepMode::fixed) &&
               std::isfinite(steps.adaptiveMaxEnergyLossKeV) && steps.adaptiveMaxEnergyLossKeV > 0 &&
               std::isfinite(steps.fixedEnergyLossKeV) && steps.fixedEnergyLossKeV > 0;
    };
    if (workers == 0 || settings_.channels >= std::vector<double>{}.max_size() ||
        !(settings_.transport.cutoffKeV >= 0) || !std::isfinite(settings_.transport.cutoffKeV) ||
        !validSteps(settings_.transport.incident) || !validSteps(settings_.transport.outgoing))
        throw std::invalid_argument("invalid native calculation settings");
    if (settings_.stopping.nuclear == NuclearStoppingModel::universal)
        throw std::invalid_argument("universal nuclear stopping is not implemented");
    if (settings_.stopping.nuclear == NuclearStoppingModel::tabulated && !settings_.stopping.electronic)
        throw std::invalid_argument("tabulated nuclear stopping requires a stopping-power provider");
    if (settings_.scattering.dual)
        throw std::invalid_argument("dual scattering is not implemented");
    if (settings_.scattering.smallAngleModel != SmallAngleScatteringModel::none && !settings_.stopping.electronic)
        throw std::invalid_argument("small-angle multiple scattering requires a stopping-power provider");
    if (settings_.transport.retainedCumulants == 1 || settings_.transport.retainedCumulants > 4)
        throw std::invalid_argument("retained cumulants must be Auto (0), 2, 3 or 4");
    if (settings_.detectorResponse.reconstruction == SpectrumReconstruction::gaussian_mixture &&
        settings_.spectrum_cumulant_order() < 3)
        throw std::invalid_argument("Gaussian mixture reconstruction requires at least third-order cumulant transport");
    if (!(settings_.crossSection.reactionSamplingTolerance >= 0. &&
          settings_.crossSection.reactionSamplingTolerance <= 1.))
        throw std::invalid_argument("reaction sampling tolerance must be in [0,1]");
    if (!(settings_.crossSection.weightingTolerance >= 0. && settings_.crossSection.weightingTolerance <= 1.))
        throw std::invalid_argument("cross-section weighting tolerance must be in [0,1]");
    const auto &response = settings_.detectorResponse;
    if (response.reconstruction != SpectrumReconstruction::gaussian &&
        response.reconstruction != SpectrumReconstruction::two_piece_normal &&
        response.reconstruction != SpectrumReconstruction::gaussian_mixture)
        throw std::invalid_argument("invalid spectrum reconstruction");
    if (settings_.transport.microscopicThirdRate != MicroscopicThirdRate::free_electron &&
        settings_.transport.microscopicThirdRate != MicroscopicThirdRate::zero)
        throw std::invalid_argument("invalid microscopic third-cumulant rate");
    if ((response.assembly != SpectrumAssembly::batched &&
         response.assembly != SpectrumAssembly::grouped) ||
        !(response.groupWidthKeV >= 0.) || !std::isfinite(response.groupWidthKeV) ||
        !(response.groupWidthFwhmFraction > 0. && response.groupWidthFwhmFraction <= 1.) ||
        response.groupWidthClassesPerOctave < 1 || response.groupWidthClassesPerOctave > 3)
        throw std::invalid_argument("invalid spectrum assembly settings");
    if (settings_.pileup.resolvingTimeS &&
        (!std::isfinite(*settings_.pileup.resolvingTimeS) || *settings_.pileup.resolvingTimeS < 0))
        throw std::invalid_argument("invalid pileup resolving time");
    if (settings_.pileup.pulseRiseTimeS &&
        (!std::isfinite(*settings_.pileup.pulseRiseTimeS) || *settings_.pileup.pulseRiseTimeS <= 0))
        throw std::invalid_argument("accurate pileup requires a positive pulse rise time");
    if (settings_.straggling.nuclearModel != NuclearStragglingModel::none &&
        settings_.straggling.nuclearModel != NuclearStragglingModel::bohr)
        throw std::invalid_argument("invalid nuclear straggling model");
    if (has_straggling(settings_) && !settings_.stopping.electronic)
        throw std::invalid_argument("straggling requires a stopping-power provider");
    if (settings_.straggling.model == StragglingModel::chu || settings_.straggling.model == StragglingModel::chu_yang) {
        if (!settings_.straggling.corrections)
            settings_.straggling.corrections = StragglingCorrections::load_internal(settings_.straggling.model);
        else if (settings_.straggling.corrections->model() != settings_.straggling.model)
            throw std::invalid_argument("corrected straggling requires matching correction data");
    }
    std::unordered_set<std::string> labels;
    for (const auto &item : settings_.measurements)
        if (item.measurement.empty() || !labels.insert(item.measurement).second ||
            (item.pileupResolvingTime && (!std::isfinite(*item.pileupResolvingTime) ||
                                          *item.pileupResolvingTime < 0)))
            throw std::invalid_argument("invalid measurement calculation settings");
    if (workers > 1 && !executor_)
        executor_ = std::make_shared<BatchExecutor>(workers);
}

void IBeamEngine::simulate(const ibeamcore::Experiment &experiment, ibeamcore::simulation::Result &output) {
    simulate_candidate(experiment, output, false, true);
}

std::vector<CrossSectionDiagnostic> IBeamEngine::preflight(const ibeamcore::Experiment &experiment) const {
    return cross_section_diagnostics(experiment, true);
}

std::vector<CrossSectionDiagnostic> IBeamEngine::cross_section_diagnostics(
    const ibeamcore::Experiment &experiment, bool advisory) const {
    experiment.validate();
    std::vector<CrossSectionDiagnostic> result;
    for (const auto &measurement:experiment.setup.measurements) {
        const auto configuration=std::find_if(settings_.measurements.begin(),settings_.measurements.end(),
            [&](const auto &item){return item.measurement==measurement.label;});
        const auto detected=configuration==settings_.measurements.end() ? DetectedProduct::first : configuration->detected;
        const auto provider=configuration!=settings_.measurements.end() && configuration->crossSection
            ? configuration->crossSection.get() : settings_.crossSection.provider.get();
        const auto projectile=ion(measurement.beam.particle);
        const auto cosine=std::cos(measurement.detector.geometry.scatteringAngle*std::numbers::pi/180.);
        const auto lower=settings_.transport.cutoffKeV, upper=measurement.beam.energy;
        std::set<std::string> missing;
        if (upper<=lower)
            continue;
        for (const auto &layer:experiment.sample.layers) {
            if (layer.thickness<=0.)
                continue;
            for (const auto &species:layer.species) {
                if (species.concentration<=0.)
                    continue;
                if (advisory && provider)
                    provider->append_diagnostics(projectile,species,detected,cosine,lower,upper,result);
                if (!settings_.crossSection.includeElastic && settings_.requireCrossSectionCoverage)
                    for (const auto &isotope:ibeamcore::resolved_isotopes(species)) {
                        if (isotope.fraction>0. && (!provider || !provider->has_reaction_coverage(
                            projectile,ion(species.element,isotope.massNumber),detected,cosine,lower,upper)))
                            missing.insert(std::to_string(isotope.massNumber)+species.element);
                    }
            }
        }
        if (!missing.empty()) {
            std::string names;
            for (const auto &name:missing)
                names+=(names.empty() ? "" : ", ")+name;
            result.push_back({DiagnosticSeverity::error,"cross_section.missing",
                "Missing usable cross sections for "+names+" in "+measurement.label+
                ". Select matching reactions or enable elastic Rutherford scattering."});
        }
        if (advisory && settings_.crossSection.includeElastic)
            result.push_back({DiagnosticSeverity::information,"cross_section.rutherford_fallback",
                "Screened Rutherford is available for uncovered elastic collisions in "+measurement.label+"."});
    }
    std::sort(result.begin(),result.end(),[](const auto &a,const auto &b) {
        return std::tie(a.severity,a.code,a.message)>std::tie(b.severity,b.code,b.message);
    });
    result.erase(std::unique(result.begin(),result.end(),[](const auto &a,const auto &b) {
        return a.severity==b.severity && a.code==b.code && a.message==b.message;
    }),result.end());
    return result;
}

void IBeamEngine::simulate_candidate(const ibeamcore::Experiment &experiment,
                                     ibeamcore::simulation::Result &output, bool saveElemental,
                                     bool advisoryDiagnostics) {
    output.diagnostics.clear();
    if ((advisoryDiagnostics && reportCrossSectionDiagnostics_) ||
        (settings_.requireCrossSectionCoverage && !settings_.crossSection.includeElastic)) {
        output.diagnostics=cross_section_diagnostics(experiment, advisoryDiagnostics);
        for (const auto &diagnostic:output.diagnostics)
            if (diagnostic.severity==DiagnosticSeverity::error)
                throw std::invalid_argument(diagnostic.message);
    }
    const bool porous = layer_geometry::any_layer(experiment.sample, layer_geometry::porous);
    if (porous) {
        if (!settings_.stopping.electronic)
            throw std::invalid_argument("porosity requires stopping power");
        if (layer_geometry::any_layer(experiment.sample, [](const auto &layer) {
                return layer_geometry::porous(layer) &&
                       (layer.porosityFraction >= 1 || layer.poreDiameter <= 0);
            }))
            throw std::invalid_argument("porous layers require a volume fraction below one and a positive pore diameter");
    }
    if (!layer_geometry::any_layer(experiment.sample, layer_geometry::rough)) {
        simulate_flat_candidate(experiment, output, saveElemental, porous, false);
        return;
    }

    prepare_candidate(settings_, experiment, output);
    auto realization = experiment;
    std::vector<std::pair<ibeamcore::Layer *, std::vector<double>>> roughLayers;
    const auto collect = [&](auto &layers) {
        for (auto &layer : layers)
            if (layer_geometry::rough(layer))
                roughLayers.emplace_back(&layer, std::vector<double>{});
    };
    collect(realization.sample.layers);
    for (auto &foil : realization.sample.foils)
        collect(foil.layers);
    const std::size_t repetitions = roughLayers.size() > 1 ? 128 :
        (roughLayers.front().first->roughness >= roughLayers.front().first->thickness ? 50 : 24);
    std::mt19937 random(0);
    for (auto &[layer, samples] : roughLayers) {
        samples = layer_geometry::thickness_samples(*layer, repetitions);
        if (roughLayers.size() > 1)
            std::shuffle(samples.begin(), samples.end(), random);
        layer->roughness = 0;
    }

    ibeamcore::simulation::Result component;
    const double fraction = 1. / static_cast<double>(repetitions);
    const auto add = [fraction](ibeamcore::Counts &total, const ibeamcore::Counts &counts) {
        total.resize(std::max(total.size(), counts.size()));
        for (std::size_t i = 0; i < counts.size(); ++i)
            total[i] += fraction * counts[i];
    };
    for (auto &spectrum : output.spectra)
        spectrum.counts.clear();
    for (std::size_t index = 0; index < repetitions; ++index) {
        for (auto &[layer, samples] : roughLayers)
            layer->thickness = samples[index];
        simulate_flat_candidate(realization, component, saveElemental, porous, true);
        for (std::size_t i = 0; i < component.spectra.size(); ++i) {
            output.spectra[i].measurement = component.spectra[i].measurement;
            add(output.spectra[i].counts, component.spectra[i].counts);
            output.probed_depths[i] += fraction * component.probed_depths[i];
        }
        for (const auto &element : component.elemental_spectra) {
            auto found = std::find_if(output.elemental_spectra.begin(), output.elemental_spectra.end(),
                [&](const auto &item) { return item.element == element.element && item.measurement == element.measurement; });
            if (found == output.elemental_spectra.end()) {
                output.elemental_spectra.push_back({element.measurement, element.element, {}});
                found = std::prev(output.elemental_spectra.end());
            }
            add(found->counts, element.counts);
        }
    }
    thread_local Workspace pileupWork;
    for (std::size_t i = 0; i < output.spectra.size(); ++i) {
        auto &spectrum = output.spectra[i];
        for (auto &element : output.elemental_spectra)
            if (element.measurement == spectrum.measurement)
                element.counts.resize(spectrum.counts.size());
        apply_measurement_pileup(settings_, experiment.setup.measurements[i], spectrum.counts, pileupWork);
    }
}

void IBeamEngine::simulate_flat_candidate(const ibeamcore::Experiment &experiment,
                                           ibeamcore::simulation::Result &output, bool saveElemental,
                                           bool porous, bool deferPileup) {
    const DifferentialCrossSection &crossSection =
        settings_.crossSection.provider ? *settings_.crossSection.provider : rutherford_;
    thread_local Workspace work;
    prepare_candidate(settings_, experiment, output);
    for (std::size_t i = 0; i < output.spectra.size(); ++i) {
        if (stopped())
            throw std::runtime_error("simulation cancelled");
        const auto &measurement = experiment.setup.measurements[i];
        const auto calculate = [&]<bool scatter> {
            const auto renderBrick = [&](const Brick &brick) {
                // With zero incident width, the cross-section integral over energy
                // reduces to the deterministic brick yield, including at the cutoff.
                if (settings_.crossSection.weighting != CrossSectionWeighting::fast &&
                    (brick.front.variance > 0. || brick.rear.variance > 0. ||
                     brick.selection != ReactionSelection::all)) {
                    render_weighted_brick<scatter>(*this, settings_, brick);
                    return;
                }
                visit_ejectiles(brick, [&](const Ejectile &job) {
                    const double yield = brick.exposure * job.target->fraction *
                                         ejectile_cross_section(job) * 1e-12;
                    render_ejectile<scatter>(*this, settings_, job, yield);
                });
            };
            if (porous)
                simulate_measurement<true, scatter>(*this, settings_, crossSection, experiment, measurement, output.spectra[i],
                                           work, output, output.probed_depths[i], saveElemental, deferPileup, renderBrick);
            else
                simulate_measurement<false, scatter>(*this, settings_, crossSection, experiment, measurement, output.spectra[i],
                                     work, output, output.probed_depths[i], saveElemental, deferPileup, renderBrick);
        };
        if (settings_.scattering.smallAngleModel == SmallAngleScatteringModel::none)
            calculate.template operator()<false>();
        else
            calculate.template operator()<true>();
    }
}

std::vector<ibeamcore::simulation::Result> IBeamEngine::simulate_batch(std::span<const ibeamcore::Experiment> inputs,
                                                   ibeamcore::simulation::Progress progress) {
    std::vector<ibeamcore::simulation::Result> results(inputs.size());
    simulate_batch(inputs, results, std::move(progress));
    return results;
}

void IBeamEngine::simulate_batch(std::span<const ibeamcore::Experiment> inputs,
                                    std::span<ibeamcore::simulation::Result> outputs, ibeamcore::simulation::Progress progress) {
    simulate_batch(inputs, outputs, false, std::move(progress));
}

std::vector<ibeamcore::simulation::Result> IBeamEngine::simulate_batch(
    std::span<const ibeamcore::Experiment> inputs, bool save_elemental_spectra) {
    std::vector<ibeamcore::simulation::Result> results(inputs.size());
    simulate_batch(inputs, results, save_elemental_spectra, {});
    return results;
}

void IBeamEngine::simulate_batch(std::span<const ibeamcore::Experiment> inputs,
                                 std::span<ibeamcore::simulation::Result> outputs,
                                 bool saveElemental, ibeamcore::simulation::Progress progress) {
    if (inputs.size() != outputs.size())
        throw std::invalid_argument("simulation batch dimensions differ");
    if (inputs.empty())
        return;
    std::atomic_size_t next = 0;
    std::mutex progressMutex;
    std::size_t completed = 0;
    std::exception_ptr callbackError;
    const auto workerCount = executor_ ? std::min(batchWorkers_, inputs.size()) : 1;
    // Interactive runs can request elemental spectra through a one-candidate
    // batch. Keep their advisory diagnostics without repeating them in fits.
    const bool advisoryDiagnostics = inputs.size() == 1;
    auto run = [&] {
        for (;;) {
            const auto i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= inputs.size())
                return;
            try {
                simulate_candidate(inputs[i], outputs[i], saveElemental, advisoryDiagnostics);
            } catch (const std::exception &error) {
                fail_candidate(outputs[i], error);
            }
            if (progress) {
                std::lock_guard lock(progressMutex);
                ++completed;
                if (!callbackError) {
                    try {
                        progress(completed, inputs.size());
                    } catch (...) {
                        callbackError = std::current_exception();
                    }
                }
            }
        }
    };

    if (!executor_) {
        run();
    } else {
        std::list<std::packaged_task<void()>> jobs;
        std::vector<std::future<void>> results;
        for (std::size_t i = 0; i < workerCount; ++i)
            results.push_back(jobs.emplace_back(run).get_future());
        auto &pool = *executor_->impl_;
        {
            std::lock_guard lock(pool.mutex);
            pool.jobs.splice(pool.jobs.end(), jobs);
        }
        pool.ready.notify_all();
        std::exception_ptr workerError;
        for (auto &result : results) {
            try {
                result.get();
            } catch (...) {
                workerError = std::current_exception();
            }
        }
        if (workerError)
            std::rethrow_exception(workerError);
    }
    if (callbackError)
        std::rethrow_exception(callbackError);
}

std::string IBeamEngine::provenance() const {
    const auto defaultCrossSection =
        settings_.crossSection.provider ? settings_.crossSection.provider->provenance() : rutherford_.provenance();
    auto result = std::string("ibeamsim-v2;cross-section=") + defaultCrossSection +
                  ";stopping=" + (settings_.stopping.electronic ? settings_.stopping.electronic->provenance() : "none") +
                  ";channels=" + std::to_string(settings_.channels) +
                  ";cutoff=" + std::to_string(settings_.transport.cutoffKeV) +
                  ";cumulant-perturbation-order=" + std::to_string(settings_.transport.cumulantPerturbationOrder) +
                  ";incident-step-mode=" + (settings_.transport.incident.mode == StepMode::adaptive ? "adaptive" : "fixed") +
                  ";incident-step=" + std::to_string(settings_.transport.incident.energy_loss_kev()) +
                  ";outgoing-step=" + std::to_string(settings_.transport.outgoing.energy_loss_kev()) +
                  ";outgoing-step-mode=" + (settings_.transport.outgoing.mode == StepMode::adaptive ? "adaptive" : "fixed") +
                  ";reaction-sampling-tolerance=" + std::to_string(settings_.crossSection.reactionSamplingTolerance) +
                  ";weighting-tolerance=" + std::to_string(settings_.crossSection.weightingTolerance) +
                  ";reuse-rutherford-quadratics=" + std::to_string(settings_.crossSection.reuseRutherfordQuadratics) +
                  ";retained-cumulants=" + std::to_string(settings_.spectrum_cumulant_order()) +
                  ";microscopic-third-rate=" + std::to_string(static_cast<int>(settings_.transport.microscopicThirdRate)) +
                  ";spectrum-reconstruction=" + std::to_string(static_cast<int>(settings_.detectorResponse.reconstruction)) +
                  ";spectrum-assembly=" + std::to_string(static_cast<int>(settings_.detectorResponse.assembly)) +
                  ";assembly-width-classes-per-octave=" + std::to_string(settings_.detectorResponse.groupWidthClassesPerOctave) +
                  ";assembly-group-width-kev=" + std::to_string(settings_.detectorResponse.groupWidthKeV) +
                  ";assembly-group-width-fwhm-fraction=" + std::to_string(settings_.detectorResponse.groupWidthFwhmFraction) +
                  ";gaussian-lookup=" + std::to_string(settings_.detectorResponse.evaluation == GaussianEvaluation::lookup) +
                  ";straggling=" + straggling_name(settings_.straggling.model) +
                  ";nuclear-straggling=" +
                  (settings_.straggling.nuclearModel == NuclearStragglingModel::bohr ? "bohr" : "none") +
                  (settings_.pileup.pulseRiseTimeS ? ";pileup_model=accurate" : "") +
                  (settings_.pileup.resolvingTimeS ? ";pileup=" + std::to_string(*settings_.pileup.resolvingTimeS) : "") +
                  ";include-elastic=" + std::to_string(settings_.crossSection.includeElastic) +
                  ";cross-section-weighting=" + std::to_string(static_cast<int>(settings_.crossSection.weighting)) +
                  ";rutherford-screening=" + std::to_string(static_cast<int>(settings_.crossSection.rutherfordScreening)) +
                  ";nuclear-stopping=" + std::to_string(settings_.stopping.nuclear == NuclearStoppingModel::tabulated);
    switch (settings_.scattering.smallAngleModel) {
    case SmallAngleScatteringModel::none: break;
    case SmallAngleScatteringModel::amsel: result += ";small-angle-scattering=amsel"; break;
    case SmallAngleScatteringModel::szilagyi: result += ";small-angle-scattering=szilagyi"; break;
    }
    if (settings_.straggling.corrections && settings_.straggling.corrections->model() == settings_.straggling.model)
        result += ";straggling-data=" + settings_.straggling.corrections->provenance();
    for (const auto &item : settings_.measurements)
        result += ";" + item.measurement + "=" +
                  (item.crossSection ? item.crossSection->provenance() : defaultCrossSection) +
                  (item.detected == DetectedProduct::first ? ",first" : ",second") +
                  (item.pileupResolvingTime ? ",pileup=" + std::to_string(*item.pileupResolvingTime) : "") +
                  (item.calibration == CalibrationConvention::channel_lower_edges
                       ? ",channel-lower-edges" : ",channel-centers");
    return result;
}
}
