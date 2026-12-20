#include "detector_response.h"
#include "layer_geometry.h"
#include "multiple_scattering.h"

#include <ibeamsim/engine.h>
#include <ibeamcore/isotopes.h>
#include <ibeamcore/processing/pileup.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <deque>
#include <map>
#include <tuple>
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
// Grid construction mixes the elemental data in bulk. A short probe
// avoids building grids for brief exits while limiting repeated stepping.
constexpr std::size_t rangeActivationSteps = 24;

struct FaceArrival {
    double energy = 0;
    double variance = 0;
    double scatteringVariance = 0;
};

struct SharedFace {
    std::size_t brick = 0;
    FaceArrival arrival;
};

struct TargetIsotope {
    ReactionChannel channel;
    double fraction;
    bool elastic;
    KinematicSolutions atOneKeV;
    std::array<double, 2> sigma;
    std::array<double, 2> angularDerivativePerKeV{};
    ibeamcore::Counts *elementCounts = nullptr;
    mutable std::array<SharedFace, 2> rearFaces{};
};

struct RangeTable {
    bool attempted = false;
    bool active = false;
    bool rememberMaterial = false;
    bool hasVariance = false;
    std::size_t remainingSteps = 0;
    std::size_t failedSteps = 0;
    double maximumEnergy = 0;
    double spacing = 0;
    ibeamcore::Layer material;
    std::vector<double> ranges, stoppingPowers, varianceIntegral;
};

struct ProductRanges {
    Ion ion;
    std::size_t steps;
    std::vector<RangeTable> layers;
};

struct Workspace {
    std::vector<double> edges, pileup, crossSectionBoundaries;
    std::vector<CrossSectionStepInterval> crossSectionIntervals;
    std::vector<double> crossSectionStepCaps;
    std::vector<TargetIsotope> isotopes;
    std::vector<ReactionChannel> channels;
    std::vector<RangeTable> outgoingRanges;
    std::deque<ProductRanges> productRanges;
    std::weak_ptr<const StoppingPowerProvider> rangeProvider;
    std::weak_ptr<const StragglingCorrections> rangeCorrections;
    std::optional<Ion> rangeProjectile;
    double rangeCutoff = 0, rangeStep = 0;
    bool rangeNuclear = false;
    bool rangeHasVariance = false;
    StragglingModel rangeStraggling = StragglingModel::none;
    NuclearStragglingModel rangeNuclearStraggling = NuclearStragglingModel::none;
    ibeamcore::processing::PileupWorkspace pileupWork;
};

double stopping(const CalculationSettings &settings, Ion particle, const ibeamcore::Layer &material,
                double energy) {
    if (!settings.stopping.electronic)
        return 0;
    const auto value = settings.stopping.electronic->evaluate(particle, material, energy);
    const double total = value.electronic + (settings.stopping.nuclear == NuclearStoppingModel::tabulated ? value.nuclear : 0);
    if (!std::isfinite(total) || total < 0)
        throw std::domain_error("invalid stopping power");
    return total;
}

double bohr_variance_rate(const ibeamcore::Layer &material, Ion particle) {
    double meanZ = 0;
    for (const auto &species : material.species)
        if (species.concentration > 0)
            meanZ += species.concentration * ibeamcore::atomic_number(species.element);
    // SIMNRA Eq. 4.59 uses 10^18 atoms/cm², while transport uses 10^15.
    return 0.00026 * particle.atomicNumber * particle.atomicNumber * meanZ;
}

bool has_straggling(const CalculationSettings &settings) {
    return settings.straggling.model != StragglingModel::none ||
           settings.straggling.nuclearModel != NuclearStragglingModel::none;
}

bool has_electronic_corrections(StragglingModel model) {
    return model == StragglingModel::chu || model == StragglingModel::chu_yang;
}

double constant_variance_rate(const CalculationSettings &settings,
                              const ibeamcore::Layer &material, Ion particle) {
    double rate = settings.straggling.model == StragglingModel::bohr
        ? bohr_variance_rate(material, particle) : 0.;
    if (settings.straggling.nuclearModel == NuclearStragglingModel::bohr) {
        double mixture = 0.;
        for (const auto &species : material.species) {
            if (species.concentration == 0)
                continue;
            const auto charge = ibeamcore::atomic_number(species.element);
            for (const auto &isotope : ibeamcore::resolved_isotopes(species)) {
                if (isotope.fraction == 0)
                    continue;
                const double targetMass = ion(species.element, isotope.massNumber).massU;
                const double term = charge * particle.massU / (particle.massU + targetMass);
                mixture += species.concentration * isotope.fraction * term * term;
            }
        }
        // SIMNRA Eq. 4.70 uses 10^18 atoms/cm². Transport uses 10^15.
        rate += 0.00026 * particle.atomicNumber * particle.atomicNumber * mixture;
    }
    return rate;
}

double propagated_variance(const CalculationSettings &settings, Ion particle,
                           const ibeamcore::Layer &material, double variance, double power,
                           double start, double end, double distance, double rate,
                           double finalPower = -1.) {
    const double ratio = power > 0 && end > settings.transport.cutoffKeV
        ? (finalPower >= 0. ? finalPower : stopping(settings, particle, material, end)) / power : 1.;
    if (has_electronic_corrections(settings.straggling.model))
        rate += settings.straggling.corrections->variance_rate(particle, material,
                                                             std::midpoint(start, end));
    return ratio * ratio * variance + rate * distance;
}

bool uses_face_only_transport(const CalculationSettings &settings) {
    return settings.straggling.model == StragglingModel::none ||
           settings.straggling.model == StragglingModel::chu_yang;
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

double step_width(double stepKeV, double energy, double power,
                  double remaining) {
    if (power == 0)
        return remaining;
    return std::min(remaining, std::min(stepKeV, energy * 0.25) / power);
}

double advance(const CalculationSettings &settings, Ion particle, const ibeamcore::Layer &layer,
               double energy, double power, double distance) {
    const double midpoint = energy - power * distance / 2;
    return std::max(0., energy - distance * stopping(settings, particle, layer, midpoint));
}

// Elemental correction factors depend on the ion and energy grid. A worker
// can reuse them when candidate layer compositions change.
std::span<const double> correction_grid(const IBeamEngine &simulator,
                                        const CalculationSettings &settings, Ion moving,
                                        const ibeamcore::Layer &material,
                                        std::size_t count, double spacing) {
    using ElementKey = std::tuple<int, int, double, int>;
    struct Cache {
        std::weak_ptr<const StragglingCorrections> provider;
        double cutoff = 0, spacing = 0;
        std::map<ElementKey, std::vector<double>> factors;
        std::vector<double> mixture;
    };
    thread_local Cache cache;
    if (cache.provider.lock() != settings.straggling.corrections ||
        cache.cutoff != settings.transport.cutoffKeV || cache.spacing != spacing) {
        cache.provider = settings.straggling.corrections;
        cache.cutoff = settings.transport.cutoffKeV;
        cache.spacing = spacing;
        cache.factors.clear();
    }
    cache.mixture.assign(count, 0.);
    for (const auto &species : material.species) {
        if (species.concentration <= 0)
            continue;
        const int z = ibeamcore::atomic_number(species.element);
        const ElementKey key{moving.atomicNumber, moving.massNumber, moving.massU, z};
        if (cache.factors.size() >= 32 && !cache.factors.contains(key))
            cache.factors.clear();
        auto &factors = cache.factors[key];
        if (factors.size() < count)
            factors.reserve(count);
        for (std::size_t i = factors.size(); i < count; ++i) {
            if (i % 128 == 0 && simulator.stopped())
                throw std::runtime_error("simulation cancelled");
            const double energy = settings.transport.cutoffKeV + static_cast<double>(i) * spacing;
            factors.push_back(settings.straggling.corrections->factor(moving, z, energy));
        }
        const double concentrationZ = species.concentration * z;
        for (std::size_t i = 0; i < count; ++i)
            cache.mixture[i] += concentrationZ * factors[i];
    }
    return cache.mixture;
}

void build_ranges(RangeTable &table, const IBeamEngine &simulator,
                  const CalculationSettings &settings, Ion moving, const ibeamcore::Layer &material,
                  std::size_t size, double spacing, bool withVariance) {
    const auto oldSize = table.ranges.size();
    if (size < oldSize || (table.failedSteps && size >= table.failedSteps))
        return;
    const auto start = oldSize == 0 ? 0 : oldSize - 1;
    const auto restore = [&] {
        table.ranges.resize(oldSize);
        if (withVariance) {
            table.stoppingPowers.resize(oldSize);
            table.varianceIntegral.resize(oldSize);
        }
    };
    const auto append = [&] {
        thread_local std::vector<StoppingPower> stoppingGrid;
        stoppingGrid.resize(size - start + 1);
        settings.stopping.electronic->evaluate_grid(moving, material, settings.transport.cutoffKeV, spacing, stoppingGrid, start);
        const auto totalPower = [&](std::size_t i) {
            const auto &power = stoppingGrid[i - start];
            const double total = power.electronic + (settings.stopping.nuclear == NuclearStoppingModel::tabulated ? power.nuclear : 0);
            if (!std::isfinite(total) || total < 0)
                throw std::domain_error("invalid stopping power");
            return total;
        };
        double previous = totalPower(start);
        const double baseRate = withVariance ? constant_variance_rate(settings, material, moving) : 0.;
        const double poreRate = withVariance ? layer_geometry::pore_path_variance_rate(material) : 0.;
        const auto corrections = withVariance && has_electronic_corrections(settings.straggling.model)
            ? correction_grid(simulator, settings, moving, material, size + 1, spacing)
            : std::span<const double>{};
        const double scale = 0.00026 * moving.atomicNumber * moving.atomicNumber;
        const auto integrand = [&](std::size_t i, double power) {
            const double rate = baseRate + (corrections.empty() ? 0. : scale * corrections[i]);
            // Porosity contributes S^2 times the variance in solid path length.
            return rate / (power * power * power) + poreRate / power;
        };
        if (previous <= 0)
            return false;
        table.ranges.resize(size + 1);
        if (withVariance) {
            table.stoppingPowers.resize(size + 1);
            table.varianceIntegral.resize(size + 1);
            if (oldSize == 0) {
                table.stoppingPowers[0] = previous;
                table.varianceIntegral[0] = 0;
            }
        }
        double previousVarianceRate = withVariance ? integrand(start, previous) : 0.;
        for (std::size_t i = start + 1; i <= size; ++i) {
            if (i % 128 == 0 && simulator.stopped())
                throw std::runtime_error("simulation cancelled");
            const double next = totalPower(i);
            if (next <= 0)
                return false;
            const double range = table.ranges[i - 1] + spacing / 2 * (1 / previous + 1 / next);
            if (!std::isfinite(range) || range <= table.ranges[i - 1])
                return false;
            table.ranges[i] = range;
            if (withVariance) {
                const double varianceRate = integrand(i, next);
                table.stoppingPowers[i] = next;
                table.varianceIntegral[i] = table.varianceIntegral[i - 1] +
                    spacing / 2 * (previousVarianceRate + varianceRate);
                if (!std::isfinite(table.varianceIntegral[i]))
                    return false;
                previousVarianceRate = varianceRate;
            }
            previous = next;
        }
        return true;
    };
    try {
        if (append()) {
            if (oldSize == 0 && table.rememberMaterial)
                table.material = material;
            table.hasVariance = withVariance;
            table.spacing = spacing;
            table.maximumEnergy = settings.transport.cutoffKeV + static_cast<double>(size) * spacing;
            return;
        }
    } catch (const std::out_of_range &) {
        // Preserve the covered prefix if the provider cannot extend the grid.
    } catch (...) {
        restore();
        throw;
    }
    restore();
    table.failedSteps = size;
}

struct RangeArrival {
    double energy;
    double initialPower = 1, finalPower = 1, addedVariance = 0;
};

RangeArrival range_arrival(const RangeTable &table, double cutoff, double energy, double distance,
                           bool withVariance) {
    const double coordinate = (energy - cutoff) / table.spacing;
    const auto index = std::min(static_cast<std::size_t>(coordinate), table.ranges.size() - 2);
    const double startFraction = std::clamp(coordinate - static_cast<double>(index), 0., 1.);
    const double range = std::lerp(table.ranges[index], table.ranges[index + 1], startFraction);
    const double remaining = range - distance;
    if (remaining <= 0)
        return {cutoff};
    const auto upper = std::lower_bound(table.ranges.begin() + 1, table.ranges.begin() + index + 2, remaining);
    const auto lower = upper - 1;
    const double fraction = (remaining - *lower) / (*upper - *lower);
    const auto endIndex = static_cast<std::size_t>(lower - table.ranges.begin());
    RangeArrival result{cutoff + table.spacing * (static_cast<double>(endIndex) + fraction)};
    if (withVariance) {
        const auto interpolate = [](const std::vector<double> &array, std::size_t i, double f) {
            return std::lerp(array[i], array[i + 1], f);
        };
        result.initialPower = interpolate(table.stoppingPowers, index, startFraction);
        result.finalPower = interpolate(table.stoppingPowers, endIndex, fraction);
        result.addedVariance = std::max(0., interpolate(table.varianceIntegral, index, startFraction) -
                                            interpolate(table.varianceIntegral, endIndex, fraction));
    }
    return result;
}

struct SegmentPowers {
    double initial = 0.;
    double final = 0.;
    bool available = false;
};

template <bool scatter = false>
double range_transport(const RangeTable &table, double cutoff, double energy, double distance,
                       double *variance, SegmentPowers *powers = nullptr) {
    const bool needPowers = scatter && powers && table.hasVariance;
    const auto arrival = range_arrival(table, cutoff, energy, distance, variance != nullptr || needPowers);
    if (variance && arrival.energy > cutoff)
        *variance = arrival.finalPower * arrival.finalPower *
                    (*variance / (arrival.initialPower * arrival.initialPower) + arrival.addedVariance);
    if constexpr (scatter)
        if (needPowers && arrival.energy > cutoff)
            *powers = {arrival.initialPower, arrival.finalPower, true};
    return arrival.energy;
}

template <bool scatter = false>
double transport(const IBeamEngine &simulator, const CalculationSettings &settings, Ion moving,
                 const ibeamcore::Layer &material, double energy, double distance,
                 RangeTable *table, std::size_t rangeSteps, double rangeSpacing, double *variance,
                 bool buildVariance, SegmentPowers *powers = nullptr) {
    if (distance <= 0 || energy <= settings.transport.cutoffKeV)
        return energy;
    const double maximumEnergy = settings.transport.cutoffKeV + static_cast<double>(rangeSteps) * rangeSpacing;
    if (table && table->active) {
        if (energy > table->maximumEnergy && energy <= maximumEnergy)
            build_ranges(*table, simulator, settings, moving, material, rangeSteps,
                         rangeSpacing, buildVariance);
        if (energy <= std::min(maximumEnergy, table->maximumEnergy))
            return range_transport<scatter>(*table, settings.transport.cutoffKeV, energy, distance, variance, powers);
    }
    const double rate = variance ? constant_variance_rate(settings, material, moving) : 0.;
    const double poreRate = variance && layer_geometry::porous(material)
        ? layer_geometry::pore_path_variance_rate(material) : 0.;
    const double initialDistance = distance;
    while (distance > 0 && energy > settings.transport.cutoffKeV) {
        if (simulator.stopped())
            throw std::runtime_error("simulation cancelled");
        const double power = stopping(settings, moving, material, energy);
        if (table && !table->attempted && --table->remainingSteps == 0) {
            table->attempted = true;
            if (table->ranges.empty() || table->maximumEnergy < maximumEnergy)
                build_ranges(*table, simulator, settings, moving, material, rangeSteps,
                             rangeSpacing, buildVariance);
            table->active = !table->ranges.empty();
            if (table->active && energy <= std::min(maximumEnergy, table->maximumEnergy)) {
                if (poreRate > 0.)
                    *variance += power * power * poreRate * (initialDistance - distance);
                return range_transport(*table, settings.transport.cutoffKeV, energy, distance, variance);
            }
        }
        const double step = step_width(settings.transport.outgoing.energy_loss_kev(), energy, power, distance);
        if (distance - step == distance)
            throw std::runtime_error("outgoing transport step is too small");
        const double end = advance(settings, moving, material, energy, power, step);
        if (variance)
            *variance = propagated_variance(settings, moving, material, *variance,
                                             power, energy, end, step, rate);
        energy = end;
        distance -= step;
    }
    if (poreRate > 0. && energy > settings.transport.cutoffKeV) {
        const double power = stopping(settings, moving, material, energy);
        *variance += power * power * poreRate * initialDistance;
    }
    return energy;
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

struct CollisionPath {
    const ibeamcore::Experiment &experiment;
    const ibeamcore::DetectorFoil *foil;
    const DifferentialCrossSection &crossSection;
    DetectedProduct detected;
    RutherfordScreening screening;
    double cosOut, cosLab, detectorSigma;
    ScatteringGeometry *scattering;
    ibeamcore::Spectrum &output;
    Workspace &work;
    const ibeamcore::Detector &calibration;
    bool straggle, reuseRanges;
    std::size_t rangeSteps;
    double rangeSpacing;
};

struct Brick {
    const CollisionPath *path = nullptr;
    std::size_t layer = 0;
    double position = 0, energy = 0, variance = 0, exposure = 0;
    double depthWidth = 0, energyWidth = 0;
    bool averageCrossSection = false;
    std::size_t sequence = 0;
    double frontVariance = 0, rearVariance = 0;
    const std::array<multiple_scattering::Moments, 3> *incidentScattering = nullptr;
};

void apply_measurement_pileup(const CalculationSettings &settings,
                              const ibeamcore::Measurement &measurement,
                              ibeamcore::Counts &counts, Workspace &work) {
    auto time = settings.pileup.resolvingTimeS;
    for (const auto &option : settings.measurements)
        if (option.measurement == measurement.label && option.pileupResolvingTime)
            time = option.pileupResolvingTime;
    if (time) {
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
               bool saveElemental, bool deferPileup, bool reuseThicknessRanges, auto &&renderBrick) {
    if (simulator.stopped())
        throw std::runtime_error("simulation cancelled");
    const auto configuration = std::find_if(settings.measurements.begin(), settings.measurements.end(),
        [&](const auto &item) { return item.measurement == measurement.label; });
    const auto detected = configuration == settings.measurements.end()
                              ? DetectedProduct::first : configuration->detected;
    const DifferentialCrossSection &crossSection =
        configuration != settings.measurements.end() && configuration->crossSection
            ? *configuration->crossSection : defaultCrossSection;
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
    const bool straggle = has_straggling(settings) || porous;
    const double beamSigma = fwhmToSigma * measurement.beam.spread;
    const double detectorSigma = fwhmToSigma * measurement.detector.resolution;
    double incomingVariance = beamSigma * beamSigma;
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
    const bool reuseRanges = settings.stopping.electronic && (!straggle || varianceRanges) && settings.transport.outgoing.mode == StepMode::adaptive &&
                             detected == DetectedProduct::first;
    // Variance uses the integral of G/S^3, which can vary more rapidly than 1/S.
    const double outgoingSpacing = std::min(128., settings.transport.outgoing.adaptiveMaxEnergyLossKeV);
    const double rangeSpacing = varianceRanges ? outgoingSpacing / 4 : outgoingSpacing;
    std::size_t rangeSteps = 0;
    if (reuseRanges) {
        const double gridSteps = std::floor((energy - settings.transport.cutoffKeV) / rangeSpacing);
        if (gridSteps >= 1 && gridSteps <= 65536)
            rangeSteps = static_cast<std::size_t>(gridSteps);
        const bool samePhysics = work.rangeProvider.lock() == settings.stopping.electronic &&
            work.rangeProjectile == projectile && work.rangeCutoff == settings.transport.cutoffKeV &&
            work.rangeStep == rangeSpacing && work.rangeHasVariance == straggle && work.rangeNuclear == (settings.stopping.nuclear == NuclearStoppingModel::tabulated) &&
            work.rangeStraggling == settings.straggling.model &&
            work.rangeNuclearStraggling == settings.straggling.nuclearModel &&
            work.rangeCorrections.lock() == settings.straggling.corrections;
        const auto resetTables = [&](std::vector<RangeTable> &tables) {
            tables.resize(layers.size());
            for (std::size_t i = 0; i < layers.size(); ++i) {
                auto &table = tables[i];
                if (!samePhysics || (!reuseThicknessRanges && table.material != layers[i]))
                    table.ranges.clear();
                table.rememberMaterial = true;
                // Cached grid values leave the per-candidate activation decision intact.
                table.active = false;
                table.attempted = rangeSteps == 0;
                table.failedSteps = 0;
                table.remainingSteps = rangeActivationSteps;
            }
        };
        resetTables(work.outgoingRanges);
        constexpr std::size_t cachedProducts = 8;
        if (!samePhysics)
            work.productRanges.clear();
        while (work.productRanges.size() > cachedProducts)
            work.productRanges.pop_front();
        for (auto &product : work.productRanges) {
            product.steps = 0;
            resetTables(product.layers);
        }
        work.rangeProvider = settings.stopping.electronic;
        work.rangeProjectile = projectile;
        work.rangeCutoff = settings.transport.cutoffKeV;
        work.rangeStep = rangeSpacing;
        work.rangeHasVariance = straggle;
        work.rangeNuclear = settings.stopping.nuclear == NuclearStoppingModel::tabulated;
        work.rangeStraggling = settings.straggling.model;
        work.rangeNuclearStraggling = settings.straggling.nuclearModel;
        work.rangeCorrections = settings.straggling.corrections;
    }
    const CollisionPath path{experiment, foil == experiment.sample.foils.end() ? nullptr : &*foil,
                             crossSection, detected, settings.crossSection.rutherfordScreening,
                             cosOut, cosLab, detectorSigma, scatter ? &*scatteringGeometry : nullptr, output, work, calibration,
                             straggle, reuseRanges, rangeSteps, rangeSpacing};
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
                    if (target.elastic)
                        target.atOneKeV = two_body(channel, detected, 1, cosLab);
                    crossSection.append_energy_boundaries(channel, detected, cosLab,
                                                          work.crossSectionBoundaries);
                    if (adaptive) {
                        crossSection.append_step_intervals(channel, detected, cosLab,
                                                           work.crossSectionIntervals);
                        nonelastic |= !target.elastic;
                    }
                    for (unsigned j = 0; j < target.atOneKeV.size; ++j) {
                        maximumK = std::max(maximumK, target.atOneKeV.values[j].energyKeV);
                        if constexpr (scatter)
                            target.angularDerivativePerKeV[j] =
                                scatteringGeometry->angular_derivative(channel, detected, 1., target.atOneKeV.values[j].energyKeV);
                        target.sigma[j] = fwhmToSigma * std::hypot(measurement.detector.resolution,
                            measurement.beam.spread * target.atOneKeV.values[j].energyKeV);
                    }
                    work.isotopes.push_back(target);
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
        double depth = 0;
        double incomingPower = stopping(settings, projectile, layer, energy);
        const bool midpointVariance = straggle && !uses_face_only_transport(settings);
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
            const auto next = std::lower_bound(boundaries.begin(), boundaries.end(), energy);
            if (adaptive) {
                // Rutherford rises as E^-2 at low energy.
                stepKeV = std::min(stepKeV, energy * 0.025);
                if (!caps.empty() && next != boundaries.end())
                    stepKeV = std::min(stepKeV, caps[static_cast<std::size_t>(next - boundaries.begin())]);
            }
            const double remainingPath = (layer.thickness - depth) / cosIn;
            const double power = incomingPower;
            double distance = step_width(stepKeV, energy, power, std::min(maxBrickPath, remainingPath));
            const auto energy_after = [&](double path) {
                return advance(settings, projectile, layer, energy, power, path);
            };
            double end = energy_after(distance);
            double boundary = settings.transport.cutoffKeV;
            if (next != boundaries.begin())
                boundary = std::max(boundary, *(next - 1));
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
            const double width = cosIn * distance;
            const double midpoint = (energy + end) / 2;
            const double collisionVariance = midpointVariance
                ? propagated_variance(settings, projectile, layer, incomingVariance,
                                      power, energy, midpoint, distance / 2, incomingRate) +
                  addPoreVariance(midpoint, distance / 2) : incomingVariance;
            if (depth + width == depth)
                throw std::runtime_error("incoming transport step is too small");
            const double position = depth + width / 2;
            const double endDepth = std::min(layer.thickness, depth + width);
            const bool aboveCutoff = end > settings.transport.cutoffKeV;
            if (aboveCutoff && (endDepth < layer.thickness || (straggle && power > 0.)))
                incomingPower = stopping(settings, projectile, layer, end);
            const double endVariance = straggle && end > settings.transport.cutoffKeV
                ? propagated_variance(settings, projectile, layer, incomingVariance,
                                      power, energy, end, distance, incomingRate, incomingPower) +
                  addPoreVariance(end, distance) : incomingVariance;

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
                advanceScattering(faceScattering[1], midpoint, distance / 2, false);
                if (end > 0.)
                    advanceScattering(incidentScattering, end, distance, true);
                faceScattering[2] = incidentScattering;
            }
            renderBrick(Brick{&path, i, position, midpoint, collisionVariance, exposure * distance,
                              width, energy - end, integrateCrossSection, ++sequence,
                              incomingVariance, endVariance, scatter ? &faceScattering : nullptr});

            depth = endDepth;
            incomingVariance = endVariance;
            energy = end;
        }
        completedDepth += depth;
    }
    probedDepth = completedDepth;
    for (auto &element : elements) {
        const auto size = element.counts.size();
        for (std::size_t channel = 0; channel < size; ++channel)
            output.counts[channel] += element.counts[channel];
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

double brick_cross_section(const Brick &brick, const CrossSectionQuery &query) {
    const auto &provider = brick.path->crossSection;
    return brick.averageCrossSection && brick.energyWidth > 0.
        ? provider.mean_mb_per_sr(query, brick.energy - brick.energyWidth / 2,
                                 brick.energy + brick.energyWidth / 2)
        : provider.mb_per_sr(query);
}

void visit_ejectiles(const Brick &brick, auto &&visit) {
    const auto &path = *brick.path;
    for (const auto &target : path.work.isotopes) {
        const auto solutions = target.elastic ? target.atOneKeV :
            two_body(target.channel, path.detected, brick.energy, path.cosLab);
        for (unsigned branch = 0; branch < solutions.size; ++branch) {
            const auto solution = solutions.values[branch];
            const double xs = target.elastic ? 0. : brick_cross_section(brick,
                {target.channel, path.detected, brick.energy, path.cosLab, solution, solutions.size, path.screening});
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
        auto solution = job.solution;
        solution.energyKeV *= job.brick->energy;
        xs = brick_cross_section(*job.brick, {job.target->channel, path.detected, job.brick->energy,
                                        path.cosLab, solution, job.target->atOneKeV.size, path.screening});
    }
    if (!(xs >= 0) || !std::isfinite(xs))
        throw std::domain_error("invalid differential cross section");
    return xs;
}

struct RangePlan {
    std::vector<RangeTable> *tables = nullptr;
    std::size_t steps = 0;
    const std::size_t *productSteps = nullptr;

    std::size_t grid_steps() const { return productSteps ? *productSteps : steps; }
};

RangePlan outgoing_ranges(const CollisionPath &path, const CalculationSettings &settings,
                          Ion moving, double energy) {
    if (!path.reuseRanges || !path.rangeSteps || energy <= settings.transport.cutoffKeV)
        return {};
    if (moving == path.work.rangeProjectile &&
        energy <= settings.transport.cutoffKeV + static_cast<double>(path.rangeSteps) * path.rangeSpacing)
        return {&path.work.outgoingRanges, path.rangeSteps};

    auto &products = path.work.productRanges;
    auto product = std::find_if(products.begin(), products.end(), [&](const ProductRanges &entry) {
        return entry.ion == moving;
    });
    if (product != products.end() &&
        energy <= settings.transport.cutoffKeV + static_cast<double>(product->steps) * path.rangeSpacing)
        return {&product->layers, 0, &product->steps};

    // Exothermic reactions can exceed the incident beam energy. Round up
    // to a 128 keV block so nearby ejectiles reuse the covered prefix.
    const double span = std::ceil((energy - settings.transport.cutoffKeV) / 128) * 128;
    const double gridSteps = std::ceil(span / path.rangeSpacing);
    if (!(gridSteps >= 1 && gridSteps <= 65536))
        return {};
    const auto required = static_cast<std::size_t>(gridSteps);
    if (product == products.end()) {
        products.push_back({moving, required,
                            std::vector<RangeTable>(path.experiment.sample.layers.size())});
        product = products.end() - 1;
        for (auto &table : product->layers) {
            table.rememberMaterial = true;
            table.remainingSteps = rangeActivationSteps;
        }
    }
    product->steps = std::max(product->steps, required);
    return {&product->layers, 0, &product->steps};
}

template <bool scatter = false>
void transport_ejectile(const IBeamEngine &simulator, const CalculationSettings &settings,
                        const Ejectile &job, double position, double &energy, double *variance,
                        multiple_scattering::Moments *scattering = nullptr,
                        std::size_t face = 0) {
    if (!settings.stopping.electronic)
        return;
    const auto &path = *job.brick->path;
    const auto &channel = job.target->channel;
    const auto moving = path.detected == DetectedProduct::first ? channel.first : channel.second;
    auto *outgoingVariance = path.straggle ? variance : nullptr;
    const auto &layers = path.experiment.sample.layers;
    const auto i = job.brick->layer;
    const auto plan = outgoing_ranges(path, settings, moving, energy);
    std::span<const double> angularWidths;
    if constexpr (scatter)
        angularWidths = path.scattering->ray_widths(settings.scattering.smallAngleModel, moving, layers, i,
                                                    job.brick->sequence, face, position, path.cosOut);
    auto through = [&](std::size_t index, double distance) {
        const double initialEnergy = energy;
        SegmentPowers powers;
        energy = transport<scatter>(simulator, settings, moving, layers[index], energy, distance,
                                    plan.tables ? &(*plan.tables)[index] : nullptr, plan.grid_steps(),
                                    path.rangeSpacing, outgoingVariance, path.straggle, &powers);
        if constexpr (scatter) {
            if (distance > 0 && energy > settings.transport.cutoffKeV) {
                const auto &material = layers[index];
                const double initialPower = powers.available ? powers.initial :
                    stopping(settings, moving, material, initialEnergy);
                const double finalPower = powers.available ? powers.final :
                    stopping(settings, moving, material, energy);
                const double increment = angularWidths[index] / (initialEnergy * energy);
                const double slope = path.scattering->outSlope;
                scattering->advance(increment, finalPower * distance * slope,
                                    initialPower > 0 ? finalPower / initialPower : 1.);
            }
        }
    };
    if (path.cosOut > 0) {
        through(i, position / path.cosOut);
        for (auto j = i; j > 0 && energy > settings.transport.cutoffKeV; --j)
            through(j - 1, layers[j - 1].thickness / path.cosOut);
    } else {
        through(i, (layers[i].thickness - position) / -path.cosOut);
        for (auto j = i + 1; j < layers.size() && energy > settings.transport.cutoffKeV; ++j)
            through(j, layers[j].thickness / -path.cosOut);
    }
    if (path.foil) {
        for (const auto &filter : path.foil->layers) {
            if (energy <= settings.transport.cutoffKeV)
                break;
            const double initialEnergy = energy;
            energy = transport(simulator, settings, moving, filter, energy,
                               filter.thickness / std::cos(path.foil->incidenceAngle * degrees),
                               nullptr, 0, 0., outgoingVariance, false);
            if constexpr (scatter) {
                if (energy > settings.transport.cutoffKeV) {
                    const double initialPower = stopping(settings, moving, filter, initialEnergy);
                    const double finalPower = stopping(settings, moving, filter, energy);
                    scattering->advance(0., 0., initialPower > 0 ? finalPower / initialPower : 1.);
                }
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

template <bool scatter = false>
FaceArrival transport_brick_position(const IBeamEngine &simulator, const CalculationSettings &settings,
                                     const Ejectile &job, double fraction, bool propagateVariance) {
    const auto &brick = *job.brick;
    const double position = brick.position + (fraction - .5) * brick.depthWidth;
    const double incident = brick.energy + (.5 - fraction) * brick.energyWidth;
    double energy = job.solution.energyKeV * incident;
    double derivative = job.solution.energyDerivative;
    if (!job.target->elastic) {
        const auto &path = *brick.path;
        const auto solutions = two_body(job.target->channel, path.detected, incident, path.cosLab);
        if (job.branch >= solutions.size)
            return {settings.transport.cutoffKeV, 0.};
        energy = solutions.values[job.branch].energyKeV;
        derivative = solutions.values[job.branch].energyDerivative;
    }
    double variance = propagateVariance
        ? derivative * derivative * std::lerp(brick.frontVariance, brick.rearVariance, fraction) : 0.;
    if constexpr (scatter) {
        const double ejectileEnergy = energy;
        multiple_scattering::Moments outgoing;
        const std::size_t sample = fraction == 0. ? 0 : fraction == 1. ? 2 : 1;
        transport_ejectile<true>(simulator, settings, job, position, energy,
                                 propagateVariance ? &variance : nullptr, &outgoing, sample);
        double spread = 0.;
        if (energy > settings.transport.cutoffKeV) {
            const auto &moments = *brick.incidentScattering;
            if (sample != 1 || fraction == .5) {
                spread = scattering_variance(job, moments[sample], outgoing, incident, ejectileEnergy, derivative);
            } else {
                const auto left = fraction < .5 ? 0 : 1;
                const double blend = 2. * fraction - left;
                const auto &a = moments[left];
                const auto &b = moments[left + 1];
                multiple_scattering::Moments incoming;
                incoming.angleVariance = std::lerp(a.angleVariance, b.angleVariance, blend);
                incoming.energyVariance = std::lerp(a.energyVariance, b.energyVariance, blend);
                incoming.covariance = std::lerp(a.covariance, b.covariance, blend);
                spread = scattering_variance(job, incoming, outgoing, incident, ejectileEnergy, derivative);
            }
        }
        return {energy, variance, spread};
    } else {
        transport_ejectile(simulator, settings, job, position, energy, propagateVariance ? &variance : nullptr);
        return {energy, variance};
    }
}

double visible_brick_yield(const Ejectile &job, double surviving, double crossing) {
    const auto &brick = *job.brick;
    const auto &path = *brick.path;
    const double incidentHigh = brick.energy + (0.5 - std::min(surviving, crossing)) * brick.energyWidth;
    const double incidentLow = brick.energy + (0.5 - std::max(surviving, crossing)) * brick.energyWidth;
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

template <bool scatter>
void render_ejectile(const IBeamEngine &simulator, const CalculationSettings &settings,
                     const Ejectile &job,
                     double variance, double yield) {
    const bool faceOnly = uses_face_only_transport(settings);
    if (yield == 0)
        return;
    const auto &path = *job.brick->path;
    double sigma = job.target->elastic && !path.straggle
        ? job.target->sigma[job.branch] : std::sqrt(variance + path.detectorSigma * path.detectorSigma);
    auto &rear = job.target->rearFaces[job.branch];
    // Targets are rebuilt per layer. A gap means this branch did not render the shared face.
    const bool faceVariance = faceOnly && path.straggle;
    const auto front = rear.brick != 0 && rear.brick == job.brick->sequence - 1
        ? rear.arrival : transport_brick_position<scatter>(simulator, settings, job, 0., faceVariance);
    const auto back = transport_brick_position<scatter>(simulator, settings, job, 1., faceVariance);
    rear = {job.brick->sequence, back};
    double lower = std::min(front.energy, back.energy);
    const double upper = std::max(front.energy, back.energy);
    if (upper <= settings.transport.cutoffKeV)
        return;
    double scatteringVariance = 0.;
    if (lower <= settings.transport.cutoffKeV) {
        const double surviving = front.energy > settings.transport.cutoffKeV ? 0. : 1.;
        double inside = surviving, outside = 1. - surviving;
        for (int iteration = 0; iteration < 16; ++iteration) {
            const double position = std::midpoint(inside, outside);
            const auto probe = transport_brick_position(simulator, settings, job, position, false);
            if (probe.energy > settings.transport.cutoffKeV)
                inside = position;
            else
                outside = position;
        }
        const double crossing = std::midpoint(inside, outside);
        yield = visible_brick_yield(job, surviving, crossing);
        lower = settings.transport.cutoffKeV;
        if (path.straggle || scatter) {
            const auto center = transport_brick_position<scatter>(simulator, settings, job,
                std::midpoint(surviving, crossing), path.straggle);
            if (path.straggle)
                sigma = std::sqrt(center.variance + path.detectorSigma * path.detectorSigma);
            if constexpr (scatter)
                scatteringVariance = center.scatteringVariance;
        }
    } else {
        if (faceVariance) {
            sigma = std::sqrt(std::midpoint(front.variance, back.variance) +
                              path.detectorSigma * path.detectorSigma);
        }
        if constexpr (scatter)
            scatteringVariance = std::midpoint(front.scatteringVariance, back.scatteringVariance);
    }

    if constexpr (scatter)
        sigma = std::sqrt(sigma * sigma + scatteringVariance);

    if (settings.channels == 0) {
        const double responseUpper = upper + detector_response::responseExtent * sigma;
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
    auto &counts = job.target->elementCounts ? *job.target->elementCounts : path.output.counts;
    if (counts.size() != path.output.counts.size())
        counts.resize(path.output.counts.size());
    detector_response::accumulate(path.work.edges, counts, lower, upper, sigma, yield,
                                  settings.detectorResponse.evaluation == GaussianEvaluation::lookup,
                                  linearSpacing);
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
    if (settings_.straggling.distribution != StragglingDistribution::gaussian)
        throw std::invalid_argument("asymmetric Gaussian straggling is not implemented");
    if (settings_.pileup.resolvingTimeS &&
        (!std::isfinite(*settings_.pileup.resolvingTimeS) || *settings_.pileup.resolvingTimeS < 0))
        throw std::invalid_argument("invalid pileup resolving time");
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
    // Elemental stopping is independent of layer thickness and roughness.
    const bool thicknessIndependent = dynamic_cast<const ElementalStoppingPower *>(settings_.stopping.electronic.get());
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
        simulate_flat_candidate(realization, component, saveElemental, porous, true,
                                thicknessIndependent && index != 0 && realization.setup.measurements.size() == 1);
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
                                           bool porous, bool deferPileup, bool reuseThicknessRanges) {
    const DifferentialCrossSection &crossSection =
        settings_.crossSection.provider ? *settings_.crossSection.provider : rutherford_;
    thread_local Workspace work;
    prepare_candidate(settings_, experiment, output);
    const bool faceOnly = uses_face_only_transport(settings_);
    for (std::size_t i = 0; i < output.spectra.size(); ++i) {
        if (stopped())
            throw std::runtime_error("simulation cancelled");
        const auto &measurement = experiment.setup.measurements[i];
        const auto calculate = [&]<bool scatter> {
            const auto renderBrick = [&](const Brick &brick) {
                visit_ejectiles(brick, [&](const Ejectile &job) {
                    double variance = 0.;
                    if (!faceOnly) {
                        const double k = job.solution.energyDerivative;
                        double energy = job.solution.energyKeV * (job.target->elastic ? brick.energy : 1.);
                        variance = k * k * brick.variance;
                        transport_ejectile(*this, settings_, job, brick.position, energy, &variance);
                    }
                    const double yield = brick.exposure * job.target->fraction *
                                         ejectile_cross_section(job) * 1e-12;
                    render_ejectile<scatter>(*this, settings_, job, variance, yield);
                });
            };
            if (porous)
                simulate_measurement<true, scatter>(*this, settings_, crossSection, experiment, measurement, output.spectra[i],
                                           work, output, output.probed_depths[i], saveElemental, deferPileup,
                                           reuseThicknessRanges, renderBrick);
            else
                simulate_measurement<false, scatter>(*this, settings_, crossSection, experiment, measurement, output.spectra[i],
                                     work, output, output.probed_depths[i], saveElemental, deferPileup,
                                     reuseThicknessRanges, renderBrick);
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
                  ";incident-step-mode=" + (settings_.transport.incident.mode == StepMode::adaptive ? "adaptive" : "fixed") +
                  ";incident-step=" + std::to_string(settings_.transport.incident.energy_loss_kev()) +
                  ";outgoing-step=" + std::to_string(settings_.transport.outgoing.energy_loss_kev()) +
                  ";outgoing-step-mode=" + (settings_.transport.outgoing.mode == StepMode::adaptive ? "adaptive" : "fixed") +
                  ";gaussian-lookup=" + std::to_string(settings_.detectorResponse.evaluation == GaussianEvaluation::lookup) +
                  ";straggling=" + straggling_name(settings_.straggling.model) +
                  ";nuclear-straggling=" +
                  (settings_.straggling.nuclearModel == NuclearStragglingModel::bohr ? "bohr" : "none") +
                  (settings_.pileup.resolvingTimeS ? ";pileup=" + std::to_string(*settings_.pileup.resolvingTimeS) : "") +
                  ";include-elastic=" + std::to_string(settings_.crossSection.includeElastic) +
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
