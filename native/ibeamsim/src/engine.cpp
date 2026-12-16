#include <ibeamsim/engine.h>
#include <ibeamcore/isotopes.h>
#include <ibeamcore/processing/pileup.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <coroutine>
#include <future>
#include <list>
#include <mutex>
#include <numbers>
#include <numeric>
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
constexpr double responseExtent = 8;

// Shared by all workers and independent of detector calibration and FWHM.
// The Gaussian deposition interval is ±8 sigma (approximately ±5.66 here).
constexpr int erfGridScale = 2048;
constexpr int erfGridRadius = 6 * erfGridScale;
const auto erfGrid = [] {
    std::array<double, 2 * erfGridRadius + 1> values{};
    for (int i = -erfGridRadius; i <= erfGridRadius; ++i)
        values[i + erfGridRadius] = std::erf(static_cast<double>(i) / erfGridScale);
    return values;
}();

double lookup_erf(double x) {
    const double coordinate = std::clamp(x * erfGridScale + erfGridRadius, 0.,
                                        static_cast<double>(2 * erfGridRadius));
    const auto index = std::min(static_cast<std::size_t>(coordinate), erfGrid.size() - 2);
    const double low = erfGrid[index];
    return low + (coordinate - static_cast<double>(index)) * (erfGrid[index + 1] - low);
}

struct TargetIsotope {
    ReactionChannel channel;
    double fraction;
    bool elastic;
    KinematicSolutions atOneKeV;
    std::array<double, 2> sigma;
};

struct RangeTable {
    bool attempted = false;
    bool active = false;
    std::size_t remainingSteps = 0;
    double maximumEnergy = 0;
    double spacing = 0;
    ibeamcore::Layer material;
    std::vector<double> ranges, stoppingPowers, varianceIntegral;
};

struct Workspace {
    std::vector<double> edges, pileup, crossSectionBoundaries;
    std::vector<TargetIsotope> isotopes;
    std::vector<ReactionChannel> channels;
    std::vector<RangeTable> outgoingRanges;
    std::weak_ptr<const StoppingPowerProvider> rangeProvider;
    std::weak_ptr<const StragglingCorrections> rangeCorrections;
    std::optional<Ion> rangeProjectile;
    double rangeCutoff = 0, rangeStep = 0;
    bool rangeNuclear = false;
    StragglingModel rangeStraggling = StragglingModel::none;
    ibeamcore::processing::PileupWorkspace pileupWork;
};

double stopping(const CalculationSettings &settings, Ion particle, const ibeamcore::Layer &material,
                double energy) {
    if (!settings.stopping)
        return 0;
    const auto value = settings.stopping->evaluate(particle, material, energy);
    const double total = value.electronic + (settings.nuclearStopping ? value.nuclear : 0);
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

double propagated_variance(const CalculationSettings &settings, Ion particle,
                           const ibeamcore::Layer &material, double variance, double power,
                           double start, double end, double distance, double rate) {
    const double ratio = power > 0 && end > settings.cutoffKeV
                             ? stopping(settings, particle, material, end) / power : 1.;
    if (settings.straggling != StragglingModel::bohr)
        rate = settings.stragglingCorrections->variance_rate(particle, material,
                                                           std::midpoint(start, end));
    return ratio * ratio * variance + rate * distance;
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

void build_ranges(RangeTable &table, const IBeamEngine &simulator,
                  const CalculationSettings &settings, Ion moving, const ibeamcore::Layer &material,
                  std::size_t size, double spacing, bool withVariance) {
    table.spacing = spacing;
    table.maximumEnergy = settings.cutoffKeV + static_cast<double>(size) * table.spacing;
    table.ranges.resize(size + 1);
    table.ranges[0] = 0;
    if (withVariance) {
        table.stoppingPowers.resize(size + 1);
        table.varianceIntegral.resize(size + 1);
        table.varianceIntegral[0] = 0;
    }
    try {
        double previous = stopping(settings, moving, material, settings.cutoffKeV);
        const double bohrRate = withVariance && settings.straggling == StragglingModel::bohr
            ? bohr_variance_rate(material, moving) : 0.;
        const auto integrand = [&](double energy, double power) {
            const double rate = settings.straggling == StragglingModel::bohr ? bohrRate :
                settings.stragglingCorrections->variance_rate(moving, material, energy);
            return rate / (power * power * power);
        };
        double previousVarianceRate = 0.;
        if (withVariance && previous > 0) {
            table.stoppingPowers[0] = previous;
            previousVarianceRate = integrand(settings.cutoffKeV, previous);
        }
        for (std::size_t i = 1; i <= size; ++i) {
            if (i % 128 == 0 && simulator.stopped())
                throw std::runtime_error("simulation cancelled");
            const double energy = settings.cutoffKeV + static_cast<double>(i) * table.spacing;
            const double next = stopping(settings, moving, material, energy);
            if (previous <= 0 || next <= 0) {
                table.ranges.clear();
                return;
            }
            // Integrate dR/dE = 1/S(E). Distances are in the same areal units
            // as the layers. Each successive range must be invertible.
            const double range = table.ranges[i - 1] + table.spacing / 2 * (1 / previous + 1 / next);
            if (!std::isfinite(range) || range <= table.ranges[i - 1]) {
                table.ranges.clear();
                return;
            }
            table.ranges[i] = range;
            if (withVariance) {
                const double varianceRate = integrand(energy, next);
                table.stoppingPowers[i] = next;
                table.varianceIntegral[i] = table.varianceIntegral[i - 1] +
                    table.spacing / 2 * (previousVarianceRate + varianceRate);
                if (!std::isfinite(table.varianceIntegral[i])) {
                    table.ranges.clear();
                    return;
                }
                previousVarianceRate = varianceRate;
            }
            previous = next;
        }
    } catch (const std::out_of_range &) {
        // A provider can cover the actual transport path without covering the
        // full lookup interval. Retain the stepwise coverage behavior.
        table.ranges.clear();
    }
    if (!table.ranges.empty())
        table.material = material;
}

double range_transport(const RangeTable &table, double cutoff, double energy, double distance,
                       double *variance) {
    const double coordinate = (energy - cutoff) / table.spacing;
    const auto index = std::min(static_cast<std::size_t>(coordinate), table.ranges.size() - 2);
    const double startFraction = std::clamp(coordinate - static_cast<double>(index), 0., 1.);
    const double range = std::lerp(table.ranges[index], table.ranges[index + 1], startFraction);
    const double remaining = range - distance;
    if (remaining <= 0)
        return cutoff;
    const auto upper = std::lower_bound(table.ranges.begin() + 1, table.ranges.end(), remaining);
    const auto lower = upper - 1;
    const double fraction = (remaining - *lower) / (*upper - *lower);
    const auto endIndex = static_cast<std::size_t>(lower - table.ranges.begin());
    if (variance) {
        const auto interpolate = [](const std::vector<double> &array, std::size_t i, double f) {
            return std::lerp(array[i], array[i + 1], f);
        };
        const double s0 = interpolate(table.stoppingPowers, index, startFraction);
        const double s1 = interpolate(table.stoppingPowers, endIndex, fraction);
        const double added = interpolate(table.varianceIntegral, index, startFraction) -
                             interpolate(table.varianceIntegral, endIndex, fraction);
        *variance = s1 * s1 * (*variance / (s0 * s0) + std::max(0., added));
    }
    return cutoff + table.spacing * (static_cast<double>(endIndex) + fraction);
}

double transport(const IBeamEngine &simulator, const CalculationSettings &settings, Ion moving,
                 const ibeamcore::Layer &material, double energy, double distance,
                 RangeTable *table, std::size_t rangeSteps, double rangeSpacing, double *variance) {
    if (distance <= 0 || energy <= settings.cutoffKeV)
        return energy;
    const double maximumEnergy = settings.cutoffKeV + static_cast<double>(rangeSteps) * rangeSpacing;
    if (table && table->active && energy <= maximumEnergy)
        return range_transport(*table, settings.cutoffKeV, energy, distance, variance);
    const double rate = variance && settings.straggling == StragglingModel::bohr
                            ? bohr_variance_rate(material, moving) : 0.;
    while (distance > 0 && energy > settings.cutoffKeV) {
        if (simulator.stopped())
            throw std::runtime_error("simulation cancelled");
        const double power = stopping(settings, moving, material, energy);
        if (table && !table->attempted && --table->remainingSteps == 0) {
            table->attempted = true;
            if (table->ranges.empty() || table->maximumEnergy < maximumEnergy)
                build_ranges(*table, simulator, settings, moving, material, rangeSteps,
                             rangeSpacing, variance != nullptr);
            table->active = !table->ranges.empty();
            if (table->active && energy <= maximumEnergy)
                return range_transport(*table, settings.cutoffKeV, energy, distance, variance);
        }
        const double step = step_width(settings.outgoingStepKeV, energy, power, distance);
        if (distance - step == distance)
            throw std::runtime_error("outgoing transport step is too small");
        const double end = advance(settings, moving, material, energy, power, step);
        if (variance)
            *variance = propagated_variance(settings, moving, material, *variance,
                                             power, energy, end, step, rate);
        energy = end;
        distance -= step;
    }
    return energy;
}

void deposit(std::span<const double> edges, std::span<double> counts, double energy,
             double sigma, double yield, bool useLookup) {
    if (sigma == 0) {
        const auto upper = std::upper_bound(edges.begin(), edges.end(), energy);
        if (upper != edges.begin() && upper != edges.end())
            counts[static_cast<std::size_t>(upper - edges.begin() - 1)] += yield;
        return;
    }
    const double lower = energy - responseExtent * sigma;
    const double upper = energy + responseExtent * sigma;
    if (lower > edges.back() || upper < edges.front())
        return;
    const auto start = std::upper_bound(edges.begin() + 1, edges.end(), lower);
    auto index = static_cast<std::size_t>(start - edges.begin() - 1);
    const double scale = 1 / (sigma * std::numbers::sqrt2);
    auto accumulate = [&](auto erf) {
        double previous = erf((edges[index] - energy) * scale);
        const double halfYield = yield / 2;
        for (; index < counts.size() && edges[index] <= upper; ++index) {
            const double next = erf((edges[index + 1] - energy) * scale);
            counts[index] += halfYield * (next - previous);
            previous = next;
        }
    };
    if (useLookup)
        accumulate([](double x) { return lookup_erf(x); });
    else
        accumulate([](double x) { return std::erf(x); });
}

struct CollisionPath {
    const ibeamcore::Experiment &experiment;
    const ibeamcore::DetectorFoil *foil;
    const DifferentialCrossSection &crossSection;
    DetectedProduct detected;
    double cosOut, cosLab, detectorSigma;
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
};

struct IncomingStep {
    Ion projectile;
    const ibeamcore::Layer &material;
    double start, maxDistance;
    double power = 0, distance = 0, end = 0;
};

class BrickStream {
public:
    struct promise_type {
        Brick brick;
        IncomingStep *incoming = nullptr;
        std::exception_ptr error;
        BrickStream get_return_object() { return BrickStream(Handle::from_promise(*this)); }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        std::suspend_always yield_value(Brick value) noexcept {
            incoming = nullptr;
            brick = value;
            return {};
        }
        std::suspend_always yield_value(IncomingStep &value) noexcept {
            incoming = &value;
            return {};
        }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { error = std::current_exception(); }
    };
    using Handle = std::coroutine_handle<promise_type>;
    explicit BrickStream(Handle handle) : handle_(handle) {}
    BrickStream() = default;
    BrickStream(const BrickStream &) = delete;
    BrickStream(BrickStream &&other) noexcept : handle_(std::exchange(other.handle_, {})) {}
    BrickStream &operator=(BrickStream &&other) noexcept {
        if (handle_)
            handle_.destroy();
        handle_ = std::exchange(other.handle_, {});
        return *this;
    }
    ~BrickStream() { if (handle_) handle_.destroy(); }

    bool next() {
        handle_.resume();
        if (handle_.promise().error)
            std::rethrow_exception(handle_.promise().error);
        return !handle_.done();
    }
    const Brick &brick() const { return handle_.promise().brick; }
    IncomingStep &incoming() const { return *handle_.promise().incoming; }

private:
    Handle handle_{};
};

BrickStream incoming_bricks(const IBeamEngine &simulator, const CalculationSettings &settings,
               const DifferentialCrossSection &defaultCrossSection, const ibeamcore::Experiment &experiment,
               const ibeamcore::Measurement &measurement, ibeamcore::Spectrum &output, Workspace &work,
               bool packed = false) {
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
    if (foil != experiment.sample.foils.end() && !settings.stopping)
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
    const bool straggle = settings.straggling != StragglingModel::none;
    const double beamSigma = fwhmToSigma * measurement.beam.spread;
    const double detectorSigma = fwhmToSigma * measurement.detector.resolution;
    double incomingVariance = beamSigma * beamSigma;
    const auto &layers = experiment.sample.layers;
    const bool varianceRanges = packed && straggle && settings.cutoffKeV > 0;
    const bool reuseRanges = settings.stopping && (!straggle || varianceRanges) && settings.useRangeTransport &&
                             detected == DetectedProduct::first;
    // Variance uses the integral of G/S^3, which can vary more rapidly than 1/S.
    const double outgoingSpacing = std::min(2., settings.outgoingStepKeV);
    const double rangeSpacing = varianceRanges ? outgoingSpacing / 4 : outgoingSpacing;
    std::size_t rangeSteps = 0;
    if (reuseRanges) {
        const double gridSteps = std::floor((energy - settings.cutoffKeV) / rangeSpacing);
        if (gridSteps >= 1 && gridSteps <= 65536)
            rangeSteps = static_cast<std::size_t>(gridSteps);
        const bool samePhysics = work.rangeProvider.lock() == settings.stopping &&
            work.rangeProjectile == projectile && work.rangeCutoff == settings.cutoffKeV &&
            work.rangeStep == rangeSpacing && work.rangeNuclear == settings.nuclearStopping &&
            work.rangeStraggling == settings.straggling &&
            work.rangeCorrections.lock() == settings.stragglingCorrections;
        work.outgoingRanges.resize(layers.size());
        for (std::size_t i = 0; i < layers.size(); ++i) {
            auto &table = work.outgoingRanges[i];
            if (!samePhysics || !(table.material == layers[i]))
                table.ranges.clear();
            table.attempted = rangeSteps == 0;
            table.active = false;
            // A step makes two stopping evaluations. Build the table only
            // after repeated transport has spent about one table's worth.
            table.remainingSteps = std::max<std::size_t>(32, rangeSteps / 2);
        }
        work.rangeProvider = settings.stopping;
        work.rangeProjectile = projectile;
        work.rangeCutoff = settings.cutoffKeV;
        work.rangeStep = rangeSpacing;
        work.rangeNuclear = settings.nuclearStopping;
        work.rangeStraggling = settings.straggling;
        work.rangeCorrections = settings.stragglingCorrections;
    }
    const CollisionPath path{experiment, foil == experiment.sample.foils.end() ? nullptr : &*foil,
                             crossSection, detected, cosOut, cosLab, detectorSigma, output, work, calibration,
                             straggle, reuseRanges, rangeSteps, rangeSpacing};
    for (std::size_t i = 0; i < layers.size() && energy > settings.cutoffKeV; ++i) {
        const auto &layer = layers[i];
        if (layer.thickness == 0)
            continue;
        work.isotopes.clear();
        work.crossSectionBoundaries.clear();
        const double incomingRate = settings.straggling == StragglingModel::bohr
                                        ? bohr_variance_rate(layer, projectile) : 0.;
        for (const auto &species : layer.species) {
            if (species.concentration == 0)
                continue;
            for (const auto &isotope : ibeamcore::resolved_isotopes(species)) {
                if (isotope.fraction == 0)
                    continue;
                const auto particle = ion(species.element, isotope.massNumber);
                work.channels.clear();
                if (settings.includeElastic)
                    work.channels.push_back({projectile, particle, projectile, particle});
                crossSection.append_reactions(projectile, particle, detected, cosLab, work.channels);
                for (const auto &channel : work.channels) {
                    // Elastic branch energies scale linearly with incoming energy.
                    TargetIsotope target{channel, species.concentration * isotope.fraction,
                                         channel.elastic(), {}, {}};
                    if (target.elastic)
                        target.atOneKeV = two_body(channel, detected, 1, cosLab);
                    crossSection.append_energy_boundaries(channel, detected, cosLab,
                                                          work.crossSectionBoundaries);
                    for (unsigned j = 0; j < target.atOneKeV.size; ++j)
                        target.sigma[j] = fwhmToSigma * std::hypot(measurement.detector.resolution,
                            measurement.beam.spread * target.atOneKeV.values[j].energyKeV);
                    work.isotopes.push_back(target);
                }
            }
        }
        std::sort(work.crossSectionBoundaries.begin(), work.crossSectionBoundaries.end());
        for (double depth = 0; depth < layer.thickness && energy > settings.cutoffKeV;) {
            if (simulator.stopped())
                throw std::runtime_error("simulation cancelled");
            IncomingStep incoming{projectile, layer, energy, (layer.thickness - depth) / cosIn};
            co_yield incoming;
            const double power = incoming.power;
            double distance = incoming.distance;
            const auto energy_after = [&](double path) {
                return advance(settings, projectile, layer, energy, power, path);
            };
            double end = incoming.end;
            double boundary = settings.cutoffKeV;
            if (!work.crossSectionBoundaries.empty()) {
                const auto next = std::lower_bound(work.crossSectionBoundaries.begin(),
                                                   work.crossSectionBoundaries.end(), energy);
                if (next != work.crossSectionBoundaries.begin())
                    boundary = std::max(boundary, *(next - 1));
            }
            if (boundary > end) {
                // End the brick at the cutoff or the nearest cross-section boundary.
                double lo = 0, hi = distance;
                for (int iteration = 0; iteration < 48; ++iteration) {
                    const double middle = std::midpoint(lo, hi);
                    if (energy_after(middle) > boundary)
                        lo = middle;
                    else
                        hi = middle;
                }
                distance = std::midpoint(lo, hi);
                end = boundary;
            }
            const double width = cosIn * distance;
            const double midpoint = (energy + end) / 2;
            const double collisionVariance = straggle
                ? propagated_variance(settings, projectile, layer, incomingVariance,
                                      power, energy, midpoint, distance / 2, incomingRate) : incomingVariance;
            if (depth + width == depth)
                throw std::runtime_error("incoming transport step is too small");
            const double position = depth + width / 2;

            co_yield Brick{&path, i, position, midpoint, collisionVariance, exposure * distance};

            depth = std::min(layer.thickness, depth + width);
            if (straggle && end > settings.cutoffKeV)
                incomingVariance = propagated_variance(settings, projectile, layer, incomingVariance,
                                                       power, energy, end, distance, incomingRate);
            energy = end;
        }
    }
    if (configuration != settings.measurements.end() && configuration->pileupResolvingTime) {
        work.pileup.resize(2 * output.counts.size() - 1);
        ibeamcore::processing::apply_pileup(output.counts, work.pileup, measurement.acquisition.realTime,
                                 measurement.acquisition.liveTime, *configuration->pileupResolvingTime,
                                 work.pileupWork);
        work.pileup.swap(output.counts);
    }
}

struct Ejectile {
    const Brick *brick;
    const TargetIsotope *target;
    KinematicSolution solution;
    unsigned branch;
    std::size_t lane;
    double xs = 0;
};

void visit_ejectiles(const Brick &brick, std::size_t lane, auto &&visit) {
    const auto &path = *brick.path;
    for (const auto &target : path.work.isotopes) {
        const auto solutions = target.elastic ? target.atOneKeV :
            two_body(target.channel, path.detected, brick.energy, path.cosLab);
        for (unsigned branch = 0; branch < solutions.size; ++branch) {
            const auto solution = solutions.values[branch];
            const double xs = target.elastic ? 0. : path.crossSection.mb_per_sr(
                {target.channel, path.detected, brick.energy, path.cosLab, solution});
            if (!target.elastic && xs == 0)
                continue;
            visit(Ejectile{&brick, &target, solution, branch, lane, xs});
        }
    }
}

struct EjectileBlock {
    std::vector<Ejectile> jobs;
    std::vector<double> energy, variance, scale, incidentEnergy, incidentVariance;

    void append(const Brick &brick, std::size_t lane) {
        visit_ejectiles(brick, lane, [&](const Ejectile &job) { jobs.push_back(job); });
    }

    void initialize() {
        const auto n = jobs.size();
        energy.resize(n);
        variance.resize(n);
        scale.resize(n);
        incidentEnergy.resize(n);
        incidentVariance.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const auto &job = jobs[i];
            energy[i] = job.solution.energyKeV;
            scale[i] = job.solution.energyDerivative;
            incidentEnergy[i] = job.target->elastic ? job.brick->energy : 1.;
            incidentVariance[i] = job.brick->variance;
        }
        // Contiguous, independent lanes are amenable to compiler SIMD.
        for (std::size_t i = 0; i < n; ++i)
            energy[i] *= incidentEnergy[i];
        for (std::size_t i = 0; i < n; ++i)
            variance[i] = scale[i] * scale[i] * incidentVariance[i];
    }
};

struct ExitPath {
    std::ptrdiff_t nextLayer;
    std::size_t nextFoil = 0;
    const ibeamcore::Layer *material = nullptr;
    double remaining = 0;
    double bohrRate = 0;
    Ion moving{};
};

struct ExitBlock {
    std::vector<ExitPath> paths;
    std::vector<double> power, step, midpoint, midpointPower, end;

    void propagate(const IBeamEngine &simulator, const CalculationSettings &settings,
                   EjectileBlock &block, std::span<bool> running,
                   std::span<ibeamcore::simulation::Result> outputs);
};

void next_exit_layer(const Ejectile &job, ExitPath &flight, const CalculationSettings &settings) {
    const auto &path = *job.brick->path;
    const auto &layers = path.experiment.sample.layers;
    flight.material = nullptr;
    while (flight.nextLayer >= 0 && static_cast<std::size_t>(flight.nextLayer) < layers.size()) {
        const auto i = static_cast<std::size_t>(flight.nextLayer);
        flight.nextLayer += path.cosOut > 0 ? -1 : 1;
        const auto &layer = layers[i];
        const double thickness = i != job.brick->layer ? layer.thickness
            : path.cosOut > 0 ? job.brick->position : layer.thickness - job.brick->position;
        if (thickness > 0) {
            flight.material = &layer;
            flight.remaining = thickness / std::abs(path.cosOut);
            break;
        }
    }
    if (!flight.material && path.foil) {
        while (flight.nextFoil < path.foil->layers.size()) {
            const auto &layer = path.foil->layers[flight.nextFoil++];
            if (layer.thickness > 0) {
                flight.material = &layer;
                flight.remaining = layer.thickness / std::cos(path.foil->incidenceAngle * degrees);
                break;
            }
        }
    }
    if (flight.material && settings.straggling == StragglingModel::bohr)
        flight.bohrRate = bohr_variance_rate(*flight.material, flight.moving);
}

void transport_ejectile(const IBeamEngine &simulator, const CalculationSettings &settings,
                        const Ejectile &job, double &energy, double &variance) {
    if (!settings.stopping)
        return;
    const auto &path = *job.brick->path;
    const auto &channel = job.target->channel;
    const auto moving = path.detected == DetectedProduct::first ? channel.first : channel.second;
    auto *outgoingVariance = path.straggle ? &variance : nullptr;
    const auto &layers = path.experiment.sample.layers;
    const auto i = job.brick->layer;
    const auto position = job.brick->position;
    auto through = [&](std::size_t index, double distance) {
        energy = transport(simulator, settings, moving, layers[index], energy, distance,
                           path.reuseRanges && job.target->elastic ? &path.work.outgoingRanges[index] : nullptr,
                           path.rangeSteps, path.rangeSpacing, outgoingVariance);
    };
    if (path.cosOut > 0) {
        through(i, position / path.cosOut);
        for (auto j = i; j > 0 && energy > settings.cutoffKeV; --j)
            through(j - 1, layers[j - 1].thickness / path.cosOut);
    } else {
        through(i, (layers[i].thickness - position) / -path.cosOut);
        for (auto j = i + 1; j < layers.size() && energy > settings.cutoffKeV; ++j)
            through(j, layers[j].thickness / -path.cosOut);
    }
    if (path.foil)
        for (const auto &filter : path.foil->layers)
            energy = transport(simulator, settings, moving, filter, energy,
                           filter.thickness / std::cos(path.foil->incidenceAngle * degrees),
                           nullptr, 0, 0., outgoingVariance);
}

void render_ejectile(const CalculationSettings &settings, const Ejectile &job,
                     double energy, double variance) {
    if (energy <= settings.cutoffKeV)
        return;
    const auto &path = *job.brick->path;
    double xs = job.xs;
    if (job.target->elastic) {
        auto solution = job.solution;
        solution.energyKeV *= job.brick->energy;
        xs = path.crossSection.mb_per_sr({job.target->channel, path.detected, job.brick->energy,
                                        path.cosLab, solution});
    }
    if (!(xs >= 0) || !std::isfinite(xs))
        throw std::domain_error("invalid differential cross section");
    const double sigma = job.target->elastic && !path.straggle
        ? job.target->sigma[job.branch] : std::sqrt(variance + path.detectorSigma * path.detectorSigma);
    const double yield = job.brick->exposure * job.target->fraction * xs * 1e-12;
    if (yield == 0)
        return;
    if (settings.channels == 0) {
        const double upper = energy + responseExtent * sigma;
        if (!std::isfinite(upper))
            throw std::domain_error("nonfinite detector response extent");
        auto &edges = path.work.edges;
        while (edges.back() <= upper) {
            const double edge = ibeamcore::channel_edge(path.calibration, edges.size());
            if (!std::isfinite(edge) || edge <= edges.back())
                throw std::out_of_range("calibration is not increasing over the simulated energy range");
            edges.push_back(edge);
        }
        if (path.output.counts.size() != edges.size() - 1)
            path.output.counts.resize(edges.size() - 1);
    }
    deposit(path.work.edges, path.output.counts, energy, sigma, yield, settings.useGaussianLookup);
}

void prepare_candidate(const CalculationSettings &settings, const ibeamcore::Experiment &experiment,
                       ibeamcore::simulation::Result &output) {
    output.failure.reset();
    output.elemental_spectra.clear();
    experiment.validate();
    for (const auto &foil : experiment.sample.foils)
        ibeamcore::find_measurement(experiment, foil.measurement);
    for (const auto &item : settings.measurements)
        ibeamcore::find_measurement(experiment, item.measurement);
    output.spectra.resize(experiment.setup.measurements.size());
}

void fail_candidate(ibeamcore::simulation::Result &output, const std::exception &error) {
    output.failure = ibeamcore::simulation::Failure{"", error.what()};
    for (auto &spectrum : output.spectra)
        std::fill(spectrum.counts.begin(), spectrum.counts.end(), 0);
}

void ExitBlock::propagate(const IBeamEngine &simulator, const CalculationSettings &settings,
                          EjectileBlock &block, std::span<bool> running,
                          std::span<ibeamcore::simulation::Result> outputs) {
    const auto n = block.jobs.size();
    paths.resize(n);
    power.resize(n);
    step.resize(n);
    midpoint.resize(n);
    midpointPower.resize(n);
    end.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto &job = block.jobs[i];
        const auto &channel = job.target->channel;
        paths[i] = {static_cast<std::ptrdiff_t>(job.brick->layer), 0, nullptr, 0, 0,
                    job.brick->path->detected == DetectedProduct::first ? channel.first : channel.second};
    }
    const auto reject = [&](std::size_t i, const std::exception &error) {
        const auto lane = block.jobs[i].lane;
        fail_candidate(outputs[lane], error);
        running[lane] = false;
        step[i] = 0;
    };
    for (;;) {
        bool active = false;
        for (std::size_t i = 0; i < n; ++i) {
            const auto &job = block.jobs[i];
            auto &path = paths[i];
            step[i] = 0;
            if (!running[job.lane] || block.energy[i] <= settings.cutoffKeV)
                continue;
            try {
                if (path.remaining <= 0)
                    next_exit_layer(job, path, settings);
                if (!path.material)
                    continue;
                if (simulator.stopped())
                    throw std::runtime_error("simulation cancelled");
                power[i] = stopping(settings, path.moving, *path.material, block.energy[i]);
                step[i] = step_width(settings.outgoingStepKeV, block.energy[i], power[i], path.remaining);
                if (path.remaining - step[i] == path.remaining)
                    throw std::runtime_error("outgoing transport step is too small");
                active = true;
            } catch (const std::exception &error) {
                reject(i, error);
            }
        }
        if (!active)
            return;
        for (std::size_t i = 0; i < n; ++i)
            midpoint[i] = block.energy[i] - power[i] * step[i] / 2;
        for (std::size_t i = 0; i < n; ++i) {
            if (step[i] == 0 || !running[block.jobs[i].lane])
                continue;
            const auto &path = paths[i];
            try {
                midpointPower[i] = stopping(settings, path.moving, *path.material, midpoint[i]);
            } catch (const std::exception &error) {
                reject(i, error);
            }
        }
        for (std::size_t i = 0; i < n; ++i)
            end[i] = std::max(0., block.energy[i] - step[i] * midpointPower[i]);
        for (std::size_t i = 0; i < n; ++i) {
            const auto &job = block.jobs[i];
            auto &path = paths[i];
            if (step[i] == 0 || !running[job.lane])
                continue;
            try {
                if (job.brick->path->straggle)
                    block.variance[i] = propagated_variance(settings, path.moving, *path.material,
                        block.variance[i], power[i], block.energy[i], end[i], step[i], path.bohrRate);
                block.energy[i] = end[i];
                path.remaining -= step[i];
            } catch (const std::exception &error) {
                reject(i, error);
            }
        }
    }
}

constexpr std::size_t maximumLanes = 8;

void calculate_packed(const IBeamEngine &simulator, const CalculationSettings &settings,
                      const DifferentialCrossSection &crossSection,
                      std::span<const ibeamcore::Experiment> inputs,
                      std::span<ibeamcore::simulation::Result> outputs) {
    thread_local std::array<Workspace, maximumLanes> workspaces;
    thread_local EjectileBlock block;
    thread_local ExitBlock exitBlock;
    std::array<BrickStream, maximumLanes> streams;
    std::array<std::size_t, maximumLanes> measurement{};
    std::array<bool, maximumLanes> running{};
    std::array<double, maximumLanes> energy{}, power{}, distance{}, midpoint{}, midpointPower{}, end{};
    const auto start = [&](std::size_t lane) {
        const auto i = measurement[lane]++;
        streams[lane] = incoming_bricks(simulator, settings, crossSection, inputs[lane],
            inputs[lane].setup.measurements[i], outputs[lane].spectra[i], workspaces[lane], true);
    };
    for (std::size_t lane = 0; lane < inputs.size(); ++lane) {
        try {
            prepare_candidate(settings, inputs[lane], outputs[lane]);
            if (!outputs[lane].spectra.empty()) {
                start(lane);
                running[lane] = true;
            }
        } catch (const std::exception &error) {
            fail_candidate(outputs[lane], error);
        }
    }

    while (std::any_of(running.begin(), running.end(), [](bool active) { return active; })) {
        block.jobs.clear();
        for (std::size_t lane = 0; lane < inputs.size(); ++lane) {
            if (!running[lane])
                continue;
            try {
                while (!streams[lane].next()) {
                    if (measurement[lane] == outputs[lane].spectra.size()) {
                        running[lane] = false;
                        break;
                    }
                    start(lane);
                }
                if (running[lane]) {
                    const auto &step = streams[lane].incoming();
                    energy[lane] = step.start;
                    power[lane] = stopping(settings, step.projectile, step.material, step.start);
                    distance[lane] = step_width(settings.incidentStepKeV, step.start, power[lane], step.maxDistance);
                }
            } catch (const std::exception &error) {
                fail_candidate(outputs[lane], error);
                running[lane] = false;
            }
        }
        for (std::size_t lane = 0; lane < inputs.size(); ++lane)
            midpoint[lane] = energy[lane] - power[lane] * distance[lane] / 2;
        for (std::size_t lane = 0; lane < inputs.size(); ++lane) {
            if (!running[lane])
                continue;
            try {
                const auto &step = streams[lane].incoming();
                midpointPower[lane] = stopping(settings, step.projectile, step.material, midpoint[lane]);
            } catch (const std::exception &error) {
                fail_candidate(outputs[lane], error);
                running[lane] = false;
            }
        }
        for (std::size_t lane = 0; lane < inputs.size(); ++lane)
            end[lane] = std::max(0., energy[lane] - distance[lane] * midpointPower[lane]);
        for (std::size_t lane = 0; lane < inputs.size(); ++lane) {
            if (!running[lane])
                continue;
            try {
                auto &step = streams[lane].incoming();
                step.power = power[lane];
                step.distance = distance[lane];
                step.end = end[lane];
                streams[lane].next();
                block.append(streams[lane].brick(), lane);
            } catch (const std::exception &error) {
                fail_candidate(outputs[lane], error);
                running[lane] = false;
            }
        }
        block.initialize();
        const bool directTransport = settings.stopping && std::none_of(block.jobs.begin(), block.jobs.end(),
            [](const Ejectile &job) { return job.brick->path->reuseRanges && job.target->elastic; });
        if (directTransport)
            exitBlock.propagate(simulator, settings, block, running, outputs);
        for (std::size_t i = 0; !directTransport && i < block.jobs.size(); ++i) {
            const auto &job = block.jobs[i];
            if (!running[job.lane])
                continue;
            try {
                transport_ejectile(simulator, settings, job, block.energy[i], block.variance[i]);
            } catch (const std::exception &error) {
                fail_candidate(outputs[job.lane], error);
                running[job.lane] = false;
            }
        }
        for (std::size_t i = 0; i < block.jobs.size(); ++i) {
            const auto &job = block.jobs[i];
            if (!running[job.lane])
                continue;
            try {
                render_ejectile(settings, job, block.energy[i], block.variance[i]);
            } catch (const std::exception &error) {
                fail_candidate(outputs[job.lane], error);
                running[job.lane] = false;
            }
        }
    }
}
}

IBeamEngine::IBeamEngine(CalculationSettings settings, std::size_t workers,
                               std::shared_ptr<BatchExecutor> executor)
    : settings_(std::move(settings)), batchWorkers_(workers), executor_(std::move(executor)) {
    if (workers == 0 || settings_.channels >= std::vector<double>{}.max_size() ||
        !(settings_.cutoffKeV >= 0) || !std::isfinite(settings_.cutoffKeV) ||
        !(settings_.incidentStepKeV > 0) || !std::isfinite(settings_.incidentStepKeV) ||
        !(settings_.outgoingStepKeV > 0) || !std::isfinite(settings_.outgoingStepKeV))
        throw std::invalid_argument("invalid native calculation settings");
    if (settings_.straggling != StragglingModel::none && !settings_.stopping)
        throw std::invalid_argument("straggling requires a stopping-power provider");
    if ((settings_.straggling != StragglingModel::none && settings_.straggling != StragglingModel::bohr) &&
        (!settings_.stragglingCorrections || settings_.stragglingCorrections->model() != settings_.straggling))
        throw std::invalid_argument("corrected straggling requires matching correction data");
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
    thread_local Workspace work;
    prepare_candidate(settings_, experiment, output);
    const DifferentialCrossSection &crossSection =
        settings_.crossSection ? *settings_.crossSection : rutherford_;
    for (std::size_t i = 0; i < output.spectra.size(); ++i) {
        if (stopped())
            throw std::runtime_error("simulation cancelled");
        auto stream = incoming_bricks(*this, settings_, crossSection, experiment,
                                      experiment.setup.measurements[i], output.spectra[i], work);
        while (stream.next()) {
            auto &step = stream.incoming();
            step.power = stopping(settings_, step.projectile, step.material, step.start);
            step.distance = step_width(settings_.incidentStepKeV, step.start, step.power, step.maxDistance);
            step.end = advance(settings_, step.projectile, step.material, step.start, step.power, step.distance);
            stream.next();
            visit_ejectiles(stream.brick(), 0, [&](const Ejectile &job) {
                const double k = job.solution.energyDerivative;
                double energy = job.solution.energyKeV * (job.target->elastic ? job.brick->energy : 1.);
                double variance = k * k * job.brick->variance;
                transport_ejectile(*this, settings_, job, energy, variance);
                render_ejectile(settings_, job, energy, variance);
            });
        }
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
    if (inputs.size() != outputs.size())
        throw std::invalid_argument("simulation batch dimensions differ");
    if (inputs.empty())
        return;
    std::atomic_size_t next = 0;
    std::mutex progressMutex;
    std::size_t completed = 0;
    std::exception_ptr callbackError;
    const auto workerCount = executor_ ? std::min(batchWorkers_, inputs.size()) : 1;
    const bool packed = settings_.batchKernel == BatchKernel::packed ||
        (settings_.batchKernel == BatchKernel::automatic &&
         settings_.straggling != StragglingModel::none && settings_.useRangeTransport);
    // Keep at least two blocks per worker where the population permits it.
    const auto laneCount = packed
        ? std::clamp(inputs.size() / workerCount / 2, std::size_t{2}, maximumLanes) : 1;
    const DifferentialCrossSection &crossSection =
        settings_.crossSection ? *settings_.crossSection : rutherford_;
    auto run = [&] {
        for (;;) {
            const auto i = next.fetch_add(laneCount, std::memory_order_relaxed);
            if (i >= inputs.size())
                return;
            const auto count = std::min(laneCount, inputs.size() - i);
            if (count > 1) {
                calculate_packed(*this, settings_, crossSection, inputs.subspan(i, count), outputs.subspan(i, count));
            } else {
                try {
                    simulate(inputs[i], outputs[i]);
                } catch (const std::exception &error) {
                    fail_candidate(outputs[i], error);
                }
            }
            if (progress) {
                std::lock_guard lock(progressMutex);
                for (std::size_t j = 0; j < count; ++j) {
                    ++completed;
                    if (callbackError)
                        break;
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
        settings_.crossSection ? settings_.crossSection->provenance() : rutherford_.provenance();
    auto result = std::string("ibeamsim-v1;cross-section=") + defaultCrossSection +
                  ";stopping=" + (settings_.stopping ? settings_.stopping->provenance() : "none") +
                  ";channels=" + std::to_string(settings_.channels) +
                  ";cutoff=" + std::to_string(settings_.cutoffKeV) +
                  ";incident-step=" + std::to_string(settings_.incidentStepKeV) +
                  ";outgoing-step=" + std::to_string(settings_.outgoingStepKeV) +
                  ";range-transport=" + std::to_string(settings_.useRangeTransport) +
                  ";gaussian-lookup=" + std::to_string(settings_.useGaussianLookup) +
                  ";straggling=" + straggling_name(settings_.straggling) +
                  ";include-elastic=" + std::to_string(settings_.includeElastic) +
                  ";nuclear-stopping=" + std::to_string(settings_.nuclearStopping);
    if (settings_.stragglingCorrections && settings_.stragglingCorrections->model() == settings_.straggling)
        result += ";straggling-data=" + settings_.stragglingCorrections->provenance();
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
