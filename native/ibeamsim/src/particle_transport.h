#pragma once

#include "layer_geometry.h"

#include <ibeamcore/isotopes.h>
#include <ibeamsim/engine.h>
#include <ibeamtransport/transport.h>

#include <map>
#include <numeric>
#include <tuple>

namespace ibeamsim::particle_transport {
using namespace ibeamtransport;

inline double stopping(const CalculationSettings &settings, Ion particle, const ibeamcore::Layer &material,
                double energy) {
    if (!settings.stopping.electronic)
        return 0;
    const auto value = settings.stopping.electronic->evaluate(particle, material, energy);
    const double total = value.electronic + (settings.stopping.nuclear == NuclearStoppingModel::tabulated ? value.nuclear : 0);
    if (!std::isfinite(total) || total < 0)
        throw std::domain_error("invalid stopping power");
    return total;
}

inline double bohr_variance_rate(const ibeamcore::Layer &material, Ion particle) {
    double meanZ = 0;
    for (const auto &species : material.species)
        if (species.concentration > 0)
            meanZ += species.concentration * ibeamcore::atomic_number(species.element);
    // SIMNRA Eq. 4.59 uses 10^18 atoms/cm², while transport uses 10^15.
    return 0.00026 * particle.atomicNumber * particle.atomicNumber * meanZ;
}

inline bool has_electronic_skew(const CalculationSettings &settings) {
    return settings.transport.microscopicThirdRate == MicroscopicThirdRate::free_electron &&
           settings.spectrum_cumulant_order() >= 3 &&
           settings.straggling.model != StragglingModel::none;
}

// For dN/dT proportional to T^-2, the third loss cumulant per path is
// the Bohr variance rate times Tmax/2. Energy has the opposite sign.
inline double electronic_third_loss_per_energy(const ibeamcore::Layer &material, Ion particle) {
    constexpr double electronMassU = .000548579909065;
    const double totalMass = particle.massU + electronMassU;
    return bohr_variance_rate(material, particle) *
           (2. * electronMassU * particle.massU / (totalMass * totalMass));
}

inline double electronic_fourth_loss_per_energy_squared(const ibeamcore::Layer &material, Ion particle) {
    constexpr double electronMassU = .000548579909065;
    const double mass = particle.massU + electronMassU;
    const double transferFraction = 4. * electronMassU * particle.massU / (mass * mass);
    return bohr_variance_rate(material, particle) * transferFraction * transferFraction / 3.;
}

inline bool carries_fourth(const CalculationSettings &settings) {
    return settings.spectrum_cumulant_order() >= 4;
}

inline double cube(double value) { return value * value * value; }

inline double propagate_third(double third, double ratePerEnergy, double energy, double end,
                              double distance, double initialPower, double finalPower) {
    const double ratio = initialPower > 0. ? finalPower / initialPower : 1.;
    return cube(ratio) * third - ratePerEnergy * std::midpoint(energy, end) * distance;
}

inline bool has_straggling(const CalculationSettings &settings) {
    return settings.straggling.model != StragglingModel::none ||
           settings.straggling.nuclearModel != NuclearStragglingModel::none;
}

inline bool has_electronic_corrections(StragglingModel model) {
    return model == StragglingModel::chu || model == StragglingModel::chu_yang;
}

inline double constant_variance_rate(const CalculationSettings &settings,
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

inline double propagated_variance(const CalculationSettings &settings, Ion particle,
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

inline double step_width(double stepKeV, double energy, double power,
                  double remaining) {
    if (power == 0)
        return remaining;
    return std::min(remaining, std::min(stepKeV, energy * 0.25) / power);
}

inline double advance(const CalculationSettings &settings, Ion particle, const ibeamcore::Layer &layer,
               double energy, double power, double distance) {
    const double midpoint = energy - power * distance / 2;
    return std::max(0., energy - distance * stopping(settings, particle, layer, midpoint));
}

// Elemental correction factors depend on the ion and energy grid. A worker
// can reuse them when candidate layer compositions change.
inline std::span<const double> correction_grid(const IBeamEngine &simulator,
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
    if (cache.provider.owner_before(settings.straggling.corrections) ||
        settings.straggling.corrections.owner_before(cache.provider) ||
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

inline void build_ranges(TransportTable &table, const IBeamEngine &simulator,
                  const CalculationSettings &settings, Ion moving, const ibeamcore::Layer &material,
                  std::size_t size, double spacing, bool withVariance) {
    const auto oldSize = table.ranges.size();
    if (size < oldSize || (table.failedSteps && size >= table.failedSteps))
        return;
    const auto start = oldSize == 0 ? 0 : oldSize - 1;
    const bool generalPerturbation = withVariance && settings.transport.cumulantPerturbationOrder > 0;
    const bool withThird = withVariance && settings.spectrum_cumulant_order() >= 3;
    const double thirdRate = withThird && has_electronic_skew(settings)
        ? electronic_third_loss_per_energy(material, moving) : 0.;
    const bool withFourth = withVariance && carries_fourth(settings);
    const double fourthRate = withFourth && has_electronic_skew(settings)
        ? electronic_fourth_loss_per_energy_squared(material, moving) : 0.;
    const auto restore = [&] {
        if (withFourth)
            table.fourthIntegral.resize(oldSize);
        table.ranges.resize(oldSize);
        if (withVariance) {
            table.stoppingPowers.resize(oldSize);
            table.varianceIntegral.resize(oldSize);
            if (withThird)
                table.thirdIntegral.resize(oldSize);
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
        const auto thirdIntegrand = [&](std::size_t i, double power) {
            const double energy = settings.transport.cutoffKeV + spacing * static_cast<double>(i);
            return thirdRate * energy / (cube(power) * power);
        };
        const auto fourthIntegrand = [&](std::size_t i, double power) {
            const double energy = settings.transport.cutoffKeV + spacing * static_cast<double>(i);
            return fourthRate * energy * energy / (cube(power) * power * power);
        };
        if (previous <= 0)
            return false;
        table.ranges.resize(size + 1);
        if (withVariance) {
            table.stoppingPowers.resize(size + 1);
            table.varianceIntegral.resize(size + 1);
            if (withThird)
                table.thirdIntegral.resize(size + 1);
            if (oldSize == 0) {
                table.stoppingPowers[0] = previous;
                table.varianceIntegral[0] = 0;
            }
        }
        if (withFourth)
            table.fourthIntegral.resize(size + 1);
        double previousFourthRate = withFourth ? fourthIntegrand(start, previous) : 0.;
        double previousVarianceRate = withVariance ? integrand(start, previous) : 0.;
        double previousThirdRate = withThird ? thirdIntegrand(start, previous) : 0.;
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
            if (withThird) {
                const double nextRate = thirdIntegrand(i, next);
                table.thirdIntegral[i] = table.thirdIntegral[i - 1] + spacing / 2. * (previousThirdRate + nextRate);
                if (!std::isfinite(table.thirdIntegral[i]))
                    return false;
                previousThirdRate = nextRate;
            }
            if (withFourth) {
                const double nextRate = fourthIntegrand(i, next);
                table.fourthIntegral[i] = table.fourthIntegral[i - 1] + spacing * .5 * (previousFourthRate + nextRate);
                if (!std::isfinite(table.fourthIntegral[i]))
                    return false;
                previousFourthRate = nextRate;
            }
            previous = next;
        }
        if (generalPerturbation) {
            const double minimum = settings.transport.cutoffKeV;
            const bool microscopic = settings.transport.microscopicThirdRate == MicroscopicThirdRate::free_electron &&
                                     settings.straggling.model != StragglingModel::none;
            constexpr double electronMass = .000548579909065;
            const double mass = moving.massU + electronMass;
            const double transferFraction = 4. * electronMass * moving.massU / (mass * mass);
            const double bohr = microscopic ? bohr_variance_rate(material, moving) : 0.;
            table.perturbation = std::make_shared<CumulantPerturbationTable>(
                EnergyGrid{minimum, spacing, size}, settings.transport.cumulantPerturbationOrder,
                settings.spectrum_cumulant_order(),
                [&](double energy, std::span<double> rates) {
                    const auto i = static_cast<std::size_t>(std::llround((energy - minimum) / spacing));
                    if (i % 128 == 0 && simulator.stopped())
                        throw std::runtime_error("simulation cancelled");
                    const double power = table.stoppingPowers[i];
                    rates[0] = baseRate + (corrections.empty() ? 0. : scale * corrections[i]) + poreRate * power * power;
                    double moment = -bohr * transferFraction * energy;
                    for (std::size_t j = 1; j < rates.size(); ++j) {
                        rates[j] = moment / (j + 1);
                        moment *= -transferFraction * energy;
                    }
                    return power;
                });
        }
        return true;
    };
    try {
        if (append()) {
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


struct SegmentPowers {
    double initial = 0.;
    double final = 0.;
    bool available = false;
};

inline bool usable_perturbation(Cumulants result) {
    return result.variance >= 0. && std::isfinite(result.variance) && std::isfinite(result.mean) &&
           std::isfinite(result.third) && std::isfinite(result.fourth);
}

template <bool scatter = false>
double range_transport(const TransportTable &table, double cutoff, double energy, double distance,
                       double *variance, SegmentPowers *powers = nullptr, double *third = nullptr, double *fourth = nullptr) {
    const bool needPowers = powers && (!scatter || table.hasVariance);
    const bool withThird = third && table.hasVariance;
    const auto arrival = range_arrival(table, cutoff, energy, distance,
                                       variance != nullptr || withThird || fourth, withThird && !table.thirdIntegral.empty(), needPowers);
    if (arrival.energy <= cutoff)
        return arrival.energy;
    if (variance && table.perturbation) {
        const auto result = table.perturbation->between(
            {energy, *variance, third ? *third : 0., fourth ? *fourth : 0.}, arrival.energy);
        if (usable_perturbation(result)) {
            if (needPowers)
                *powers = {arrival.initialPower, arrival.finalPower, true};
            *variance = result.variance;
            if (third)
                *third = result.third;
            if (fourth)
                *fourth = result.fourth;
            return std::clamp(result.mean, cutoff, energy);
        }
    }
    if (withThird)
        *third = cube(arrival.finalPower) * (*third / cube(arrival.initialPower) - arrival.addedThird);
    if (fourth && !table.fourthIntegral.empty()) {
        const double ratio = arrival.finalPower / arrival.initialPower;
        const double power2 = arrival.finalPower * arrival.finalPower;
        *fourth = ratio * ratio * ratio * ratio * *fourth +
                  power2 * power2 * integral_difference(table.fourthIntegral, arrival.start, arrival.end);
    }
    if (needPowers)
        *powers = {arrival.initialPower, arrival.finalPower, true};
    if (!variance)
        return arrival.energy;
    const double normalized = *variance / (arrival.initialPower * arrival.initialPower);
    *variance = arrival.finalPower * arrival.finalPower * (normalized + arrival.addedVariance);
    return arrival.energy;
}

template <bool scatter = false>
double transport(const IBeamEngine &simulator, const CalculationSettings &settings, Ion moving,
                 const ibeamcore::Layer &material, double energy, double distance,
                 TransportTable *table, std::size_t rangeSteps, double rangeSpacing, double *variance,
                 bool buildVariance, SegmentPowers *powers = nullptr, double *third = nullptr, double *fourth = nullptr) {
    if (distance <= 0 || energy <= settings.transport.cutoffKeV)
        return energy;
    const double maximumEnergy = settings.transport.cutoffKeV + static_cast<double>(rangeSteps) * rangeSpacing;
    if (table) {
        if (energy > table->maximumEnergy && energy <= maximumEnergy)
            build_ranges(*table, simulator, settings, moving, material, rangeSteps,
                         rangeSpacing, buildVariance);
        if (!table->ranges.empty() && energy <= std::min(maximumEnergy, table->maximumEnergy))
            return range_transport<scatter>(*table, settings.transport.cutoffKeV, energy, distance, variance, powers, third, fourth);
    }
    const double rate = variance ? constant_variance_rate(settings, material, moving) : 0.;
    const double poreRate = variance && layer_geometry::porous(material)
        ? layer_geometry::pore_path_variance_rate(material) : 0.;
    const double initialDistance = distance;
    const double thirdRate = third && has_electronic_skew(settings) ? electronic_third_loss_per_energy(material, moving) : 0.;
    const double fourthRate = fourth && has_electronic_skew(settings)
        ? electronic_fourth_loss_per_energy_squared(material, moving) : 0.;
    while (distance > 0 && energy > settings.transport.cutoffKeV) {
        if (simulator.stopped())
            throw std::runtime_error("simulation cancelled");
        const double power = stopping(settings, moving, material, energy);
        const double step = step_width(settings.transport.outgoing.energy_loss_kev(), energy, power, distance);
        if (distance - step == distance)
            throw std::runtime_error("outgoing transport step is too small");
        const double end = advance(settings, moving, material, energy, power, step);
        const double finalPower = (third || fourth) && end > settings.transport.cutoffKeV
            ? stopping(settings, moving, material, end) : -1.;
        if (variance)
            *variance = propagated_variance(settings, moving, material, *variance,
                                             power, energy, end, step, rate, finalPower);
        if (third && finalPower >= 0.)
            *third = propagate_third(*third, thirdRate, energy, end, step, power, finalPower);
        if (fourth && finalPower >= 0.) {
            const double ratio = power > 0. ? finalPower / power : 1.;
            const double mid = std::midpoint(energy, end);
            *fourth = ratio * ratio * ratio * ratio * *fourth + fourthRate * mid * mid * step;
        }
        energy = end;
        distance -= step;
    }
    if (poreRate > 0. && energy > settings.transport.cutoffKeV) {
        const double power = stopping(settings, moving, material, energy);
        *variance += power * power * poreRate * initialDistance;
    }
    return energy;
}

} // namespace ibeamsim::particle_transport
