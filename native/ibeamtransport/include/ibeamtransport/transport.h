#pragma once

#include <ibeamtransport/range.h>

#include <array>
#include <functional>
#include <memory>
#include <optional>

#if defined(_WIN32) && defined(IBEAMLAB_SHARED)
#if defined(IBEAMLAB_BUILDING_LIBRARY)
#define IBEAMTRANSPORT_API __declspec(dllexport)
#else
#define IBEAMTRANSPORT_API __declspec(dllimport)
#endif
#else
#define IBEAMTRANSPORT_API
#endif

namespace ibeamtransport {

// Rates are per unit path thickness. A continuous kernel can supply a converged
// transfer quadrature. Its support must lie in (0, energy].
struct Collision {
    double loss;
    double rate;
    bool stops = false; // a collision depositing all of the particle energy
};
using CollisionKernel = std::function<void(double energy, std::vector<Collision> &out)>;

struct Rates {
    double stopping;
    std::array<double, 3> higher; // signed energy increment rates of orders 2, 3, 4
};
using MomentRates = std::function<Rates(double energy)>;
IBEAMTRANSPORT_API Rates collision_rates(std::span<const Collision> collisions);

struct EnergyGrid {
    double minimum;
    double spacing;
    std::size_t intervals;
};

struct Cumulants {
    double mean;
    double variance;
    double third;
    double fourth; // fourth central moment minus three times variance squared
};

struct GaussianMixture {
    std::array<double, 2> sigmas;
    std::array<double, 2> centers;
    std::array<double, 2> weights;
    bool matchedHigherOrders;
    IBEAMTRANSPORT_API double cdf(double energy) const;
};
/// Match up to the fourth cumulant when the moments admit one of the supported
/// shapes. Symmetric positive excess uses two centered components of unequal width.
IBEAMTRANSPORT_API GaussianMixture reconstruct(Cumulants cumulants);
/// Match mean, variance and skew using a shared-width Gaussian mixture.
/// The between-component variance is capped at half the total variance.
IBEAMTRANSPORT_API GaussianMixture reconstruct_third_order(double mean, double variance, double third);

// weak_noise applies the leading stopping-curvature correction to the mean and
// the stopping-curvature and variance-rate-gradient corrections to skewness.
// It uses the local model's variance along the entire reference trajectory and
// requires smoothly varying stopping and variance rates on the table grid.
enum class CumulantModel { local, weak_noise };

class CumulantTable {
public:
    IBEAMTRANSPORT_API CumulantTable(EnergyGrid grid, const MomentRates &rates,
        CumulantModel model = CumulantModel::local);
    // Empty when the reference trajectory reaches the lower table boundary.
    IBEAMTRANSPORT_API std::optional<Cumulants> propagate(Cumulants input, double thickness) const;
    IBEAMTRANSPORT_API std::size_t storage_bytes() const;

private:
    EnergyGrid grid_;
    TransportTable range_;
    std::array<std::vector<double>, 3> integrals_;
    WeakNoiseIntegrals corrections_;
};

// Fill signed local rates g_2, ..., g_(retainedCumulants+order). The return value is stopping.
using PerturbationRates = std::function<double(double energy, std::span<double> rates)>;
// Operator expansion about deterministic stopping, with independent
// perturbation order K and number N of retained output cumulants.
class CumulantPerturbationTable {
    struct Data;

public:
    class PreparedEntrance {
        friend class CumulantPerturbationTable;
        std::shared_ptr<const Data> owner_;
        RangePoint point_{};
        Cumulants input_{};
        std::vector<double> normalized_;
        std::vector<double> products_;
    };

    IBEAMTRANSPORT_API CumulantPerturbationTable(EnergyGrid grid, unsigned order,
        unsigned retainedCumulants, const PerturbationRates &rates);
    IBEAMTRANSPORT_API std::optional<Cumulants> propagate(Cumulants input, double thickness) const;
    IBEAMTRANSPORT_API Cumulants between(Cumulants input, double exitReferenceEnergy) const;
    IBEAMTRANSPORT_API PreparedEntrance prepare(Cumulants input) const;
    IBEAMTRANSPORT_API Cumulants between(const PreparedEntrance &input, double exitReferenceEnergy) const;
    // Ordered physical cumulants starting at C_1. Input may include up to N+K
    // cumulants. Missing input and output slots beyond N are zero.
    IBEAMTRANSPORT_API bool propagate(std::span<const double> input, double thickness,
                                     std::span<double> output) const;
    IBEAMTRANSPORT_API std::size_t storage_bytes() const;

private:
    std::shared_ptr<const Data> data_;
};

// Uniform physical-energy cells starting at zero. The final state is absorbed
// probability. Input and output contain cell masses plus that absorbing state.
class FullEnergyBins {
public:
    IBEAMTRANSPORT_API FullEnergyBins(double spacing, std::size_t bins, const CollisionKernel &kernel);
    IBEAMTRANSPORT_API std::vector<double> propagate(std::span<const double> input, double thickness,
                                  double tolerance = 1e-12) const;
    IBEAMTRANSPORT_API std::size_t storage_bytes() const;

private:
    struct Transition {
        std::size_t destination;
        double probability;
    };
    std::vector<std::size_t> offsets_;
    std::vector<Transition> transitions_;
    std::vector<double> hold_;
    double rate_ = 0;
};

} // namespace ibeamtransport
