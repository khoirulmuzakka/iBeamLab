#pragma once

#include <ibeamtransport/transport.h>

namespace ibeamtransport {

struct RungeKuttaOptions {
    double relativeTolerance = 1e-7;
    double absoluteTolerance = 1e-10;
    double minimumEnergy = 1.;
};

struct DifferentiableRates {
    Rates rates;
    double stoppingSlope;
    double stoppingCurvature;
    double varianceSlope;
};
using DifferentiableMomentRates = std::function<DifferentiableRates(double energy)>;

// Direct Cash–Karp integration of the same coefficient equations as the
// endpoint table for (K,N) = (0,2) and (1,3). The incident fourth cumulant
// is an auxiliary input at K=1.
IBEAMTRANSPORT_API std::optional<Cumulants> propagate_cumulants_rk(Cumulants input, double thickness,
    unsigned order, const DifferentiableMomentRates &rates, RungeKuttaOptions options = {});

struct HalfMaximumPoints {
    double lower, mode, upper;
};

// SIMNRA-style transport of the two half-maximum energies and the mode.
// Each split step adds locally generated straggling by moment matching and
// returns to three energies. This is a documented-method benchmark variant.
IBEAMTRANSPORT_API std::optional<HalfMaximumPoints> propagate_three_point_rk(HalfMaximumPoints input,
    double thickness, const MomentRates &rates, double maximumEnergyLossKeV = 4.,
    RungeKuttaOptions options = {});

} // namespace ibeamtransport
