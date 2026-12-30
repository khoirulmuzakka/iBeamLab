#pragma once

#include "cumulant_state.h"

namespace ibeamsim::reaction_sampling {

inline bool within_tolerance(const cumulant_state::MixtureMoments<> &coarse,
                             const cumulant_state::MixtureMoments<> &fine, double origin,
                             double detectorSigma, unsigned order, double tolerance) {
    if (!(fine.mass > 0.))
        return coarse.mass == 0.;
    if (!(coarse.mass > 0.) || std::abs(coarse.mass - fine.mass) > tolerance * fine.mass)
        return false;
    const auto a = coarse.cumulants(origin, order >= 4);
    const auto b = fine.cumulants(origin, order >= 4);
    // Include the detector variance as a floor when the intrinsic peak is narrow.
    const double variance = b.variance + detectorSigma * detectorSigma;
    const double sigma = std::sqrt(variance);
    return std::abs(a.mean - b.mean) <= tolerance * sigma &&
           std::abs(a.variance - b.variance) <= tolerance * variance &&
           (order < 3 || std::abs(a.third - b.third) <= tolerance * variance * sigma) &&
           (order < 4 || std::abs(a.fourth - b.fourth) <= tolerance * variance * variance);
}

} // namespace ibeamsim::reaction_sampling
