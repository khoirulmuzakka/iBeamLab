#pragma once

#include <ibeamtransport/transport.h>
#include <algorithm>
#include <cmath>

namespace ibeamsim::cumulant_state {

using ibeamtransport::Cumulants;

// Accumulate a mixture about a nearby reference to avoid cancellation.
struct MixtureMoments {
    double mass = 0., first = 0., second = 0., third = 0., fourth = 0.;

    void add(double weight, double offset, double variance, double skew, double kurtosis,
             bool retainFourth = true) {
        const double square = offset * offset;
        mass += weight;
        first += weight * offset;
        second += weight * (variance + square);
        third += weight * (skew + offset * (3. * variance + square));
        if (retainFourth)
            fourth += weight * (kurtosis + 3. * variance * variance + 4. * offset * skew +
                                square * (6. * variance + square));
    }

    Cumulants cumulants(double reference, bool retainFourth = true) const {
        const double a = first / mass, b = second / mass, c = third / mass;
        const double square = a * a;
        const double variance = std::max(0., b - square);
        return {reference + a, variance, c - a * (3. * variance + square),
            retainFourth ? fourth / mass - 4. * a * c - 3. * b * b + 12. * square * b - 6. * square * square : 0.};
    }
};

} // namespace ibeamsim::cumulant_state
