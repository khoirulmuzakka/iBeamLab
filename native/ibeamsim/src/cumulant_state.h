#pragma once

#include <ibeamtransport/transport.h>
#include <algorithm>
#include <array>
#include <cmath>

namespace ibeamsim::cumulant_state {

using ibeamtransport::Cumulants;

// Accumulate a mixture about a nearby reference to avoid cancellation.
template <unsigned Order = 4>
struct MixtureMoments {
    static_assert(Order >= 2 && Order <= 4);
    double mass = 0., first = 0., second = 0.;
    [[no_unique_address]] std::array<double, Order - 2> higher{};

    void add(double weight, double offset, double variance, double skew, double kurtosis,
             bool retainFourth = true) {
        const double square = offset * offset;
        mass += weight;
        first += weight * offset;
        second += weight * (variance + square);
        if constexpr (Order >= 3)
            higher[0] += weight * (skew + offset * (3. * variance + square));
        if constexpr (Order >= 4)
            if (retainFourth)
                higher[1] += weight * (kurtosis + 3. * variance * variance + 4. * offset * skew +
                                      square * (6. * variance + square));
    }

    Cumulants cumulants(double reference, bool retainFourth = true) const {
        const double a = first / mass, b = second / mass;
        const double square = a * a;
        const double variance = std::max(0., b - square);
        Cumulants result{reference + a, variance};
        if constexpr (Order >= 3) {
            const double c = higher[0] / mass;
            result.third = c - a * (3. * variance + square);
            if constexpr (Order >= 4)
                if (retainFourth)
                    result.fourth = higher[1] / mass - 4. * a * c - 3. * b * b +
                                   12. * square * b - 6. * square * square;
        }
        return result;
    }
};

} // namespace ibeamsim::cumulant_state
