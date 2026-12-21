#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>

namespace ibeamsim_gui {
class SpectrumRate {
public:
    double current(double elapsed, std::size_t count) {
        if (!(elapsed > samples_.back().seconds))
            return 0.;
        samples_.push_back({elapsed, static_cast<double>(count)});
        const double start = std::max(0., elapsed - 5.);
        while (samples_.size() > 2 && samples_[1].seconds <= start)
            samples_.pop_front();
        const auto &a = samples_[0];
        const auto &b = samples_[1];
        const double initial = std::lerp(a.count, b.count, (start - a.seconds) / (b.seconds - a.seconds));
        return (count - initial) / (elapsed - start);
    }

private:
    struct Sample {
        double seconds, count;
    };
    std::deque<Sample> samples_{{0., 0.}};
};
}
