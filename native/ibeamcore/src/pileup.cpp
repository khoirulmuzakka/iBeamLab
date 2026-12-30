#include <algorithm>
#include <ibeamcore/processing/pileup.h>
#include <limits>
#include <numbers>
#include <numeric>
namespace ibeamcore::processing {
namespace {
void times(double t, double l, double tau) {
    if (!std::isfinite(t) || !std::isfinite(l) || !std::isfinite(tau) || t <= 0 || l <= 0 ||
        l > t || tau < 0)
        throw std::invalid_argument("invalid pileup times");
}
void square_convolution(PileupWorkspace &work) {
    auto &a = work.fft;
    const auto n = a.size();
    auto &roots = work.roots;
    if (roots.size() < n) {
        const auto first = std::max(std::size_t{2}, roots.size() * 2);
        roots.resize(n);
        for (auto len = first; len <= n; len *= 2) {
            const auto half = len / 2;
            const auto step = -2. * std::numbers::pi / static_cast<double>(len);
            for (std::size_t j = 0; j < half; ++j)
                roots[half + j] = std::polar(1., static_cast<double>(j) * step);
        }
    }
    // The forward transform leaves frequencies in bit-reversed order.
    // Squaring is order independent, and the inverse consumes that order.
    for (auto len = n; len > 1; len /= 2) {
        const auto half = len / 2;
        for (std::size_t i = 0; i < n; i += len)
            for (std::size_t j = 0; j < half; ++j) {
                const auto u = a[i + j], v = a[i + half + j];
                a[i + j] = u + v;
                a[i + half + j] = (u - v) * roots[half + j];
            }
    }
    for (auto &value : a)
        value *= value;
    for (std::size_t len = 2; len <= n; len *= 2) {
        const auto half = len / 2;
        for (std::size_t i = 0; i < n; i += len)
            for (std::size_t j = 0; j < half; ++j) {
                const auto u = a[i + j], v = a[i + half + j] * std::conj(roots[half + j]);
                a[i + j] = u + v;
                a[i + half + j] = u - v;
            }
    }
}
void disjoint(std::span<const double> a, std::span<double> b) {
    auto x = reinterpret_cast<std::uintptr_t>(a.data()),
         y = reinterpret_cast<std::uintptr_t>(b.data());
    if (x < y + b.size_bytes() && y < x + a.size_bytes())
        throw std::invalid_argument("pileup output overlaps input");
}
} // namespace
void apply_pileup(std::span<const double> input, std::span<double> output, double t, double l,
                  double tau, PileupWorkspace &w) {
    times(t, l, tau);
    ibeamcore::validate_counts(input);
    if (input.empty() || output.size() != 2 * input.size() - 1)
        throw std::invalid_argument("pileup requires 2*N-1 output");
    disjoint(input, output);
    const double total = std::accumulate(input.begin(), input.end(), 0.);
    const double u = tau * total / t;
    if (!std::isfinite(total) || !std::isfinite(u))
        throw std::invalid_argument("pileup count rate overflow");
    const double a = tau / t * std::exp(-u);
    std::size_t n = 1;
    while (n < output.size())
        n *= 2;
    w.fft.resize(n);
    std::fill(w.fft.begin(), w.fft.end(), 0.);
    for (std::size_t i = 0; i < input.size(); ++i)
        w.fft[i] = input[i];
    square_convolution(w);
    const double normalization = 1. / static_cast<double>(n);
    for (std::size_t i = 0; i < output.size(); ++i) {
        const double x = i < input.size() ? input[i] : 0.;
        output[i] = (l / t) * ((1 - 2 * a * total) * x + a * std::max(0., w.fft[i].real() * normalization));
        if (!std::isfinite(output[i]))
            throw std::invalid_argument("pileup overflow");
    }
}
void apply_parabolic_pileup(std::span<const double> input, std::span<double> output,
                           double t, double l, double rise, std::optional<double> rejector,
                           ParabolicPileupWorkspace &work) {
    times(t, l, rise);
    if (!(rise > 0.) || (rejector && (!std::isfinite(*rejector) || *rejector < 0.)))
        throw std::invalid_argument("invalid parabolic pileup rise or rejector time");
    ibeamcore::validate_counts(input);
    if (input.empty() || output.size() != 2 * input.size())
        throw std::invalid_argument("parabolic pileup requires 2*N output");
    disjoint(input, output);
    const auto n = input.size();
    const double total = std::accumulate(input.begin(), input.end(), 0.);
    const double rateSpan = rise / t * total;
    if (!std::isfinite(rateSpan))
        throw std::invalid_argument("pileup count rate overflow");
    const double scale = rise / t * std::exp(-rateSpan);
    const double live = l / t;
    std::fill(output.begin(), output.end(), 0.);
    if (scale == 0. || total == 0. || rejector == 0.) {
        std::transform(input.begin(), input.end(), output.begin(), [live](double x) { return live * x; });
        return;
    }

    const auto oldRoots = work.root.size();
    if (oldRoots < 2 * n + 2) {
        work.root.resize(2 * n + 2);
        for (auto i = oldRoots; i < work.root.size(); ++i)
            work.root[i] = std::sqrt(static_cast<double>(i));
    }
    work.scaled.resize(n + 1);
    work.loss.assign(n + 1, 0.);
    work.complete.resize(n + 2);
    std::size_t first = n, last = 1;
    for (std::size_t i = 1; i <= n; ++i) {
        work.scaled[i] = input[i - 1] / work.root[i];
        if (input[i - 1] > 0.) {
            first = std::min(first, i);
            last = i;
        }
    }
    const double ratio = rejector ? *rejector / rise : 0.;
    // Include a delay exactly on the rejector boundary despite roundoff in the squared ratio.
    const double ratioSquared = ratio * ratio * (1. + 8. * std::numeric_limits<double>::epsilon());
    for (auto sum = 2 * first; sum <= 2 * last; ++sum) {
        const auto low = sum > last ? std::max(first, sum - last) : first;
        const auto high = std::min(last, sum / 2);
        const double factor = work.root[sum] * scale;
        const double rejectScale = ratioSquared / sum;
        const auto maxBins = rejector
            ? static_cast<std::size_t>(std::min(static_cast<double>(high + 1),
                                               rejectScale * high * (sum - high)))
            : high + 1;
        if (maxBins == 0)
            continue;
        std::fill_n(work.complete.begin(), maxBins + 1, 0.);
        for (auto i = low; i <= high; ++i) {
            const auto j = sum - i;
            const double weight = factor * work.scaled[i] * work.scaled[j] * (i == j ? 1. : 2.);
            if (weight == 0.)
                continue;
            // Each pair at fixed sum uses the same sqrt-difference kernel.
            // The smaller pulse limits the support to channels k >= j.
            const double end = rejector ? std::min(static_cast<double>(i + 1), rejectScale * i * j)
                                        : static_cast<double>(i + 1);
            const auto full = static_cast<std::size_t>(end);
            work.complete[full] += weight;
            const double lost = weight * work.root[full];
            work.loss[i] += lost;
            work.loss[j] += lost;
        }
        double active = 0.;
        for (auto d = maxBins; d-- > 0;) {
            active += work.complete[d + 1];
            output[sum - d - 1] += active * (work.root[d + 1] - work.root[d]);
        }
    }
    for (std::size_t i = 0; i < output.size(); ++i) {
        const double inputCount = i < n ? input[i] : 0.;
        const double singles = i < n ? inputCount - work.loss[i + 1] : 0.;
        if (singles < -1e-12 * inputCount)
            throw std::domain_error("count rate exceeds the parabolic two-pulse pileup model");
        output[i] = live * (std::max(0., singles) + output[i]);
        if (!std::isfinite(output[i]))
            throw std::invalid_argument("pileup overflow");
    }
}
void remove_pileup(std::span<const double> input, std::span<double> output, double t, double l,
                   double tau, double tolerance) {
    times(t, l, tau);
    ibeamcore::validate_counts(input);
    if (input.empty() || input.size() % 2 == 0 || output.size() != input.size() / 2 + 1 ||
        !std::isfinite(tolerance) || tolerance <= 0 || tolerance >= 1)
        throw std::invalid_argument("invalid pileup inverse dimensions or tolerance");
    disjoint(input, output);
    const double observed = std::accumulate(input.begin(), input.end(), 0.) * t / l;
    if (!std::isfinite(observed))
        throw std::invalid_argument("pileup total overflow");
    double lo = observed, hi = observed / (1 - 1 / std::numbers::e);
    for (int i = 0; i < 100; ++i) {
        double mid = (lo + hi) / 2, u = tau * mid / t;
        if (mid * (1 - u * std::exp(-u)) < observed)
            lo = mid;
        else
            hi = mid;
    }
    const double total = (lo + hi) / 2, u = tau * total / t;
    if (!std::isfinite(u))
        throw std::invalid_argument("pileup inverse count rate overflow");
    const double a = tau / t * std::exp(-u), b = 1 - 2 * a * total;
    double x0 = input[0] * t / l;
    output[0] = a == 0 ? x0 : 2 * x0 / (b + std::sqrt(b * b + 4 * a * x0));
    for (std::size_t i = 1; i < output.size(); ++i) {
        double sum = 0;
        for (std::size_t j = 1; j < i; ++j)
            sum += output[j] * output[i - j];
        double value = (input[i] * t / l - a * sum) / (b + 2 * a * output[0]);
        if (!std::isfinite(value) || value < -tolerance * std::max(1., total))
            throw std::invalid_argument("no nonnegative pileup inverse");
        output[i] = std::max(0., value);
    }
    // Full support must agree, including channels not used by the recurrence.
    for (std::size_t i = 0; i < input.size(); ++i) {
        double sum = 0;
        for (std::size_t j = (i >= output.size() ? i - output.size() + 1 : 0);
             j < output.size() && j <= i; ++j)
            sum += output[j] * output[i - j];
        double predicted = (l / t) * ((i < output.size() ? b * output[i] : 0) + a * sum);
        if (std::abs(predicted - input[i]) > tolerance * std::max(1., observed * l / t))
            throw std::invalid_argument("spectrum is inconsistent with full pileup model");
    }
}
} // namespace ibeamcore::processing
