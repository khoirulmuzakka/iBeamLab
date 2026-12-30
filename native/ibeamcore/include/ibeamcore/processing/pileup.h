#pragma once
#include <complex>
#include <optional>
#include <ibeamcore/spectrum.h>
namespace ibeamcore::processing {
/** @brief Reusable FFT and convolution storage; exclusively owned during each call.
 * Capacity grows as needed, allowing repeated spectra to reuse allocations.
 */
struct PileupWorkspace {
    std::vector<std::complex<double>> fft;
    ibeamcore::Counts convolution;
    std::vector<std::complex<double>> roots;
};
struct ParabolicPileupWorkspace {
    Counts root, scaled, loss, complete;
};
/** @brief Integrate SIMNRA's parabolic pulse-pair model on one-based ADC bins.
 * The output has 2*N bins and must be disjoint from the input. If supplied,
 * the rejector time excludes bins whose arrival interval ends after that time.
 * The live fraction is applied once, after pair gains and losses. Supply equal
 * real and live times to bypass this correction. Each call needs exclusive
 * access to its scratch workspace.
 */
IBEAMLAB_API void apply_parabolic_pileup(std::span<const double> input, std::span<double> output,
    double realTime, double liveTime, double riseTime, std::optional<double> rejectorTime,
    ParabolicPileupWorkspace &workspace);
// Pair-sum model on channel indices, not absolute energy; full support is 2*N-1.
// a=tau/T*exp(-tau*sum(x)/T), y=(L/T)*[(1-2*a*sum(x))*x+a*(x*x)].
// Requires 0<L<=T and finite tau*sum(x)/T. No clipping. The coefficient
// 1-2*u*exp(-u) stays positive for every nonnegative u, including u>=1.
// Output must be disjoint from input; workspace is exclusively owned per call.
IBEAMLAB_API void apply_pileup(std::span<const double> input, std::span<double> output,
                                    double real_time, double live_time, double tau,
                                    PileupWorkspace &workspace);
// Requires complete 2*N-1 support. Verifies reconstruction against the model;
// noisy or truncated spectra may have no physical inverse and are rejected.
IBEAMLAB_API void remove_pileup(std::span<const double> input, std::span<double> output,
                                     double real_time, double live_time, double tau,
                                     double relative_tolerance = 1e-7);
} // namespace ibeamcore::processing
