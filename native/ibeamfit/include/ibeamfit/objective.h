#pragma once
#include <ibeamfit/predictor.h>
#include <ibeamfit/result.h>
#include <memory>
namespace ibeamfit {
/** @brief Compiled fitting parameterization, weights and retained batch buffers.
 * Constructor evaluates the initial physical solution once, included in counters.
 * Invalid candidate rows receive +infinity; configuration and execution failures
 * raise diagnostics. Calls must be serialized; cancellation is thread-safe.
 */
class IBEAMLAB_API Objective {
  public:
    Objective(Problem, std::shared_ptr<ibeamcore::Predictor>);
    ~Objective();
    Objective(const Objective &) = delete;
    Objective &operator=(const Objective &) = delete;
    std::size_t dimension() const;
    std::span<const ibeamcore::ParameterBounds> bounds() const;
    std::span<const std::string> coordinate_names() const;
    std::span<const double> initial_coordinates() const;
    /** @brief Score a row-major population into caller-owned costs in one backend batch.
     * Invalid rows are compacted out before prediction; costs preserve input order.
     * Capacity is retained when the active population shrinks.
     */
    void evaluate_batch(std::span<const double> candidates, std::size_t population,
                        std::span<double> costs);
    /** @brief Decode one optimizer coordinate vector into a physical experiment. */
    ibeamcore::Experiment decode(std::span<const double>) const;
    /** @brief Decode optimizer coordinates to the reported physical parameter values. */
    ibeamcore::Counts physical_values(std::span<const double>) const;
    Result best_result() const;
    /** Borrow the best solver coordinates without copying sample/spectrum snapshots.
     * Values may change after evaluation. Access is serialized with evaluation. */
    std::span<const double> best_coordinates() const;
    Progress progress() const;
    void request_stop() noexcept;
    bool stopped() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ibeamfit
