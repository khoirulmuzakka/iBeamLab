#pragma once
#include <atomic>
#include <ibeamcore/simulation/result.h>
namespace ibeamcore::simulation {
struct Capabilities {
    bool elemental_spectra = false, project_export = false;
};
/** @brief Backend interface for simulating all measurements of a shared sample.
 * Calls on an instance are serialized by its caller. Cancellation uses an atomic
 * stop flag and is cooperative; reset_stop() permits subsequent work.
 */
class IBEAMLAB_API Simulator {
  public:
    virtual ~Simulator() = default;
    // Calls on one instance are serialized by the caller. Each worker owns a
    // separate backend instance. Output storage may be reused between calls.
    virtual void simulate(const ibeamcore::Experiment &, Result &output) = 0;
    virtual std::string provenance() const = 0;
    virtual Capabilities capabilities() const noexcept { return {}; }
    virtual void request_stop() noexcept { stop_.store(true); }
    virtual void reset_stop() noexcept { stop_.store(false); }
    bool stopped() const noexcept { return stop_.load(); }
    /** @brief Simulate a sequence and return owning results in input order.
     * A backend may return fewer results if the operation is cancelled.
     */
    virtual std::vector<Result> simulate_batch(std::span<const ibeamcore::Experiment> experiments,
                                               Progress progress = {});
    /** @brief Simulate into caller-owned result slots in input order.
     * The spans must have equal lengths and remain valid until the call returns.
     * Backends can override this overload to reuse existing spectrum buffers.
     */
    virtual void simulate_batch(std::span<const ibeamcore::Experiment> experiments,
                                std::span<Result> outputs, Progress progress = {});

  protected:
    std::atomic_bool stop_{false};
};
/** @brief Synthetic backend for tests and workflow checks; not a physical simulator. */
class IBEAMLAB_API DummySimulator final : public Simulator {
  public:
    explicit DummySimulator(std::size_t channels = 5000);
    void simulate(const ibeamcore::Experiment &, Result &) override;
    std::string provenance() const override;

  private:
    std::size_t channels_;
};
} // namespace ibeamcore::simulation
