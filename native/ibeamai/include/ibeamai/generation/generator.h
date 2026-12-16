#pragma once
#include <ibeamai/datasets/dataset.h>
#include <random>
namespace ibeamai::generation {
/** @brief On simulation failure, stop generation, store the failure, or omit the row. */
enum class FailurePolicy { Stop, Record, Discard };
/** Reference experiment and ordered physical parameters varied during generation. */
struct IBEAMLAB_API GenerationPlan {
    ibeamcore::Experiment reference;
    std::vector<ibeamcore::ParameterSpec> parameters;
    void validate() const;
};
/** @brief Outcome counters and cancellation status for one generation run. */
struct Summary {
    std::uint64_t accepted = 0, failed = 0, discarded = 0;
    bool cancelled = false;
};
// Row-major caller-owned physical values; no implicit concentration normalization.
// Bounded batches use backend workers; batch_size is independent of shard size.
// Progress reports completed rows, which may still await buffered publication.
// Cancellation/Stop leave an explicitly incomplete dataset, never a complete subset.
IBEAMLAB_API Summary generate(const GenerationPlan &, std::span<const double> rows,
                              std::size_t samples, ibeamcore::simulation::Simulator &,
                              const std::filesystem::path &, FailurePolicy = FailurePolicy::Stop,
                              ibeamcore::simulation::Progress = {}, std::string provenance = {},
                              std::size_t records_per_shard = 64, std::size_t batch_size = 256);
/** @brief Independent uniform sampling interval for one physical parameter column. */
struct Uniform {
    ibeamcore::ParameterBounds bounds;
};
// Independent uniform sampler. For concentrations supply an explicitly coupled
// external sampler instead; generated rows are validated by generate().
IBEAMLAB_API void sample_uniform(std::span<const Uniform>, std::size_t samples, std::uint64_t seed,
                                 std::span<double> output);
} // namespace ibeamai::generation
