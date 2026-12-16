#pragma once
#include <ibeamfit/analysis/plan.h>
namespace ibeamfit::analysis {
/** Combines measurement providers while retaining population batching.
 * Mutable scratch belongs to one caller. Cancellation may be requested externally. */
class IBEAMLAB_API Predictor final : public ibeamcore::Predictor {
    Plan plan_;
    struct Workspace {
        std::vector<ibeamcore::Experiment> inputs;
        std::vector<ibeamcore::simulation::Result> outputs;
    };
    // Distinct detector layouts must not shrink/destroy each other's buffers.
    std::vector<Workspace> workspaces_;

  public:
    explicit Predictor(Plan);
    bool can_vary(const ibeamcore::ParameterTarget &) const override;
    bool can_vary_layer_properties() const override;
    void predict(std::span<const ibeamcore::Experiment>, std::span<ibeamcore::simulation::Result>) override;
    void request_stop() noexcept override;
    void reset_stop() noexcept override;
    bool stopped() const noexcept override;
};
} // namespace ibeamfit::analysis
