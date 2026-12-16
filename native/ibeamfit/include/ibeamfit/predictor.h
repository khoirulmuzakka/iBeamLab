#pragma once
#include <ibeamcore/forward_model.h>
#include <ibeamfit/problem.h>
#include <ibeamcore/simulation/simulator.h>
namespace ibeamai::inference {
class IBEAMLAB_API ForwardModel;
}
namespace ibeamfit {
/** @brief Non-owning adapter retaining true ONNX population execution and outputs. */
class IBEAMLAB_API ForwardPredictor final : public ibeamcore::Predictor {
    ibeamai::inference::ForwardModel &model_;

  public:
    explicit ForwardPredictor(ibeamai::inference::ForwardModel &model) : model_(model) {}
    bool can_vary(const ibeamcore::ParameterTarget &) const override;
    void predict(std::span<const ibeamcore::Experiment>, std::span<ibeamcore::simulation::Result>) override;
};
/** @brief Non-owning adapter for native or Python-backed simulation providers. */
class IBEAMLAB_API SimulatorPredictor final : public ibeamcore::Predictor {
    ibeamcore::simulation::Simulator &simulator_;

  public:
    explicit SimulatorPredictor(ibeamcore::simulation::Simulator &simulator) : simulator_(simulator) {}
    bool can_vary_layer_properties() const override { return true; }
    void predict(std::span<const ibeamcore::Experiment>, std::span<ibeamcore::simulation::Result>) override;
    void request_stop() noexcept override { simulator_.request_stop(); }
    void reset_stop() noexcept override { simulator_.reset_stop(); }
    bool stopped() const noexcept override { return simulator_.stopped(); }
};
} // namespace ibeamfit
