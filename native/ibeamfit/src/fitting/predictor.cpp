#include <ibeamfit/predictor.h>
namespace ibeamfit {
void SimulatorPredictor::predict(std::span<const ibeamcore::Experiment> inputs,
                                 std::span<ibeamcore::simulation::Result> outputs) {
    if (inputs.size() != outputs.size())
        throw std::invalid_argument("predictor output dimensions differ");
    simulator_.simulate_batch(inputs, outputs);
}
} // namespace ibeamfit
