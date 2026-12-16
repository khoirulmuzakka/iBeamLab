#include <algorithm>
#include <ibeamfit/predictor.h>
#include <type_traits>
#include <ibeamai/inference/models.h>
namespace ibeamfit {
bool ForwardPredictor::can_vary(const ibeamcore::ParameterTarget &target) const {
    const auto &f = std::get<ibeamai::model::ForwardModelMetadata>(model_.metadata().model);
    if (model_.metadata().layer_input() &&
        (std::holds_alternative<ibeamcore::LayerThickness>(target) ||
         std::holds_alternative<ibeamcore::SpeciesConcentration>(target)))
        return true;
    if (const auto *parameters = std::get_if<ibeamai::model::ParameterInputSchema>(&f.input_preparation))
        for (const auto &p : parameters->parameters)
            if (ibeamcore::parameter_key(p.target) == ibeamcore::parameter_key(target))
                return true;
    return std::visit(
        [&](const auto &t) {
            using T = std::decay_t<decltype(t)>;
            if constexpr (std::is_same_v<T, ibeamcore::CalibrationLinear> ||
                          std::is_same_v<T, ibeamcore::CalibrationOffset> ||
                          std::is_same_v<T, ibeamcore::CalibrationQuadratic> ||
                          std::is_same_v<T, ibeamcore::ParticlesSr>) {
                for (const auto &pipeline : f.output_preparation)
                    if (pipeline.measurement == t.measurement)
                        for (const auto &step : pipeline.steps) {
                            if constexpr (std::is_same_v<T, ibeamcore::ParticlesSr>) {
                                if (std::holds_alternative<ibeamai::model::ExposureScale>(step))
                                    return true;
                            } else if (std::holds_alternative<ibeamai::model::Rebin>(step))
                                return true;
                        }
            }
            return false;
        },
        target);
}
void ForwardPredictor::predict(std::span<const ibeamcore::Experiment> inputs,
                               std::span<ibeamcore::simulation::Result> outputs) {
    model_.predict_batch(inputs, outputs);
}
} // namespace ibeamfit
