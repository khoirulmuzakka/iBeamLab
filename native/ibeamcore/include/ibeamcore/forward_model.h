#pragma once
#include <ibeamcore/parameter.h>
#include <ibeamcore/simulation/result.h>

namespace ibeamcore {
/** @brief Batch spectrum provider. One instance belongs to one fitting worker. */
class IBEAMLAB_API Predictor {
  public:
    virtual ~Predictor() = default;
    virtual bool can_vary(const ibeamcore::ParameterTarget &) const { return true; }
    virtual bool can_vary_layer_properties() const { return false; }
    virtual void predict(std::span<const ibeamcore::Experiment>, std::span<ibeamcore::simulation::Result>) = 0;
    virtual void request_stop() noexcept {}
    virtual void reset_stop() noexcept {}
    virtual bool stopped() const noexcept { return false; }
};
} // namespace ibeamcore
