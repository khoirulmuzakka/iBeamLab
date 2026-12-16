#include <cmath>
#include <ibeamfit/constraints.h>
#include <stdexcept>
namespace ibeamfit {
void validate_ratio(double ratio) {
    if (!std::isfinite(ratio))
        throw std::invalid_argument("nonfinite linked parameter ratio");
}
} // namespace ibeamfit
