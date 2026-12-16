#pragma once
#include <ibeamfit/profile/model.h>
namespace ibeamfit::profile {
/** Retained normalized edges, compiled once per profile topology. One instance
 * per caller. Coefficients and physical thickness may change; topology may not.
 * Output must not alias model reference layers. Existing species buffers are reused. */
class IBEAMLAB_API Discretizer {
    std::vector<ibeamcore::Counts> edges_;
    std::vector<std::size_t> species_;
    std::vector<Spacing> spacing_;
    ibeamcore::Sample identity_;

  public:
    explicit Discretizer(const Model &);
    void apply(const Model &, ibeamcore::Sample &output) const;
};
IBEAMLAB_API ibeamcore::Sample discretize(const Model &);
} // namespace ibeamfit::profile
