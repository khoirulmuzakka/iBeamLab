#pragma once
#include <ibeamcore/parameter.h>
#include <ibeamfit/profile/discretization.h>
namespace ibeamfit {
/** Bounded coefficient in a macro layer/species function (all indices zero-based).
 * Coordinates retain their physical coefficient units; bounds may be fixed. */
struct ProfileLink {
    std::size_t layer = 0, species = 0, coefficient = 0;
    double ratio = 1;
};
struct ProfileParameter {
    std::string name;
    std::size_t layer = 0, species = 0, coefficient = 0;
    ibeamcore::ParameterBounds bounds{0, 1};
    std::vector<ProfileLink> links;
};
/** Compiled profile coefficients and sublayer topology. Macro sample parameters
 * may vary independently of these coefficients. Use one instance per objective. */
class IBEAMLAB_API Parameterization {
    ibeamfit::profile::Model model_;
    ibeamfit::profile::Discretizer discretizer_;
    std::vector<ProfileParameter> parameters_;

  public:
    Parameterization(ibeamfit::profile::Model, std::vector<ProfileParameter>);
    void apply(std::span<const double> coefficients, const ibeamcore::Sample &macro, ibeamcore::Sample &out);
};
} // namespace ibeamfit
