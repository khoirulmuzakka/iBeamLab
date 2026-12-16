#include <ibeamcore/experiment.h>

#include <ibeamcore/isotopes.h>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <unordered_set>

namespace ibeamcore {
namespace {
void finiteNonnegative(double value, const char *name) {
    if (!std::isfinite(value) || value < 0.0) {
        throw std::invalid_argument(std::string(name) + " must be finite and non-negative");
    }
}
} // namespace

static void validate_layers(const std::vector<Layer> &layers) {
    if (layers.empty())
        throw std::invalid_argument("sample must contain at least one layer");
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto &layer = layers[index];
        try {
            finiteNonnegative(layer.thickness, "layer thickness");
            finiteNonnegative(layer.roughness, "layer roughness");
            finiteNonnegative(layer.porosityFraction, "layer porosity fraction");
            finiteNonnegative(layer.poreDiameter, "layer pore diameter");
            if (layer.porosityFraction > 1.0)
                throw std::invalid_argument("porosity fraction exceeds one");
            if (layer.species.empty())
                throw std::invalid_argument("layer must contain species");
            double sum = 0.0;
            std::unordered_set<std::string> elements;
            for (const auto &species : layer.species) {
                if (species.element.empty() || !elements.insert(species.element).second)
                    throw std::invalid_argument("layer element names must be non-empty and unique");
                finiteNonnegative(species.concentration, "species concentration");
                sum += species.concentration;
                validate_isotopes(species.element, species.isotopes);
            }
            if (!std::isfinite(sum) || std::abs(sum - 1.0) > 1e-6)
                throw std::invalid_argument("species concentrations must sum to one");
        } catch (const std::invalid_argument &error) {
            throw std::invalid_argument("sample.layers[" + std::to_string(index) +
                                        "]: " + error.what());
        }
    }
}

void Sample::validate() const {
    validate_layers(layers);
    std::unordered_set<std::string> labels;
    for (const auto &foil : foils) {
        if (foil.measurement.empty() || !labels.insert(foil.measurement).second ||
            !std::isfinite(foil.incidenceAngle) || foil.incidenceAngle < 0 ||
            foil.incidenceAngle >= 90)
            throw std::invalid_argument("invalid detector foil measurement or incidence angle");
        validate_layers(foil.layers);
    }
}

void Geometry::validate() const {
    if (!std::isfinite(incidenceAngle) || incidenceAngle < 0 || incidenceAngle >= 90 ||
        !std::isfinite(exitAngle) || exitAngle < 0 || exitAngle > 180 ||
        !std::isfinite(scatteringAngle) || scatteringAngle < 0 || scatteringAngle > 180)
        throw std::invalid_argument("geometry requires incidence in [0,90), exit/scattering in [0,180] degrees");
    const auto radians = std::numbers::pi / 180.;
    const double a = incidenceAngle * radians, b = exitAngle * radians, t = scatteringAngle * radians;
    // Existence of an azimuth, including non-coplanar and transmission geometry.
    if (std::abs(std::cos(t) + std::cos(a) * std::cos(b)) > std::sin(a) * std::sin(b) + 1e-10)
        throw std::invalid_argument("inconsistent incidence, exit and scattering angles");
}

double Acquisition::effective_particles_sr() const {
    finiteNonnegative(particlesSr, "particlesSr");
    if (incidentParticles.has_value() != solidAngle.has_value())
        throw std::invalid_argument("incident particles and solid angle must be supplied together");
    if (!incidentParticles)
        return particlesSr;
    finiteNonnegative(*incidentParticles, "incident particles");
    finiteNonnegative(*solidAngle, "solid angle");
    const double exposure = *incidentParticles * *solidAngle;
    if (!std::isfinite(exposure) ||
        (particlesSr > 0 && std::abs(exposure - particlesSr) > particlesSr * 1e-8))
        throw std::invalid_argument("inconsistent particlesSr");
    return exposure;
}

void ExperimentalSetup::validate() const {
    if (measurements.empty())
        throw std::invalid_argument("experimental setup requires a measurement");
    std::unordered_set<std::string> labels;
    for (std::size_t index = 0; index < measurements.size(); ++index) {
        const auto &measurement = measurements[index];
        try {
            if (measurement.label.empty() || !labels.insert(measurement.label).second)
                throw std::invalid_argument("measurement labels must be non-empty and unique");
            if (measurement.beam.particle.empty())
                throw std::invalid_argument("beam particle cannot be empty");
            if (!std::isfinite(measurement.beam.energy) || measurement.beam.energy <= 0.0)
                throw std::invalid_argument("beam energy must be finite and positive");
            finiteNonnegative(measurement.beam.spread, "beam spread");
            measurement.detector.geometry.validate();
            finiteNonnegative(measurement.detector.resolution, "detector resolution");
            measurement.acquisition.effective_particles_sr();
            finiteNonnegative(measurement.acquisition.realTime, "real time");
            finiteNonnegative(measurement.acquisition.liveTime, "live time");
            if (!std::isfinite(measurement.detector.calibrationLinear) ||
                !std::isfinite(measurement.detector.calibrationOffset) ||
                !std::isfinite(measurement.detector.calibrationQuadratic))
                throw std::invalid_argument("detector calibration must be finite");
        } catch (const std::invalid_argument &error) {
            throw std::invalid_argument("setup.measurements[" + std::to_string(index) +
                                        "]: " + error.what());
        }
    }
}

} // namespace ibeamcore
