#include "spectrum_fixture.h"
#include "../src/detector_response.h"
#include "../src/reaction_lookup.h"
#include <algorithm>
#include <future>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <ibeamcore/isotopes.h>
#include <ibeamsim/r33.h>
#include <ibeamsim/engine.h>
#ifdef IBEAMSIM_TEST_IBEAMLAB
#include <ibeamfit/fit.h>
#endif
#include <ibeamcore/processing/pileup.h>

#include <cmath>
#include <iostream>

namespace sim = ibeamsim;

namespace {
using namespace ibeamsim::test_fixture;
using Simulator = sim::IBeamEngine;

void require(bool condition, const char *description) {
    if (!condition)
        throw std::runtime_error(description);
}

void test_gaussian_reaction() {
    const auto p = sim::ion("1H"), cu = sim::ion("Cu", 63);
    const sim::ReactionChannel reaction{p, cu, p, cu};
    const auto table = std::make_shared<sim::LabCrossSectionTable>(
        reaction, sim::DetectedProduct::first, 150.,
        std::vector<sim::CrossSectionPoint>{{1600., 0.}, {1730., 0.}, {1740., 1000.},
                                            {1750., 0.}, {1850., 0.}}, "resonance fixture");
    const double mean = 1725., sigma = 20.;
    const double cosine = std::cos(150. * std::numbers::pi / 180.);
    const sim::CrossSectionQuery query{reaction, sim::DetectedProduct::first, mean, cosine, {}};
    std::vector<double> knots;
    table->append_weighting_knots(reaction, query.detected, cosine, knots);
    const auto result = sim::reaction_moments::integrate(*table, query, 0, sigma * sigma, 10., 3000., knots);
    double area = 0., first = 0., second = 0.;
    constexpr int steps = 20000;
    for (int i = 0; i < steps; ++i) {
        const double energy = 1730. + (i + .5) * 20. / steps;
        const double delta = energy - mean;
        const double measure = table->tabulated_value(energy) * std::exp(-.5 * delta * delta / (sigma * sigma)) *
                               (20. / steps) / (sigma * std::sqrt(2. * std::numbers::pi));
        area += measure;
        first += delta * measure;
        second += delta * delta * measure;
    }
    require(std::abs(result.crossSection - area) < 1e-6 &&
            std::abs(result.energy - (mean + first / area)) < 1e-7 &&
            std::abs(result.variance - (second / area - std::pow(first / area, 2))) < 1e-6,
            "Gaussian cross-section moments agree with independent resonance quadrature");

    const sim::LabCrossSectionTable ratio(reaction, query.detected, 150.,
        {{1700., 1.}, {1730., 4.}, {1760., 1.}}, "ratio fixture", sim::CrossSectionUnits::rutherford_ratio);
    knots.clear();
    ratio.append_weighting_knots(reaction, query.detected, cosine, knots);
    const auto weightedRatio = sim::reaction_moments::integrate(ratio, query, 0, sigma * sigma, 10., 3000., knots);
    auto unit = query;
    unit.energyKeV = 1.;
    unit.solution = sim::two_body(reaction, query.detected, 1., cosine).values[0];
    const double normalization = sim::RutherfordCrossSection{}.mb_per_sr(unit);
    double ratioReference = 0.;
    for (int i = 0; i < steps; ++i) {
        const double energy = 1700. + (i + .5) * 60. / steps;
        const double z = (energy - mean) / sigma;
        ratioReference += 60. / steps * std::exp(-.5 * z * z) / (sigma * std::sqrt(2. * std::numbers::pi)) *
                          ratio.tabulated_value(energy) * normalization / (energy * energy);
    }
    require(std::abs(weightedRatio.crossSection - ratioReference) < ratioReference * 1e-8,
            "Gaussian weighting integrates the physical Rutherford ratio and preserves uncovered probability");

    for (const auto *provider : {static_cast<const sim::LabCrossSectionTable *>(table.get()), &ratio}) {
        std::vector<double> points;
        provider->append_weighting_knots(reaction, query.detected, cosine, points);
        const auto schedule = sim::reaction_moments::compile_schedule(*provider, query, 0, points);
        for (const double upper : {1742., 3000.}) {
            const auto reference = sim::reaction_moments::integrate_asymmetric(
                *provider, query, 0, sigma * sigma, -2000., 10., upper, points);
            const auto compiled = sim::reaction_moments::integrate_asymmetric(
                *provider, query, 0, sigma * sigma, -2000., 10., upper, points, schedule);
            require(std::abs(compiled.crossSection - reference.crossSection) < 1e-10 * reference.crossSection &&
                    std::abs(compiled.energy - reference.energy) < 1e-9 &&
                    std::abs(compiled.variance - reference.variance) < 1e-8 &&
                    std::abs(compiled.third - reference.third) < 1e-6,
                    "compiled differential and ratio schedules preserve the clipped asymmetric moments");
        }
    }

    auto experiment = copper();
    experiment.sample.layers[0].species[0].isotopes = {{63, 1.}};
    auto &measurement = experiment.setup.measurements[0];
    measurement.beam.energy = mean;
    measurement.beam.spread = sigma * 2.3548200450309493;
    sim::CalculationSettings settings;
    settings.crossSection.provider = table;
    ibeamcore::simulation::Result spectrum;
    Simulator(settings).simulate(experiment, spectrum);
    require(!spectrum.failure && total(spectrum.spectra.at(0).counts) == 0.,
            "fast cross section uses the nominal energy outside the resonance");
    settings.crossSection.weighting = sim::CrossSectionWeighting::gaussian_analytic;
    Simulator(settings).simulate(experiment, spectrum);
    const auto solution = sim::two_body(reaction, query.detected, result.energy, cosine);
    require(!spectrum.failure && std::abs(total(spectrum.spectra.at(0).counts) - area) < 1e-4 &&
            std::abs(centroid(spectrum.spectra.at(0).counts, measurement.detector) - solution.values[0].energyKeV) < .02,
            "accurate mode moves the reaction yield and centroid toward the resonance");

    const auto analytic = spectrum.spectra.at(0).counts;
    settings.crossSection.weighting = sim::CrossSectionWeighting::gaussian_lookup;
    Simulator(settings).simulate(experiment, spectrum);
    require(!spectrum.failure && std::abs(total(spectrum.spectra.at(0).counts) - area) < area * .002 &&
            std::abs(centroid(spectrum.spectra.at(0).counts, measurement.detector) - solution.values[0].energyKeV) < .05,
            "Gaussian lookup reproduces the integrated resonance yield and centroid");
    const auto &cachedCounts = spectrum.spectra.at(0).counts;
    double difference = 0.;
    for (std::size_t i = 0; i < std::min(analytic.size(), cachedCounts.size()); ++i)
        difference += std::abs(analytic[i] - cachedCounts[i]);
    require(difference < .002 * area, "Gaussian lookup reproduces the resonance spectrum");

    sim::reaction_moments::Lookup lookup;
    lookup.prepare(table);
    auto &surface = lookup.surface(query, 0, 10., *table);
    const auto evaluate = [&](double energy, double v, double upper) {
        return lookup.evaluate(surface, *table, energy, v, upper, surface.knots);
    };
    const auto cached = evaluate(mean + .15, sigma * sigma, 3000.);
    auto shifted = query;
    shifted.energyKeV += .15;
    const auto reference = sim::reaction_moments::integrate(*table, shifted, 0, sigma * sigma, 10., 3000., surface.knots);
    require(std::abs(cached.crossSection / reference.crossSection - 1.) < .002 &&
            std::abs(cached.energy - reference.energy) < .04 &&
            std::abs(std::sqrt(cached.variance) - std::sqrt(reference.variance)) < .04,
            "Gaussian lookup interpolates off-grid Gaussian moments");
    const auto truncated = evaluate(mean + .15, sigma * sigma, 1738.);
    const auto exactTruncated = sim::reaction_moments::integrate(*table, shifted, 0, sigma * sigma, 10., 1738., surface.knots);
    require(truncated.crossSection == exactTruncated.crossSection && truncated.energy == exactTruncated.energy &&
            truncated.variance == exactTruncated.variance && truncated.crossSection != cached.crossSection,
            "Gaussian lookup uses analytic weighting at the physical support boundary");
}

void test_gaussian_lookup_reuse() {
    class Constant final : public sim::DifferentialCrossSection {
    public:
        explicit Constant(double rate) : rate_(rate) {}
        double mb_per_sr(const sim::CrossSectionQuery &) const override {
            ++evaluations;
            return rate_;
        }
        std::string provenance() const override { return "lookup fixture"; }
        mutable std::size_t evaluations = 0;
    private:
        double rate_;
    };
    const auto p = sim::ion("1H"), cu = sim::ion("Cu", 63);
    const sim::CrossSectionQuery query{{p, cu, p, cu}, sim::DetectedProduct::first, 1700.2, -1., {}};
    sim::reaction_moments::Lookup lookup;
    const auto provider = std::make_shared<Constant>(10.);
    lookup.prepare(provider);
    auto &surface = lookup.surface(query, 0, 10., *provider);
    const auto first = lookup.evaluate(surface, *provider, query.energyKeV, 81., 3000., surface.knots);
    const auto initialEvaluations = provider->evaluations;
    lookup.prepare(provider);
    const auto next = lookup.evaluate(surface, *provider, 1700.21, 81., 3100., surface.knots);
    require(initialEvaluations > 0 && provider->evaluations == initialEvaluations &&
            std::abs(first.crossSection - 10.) < 1e-8 && std::abs(next.crossSection - 10.) < 1e-8,
            "Gaussian lookup reuses a populated interior cell across beam settings");
    const auto other = std::make_shared<Constant>(20.);
    lookup.prepare(other);
    auto &replacement = lookup.surface(query, 0, 10., *other);
    const auto changed = lookup.evaluate(replacement, *other, query.energyKeV, 81., 3000., replacement.knots);
    require(other->evaluations > 0 && std::abs(changed.crossSection - 20.) < 1e-8,
            "Gaussian lookup invalidates cached moments when the provider changes");
}

void test_asymmetric_straggling() {
    const auto p = sim::ion("1H"), cu = sim::ion("Cu", 63);
    const sim::ReactionChannel reaction{p, cu, p, cu};
    const sim::CrossSectionQuery query{reaction, sim::DetectedProduct::first, 1700., -1., {}};
    sim::LabCrossSectionTable table(reaction, query.detected, 180., {{1500., 10.}, {1900., 10.}}, "flat fixture");
    const std::array knots{1500., 1900.};
    const auto moments = sim::reaction_moments::integrate_asymmetric(table, query, 0, 100., -400., 10., 3000., knots);
    require(std::abs(moments.crossSection - 10.) < 1e-8 && std::abs(moments.energy - 1700.) < 1e-7 &&
            std::abs(moments.variance - 100.) < 1e-6 && std::abs(moments.third + 400.) < 1e-5,
            "two-piece Gaussian weighting preserves all three moments for a flat cross section");

    const sim::LabCrossSectionTable sloped(reaction, query.detected, 180.,
                                          {{1500., 8.}, {1900., 12.}}, "affine fixture");
    const auto smoothRegions=sim::reaction_moments::compile_smooth_regions(sloped,query,0,knots,{});
    require(smoothRegions.size()==1 && smoothRegions.front().lower==1500. &&
            smoothRegions.front().upper==1900. &&
            std::abs(smoothRegions.front().at(1730.)-sloped.tabulated_value(1730.))<1e-12,
            "compiled smooth regions preserve affine data and end at its coverage boundaries");
    for (double upper : {1702., 3000.}) {
        const auto reference = sim::reaction_moments::integrate_asymmetric(
            sloped, query, 0, 100., -400., 10., upper, knots);
        const auto smooth = sim::reaction_moments::local_quadratic(
            1700., 100., -400., 100., 9., 10., 11., 10., upper);
        require(std::abs(smooth.crossSection - reference.crossSection) < 1e-10 &&
                std::abs(smooth.energy - reference.energy) < 1e-8 &&
                std::abs(smooth.variance - reference.variance) < 1e-7 &&
                std::abs(smooth.third - reference.third) < 1e-6,
                "smooth asymmetric weighting preserves the analytic moments with and without clipping");
    }

    const auto shape = sim::straggling_shape::TwoPieceNormal::from_moments(0., 100., -400.);
    std::vector<double> edges(2401);
    for (std::size_t i = 0; i < edges.size(); ++i)
        edges[i] = -120. + .1 * static_cast<double>(i);
    ibeamcore::Counts direct(edges.size() - 1), lookup(direct.size());
    sim::detector_response::accumulate_asymmetric(edges, direct, -1., 1., shape, 1., false, .1);
    sim::detector_response::accumulate_asymmetric(edges, lookup, -1., 1., shape, 1., true, .1);
    double difference = 0.;
    for (std::size_t i = 0; i < direct.size(); ++i)
        difference += std::abs(direct[i] - lookup[i]);
    require(std::abs(total(direct) - 1.) < 1e-12 && std::abs(total(lookup) - 1.) < 1e-12 && difference < 1e-5,
            "asymmetric interval lookup conserves yield and agrees with analytic rendering");

    // One half is broad enough for six-channel blocks and the other is narrow.
    // The energy interval puts both joins in the same channel.
    for (const auto unequal : {sim::straggling_shape::TwoPieceNormal{0., 4., .1},
                             sim::straggling_shape::TwoPieceNormal{0., .1, 4.}}) {
        ibeamcore::Counts exact(direct.size()), blocked(direct.size());
        sim::detector_response::accumulate_asymmetric(edges, exact, .02, .08, unequal, 1., false, .1);
        sim::detector_response::accumulate_asymmetric(edges, blocked, .02, .08, unequal, 1., true, .1);
        double error = 0.;
        for (std::size_t channel = 0; channel < exact.size(); ++channel) {
            require(blocked[channel] >= 0., "asymmetric response bins remain nonnegative across joins");
            error += std::abs(exact[channel] - blocked[channel]);
        }
        require(std::abs(total(blocked) - 1.) < 1e-12 && error < 5e-5,
                "independent asymmetric tail blocks preserve yield and match integrated channels");
    }

    auto experiment = copper(.001);
    experiment.sample.layers[0].species[0].isotopes = {{63, 1.}};
    experiment.sample.foils = {{"RBS", {{3000., 0., 0., 0., {{"Cu", 1., {}}}}}, 0.}};
    auto &measurement = experiment.setup.measurements[0];
    measurement.detector.resolution = .2;
    measurement.detector.calibrationLinear = .1;
    const double cosine = std::cos(150. * std::numbers::pi / 180.);
    const double mean = sim::two_body(reaction, query.detected, measurement.beam.energy, cosine).values[0].energyKeV - 300.;
    measurement.detector.calibrationOffset = mean - 60.;
    sim::CalculationSettings settings;
    settings.channels = 1200;
    settings.straggling.model = sim::StragglingModel::bohr;
    settings.stopping.electronic = std::make_shared<sim::ElementalStoppingPower>(
        std::vector<sim::ElementStoppingTable>{{p, "Cu", {{0., {.1, 0.}}, {4000., {.1, 0.}}}}}, "flat stopping");
    const auto surface = Simulator(settings).surface_edges(experiment);
    require(surface.size() == 1 && surface.front().label == "Cu-RBS" &&
            std::abs(surface.front().energyKeV - mean) < 1e-8,
            "surface edge uses the selected isotope, geometry and detector foil stopping");
    ibeamcore::simulation::Result gaussian, asymmetric;
    Simulator(settings).simulate(experiment, gaussian);
    settings.straggling.distribution = sim::StragglingDistribution::asymmetric_gaussian;
    Simulator(settings).simulate(experiment, asymmetric);
    require(!gaussian.failure && !asymmetric.failure, "Gaussian and asymmetric foil transport complete");
    const auto &symmetricCounts = gaussian.spectra.at(0).counts;
    const auto &skewedCounts = asymmetric.spectra.at(0).counts;
    const auto third = [&](const auto &counts) {
        double result = 0.;
        const double center = centroid(counts, measurement.detector);
        for (std::size_t i = 0; i < counts.size(); ++i)
            result += counts[i] * std::pow(measurement.detector.calibrationOffset + .1 * i - center, 3);
        return result / total(counts);
    };
    require(std::abs(total(symmetricCounts) / total(skewedCounts) - 1.) < 1e-6 &&
            std::abs(centroid(skewedCounts, measurement.detector) - mean) < .02 &&
            std::abs(third(symmetricCounts)) < .01 && third(skewedCounts) < -10.,
            "asymmetric foil transport conserves yield and mean and generates the low-energy tail");
}

void test_geometrical_straggling() {
    auto experiment = copper(.001);
    auto &measurement = experiment.setup.measurements.front();
    measurement.detector.geometry = {0., 30., 150.};
    measurement.detector.calibrationLinear = .25;
    measurement.detector.resolution = 2.;
    experiment.sample.layers.front().species.front().isotopes = {{63, 1.}};
    sim::CalculationSettings settings;
    auto &configuration = settings.measurements.emplace_back();
    configuration.measurement = measurement.label;
    configuration.acceptance.apertureWidthMm = 3.;
    configuration.acceptance.distanceMm = 30.;

    ibeamcore::simulation::Result enabled, disabled, zero;
    Simulator(settings).simulate(experiment, enabled);
    settings.straggling.geometrical = false;
    Simulator(settings).simulate(experiment, disabled);
    settings.straggling.geometrical.reset();
    settings.measurements.front().acceptance.apertureWidthMm = 0.;
    Simulator(settings).simulate(experiment, zero);
    require(!enabled.failure && !disabled.failure && !zero.failure,
            "finite and zero detector acceptance simulate successfully");
    const auto &a = enabled.spectra.front().counts;
    const auto &b = disabled.spectra.front().counts;
    const auto variance = [&](const auto &counts) {
        const double mean = centroid(counts, measurement.detector);
        double value = 0.;
        for (std::size_t channel = 0; channel < counts.size(); ++channel) {
            const double offset = .25 * channel - mean;
            value += counts[channel] * offset * offset;
        }
        return value / total(counts);
    };
    require(b == zero.spectra.front().counts && variance(a) > variance(b) + 1. &&
            std::abs(total(a) / total(b) - 1.) < 1e-6,
            "finite acceptance broadens the edge at fixed yield and defaults off for a zero aperture");
}

void test_dominant_surface_edges() {
    auto experiment = copper(.001);
    auto &layer = experiment.sample.layers.front();
    layer.species = {{"C", .5, {}}, {"O", .5, {}}};
    const auto &measurement = experiment.setup.measurements.front();
    const auto projectile = sim::ion(measurement.beam.particle);
    const auto cosine = std::cos(measurement.detector.geometry.scatteringAngle * std::numbers::pi / 180.);
    const auto edges = Simulator(sim::CalculationSettings{}).surface_edges(experiment);
    require(edges.size() == 5 && std::count_if(edges.begin(), edges.end(), [](const auto &edge) {
                return edge.showForElement;
            }) == 2, "isotope markers retain one dominant marker per element");
    for (const auto &[symbol, mass] : {std::pair{"C", 12}, std::pair{"O", 16}}) {
        const auto isotope = sim::ion(symbol, mass);
        const auto expected = sim::two_body({projectile, isotope, projectile, isotope},
            sim::DetectedProduct::first, measurement.beam.energy, cosine).values[0].energyKeV;
        const auto marker = std::find_if(edges.begin(), edges.end(), [&](const auto &edge) {
            return edge.label == std::string(symbol) + "-RBS" && edge.showForElement;
        });
        require(marker != edges.end() && marker->massNumber == mass &&
                std::abs(marker->energyKeV - expected) < 1e-10,
                "surface markers select the dominant isotopes");
    }
}

class ConstantTransportFixture final : public sim::StoppingPowerProvider {
public:
    sim::StoppingPower evaluate(sim::Ion, const ibeamcore::Layer &material, double) const override {
        return {material.species.size() == 1 ? .5 : .6, 0.};
    }

    void evaluate_grid(sim::Ion ion, const ibeamcore::Layer &material, double origin,
                       double spacing, std::span<sim::StoppingPower> out, std::size_t offset) const override {
        ++grids;
        if (directOnly)
            throw std::out_of_range("fixture supplies point values only");
        StoppingPowerProvider::evaluate_grid(ion, material, origin, spacing, out, offset);
    }

    std::string provenance() const override { return "constant transport fixture"; }
    bool directOnly = false;
    mutable std::size_t grids = 0;
};

class NarrowCrossSectionFixture final : public sim::DifferentialCrossSection {
public:
    double mb_per_sr(const sim::CrossSectionQuery &query) const override {
        return query.energyKeV >= 2901. && query.energyKeV <= 2907. ? 10. : 0.;
    }

    void append_energy_boundaries(const sim::ReactionChannel &, sim::DetectedProduct, double,
                                  std::vector<double> &boundaries) const override {
        boundaries.insert(boundaries.end(), {2901., 2907.});
    }

    std::string provenance() const override { return "narrow cross-section fixture"; }
};

void test_material_transport() {
    auto sample = copper(400.);
    sample.sample.layers.push_back(sample.sample.layers.front());
    sample.sample.foils = {{"RBS", {sample.sample.layers.front()}, 0.}};
    const auto provider = std::make_shared<ConstantTransportFixture>();
    sim::CalculationSettings settings;
    settings.stopping.electronic = provider;
    Simulator engine(settings, 1);
    ibeamcore::simulation::Result result;
    engine.simulate(sample, result);
    require(provider->grids == 1, "incident, exit, repeated layer, and foil share one transport grid");
    sample.sample.layers[0].thickness *= 1.5;
    engine.simulate(sample, result);
    require(provider->grids == 1, "thickness-only changes reuse the transport grid");
    const auto tabulated = result.spectra[0].counts;

    const auto direct = std::make_shared<ConstantTransportFixture>();
    direct->directOnly = true;
    settings.stopping.electronic = direct;
    Simulator(settings, 1).simulate(sample, result);
    double error = 0.;
    for (std::size_t i = 0; i < tabulated.size(); ++i)
        error += std::abs(tabulated[i] - result.spectra[0].counts[i]);
    require(error < total(tabulated) * 1e-10, "constant-power integral and direct fallback agree");

    sample.sample.layers[0].species = {{"Cu", .8, {}}, {"Ni", .2, {}}};
    engine.simulate(sample, result);
    require(provider->grids == 3, "provider invalidation rebuilds the two active materials");
    sample.sample.layers[0].species = {{"Cu", .7, {}}, {"Ni", .3, {}}};
    engine.simulate(sample, result);
    require(provider->grids == 4, "composition change builds only the changed material grid");

    settings.stopping.electronic = provider;
    settings.transport.incident.mode = sim::StepMode::fixed;
    settings.transport.incident.fixedEnergyLossKeV = 128.;
    settings.crossSection.provider = std::make_shared<NarrowCrossSectionFixture>();
    Simulator(settings, 1).simulate(copper(400.), result);
    require(std::abs(total(result.spectra[0].counts) - 120.) < 1e-8,
            "energy-driven bricks respect a reaction window narrower than the fixed step");
}

void test_r33_mixture_compositions() {
    const auto directory=std::filesystem::temp_directory_path()/
        ("ibeamsim-r33-natural-"+std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    require(std::filesystem::create_directory(directory),"create temporary R33 test directory");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code error;
            std::filesystem::remove_all(path,error);
        }
    } cleanup{directory};
    const auto file=directory/"natural.r33";
    const auto writeTable=[&](const std::string &reaction,const std::string &composition,
                              const std::string &masses,const std::string &zeds) {
        std::ofstream output(file,std::ios::trunc);
        output << "Version: R33\nReaction: " << reaction
               << "\nDistribution: Energy\nComposition: " << composition << "\nMasses: " << masses
               << "\nZeds: " << zeds
               << "\nQvalue: 0\nTheta: 150\nUnits: mb\nData:\n100 0 1 0\n200 0 2 0\nEndData:\n";
        output.close();
        require(bool(output),"write R33 natural-composition test table");
    };

    writeTable("23Na(p,p0)23Na","Natural","1,23,1,23","1,11,1,11");
    const auto metadata=sim::inspect_r33(file);
    require(metadata.reaction=="natNa(p,p)natNa" &&
            metadata.kind==sim::R33DataKind::natural_elastic && metadata.channel.elastic(),
            "map natural sodium composition to the natNa fallback");
    sim::R33Selection selection;
    selection.file=file;
    const sim::R33CrossSection sodiumProvider(std::vector{selection});
    auto isotopeSelection=selection;
    isotopeSelection.projectile=sim::ion("1H");
    isotopeSelection.target=sim::ion("Na",23);
    isotopeSelection.elastic=true;
    isotopeSelection.reaction="23Na(p,p)23Na";
    const sim::R33CrossSection selectedNaturalIsotope(std::vector{isotopeSelection});
    const double cosine=std::cos(150.*std::numbers::pi/180.);
    const auto sodiumIon=sim::ion("Na",23);
    const sim::ReactionChannel sodiumElastic{sim::ion("1H"),sodiumIon,sim::ion("1H"),sodiumIon};
    const auto sodiumSolutions=sim::two_body(sodiumElastic,sim::DetectedProduct::first,150.,cosine);
    const sim::CrossSectionQuery sodiumQuery{sodiumElastic,sim::DetectedProduct::first,150.,cosine,
                                              sodiumSolutions.values[0],sodiumSolutions.size};
    require(sodiumProvider.mb_per_sr(sodiumQuery)>0.,"use natural-composition sodium cross section");
    require(selectedNaturalIsotope.mb_per_sr(sodiumQuery)>0.,
            "allow natural-composition data selected for the matching isotope channel");
    std::vector<sim::CrossSectionDiagnostic> diagnostics;
    sodiumProvider.append_diagnostics(sodiumElastic.projectile,{"Na",1.,{}},sim::DetectedProduct::first,
                                      cosine,100.,200.,diagnostics);
    require(diagnostics.empty(),"natural composition does not add a composition warning");

    writeTable("28Si(p,p0)28Si","Natural","1,28,1,28","1,14,1,14");
    const auto naturalSilicon=sim::inspect_r33(file);
    require(naturalSilicon.reaction=="natSi(p,p)natSi" &&
            naturalSilicon.kind==sim::R33DataKind::natural_elastic,
            "map natural multi-isotope composition to the natSi fallback");
    selection.file=file;
    const sim::R33CrossSection naturalSiliconProvider(std::vector{selection});
    diagnostics.clear();
    naturalSiliconProvider.append_diagnostics(sim::ion("1H"),{"Si",1.,{{28,1.}}},
        sim::DetectedProduct::first,cosine,100.,200.,diagnostics);
    require(diagnostics.size()==1 && diagnostics.front().code=="r33.natural_target",
            "warn only when natural-target data are applied to an enriched sample");

    writeTable("24Mg(p,p0)24Mg","Enriched up to 99%","1,24,1,24","1,12,1,12");
    const auto enrichedMetadata=sim::inspect_r33(file);
    require(enrichedMetadata.reaction=="natMg(p,p)natMg" &&
            enrichedMetadata.kind==sim::R33DataKind::estimated_enriched_elastic &&
            enrichedMetadata.enrichedMassNumber==24,
            "map enriched magnesium to an estimated natural-style fallback");
    selection.file=file;
    const sim::R33CrossSection enriched(std::vector{selection});
    const auto magnesiumIsotopes=ibeamcore::natural_isotopes("Mg");
    const auto enrichedNatural=std::find_if(magnesiumIsotopes.begin(),magnesiumIsotopes.end(),
        [](const auto &isotope){return isotope.massNumber==24;});
    require(enrichedNatural!=magnesiumIsotopes.end(),"find enriched magnesium reference isotope");
    double rutherfordAtOne=0.;
    for (const auto &isotope:magnesiumIsotopes) {
        const auto target=sim::ion("Mg",isotope.massNumber);
        const sim::ReactionChannel elastic{sim::ion("1H"),target,sim::ion("1H"),target};
        const auto solutions=sim::two_body(elastic,sim::DetectedProduct::first,1.,cosine);
        const auto yield=sim::RutherfordCrossSection{}.mb_per_sr(
            {elastic,sim::DetectedProduct::first,1.,cosine,solutions.values[0],solutions.size});
        const auto fraction=isotope.massNumber==24
            ? .99 : .01*isotope.fraction/(1.-enrichedNatural->fraction);
        rutherfordAtOne+=fraction*yield;
    }
    for (const int mass:{24,25,26}) {
        const auto target=sim::ion("Mg",mass);
        const sim::ReactionChannel elastic{sim::ion("1H"),target,sim::ion("1H"),target};
        const auto solutions=sim::two_body(elastic,sim::DetectedProduct::first,150.,cosine);
        const sim::CrossSectionQuery query{elastic,sim::DetectedProduct::first,150.,cosine,
                                            solutions.values[0],solutions.size};
        const auto expected=1.5*sim::RutherfordCrossSection{}.mb_per_sr(query)*150.*150./rutherfordAtOne;
        require(std::abs(enriched.mb_per_sr(query)-expected)<expected*1e-12,
                "enriched estimate scales isotope-resolved elastic yields by estimated mixture normalization");
    }
    diagnostics.clear();
    enriched.append_diagnostics(sim::ion("1H"),{"Mg",1.,{}},sim::DetectedProduct::first,
                                cosine,100.,200.,diagnostics);
    require(diagnostics.size()==1 &&
            diagnostics.front().code=="r33.estimated_enriched_composition" &&
            diagnostics.front().message.find("99%")!=std::string::npos,
            "estimated enriched composition emits an explicit warning");
}

void tests() {
    test_r33_mixture_compositions();
    test_asymmetric_straggling();
    test_geometrical_straggling();
    test_dominant_surface_edges();
    test_gaussian_reaction();
    test_gaussian_lookup_reuse();
    {
        const auto projectile = sim::ion("1H"), target = sim::ion("Cu", 63);
        const sim::ReactionChannel channel{projectile, target, projectile, target};
        std::vector<sim::CrossSectionPoint> knots;
        for (int i = 0; i <= 100; ++i)
            knots.push_back({1000. + i, 1. + (i % 7) * (i % 7)});
        const sim::LabCrossSectionTable table(channel, sim::DetectedProduct::first, 180., knots, "cursor fixture");
        const sim::LabCrossSectionTable second(channel, sim::DetectedProduct::first, 180.,
                                               {{1020., 2.}, {1070., 3.}}, "second cursor fixture");
        sim::CrossSectionCursor cursor;
        const auto check = [&](const auto &provider, double energy, double halfWidth) {
            const auto solution = sim::two_body(channel, sim::DetectedProduct::first, energy, -1.);
            const sim::CrossSectionQuery query{channel, sim::DetectedProduct::first, energy, -1.,
                                               solution.values[0], solution.size};
            require(provider.ordered_mb_per_sr(query, energy - halfWidth, energy + halfWidth, cursor) ==
                    provider.mean_mb_per_sr(query, energy - halfWidth, energy + halfWidth),
                    "ordered cross-section evaluation preserves tabulated values and integrals");
        };
        for (double energy = 1100.; energy >= 1000.; energy -= .25) {
            check(table, energy, .625);
            check(table, energy, 0.);
        }
        check(table, 1095., 1.);
        check(second, 1070., .5);
        check(table, 1000., 0.);
    }
    test_material_transport();
    auto experiment = copper();
    auto &measurement = experiment.setup.measurements[0];
    const auto h = sim::ion("1H"), cu = sim::ion("Cu", 63);
    experiment.sample.layers[0].species[0].isotopes = {{63, 1}};
    measurement.detector.geometry = {};
    sim::CalculationSettings settings;
    settings.channels = 1200;
    settings.detectorResponse.evaluation = sim::GaussianEvaluation::analytic;
    Simulator simulator(settings, 4);
    ibeamcore::simulation::Result r;
    simulator.simulate(experiment, r);
    const auto &counts = r.spectra[0].counts;
    const double ratio = (cu.massU - h.massU) / (cu.massU + h.massU);
    const double k = ratio * ratio;
    require(std::abs(centroid(counts, measurement.detector) - k * measurement.beam.energy) < 1e-8,
            "RBS edge energy");
    const double amplitude = 1439.96455 * cu.atomicNumber / (4 * measurement.beam.energy);
    const double expected = 10 * amplitude * amplitude *
                            std::pow(1 - std::pow(h.massU / cu.massU, 2), 2);
    require(std::abs(total(counts) - expected) < expected * 1e-10, "RBS absolute yield");

    const sim::ReactionChannel screeningChannel{h, cu, h, cu};
    sim::CrossSectionQuery screeningQuery{screeningChannel, sim::DetectedProduct::first, 500., -1.,
        sim::two_body(screeningChannel, sim::DetectedProduct::first, 500., -1.).values[0]};
    const sim::RutherfordCrossSection rutherford;
    const double unscreened = rutherford.mb_per_sr(screeningQuery);
    const double centerEnergy = 500. * cu.massU / (h.massU + cu.massU);
    screeningQuery.screening = sim::RutherfordScreening::lecuyer;
    const double lecuyer = 1. - 0.04873 * std::pow(cu.atomicNumber, 4. / 3.) / centerEnergy;
    require(std::abs(rutherford.mb_per_sr(screeningQuery) / unscreened - lecuyer) < 1e-12,
            "L'Ecuyer Rutherford correction");
    screeningQuery.screening = sim::RutherfordScreening::andersen;
    const double v = 0.04873 * cu.atomicNumber * std::sqrt(1. + std::pow(cu.atomicNumber, 2. / 3.)) / centerEnergy;
    const double andersen = 1. / std::pow(1. + v / 2., 2);
    require(std::abs(rutherford.mb_per_sr(screeningQuery) / unscreened - andersen) < 1e-12,
            "Andersen Rutherford correction");

    const double recoilCosine = std::sqrt(0.5);
    auto recoilScreening = screeningQuery;
    recoilScreening.detected = sim::DetectedProduct::second;
    recoilScreening.labCosine = recoilCosine;
    recoilScreening.solution = sim::two_body(screeningChannel, recoilScreening.detected, 500., recoilCosine).values[0];
    const double andersenRecoil = rutherford.mb_per_sr(recoilScreening);
    recoilScreening.screening = sim::RutherfordScreening::lecuyer;
    require(rutherford.mb_per_sr(recoilScreening) == andersenRecoil, "L'Ecuyer uses Andersen for recoils");

    const auto helium = sim::ion("4He"), gold = sim::ion("197Au");
    const sim::ReactionChannel universalChannel{helium, gold, helium, gold};
    const double angle = std::cos(165. * std::acos(-1.) / 180.);
    sim::CrossSectionQuery universalQuery{universalChannel, sim::DetectedProduct::first, 500., angle,
        sim::two_body(universalChannel, sim::DetectedProduct::first, 500., angle).values[0]};
    const double goldUnscreened = rutherford.mb_per_sr(universalQuery);
    universalQuery.screening = sim::RutherfordScreening::universal;
    // Independent adaptive quadrature of the ZBL classical scattering integral.
    require(std::abs(rutherford.mb_per_sr(universalQuery) / goldUnscreened - 0.95434946) < 2e-6,
            "Universal Rutherford correction for helium on gold");
    for (const double center : {10.5, 50.5, 500.5, 2'900.5}) {
        const double halfWidth=center*.0125;
        const double offset=halfWidth*std::sqrt(3./5.);
        universalQuery.energyKeV=center-offset;
        const double low=rutherford.mb_per_sr(universalQuery);
        universalQuery.energyKeV=center+offset;
        const double high=rutherford.mb_per_sr(universalQuery);
        universalQuery.energyKeV=center;
        const double exact=(5.*(low+high)+8.*rutherford.mb_per_sr(universalQuery))/18.;
        const double interpolated=rutherford.mean_mb_per_sr(universalQuery,center-halfWidth,center+halfWidth);
        require(std::abs(interpolated/exact-1.)<2e-6,"Universal screening lookup agrees with direct integration");
    }

    auto nuclearSample = experiment;
    nuclearSample.setup.measurements[0].beam.particle = "4He";
    auto &nuclearDetector = nuclearSample.setup.measurements[0].detector;
    nuclearDetector.calibrationLinear = 0.1;
    nuclearDetector.resolution = 0.;
    nuclearSample.sample.foils = {{"RBS", {{40, 0, 0, 0, {{"C", 1, {{13, 1}}}}}}, 60}};
    auto nuclearSettings = settings;
    nuclearSettings.channels = 0;
    nuclearSettings.transport.incident.mode = sim::StepMode::fixed;
    nuclearSettings.transport.outgoing.mode = sim::StepMode::fixed;
    nuclearSettings.stopping.electronic = std::make_shared<sim::ElementalStoppingPower>(
        std::vector<sim::ElementStoppingTable>{
            {helium, "Cu", {{0, {1, 0}}, {4000, {1, 0}}}},
            {helium, "C", {{0, {1, 0}}, {4000, {1, 0}}}}},
        "constant nuclear-straggling fixture");
    const auto carbon = sim::ion("13C");
    const double heliumK = std::pow((cu.massU - helium.massU) / (cu.massU + helium.massU), 2);
    const auto nuclearRate = [&](sim::Ion target) {
        return 0.00026 * std::pow(helium.atomicNumber * target.atomicNumber *
                                 helium.massU / (helium.massU + target.massU), 2);
    };
    const double sampleFactor = (heliumK * heliumK + 1.) / 2.;
    const double nuclearVariance = nuclearRate(cu) * sampleFactor + nuclearRate(carbon) * 80.;
    const double electronicVariance = 0.00026 * 4. *
        (cu.atomicNumber * sampleFactor + carbon.atomicNumber * 80.);
    for (const bool electronic : {false, true}) {
        nuclearSettings.straggling.nuclearModel = sim::NuclearStragglingModel::bohr;
        nuclearSettings.straggling.model = electronic ? sim::StragglingModel::bohr : sim::StragglingModel::none;
        ibeamcore::simulation::Result nuclearResult;
        Simulator(nuclearSettings).simulate(nuclearSample, nuclearResult);
        const auto &spectrum = nuclearResult.spectra[0].counts;
        const double center = centroid(spectrum, nuclearDetector);
        double variance = 0.;
        for (std::size_t channel = 0; channel < spectrum.size(); ++channel) {
            const double energy = nuclearDetector.calibrationOffset + channel * nuclearDetector.calibrationLinear;
            variance += spectrum[channel] * (energy - center) * (energy - center);
        }
        variance /= total(spectrum);
        const double expectedVariance = nuclearVariance + (electronic ? electronicVariance : 0.) +
            (std::pow(1. + heliumK, 2) +
             nuclearDetector.calibrationLinear * nuclearDetector.calibrationLinear) / 12.;
        require(std::abs(variance - expectedVariance) < 1e-4,
                "Bohr nuclear variance through incident, outgoing, and isotope-enriched foil paths");
    }

    auto lookupSettings = settings;
    lookupSettings.detectorResponse.evaluation = sim::GaussianEvaluation::lookup;
    Simulator lookup(lookupSettings);
    auto broadened = experiment;
    broadened.setup.measurements[0].beam.spread = 5;
    broadened.setup.measurements[0].detector.calibrationQuadratic = 0.0002;
    ibeamcore::simulation::Result lookupResult, exactResult;
    lookup.simulate(broadened, lookupResult);
    simulator.simulate(broadened, exactResult);
    auto automatic = settings;
    automatic.channels = 0;
    Simulator automaticSimulator(automatic);
    auto lowerEnergy = broadened;
    lowerEnergy.setup.measurements[0].beam.energy -= 400;
    const std::array candidates{broadened, lowerEnergy};
    const auto sized = automaticSimulator.simulate_batch(candidates);
    require(!sized[0].failure && !sized[1].failure, "automatic channel sizing succeeds");
    const auto &automaticCounts = sized[0].spectra[0].counts;
    require(automaticCounts.size() < exactResult.spectra[0].counts.size() &&
            sized[1].spectra[0].counts.size() < automaticCounts.size(),
            "automatic channel count follows the detected energy");
    require(std::equal(automaticCounts.begin(), automaticCounts.end(), exactResult.spectra[0].counts.begin()) &&
            total(automaticCounts) == total(exactResult.spectra[0].counts),
            "automatic sizing preserves the channels and yield of a fixed spectrum");
    double detectorDifference = 0;
    for (std::size_t i = 0; i < exactResult.spectra[0].counts.size(); ++i)
        detectorDifference += std::abs(lookupResult.spectra[0].counts[i] -
                                       exactResult.spectra[0].counts[i]);
    require(detectorDifference < total(exactResult.spectra[0].counts) * 1e-6,
            "Gaussian lookup agrees with analytic detector response");

    auto cutoffSample = experiment;
    cutoffSample.sample.layers[0].thickness = 40.;
    cutoffSample.setup.measurements[0].beam.energy = 100.;
    auto transportSettings = settings;
    transportSettings.stopping.electronic = std::make_shared<sim::ElementalStoppingPower>(
        std::vector<sim::ElementStoppingTable>{{h, "Cu", {{0, {1, 0}}, {4000, {1, 0}}}}},
        "constant cutoff fixture");
    transportSettings.transport.outgoing.mode = sim::StepMode::fixed;
    transportSettings.transport.cutoffKeV = 93.;
    ibeamcore::simulation::Result clipped;
    Simulator(transportSettings).simulate(cutoffSample, clipped);
    const double visibleThickness = (k * 100. - transportSettings.transport.cutoffKeV) / (1. + k);
    const double rutherfordFactor = expected * measurement.beam.energy * measurement.beam.energy;
    const double expectedClipped = rutherfordFactor * (1. / (100. - visibleThickness) - 1. / 100.);
    require(std::abs(total(clipped.spectra[0].counts) - expectedClipped) < expectedClipped * 1e-4,
            "cutoff retains a surviving face when the brick midpoint stops");
    transportSettings.transport.incident.mode = sim::StepMode::fixed;
    transportSettings.transport.incident.fixedEnergyLossKeV = 5.;
    Simulator(transportSettings).simulate(cutoffSample, clipped);
    require(std::abs(total(clipped.spectra[0].counts) - expectedClipped) < expectedClipped * 1e-4,
            "fixed bricks also render the surviving face interval");
    transportSettings.transport.incident.mode = sim::StepMode::adaptive;

    auto narrow = experiment;
    narrow.sample.layers[0].thickness = 8. * 0.00011 / (1. + k);
    narrow.setup.measurements[0].beam.energy = 1000.;
    auto &narrowDetector = narrow.setup.measurements[0].detector;
    narrowDetector.resolution = 2.3548200450309493;
    narrowDetector.calibrationLinear = 1.;
    narrowDetector.calibrationOffset = k * 1000. + 5. - 10.5 - 0.000055;
    transportSettings.channels = 32;
    transportSettings.transport.cutoffKeV = 1.;
    ibeamcore::simulation::Result exactTail, lookupTail;
    Simulator(transportSettings).simulate(narrow, exactTail);
    transportSettings.detectorResponse.evaluation = sim::GaussianEvaluation::lookup;
    Simulator(transportSettings).simulate(narrow, lookupTail);
    double tailDifference = 0.;
    for (std::size_t channel = 0; channel < exactTail.spectra[0].counts.size(); ++channel)
        tailDifference += std::abs(lookupTail.spectra[0].counts[channel] - exactTail.spectra[0].counts[channel]);
    require(tailDifference < total(exactTail.spectra[0].counts) * 2e-6,
            "narrow intervals preserve their response across the lookup tail boundary");

    transportSettings.channels = 1200;
    transportSettings.straggling.model = sim::StragglingModel::bohr;
    transportSettings.transport.outgoing.mode = sim::StepMode::adaptive;
    auto thick = experiment;
    thick.sample.layers[0].thickness = 1000.;
    Simulator packedTransport(transportSettings);
    const std::array transportBatch{thick, thick, thick};
    const auto packedResults = packedTransport.simulate_batch(transportBatch);
    ibeamcore::simulation::Result singleTransport;
    packedTransport.simulate(thick, singleTransport);
    for (const auto &result : packedResults)
        require(!result.failure && result.spectra[0].counts == singleTransport.spectra[0].counts,
                "Bohr transport agrees across batch calls, single calls, and a warmed range cache");

    sim::CalculationSettings pileup = settings;
    pileup.measurements = {{"RBS", sim::DetectedProduct::first, {}, 1e-6}};
    measurement.acquisition.realTime = 100;
    measurement.acquisition.liveTime = 90;
    Simulator pileupSimulator(pileup);
    ibeamcore::simulation::Result piled;
    pileupSimulator.simulate(experiment, piled);
    ibeamcore::Counts expectedPileup(2 * counts.size() - 1);
    ibeamcore::processing::PileupWorkspace pileupWork;
    ibeamcore::processing::apply_pileup(counts, expectedPileup, 100, 90, 1e-6, pileupWork);
    require(piled.spectra[0].counts == expectedPileup, "inference pileup parity");

    pileup.pileup.pulseRiseTimeS = 2e-6;
    Simulator accuratePileup(pileup);
    accuratePileup.simulate(experiment, piled);
    require(!piled.failure && piled.spectra[0].counts.size() == 2 * counts.size(),
            "accurate pileup uses full pulse-height support");
    const ibeamcore::Counts pulses{0., 15., 3., 7., 6.};
    ibeamcore::processing::ParabolicPileupWorkspace parabolicWork;
    for (const auto rejector : {std::optional<double>{}, std::optional{0.},
                                std::optional{.8e-6}}) {
        constexpr double real = .001, live = .0009, rise = 1e-6;
        auto reference = pulses;
        reference.resize(2 * pulses.size());
        const double probability = std::exp(-total(pulses) * rise / real) / real;
        for (std::size_t i = 1; i <= pulses.size(); ++i)
            for (std::size_t j = 1; j <= pulses.size(); ++j)
                for (auto k = std::max(i, j); k <= i + j; ++k) {
                    const double factor = rise * std::sqrt(double(i + j) / double(i * j));
                    const double high = factor * std::sqrt(double(i + j - k + 1));
                    if (rejector && high > *rejector)
                        continue;
                    const double low = factor * std::sqrt(double(i + j - k));
                    const double gain = probability * pulses[i - 1] * pulses[j - 1] * (high - low);
                    reference[k - 1] += gain;
                    reference[i - 1] -= gain;
                    reference[j - 1] -= gain;
                }
        ibeamcore::Counts actual(reference.size());
        ibeamcore::processing::apply_parabolic_pileup(pulses, actual, real, live, rise,
                                                     rejector, parabolicWork);
        for (std::size_t k = 0; k < actual.size(); ++k)
            require(std::abs(actual[k] - reference[k] * live / real) < 1e-12,
                    "parabolic pileup agrees with direct ordered-pair integration");
    }

    sim::CalculationSettings tabulated = settings;
    tabulated.measurements = {{"RBS", sim::DetectedProduct::first,
        std::make_shared<sim::LabCrossSectionTable>(
            sim::ReactionChannel{h, cu, h, cu}, sim::DetectedProduct::first, 180,
            std::vector<sim::CrossSectionPoint>{{2000, 10}, {4000, 30}}, "fixture")}};
    Simulator tableSimulator(tabulated);
    ibeamcore::simulation::Result table;
    tableSimulator.simulate(experiment, table);
    require(std::abs(total(table.spectra[0].counts) - 19.74) < 1e-9, "tabulated absolute yield");
    require(std::abs(centroid(table.spectra[0].counts, measurement.detector) -
                     centroid(counts, measurement.detector)) < 1e-9, "tabulated kinematics");

    std::vector<ibeamcore::Experiment> inputs(32, experiment);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        inputs[i].sample.layers.front().thickness += static_cast<double>(i);
        inputs[i].setup.measurements.front().beam.energy += static_cast<double>(i);
    }
    inputs[3].setup.measurements.clear();
    auto outputs = simulator.simulate_batch(inputs);
    require(outputs[3].failure.has_value(), "batch candidate failure");
    const auto *storage = outputs[0].spectra[0].counts.data();
    simulator.simulate_batch(inputs, outputs);
    require(storage == outputs[0].spectra[0].counts.data(), "batch output capacity reuse");
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (i == 3)
            continue;
        simulator.simulate(inputs[i], r);
        require(outputs[i].spectra[0].counts == r.spectra[0].counts, "ordered batch spectrum");
    }
    simulator.request_stop();
    simulator.simulate_batch(inputs, outputs);
    require(outputs[0].failure.has_value() && total(outputs[0].spectra[0].counts) == 0,
            "cancelled batch clears previously computed data");

#ifdef IBEAMSIM_TEST_IBEAMLAB
    if (ibeamfit::arrde_available()) {
        namespace fit = ibeamfit;
        auto backend = std::make_shared<Simulator>(settings, 4);
        ibeamcore::simulation::Result expectedSpectrum;
        backend->simulate(experiment, expectedSpectrum);
        fit::Problem problem;
        problem.initial_sample = experiment.sample;
        problem.initial_sample.layers[0].thickness = 1.1;
        problem.data.setup = experiment.setup;
        problem.data.setup.measurements[0].detector.calibrationOffset += 1;
        problem.data.spectra = {{"RBS", expectedSpectrum.spectra[0].counts, {}, {}, {}}};
        problem.parameters = {
            {"thickness", ibeamcore::LayerThickness{0}, {0.5, 1.5}, {}},
            {"offset", ibeamcore::CalibrationOffset{"RBS"}, {-18, -10}, {}},
        };
        auto predictor = std::make_shared<fit::SimulatorPredictor>(*backend);
        fit::Objective objective(std::move(problem), predictor);
        fit::Options options{1000, 20, 42, false};
        options.algorithm = "DE";
        const auto best = fit::fit(objective, options);
        require(std::abs(best.experiment.sample.layers[0].thickness - 1) < 0.005 &&
                std::abs(best.experiment.setup.measurements[0].detector.calibrationOffset + 14.18)
                    < 0.05, "native DE recovers thickness and calibration");
    }

#endif
    measurement.detector.geometry = {0, 150, 30};
    const auto recoil = sim::two_body({h, cu, h, cu}, sim::DetectedProduct::second,
                                     measurement.beam.energy, std::sqrt(3.) / 2);
    const double recoilK = 3 * h.massU * cu.massU / std::pow(h.massU + cu.massU, 2);
    require(recoil.size == 1 &&
            std::abs(recoil.values[0].energyKeV - measurement.beam.energy * recoilK) < 1e-9,
            "ERDA recoil energy");

    settings.measurements = {{"RBS", sim::DetectedProduct::second}};
    settings.stopping.electronic = std::make_shared<sim::ElementalStoppingPower>(
        std::vector<sim::ElementStoppingTable>{{h, "Cu", {{0, {0, 0}}, {4000, {0, 0}}}},
            {cu, "Cu", {{0, {1, 0}}, {4000, {1, 0}}}}}, "constant fixture");
    const sim::CompoundStoppingPower compound(
        {{cu, {{"Cu", 1, {{63, 1}}}}, {{100, {2, 1}}, {200, {4, 3}}}}},
        "compound fixture", settings.stopping.electronic);
    const auto atMidpoint = compound.evaluate(cu, experiment.sample.layers[0], 150);
    require(atMidpoint.electronic == 3 && atMidpoint.nuclear == 2, "compound stopping interpolation");
    require(compound.evaluate(h, experiment.sample.layers[0], 150).electronic == 0,
            "explicit compound fallback");
    Simulator erda(settings);
    erda.simulate(experiment, r);
    const auto reference = centroid(r.spectra[0].counts, measurement.detector);
    const auto yield = total(r.spectra[0].counts);
    const double recoilAngleCosine = std::sqrt(3.) / 2;
    const double cmEnergy = measurement.beam.energy * cu.massU / (h.massU + cu.massU);
    const double recoilAmplitude = 1439.96455 * cu.atomicNumber / (4 * cmEnergy);
    const double expectedRecoilYield = 40 * recoilAmplitude * recoilAmplitude /
                                       std::pow(recoilAngleCosine, 3);
    require(std::abs(yield - expectedRecoilYield) < expectedRecoilYield * 1e-10,
            "ERDA absolute yield");
    experiment.sample.foils = {{"RBS", {{20, 0, 0, 0, {{"Cu", 1, {}}}}}, 0}};
    erda.simulate(experiment, r);
    require(std::abs(centroid(r.spectra[0].counts, measurement.detector) - reference + 20) < 1e-8,
            "ERDA foil loss");
    require(std::abs(total(r.spectra[0].counts) - yield) < 1e-8, "foil preserves transmitted yield");
    experiment.sample.foils[0].layers[0].thickness = 200;
    erda.simulate(experiment, r);
    require(total(r.spectra[0].counts) == 0, "foil stops recoils");

    experiment = copper(400);
    settings.measurements.clear();
    settings.stopping.electronic = std::make_shared<sim::ElementalStoppingPower>(
        std::vector<sim::ElementStoppingTable>{
            {h, "Cu", {{0, {0.5, 0}}, {4000, {0.5, 0}}}},
            {h, "Ni", {{0, {0.8, 0}}, {4000, {0.8, 0}}}},
        },
        "constant stopping fixture");
    auto stepwiseSettings = settings;
    stepwiseSettings.transport.outgoing.mode = sim::StepMode::fixed;
    std::vector<ibeamcore::Experiment> rangeCandidates(12, experiment);
    for (std::size_t i = 0; i < rangeCandidates.size(); ++i) {
        rangeCandidates[i].setup.measurements[0].beam.energy += static_cast<double>(i);
        if (i % 3 == 2)
            rangeCandidates[i].sample.layers[0].species = {{"Cu", 0.8, {}}, {"Ni", 0.2, {}}};
    }
    Simulator parallel(stepwiseSettings, 4);
    auto rangeSettings = stepwiseSettings;
    rangeSettings.transport.outgoing.mode = sim::StepMode::adaptive;
    Simulator reusable(rangeSettings, 4);
    Simulator serialRanges(rangeSettings);
    const auto ranged = reusable.simulate_batch(rangeCandidates);
    const auto stepped = parallel.simulate_batch(rangeCandidates);
    for (std::size_t i = 0; i < rangeCandidates.size(); ++i) {
        serialRanges.simulate(rangeCandidates[i], r);
        require(!ranged[i].failure && !stepped[i].failure &&
                r.spectra[0].counts == ranged[i].spectra[0].counts,
                "range caching preserves parallel results as compositions and energies vary");
        const auto &expectedCounts = stepped[i].spectra[0].counts;
        double error = 0;
        for (std::size_t j = 0; j < expectedCounts.size(); ++j)
            error += std::abs(r.spectra[0].counts[j] - expectedCounts[j]);
        require(error < total(expectedCounts) * 1e-10,
                "range cache invalidates when mixture composition changes");
    }

    auto stragglingSettings = rangeSettings;
    stragglingSettings.straggling.model = sim::StragglingModel::bohr;
    stragglingSettings.straggling.nuclearModel = sim::NuclearStragglingModel::bohr;
    // Exercise the default correction and the range-cache key on the same thread.
    auto curvedSettings = stragglingSettings;
    std::vector<sim::ElementStoppingTable> curvedTables{{h, "Cu", {}}};
    for (double energy = 0.; energy <= 4000.; energy += 4.)
        curvedTables.front().points.push_back({energy, {.3 + 1e-7 * energy * energy, 0.}});
    curvedSettings.stopping.electronic =
        std::make_shared<sim::ElementalStoppingPower>(std::move(curvedTables), "curved stopping fixture");
    auto localSettings = curvedSettings;
    localSettings.transport.quadraticCorrection = false;
    Simulator corrected(curvedSettings), local(localSettings);
    ibeamcore::simulation::Result correctedResult, localResult, repeatedCorrection;
    corrected.simulate(experiment, correctedResult);
    local.simulate(experiment, localResult);
    corrected.simulate(experiment, repeatedCorrection);
    const auto &detector = experiment.setup.measurements.front().detector;
    require(centroid(correctedResult.spectra[0].counts, detector) < centroid(localResult.spectra[0].counts, detector) &&
            correctedResult.spectra[0].counts == repeatedCorrection.spectra[0].counts,
            "default quadratic correction shifts the Gaussian spectrum and invalidates the range cache");
    auto directStragglingSettings = stragglingSettings;
    directStragglingSettings.transport.outgoing.mode = sim::StepMode::fixed;
    Simulator directStraggling(directStragglingSettings, 4);
    Simulator rangedStraggling(stragglingSettings, 4);
    const auto direct = directStraggling.simulate_batch(rangeCandidates);
    const auto withRanges = rangedStraggling.simulate_batch(rangeCandidates);
    for (std::size_t i = 0; i < direct.size(); ++i) {
        require(!direct[i].failure && !withRanges[i].failure,
                "direct and range integral straggling transport complete");
        const auto &reference = direct[i].spectra[0].counts;
        double error = 0;
        for (std::size_t j = 0; j < reference.size(); ++j)
            error += std::abs(withRanges[i].spectra[0].counts[j] - reference[j]);
        require(error < total(reference) * 1e-8, "range variance preserves constant stopping spectra");
    }

    auto porousCandidate = experiment;
    porousCandidate.sample.layers[0].porosityFraction = .3;
    porousCandidate.sample.layers[0].poreDiameter = 75.;
    ibeamcore::simulation::Result directPorous, rangedPorous;
    directStraggling.simulate(porousCandidate, directPorous);
    rangedStraggling.simulate(porousCandidate, rangedPorous);
    const auto &directCounts = directPorous.spectra[0].counts;
    const auto &rangedCounts = rangedPorous.spectra[0].counts;
    double porousError = 0.;
    for (std::size_t channel = 0; channel < directCounts.size(); ++channel)
        porousError += std::abs(directCounts[channel] - rangedCounts[channel]);
    require(porousError < total(directCounts) * 1e-8,
            "porosity variance survives switching from direct steps to range tables");

    auto scatteringSettings = rangeSettings;
    scatteringSettings.scattering.smallAngleModel = sim::SmallAngleScatteringModel::amsel;
    scatteringSettings.stopping.electronic = std::make_shared<sim::ElementalStoppingPower>(
        std::vector<sim::ElementStoppingTable>{
            {h, "Cu", {{0, {0.5, 0}}, {1421, {0.5, 0}}, {1424, {0.9, 0}}, {4000, {0.7, 0}}}},
        }, "range cache scattering fixture");
    auto warmSettings = scatteringSettings;
    warmSettings.straggling.model = sim::StragglingModel::bohr;
    warmSettings.transport.outgoing.adaptiveMaxEnergyLossKeV =
        4 * scatteringSettings.transport.outgoing.adaptiveMaxEnergyLossKeV;
    auto thickCopper = copper(2200);
    std::async(std::launch::async, [&] {
        Simulator scatterOnly(scatteringSettings), withBohr(warmSettings);
        ibeamcore::simulation::Result cold, warm, repeated;
        scatterOnly.simulate(thickCopper, cold);
        withBohr.simulate(thickCopper, warm);
        scatterOnly.simulate(thickCopper, repeated);
        require(cold.spectra[0].counts == repeated.spectra[0].counts,
                "disabling straggling drops stopping powers from the previous range table");
    }).get();
}
} // namespace

int main() {
    try {
        tests();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
