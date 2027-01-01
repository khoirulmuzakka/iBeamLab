#include "project.h"
#include <ibeamcore/isotopes.h>
#include <ibeamsim/srim.h>

#include <QSaveFile>
#include <cmath>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>

namespace ibeamsim_gui {
namespace {
template<class T>
T read(const toml::table &table, std::string_view key, T fallback) {
    if (!table.contains(key))
        return fallback;
    if (const auto value = table[key].value<T>())
        return *value;
    throw std::invalid_argument("Invalid value for " + std::string(key));
}

template<class T>
T choice(const toml::table &table, std::string_view key, T fallback,
         std::initializer_list<std::pair<std::string_view, T>> options) {
    if (!table.contains(key))
        return fallback;
    const auto value = read(table, key, std::string{});
    for (const auto &[name, result] : options)
        if (value == name)
            return result;
    throw std::invalid_argument("Unsupported " + std::string(key) + ": " + value);
}

void rebaseAssets(Project &project, const fs::path &base, bool relative) {
    for (const auto &[section, key] : {std::pair{"stopping", "electronic_file"},
                                      std::pair{"stopping", "srim_folder"},
                                      std::pair{"cross_section", "r33_folder"}}) {
        auto &table = project.section({"calculation", section});
        if (auto name = table[key].value<std::string>()) {
            fs::path path = fs::u8path(*name);
            if (relative) {
                auto rebased = path.lexically_relative(base);
                if (!rebased.empty())
                    path = rebased;
            } else {
                path = (base / path).lexically_normal();
            }
            const auto utf8 = path.generic_u8string();
            table.insert_or_assign(key, std::string(utf8.begin(), utf8.end()));
        }
    }
}

std::shared_ptr<const ibeamsim::StoppingPowerProvider> stoppingTable(
    const fs::path &path, const std::string &projectile) {
    std::ifstream input(path);
    if (!input)
        throw std::runtime_error("Unable to open the stopping table");
    std::map<std::pair<std::string, std::string>, std::vector<ibeamsim::StoppingPoint>> tables;
    std::size_t lineNumber = 0;
    for (std::string line; std::getline(input, line);) {
        ++lineNumber;
        std::istringstream row(line.substr(0, line.find('#')));
        std::vector<std::string> fields;
        for (std::string token; row >> token;)
            fields.push_back(token);
        if (fields.empty())
            continue;
        if (fields.size() < 3 || fields.size() > 5)
            throw std::runtime_error("Invalid stopping table row " + std::to_string(lineNumber));
        const auto first = fields.size() == 5 ? 1u : 0u;
        auto number = [&](std::size_t index) {
            std::size_t end;
            auto value = std::stod(fields[index], &end);
            if (end != fields[index].size() || !std::isfinite(value))
                throw std::runtime_error("Invalid number at stopping row " + std::to_string(lineNumber));
            return value;
        };
        tables[{first ? fields.front() : projectile, fields[first]}].push_back(
            {number(first + 1), {number(first + 2), fields.size() > first + 3 ? number(first + 3) : 0.}});
    }
    std::vector<ibeamsim::ElementStoppingTable> result;
    for (auto &[key, points] : tables)
        result.push_back({ibeamsim::ion(key.first), key.second, std::move(points)});
    return std::make_shared<ibeamsim::ElementalStoppingPower>(std::move(result), path.string());
}

std::vector<ibeamsim::R33Selection> selections(const Project &project,
    const ibeamcore::Measurement &measurement,bool includeElastic,ibeamsim::DetectedProduct detected) {
    const auto &cross = project.section({"calculation", "cross_section"});
    const auto *elements = cross["elements"].as_table();
    const auto folder = fs::u8path(read(cross, "r33_folder", std::string{}));
    std::multimap<QString, fs::path> files;
    if (elements && detected==ibeamsim::DetectedProduct::first && fs::is_directory(folder)) {
        for (const auto &entry : fs::recursive_directory_iterator(folder, fs::directory_options::skip_permission_denied))
            if (entry.is_regular_file() && displayPath(entry.path().extension()).compare(".r33", Qt::CaseInsensitive) == 0)
                files.emplace(displayPath(entry.path().filename()).toCaseFolded(), entry.path());
    }
    const auto active = activeTargets(project);
    const auto projectile = ibeamsim::ion(measurement.beam.particle);
    std::vector<ibeamsim::R33Selection> result;
    if (elements && detected==ibeamsim::DetectedProduct::first)
    for (const auto &[element, definition] : *elements) {
        const auto *isotopes = toml::node_view{definition}["isotopes"].as_table();
        if (!isotopes)
            continue;
        for (const auto &[target, isotope] : *isotopes) {
            const auto identity=active.find(std::string(target.str()));
            if (identity==active.end())
                continue;
            const auto targetIon = identity->second.second;
            const auto *channels = toml::node_view{isotope}["channels"].as_table();
            if (!channels)
                continue;
            for (const auto &[channel, schedule] : *channels) {
                const auto *windows = schedule.as_array();
                if (!windows)
                    throw std::invalid_argument("Expected an array of R33 energy windows");
                for (const auto &window : *windows) {
                    const auto *entry = window.as_table();
                    if (!entry)
                        throw std::invalid_argument("Expected an R33 window table");
                    const auto name = read(*entry, "file", std::string{});
                    // The GUI uses the engine's implicit Rutherford fallback for all uncovered elastic energies.
                    if (name=="default_rbs")
                        continue;
                    ibeamsim::R33Selection selection;
                    if (fs::u8path(name).filename()!=fs::u8path(name))
                        throw std::invalid_argument("Expected an R33 filename rather than a path");
                    {
                        const auto matches = files.equal_range(QString::fromStdString(name).toCaseFolded());
                        const auto collection = (*entry)["collection"].value<std::string>();
                        for (auto it = matches.first; it != matches.second; ++it) {
                            if (collection && *it->second.lexically_relative(folder).begin() != fs::u8path(*collection))
                                continue;
                            if (!selection.file.empty())
                                throw std::invalid_argument("Ambiguous R33 filename: " + name);
                            selection.file = it->second;
                        }
                        if (selection.file.empty())
                            throw std::invalid_argument("R33 file not found: " + name);
                        const auto metadata = ibeamsim::inspect_r33(selection.file);
                        if (!includeElastic && metadata.channel.elastic())
                            continue;
                    }
                    selection.projectile = projectile;
                    if (targetIon.massNumber!=0)
                        selection.target = targetIon;
                    selection.labAngleDegrees = measurement.detector.geometry.scatteringAngle;
                    selection.useDetectorAngle = true;
                    selection.assumeIsotropicCM = (*entry)["assume_isotropic_cm"].value_or(false);
                    selection.reaction = channel.str();
                    selection.minimumKeV = (*entry)["energy_min_kev"].value<double>();
                    selection.maximumKeV = (*entry)["energy_max_kev"].value<double>();
                    result.push_back(std::move(selection));
                }
            }
        }
    }
    return result;
}
}

fs::path localPath(const QString &value) {
    return fs::path(value.toStdU16String());
}
QString displayPath(const fs::path &path) {
    return QString::fromStdU16String(path.u16string());
}
bool angleMatches(double file, double setup) {
    constexpr double rad = std::numbers::pi / 180.;
    return std::abs(std::cos(file * rad) - std::cos(setup * rad)) <= 1e-10;
}

toml::table &Project::section(Key keys) {
    auto *table = &document;
    for (const auto key : keys) {
        if (!table->contains(key))
            table->insert(key, toml::table{});
        table = (*table)[key].as_table();
        if (!table)
            throw std::invalid_argument("Expected table: " + std::string(key));
    }
    return *table;
}

const toml::table &Project::section(Key keys) const {
    const auto *table = &document;
    static const toml::table empty;
    for (const auto key : keys) {
        if (!table->contains(key))
            return empty;
        table = (*table)[key].as_table();
        if (!table)
            throw std::invalid_argument("Expected table: " + std::string(key));
    }
    return *table;
}

Project Project::open(const fs::path &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("Unable to open project");
    Project project{toml::parse(input), fs::absolute(path)};
    if (project.document["format"].value_or("") != std::string_view("ibeamsim.project") ||
        project.document["format_version"].value_or(0) != 2)
        throw std::invalid_argument("Expected an iBeamSim version 2 project");
    if (project.document.contains("fitting") && !project.document["fitting"].is_table())
        throw std::invalid_argument("Expected a table for fitting settings");
    if (auto *response = project.document["calculation"]["detector_response"].as_table();
        response && (*response)["reconstruction"].value_or("") == std::string_view("automatic"))
        response->insert_or_assign("reconstruction", "gaussian");
    rebaseAssets(project, project.file.parent_path(), false);
    const auto experiment=project.experiment();
    experiment.validate();
    auto &acquisition=project.section({"setup","acquisition"});
    if (acquisition.erase("incident_particles"))
        acquisition.insert_or_assign("particles_sr",experiment.setup.measurements.front().acquisition.effective_particles_sr());
    return project;
}

void Project::save(const fs::path &path) {
    experiment().validate();
    auto copy = *this;
    if (auto *transport = copy.document["calculation"]["transport"].as_table();
        transport) {
        transport->erase("deviation_approximation_order");
        transport->erase("cumulant_max_order");
    }
    const auto destination = fs::absolute(path);
    rebaseAssets(copy, destination.parent_path(), true);
    std::ostringstream stream;
    stream << copy.document << '\n';
    const auto payload = QByteArray::fromStdString(stream.str());
    QSaveFile output(displayPath(destination));
    if (!output.open(QIODevice::WriteOnly) || output.write(payload) != payload.size() || !output.commit())
        throw std::runtime_error(output.errorString().toStdString());
    file = destination;
}

std::vector<ibeamcore::Layer> readLayers(const toml::table &table) {
    std::vector<ibeamcore::Layer> layers;
    const auto *rows = table["layers"].as_array();
    if (!rows)
        throw std::invalid_argument("Expected a layers array");
    for (const auto &row : *rows) {
        const auto *data = row.as_table();
        if (!data || !(*data)["composition"].is_table())
            throw std::invalid_argument("Expected a layer composition table");
        ibeamcore::Layer layer;
        layer.thickness = read(*data, "areal_thickness", -1.);
        layer.roughness = read(*data, "roughness", 0.);
        layer.porosityFraction = read(*data, "porosity_fraction", 0.);
        layer.poreDiameter = read(*data, "pore_diameter", 0.);
        for (const auto &[name, value] : *(*data)["composition"].as_table()) {
            const auto fraction = value.value<double>();
            if (!fraction)
                throw std::invalid_argument("Expected numeric atomic fractions");
            ibeamcore::Species species{std::string(name.str()), *fraction, {}};
            if (const auto *isotopes = (*data)["isotopes"][name.str()].as_table()) {
                for (const auto &[mass, abundance] : *isotopes) {
                    std::size_t used;
                    const auto number = std::stoi(std::string(mass.str()), &used);
                    const auto value = abundance.value<double>();
                    if (!value || used != mass.str().size())
                        throw std::invalid_argument("Invalid isotope composition");
                    species.isotopes.push_back({number, *value});
                }
            }
            layer.species.push_back(std::move(species));
        }
        layers.push_back(std::move(layer));
    }
    return layers;
}

toml::table encodeLayer(const ibeamcore::Layer &layer) {
    toml::table composition, isotopes;
    for (const auto &species : layer.species) {
        composition.insert(species.element, species.concentration);
        if (!species.isotopes.empty()) {
            toml::table entries;
            for (const auto &isotope : species.isotopes)
                entries.insert(std::to_string(isotope.massNumber), isotope.fraction);
            isotopes.insert(species.element, std::move(entries));
        }
    }
    toml::table result{{"areal_thickness", layer.thickness}, {"composition", std::move(composition)}};
    if (!isotopes.empty())
        result.insert("isotopes", std::move(isotopes));
    if (layer.roughness > 0)
        result.insert("roughness", layer.roughness);
    if (layer.porosityFraction > 0) {
        result.insert("porosity_fraction", layer.porosityFraction);
        result.insert("pore_diameter", layer.poreDiameter);
    }
    return result;
}

ibeamcore::Experiment Project::experiment() const {
    const auto &beam = section({"setup", "beam"});
    const auto &geometry = section({"setup", "geometry"});
    const auto &detector = section({"setup", "detector"});
    const auto &calibration = section({"setup", "detector", "calibration"});
    const auto &exposure = section({"setup", "acquisition"});
    ibeamcore::Measurement m;
    m.label = "Detector";
    m.beam = {read(beam, "particle", std::string{}), read(beam, "energy_kev", 0.),
              read(beam, "energy_spread_fwhm_kev", 0.)};
    m.detector.geometry = {read(geometry, "incidence_angle_deg", 0.), read(geometry, "exit_angle_deg", 0.),
                           read(geometry, "scattering_angle_deg", 180.)};
    m.detector.calibrationOffset = read(calibration, "offset_kev", 0.);
    m.detector.calibrationLinear = read(calibration, "linear_kev_per_channel", 1.);
    m.detector.calibrationQuadratic = read(calibration, "quadratic_kev_per_channel2", 0.);
    m.detector.resolution = read(detector, "resolution_fwhm_kev", 0.);
    m.acquisition.realTime = read(exposure, "real_time_s", 0.);
    m.acquisition.liveTime = read(exposure, "live_time_s", 0.);
    m.acquisition.particlesSr = read(exposure, "particles_sr", 0.);
    if (exposure.contains("incident_particles")) {
        m.acquisition.incidentParticles = read(exposure, "incident_particles", 0.);
        m.acquisition.solidAngle = read(detector, "solid_angle_sr", 0.);
    }
    ibeamcore::Experiment result;
    result.setup.measurements.push_back(std::move(m));
    result.sample.layers = readLayers(section({"sample"}));
    if (section({"sample"}).contains("foil")) {
        const auto &foil = section({"sample", "foil"});
        result.sample.foils.push_back({"Detector", readLayers(foil), read(foil, "incidence_angle_deg", 0.)});
    }
    return result;
}

ibeamsim::CalculationSettings Project::calculation(const ibeamcore::Experiment &experiment, double maximumBeamEnergyKeV) const {
    using namespace ibeamsim;
    const auto &m = experiment.setup.measurements.front();
    CalculationSettings settings;
    settings.requireCrossSectionCoverage=true;
    const auto &transport = section({"calculation", "transport"});
    settings.transport.cutoffKeV = read(transport, "cutoff_kev", 10.);
    if (transport.contains("cumulant_perturbation_order")) {
        const auto order = transport["cumulant_perturbation_order"].value<unsigned>();
        if (!order || *order > std::numeric_limits<unsigned>::max() - 3)
            throw std::invalid_argument("cumulant_perturbation_order must be a nonnegative integer");
        settings.transport.cumulantPerturbationOrder = *order;
    }
    if (transport.contains("retained_cumulants") &&
        transport["retained_cumulants"].value_or(std::string{}) != "auto") {
        settings.transport.retainedCumulants = read(transport, "retained_cumulants", 0u);
        if (settings.transport.retainedCumulants < 2 || settings.transport.retainedCumulants > 4)
            throw std::invalid_argument("retained_cumulants must be auto, 2, 3 or 4");
    }
    settings.transport.microscopicThirdRate = choice(transport, "microscopic_third_rate",
        MicroscopicThirdRate::free_electron, {{"free_electron", MicroscopicThirdRate::free_electron},
                                              {"zero", MicroscopicThirdRate::zero}});
    auto steps = [&](std::string_view direction, StepSettings &step) {
        const auto &data = section({"calculation", "transport", direction});
        step.mode = choice(data, "mode", step.mode, {{"adaptive", StepMode::adaptive}, {"fixed", StepMode::fixed}});
        step.adaptiveMaxEnergyLossKeV = read(data, "adaptive_max_energy_loss_kev", step.adaptiveMaxEnergyLossKeV);
        step.fixedEnergyLossKeV = read(data, "fixed_energy_loss_kev", step.fixedEnergyLossKeV);
    };
    steps("incident", settings.transport.incident);
    steps("outgoing", settings.transport.outgoing);
    const auto &stopping = section({"calculation", "stopping"});
    const auto electronic=read(stopping,"electronic_model",std::string("none"));
    if (electronic=="elemental_table")
        settings.stopping.electronic = stoppingTable(fs::u8path(read(stopping, "electronic_file", std::string{})), m.beam.particle);
    else if (electronic=="andersen_ziegler")
        settings.stopping.electronic = published_stopping_power(PublishedStoppingModel::andersen_ziegler);
    else if (electronic=="ziegler_biersack")
        settings.stopping.electronic = published_stopping_power(PublishedStoppingModel::ziegler_biersack);
    else if (electronic=="zb_kkk")
        settings.stopping.electronic = published_stopping_power(PublishedStoppingModel::zb_kkk);
    else if (electronic=="dpass")
        throw std::invalid_argument("DPASS stopping data are not installed");
    else if (electronic!="none" && electronic!="srim")
        throw std::invalid_argument("Unsupported electronic stopping model: "+electronic);
    settings.stopping.nuclear = choice(stopping, "nuclear_model", NuclearStoppingModel::none,
        {{"none", NuclearStoppingModel::none}, {"tabulated", NuclearStoppingModel::tabulated}});
    const auto &straggling = section({"calculation", "straggling"});
    settings.straggling.model = choice(straggling, "model", StragglingModel::none,
        {{"none", StragglingModel::none}, {"bohr", StragglingModel::bohr},
         {"chu", StragglingModel::chu}, {"chu_yang", StragglingModel::chu_yang}});
    settings.straggling.nuclearModel = choice(straggling, "nuclear_model", NuclearStragglingModel::none,
        {{"none", NuclearStragglingModel::none}, {"bohr", NuclearStragglingModel::bohr}});
    settings.straggling.geometrical = straggling["geometrical"].value<bool>();
    const auto &scattering = section({"calculation", "scattering"});
    settings.scattering.smallAngleModel = choice(scattering, "multiple_scattering_small_angle_model",
        SmallAngleScatteringModel::none, {{"None", SmallAngleScatteringModel::none},
        {"Amsel", SmallAngleScatteringModel::amsel}, {"Szilagyi", SmallAngleScatteringModel::szilagyi}});
    settings.scattering.dual = read(scattering, "dual", false);
    const auto &response = section({"calculation", "detector_response"});
    settings.detectorResponse.assembly = SpectrumAssembly::grouped;
    settings.detectorResponse.reconstruction = choice(response, "reconstruction", SpectrumReconstruction::gaussian,
        {{"gaussian", SpectrumReconstruction::gaussian},
         {"two_piece_normal", SpectrumReconstruction::two_piece_normal},
         {"gaussian_mixture", SpectrumReconstruction::gaussian_mixture}});
    settings.detectorResponse.groupWidthFwhmFraction = read(response, "group_width_fwhm_fraction", .4);
    const auto &pileup = section({"calculation", "pileup"});
    const int pileupModel = choice(pileup, "model", 1, {{"none", 0}, {"pair_sum", 1}, {"accurate", 2}});
    settings.pileup.resolvingTimeS.reset();
    if (pileupModel != 0)
        settings.pileup.resolvingTimeS = read(pileup, "resolving_time_s", defaultResolvingTimeS);
    if (pileupModel == 2) {
        settings.pileup.pulseRiseTimeS = read(pileup, "pulse_rise_time_s", 1e-6);
        settings.pileup.rejectOverlaps = read(pileup, "reject_overlaps", true);
        settings.pileup.applyLiveTimeCorrection = read(pileup, "live_time_correction", true);
    }
    const auto &cross = section({"calculation", "cross_section"});
    settings.crossSection.rutherfordScreening = choice(cross, "rutherford_screening", RutherfordScreening::none,
        {{"none", RutherfordScreening::none}, {"lecuyer", RutherfordScreening::lecuyer},
         {"andersen", RutherfordScreening::andersen}, {"universal", RutherfordScreening::universal}});
    settings.crossSection.includeElastic = read(cross, "include_elastic", true);
    settings.crossSection.weighting = choice(cross, "weighting", settings.crossSection.weighting,
        {{"fast", CrossSectionWeighting::fast}, {"gaussian_analytic", CrossSectionWeighting::gaussian_analytic},
         {"gaussian_lookup", CrossSectionWeighting::gaussian_lookup}});
    MeasurementCalculation detector;
    detector.measurement = m.label;
    detector.detected = choice(section({"calculation"}), "detected_product", DetectedProduct::first,
        {{"scattered_projectile", DetectedProduct::first}, {"target_recoil", DetectedProduct::second}});
    detector.calibration = choice(section({"setup", "detector", "calibration"}), "convention",
        CalibrationConvention::channel_centers, {{"channel_centers", CalibrationConvention::channel_centers},
        {"channel_lower_edges", CalibrationConvention::channel_lower_edges}});
    if (auto entries = selections(*this,m,settings.crossSection.includeElastic,detector.detected); !entries.empty())
        settings.crossSection.provider = std::make_shared<R33CrossSection>(entries);
    const auto &aperture = section({"setup", "geometry", "acceptance"});
    const auto shape = [&](const char *key) {
        return choice(aperture, key, ApertureShape::circular,
                      {{"circular", ApertureShape::circular}, {"rectangular", ApertureShape::rectangular}});
    };
    auto &acceptance = detector.acceptance;
    acceptance.beamShape = shape("beam_shape");
    acceptance.apertureShape = shape("aperture_shape");
    acceptance.position = choice(aperture, "position", DetectorPosition::ibm,
        {{"ibm", DetectorPosition::ibm}, {"cornell", DetectorPosition::cornell},
         {"general", DetectorPosition::general}});
    acceptance.beamWidthMm = read(aperture, "beam_width_mm", 0.);
    acceptance.beamHeightMm = read(aperture, "beam_height_mm", 0.);
    acceptance.apertureWidthMm = read(aperture, "aperture_width_mm", 0.);
    acceptance.apertureHeightMm = read(aperture, "aperture_height_mm", 0.);
    acceptance.distanceMm = read(aperture, "distance_mm", 30.);
    settings.measurements.push_back(std::move(detector));
    if (electronic=="srim")
        settings.stopping.electronic=srim_stopping_power(
            fs::u8path(read(stopping,"srim_folder",std::string{})),experiment,settings,maximumBeamEnergyKeV);
    return settings;
}

Curves Project::spectra() const {
    Curves result;
    for (const auto &[name, value] : section({"spectra"})) {
        const auto *counts = toml::node_view{value}["counts"].as_array();
        if (!counts || counts->empty())
            continue;
        auto &curve = result[std::string(name.str())];
        for (const auto &count : *counts) {
            const auto v = count.value<double>();
            if (!v || !std::isfinite(*v) || *v < 0.)
                throw std::invalid_argument("Invalid stored spectrum counts");
            curve.push_back(*v);
        }
    }
    return result;
}

void Project::putSpectrum(std::string name, const ibeamcore::Counts &counts) {
    toml::array values;
    values.reserve(counts.size());
    for (auto value : counts)
        values.push_back(value);
    section({"spectra"}).insert_or_assign(name, toml::table{{"counts", std::move(values)}});
}

std::map<std::string,std::pair<std::string,ibeamsim::Ion>> activeTargets(const Project &project) {
    std::map<std::string,std::pair<std::string,ibeamsim::Ion>> result;
    for (const auto &layer : readLayers(project.section({"sample"}))) {
        if (layer.thickness <= 0.)
            continue;
        for (const auto &species : layer.species)
            if (species.concentration > 0.) {
                if (!ibeamcore::natural_isotopes(species.element).empty())
                    result.emplace("nat"+species.element,
                        std::pair{species.element,ibeamsim::Ion{ibeamcore::atomic_number(species.element),0,0.}});
                for (const auto &isotope : ibeamcore::resolved_isotopes(species))
                    if (isotope.fraction > 0.)
                        result.emplace(std::to_string(isotope.massNumber)+species.element,
                                       std::pair{species.element,ibeamsim::ion(species.element,isotope.massNumber)});
            }
    }
    return result;
}
}


