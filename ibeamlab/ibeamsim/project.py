"""Load a single-setup iBeamSim project into the native engine."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

from .._engine import engine


def _read_project(path):
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    with Path(path).open("rb") as project:
        document = tomllib.load(project)
    if document.get("format") != "ibeamsim.project" or document.get("format_version") != 1:
        raise ValueError("expected an iBeamSim version 1 project")
    return document


def load_transport_settings(path, settings=None):
    """Apply the project's transport table to native calculation settings."""
    transport = _read_project(path)["calculation"]["transport"]
    return _apply_transport(transport, engine().CalculationSettings() if settings is None else settings)


def _apply_transport(transport, settings):
    method = transport["method"]
    if method not in ("direct", "range_integral"):
        raise ValueError("transport.method must be direct or range_integral")
    values = {}
    for key in ("incident_step_kev", "outgoing_step_kev", "cutoff_kev"):
        value = transport[key]
        if type(value) not in (int, float) or not math.isfinite(value) or (
            value < 0 if key == "cutoff_kev" else value <= 0
        ):
            raise ValueError(f"invalid transport.{key}")
        values[key] = value
    settings.incidentStepKeV = values["incident_step_kev"]
    settings.outgoingStepKeV = values["outgoing_step_kev"]
    settings.cutoffKeV = values["cutoff_kev"]
    settings.useRangeTransport = method == "range_integral"
    return settings


def _choice(value, choices, field):
    if value not in choices:
        raise ValueError(f"{field} must be one of {', '.join(choices)}")
    return value


def _layer(n, data):
    layer = n.Layer()
    layer.thickness = data["areal_thickness"]
    layer.roughness = data.get("roughness", 0.0)
    layer.porosityFraction = data.get("porosity_fraction", 0.0)
    layer.poreDiameter = data.get("pore_diameter", 0.0)
    overrides = data.get("isotopes", {})
    if overrides.keys() - data["composition"].keys():
        raise ValueError("isotope overrides require the element in the layer composition")
    species = []
    for symbol, fraction in data["composition"].items():
        item = n.Species()
        item.element, item.concentration = symbol, fraction
        isotopes = []
        for mass, abundance in overrides.get(symbol, {}).items():
            isotope = n.Isotope()
            isotope.massNumber, isotope.fraction = int(mass), abundance
            isotopes.append(isotope)
        item.isotopes = isotopes
        species.append(item)
    layer.species = species
    return layer


def _experiment(n, setup, sample_data):
    beam = n.Beam()
    beam_data = setup["beam"]
    beam.particle, beam.energy = beam_data["particle"], beam_data["energy_kev"]
    beam.spread = beam_data.get("energy_spread_fwhm_kev", 0.0)

    geometry = n.Geometry()
    angles = setup["geometry"]
    geometry.incidenceAngle = angles["incidence_angle_deg"]
    geometry.exitAngle = angles["exit_angle_deg"]
    geometry.scatteringAngle = angles["scattering_angle_deg"]
    detector = n.Detector()
    detector_data = setup["detector"]
    calibration = detector_data["calibration"]
    detector.geometry = geometry
    detector.resolution = detector_data["resolution_fwhm_kev"]
    detector.calibrationOffset = calibration.get("offset_kev", 0.0)
    detector.calibrationLinear = calibration["linear_kev_per_channel"]
    detector.calibrationQuadratic = calibration.get("quadratic_kev_per_channel2", 0.0)

    acquisition = n.Acquisition()
    exposure = setup["acquisition"]
    if ("particles_sr" in exposure) == ("incident_particles" in exposure):
        raise ValueError("supply exactly one of particles_sr and incident_particles")
    if "particles_sr" in exposure:
        acquisition.particlesSr = exposure["particles_sr"]
    else:
        acquisition.incidentParticles = exposure["incident_particles"]
        acquisition.solidAngle = detector_data["solid_angle_sr"]
    acquisition.realTime = exposure.get("real_time_s", 0.0)
    acquisition.liveTime = exposure.get("live_time_s", 0.0)

    measurement = n.Measurement()
    measurement.label = "Simulated"
    measurement.beam, measurement.detector, measurement.acquisition = beam, detector, acquisition
    experimental_setup = n.ExperimentalSetup()
    experimental_setup.measurements = [measurement]
    sample = n.Sample()
    sample.layers = [_layer(n, layer) for layer in sample_data["layers"]]
    if "foil" in sample_data:
        foil = n.DetectorFoil()
        foil.measurement = measurement.label
        foil.incidenceAngle = sample_data["foil"].get("incidence_angle_deg", 0.0)
        foil.layers = [_layer(n, layer) for layer in sample_data["foil"]["layers"]]
        sample.foils = [foil]
    experiment = n.Experiment()
    experiment.setup, experiment.sample = experimental_setup, sample
    experiment.validate()
    return experiment, measurement


def _load_stopping(n, path, projectile):
    """Read elemental tables in keV per 10^15 atoms/cm²."""
    tables = {}
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            try:
                ion = fields.pop(0) if len(fields) == 5 else projectile
                element, energy, electronic, *nuclear = fields
                if len(nuclear) > 1:
                    raise ValueError("too many columns")
                power = n.StoppingPower(float(electronic), float(nuclear[0]) if nuclear else 0.0)
                point = n.StoppingPoint(float(energy), power)
            except ValueError as error:
                raise ValueError(f"invalid stopping row in {path} at line {number}") from error
            tables.setdefault((ion, element), []).append(point)
    return n.ElementalStoppingPower(
        [n.ElementStoppingTable(n.Ion(ion), element, points)
         for (ion, element), points in tables.items()], str(path),
    )


def _channel_entries(source):
    for target, channels in source.get("isotopes", {}).items():
        for channel, entries in channels.items():
            yield target, channel, entries, False
    for element, definition in source.get("elements", {}).items():
        for target, isotope in definition["isotopes"].items():
            if target.lstrip("0123456789") != element or not target[0].isdigit():
                raise ValueError(f"isotope {target} does not belong to element {element}")
            for channel, entries in isotope["channels"].items():
                yield target, channel, entries, True


def _elastic_channel(channel, projectile, target):
    notation = re.fullmatch(r"([^()]+)\(([^,()]+),([^()]+)\)([^()]+)", "".join(channel.split()))
    if not notation or notation[1] != target:
        raise ValueError(f"invalid reaction name for {target}: {channel}")
    aliases = {"p": "1H", "d": "2H", "t": "3H", "a": "4He", "H": "1H", "D": "2H", "T": "3H"}
    projectile = aliases.get(projectile, projectile)
    if aliases.get(notation[2], notation[2]) != projectile:
        raise ValueError(f"incident projectile does not match the setup for {channel}")
    ejectile = notation[3].removesuffix("0")
    return aliases.get(ejectile, ejectile) == projectile and notation[4] == target


def _cross_sections(n, directory, data, measurement, sample):
    _choice(data.get("default_elastic", "rutherford"), ("rutherford",), "cross_section.default_elastic")
    projectile = measurement.beam.particle
    angle = measurement.detector.geometry.scatteringAngle
    elements = set()
    isotopes = set()
    for layer in sample.layers:
        for species in layer.species:
            if species.concentration > 0:
                elements.add(species.element)
                isotopes.update(f"{isotope.massNumber}{species.element}"
                                for isotope in (species.isotopes or n.natural_isotopes(species.element))
                                if isotope.fraction > 0)
    sources = [(data, False)]
    if "preset" in data:
        preset = data.get("presets", {}).get(data["preset"])
        if preset is None:
            raise ValueError(f"unknown cross-section preset {data['preset']}")
        if (preset["projectile"] != projectile or
                not math.isclose(preset["scattering_angle_deg"], angle, rel_tol=0, abs_tol=1e-8)):
            raise ValueError("cross-section preset projectile or angle does not match the setup")
        sources.insert(0, (preset, True))
    folder = directory / data.get("folder", ".")
    selections = []
    available = None
    for source, is_preset in sources:
        for natural in source.get("natural_targets", {}):
            if not is_preset or natural.removesuffix("nat") in elements:
                raise ValueError(f"natural-target R33 data are unsupported for {natural}")
        for target, channel, entries, named in _channel_entries(source):
            if is_preset and target not in isotopes:
                continue
            elastic = _elastic_channel(channel, projectile, target) if named else channel == "elastic"
            for entry in entries if isinstance(entries, list) else [entries]:
                _choice(entry.get("model", "r33"), ("r33",), "cross_section.model")
                filename = entry["file"]
                selection = n.R33Selection()
                if filename == "default_rbs":
                    if not elastic:
                        raise ValueError("default_rbs can only be used for elastic scattering")
                    selection.file = filename
                else:
                    if Path(filename).name != filename or filename in (".", ".."):
                        raise ValueError(f"expected a cross-section filename, got {filename}")
                    if available is None:
                        available = {}
                        if not folder.is_dir():
                            raise FileNotFoundError(f"cross-section folder does not exist: {folder}")
                        for file in folder.rglob("*"):
                            if file.is_file():
                                available.setdefault(file.name.casefold(), []).append(file)
                    matches = available.get(filename.casefold(), [])
                    if "collection" in entry:
                        matches = [file for file in matches
                                   if file.relative_to(folder).parts[0] == entry["collection"]]
                    if len(matches) != 1:
                        raise ValueError(f"expected one match for {filename}, found {len(matches)}")
                    selection.file = matches[0]
                selection.minimumKeV = entry.get("energy_min_kev")
                selection.maximumKeV = entry.get("energy_max_kev")
                selection.projectile, selection.target = n.Ion(projectile), n.Ion(target)
                selection.labAngleDegrees, selection.elastic = angle, elastic
                selection.reaction = channel if named else ""
                selections.append(selection)
    return n.R33CrossSection(selections) if selections else None


@dataclass
class ISimProject:
    """A loaded experiment, native engine and saved curves."""

    experiment: object
    settings: object
    simulator: object
    spectra: dict[str, tuple[float, ...]]

    def simulate(self):
        """Calculate the current experiment and return its native simulation result."""
        return self.simulator.simulate(self.experiment)


def load_project(path, *, batch_workers=1):
    """Read a version 1 .isim project and construct its native simulator."""
    path = Path(path).resolve()
    document = _read_project(path)
    n = engine()
    experiment, measurement = _experiment(n, document["setup"], document["sample"])
    calculation = document["calculation"]
    settings = _apply_transport(calculation["transport"], n.CalculationSettings())
    settings.includeElastic = calculation.get("include_elastic", True)

    stopping = calculation.get("stopping", {})
    stopping_model = _choice(stopping.get("model", "none"), ("none", "elemental_table"), "stopping.model")
    settings.nuclearStopping = stopping.get("include_nuclear", False)
    if stopping_model == "elemental_table":
        settings.stopping = _load_stopping(n, path.parent / stopping["file"], measurement.beam.particle)

    straggling = calculation.get("straggling", {})
    model = _choice(straggling.get("model", "none"), ("none", "bohr", "chu", "chu_yang"), "straggling.model")
    settings.straggling = getattr(n.StragglingModel, model)
    if model == "chu":
        settings.stragglingCorrections = n.StragglingCorrections.load_chu(path.parent / straggling["chu_table"])
    if model == "chu_yang":
        settings.stragglingCorrections = n.StragglingCorrections.load_chu_yang(
            path.parent / straggling["yang_coefficients"], path.parent / straggling["fermi_coefficients"],
        )

    response = calculation.get("detector_response", {})
    settings.useGaussianLookup = _choice(response.get("gaussian_evaluation", "lookup"),
                                          ("lookup", "analytic"), "gaussian_evaluation") == "lookup"
    options = n.MeasurementCalculation()
    options.measurement = measurement.label
    product = _choice(calculation.get("detected_product", "scattered_projectile"),
                      ("scattered_projectile", "target_recoil"), "detected_product")
    options.detected = n.DetectedProduct.first if product == "scattered_projectile" else n.DetectedProduct.second
    convention = document["setup"]["detector"]["calibration"].get("convention", "channel_centers")
    options.calibration = getattr(n.CalibrationConvention, _choice(
        convention, ("channel_centers", "channel_lower_edges"), "calibration.convention",
    ))
    pileup = calculation.get("pileup", {})
    if _choice(pileup.get("model", "none"), ("none", "pair_sum"), "pileup.model") == "pair_sum":
        options.pileupResolvingTime = pileup["resolving_time_s"]
    settings.measurements = [options]
    settings.crossSection = _cross_sections(n, path.parent, calculation.get("cross_section", {}),
                                            measurement, experiment.sample)
    if settings.crossSection is not None and product == "target_recoil":
        raise ValueError("R33 tables in .isim projects describe detected ejectiles")
    if document["sample"].get("foil") and settings.stopping is None:
        raise ValueError("a detector foil requires a stopping-power table")

    spectra = {}
    for name, curve in document.get("spectra", {}).items():
        counts = tuple(curve["counts"])
        if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in counts):
            raise ValueError(f"invalid saved counts in {name}")
        spectra[name] = counts
    return ISimProject(experiment, settings, n.IBeamSimulator(settings, batch_workers), spectra)
