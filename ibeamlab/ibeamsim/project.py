"""Validate, load and save single-setup iBeamSim projects."""

from copy import deepcopy
import math
import os
import re
from tempfile import NamedTemporaryFile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from .._engine import engine


def _read_project(path):
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    with Path(path).open("rb") as project:
        document = tomllib.load(project)
    if document.get("format") != "ibeamsim.project" or type(document.get("format_version")) is not int or document["format_version"] != 2:
        raise ValueError("expected an iBeamSim version 2 project")
    return document


class ISimWarning(UserWarning):
    """An invalid project entry was discarded."""


def _discard(path, reason):
    warnings.warn(f"{path}: {reason}; entry discarded", ISimWarning, stacklevel=3)


def _number(value, path, *, minimum=0, maximum=math.inf, positive=False):
    if type(value) not in (int, float):
        raise ValueError(f"{path} must be a number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or not minimum <= value <= maximum or (positive and value == 0):
        lower = "(" if positive or minimum == -math.inf else "["
        upper = ")" if maximum == math.inf else "]"
        raise ValueError(f"{path} must be finite and in {lower}{minimum:g}, {maximum:g}{upper}")
    return value


def _positive(value, path):
    return _number(value, path, positive=True)


def _text(value, path):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{path} must be a nonempty string without NUL characters")
    return value


def _boolean(value, path):
    if type(value) is not bool:
        raise ValueError(f"{path} must be a boolean")
    return value


def _cumulant_order(value, path):
    if value == "auto":
        return value
    if type(value) is not int or value not in (2, 3, 4):
        raise ValueError(f"{path} must be auto, 2, 3, or 4")
    return value


def _perturbation_order(value, path):
    if type(value) is not int or not 0 <= value <= 0xFFFFFFFF - 3:
        raise ValueError(f"{path} must be a nonnegative perturbation order")
    return value


def _width_classes(value, path):
    if type(value) is not int or value not in (1, 2, 3):
        raise ValueError(f"{path} must be 1, 2, or 3")
    return value


def _choices(*values):
    return lambda value, path: _choice(value, values, path)


def _table(value, path):
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a table")
    return value


def _section(rules, *, required=()):
    def validate(value, path):
        result = {}
        for key, entry in _table(value, path).items():
            entry_path = f"{path}.{key}"
            if key not in rules:
                _discard(entry_path, "unknown field")
                continue
            try:
                result[key] = rules[key](entry, entry_path)
            except ValueError as error:
                _discard(entry_path, error)
        missing = [key for key in required if key not in result]
        if missing:
            raise ValueError(f"{path} requires valid fields {', '.join(missing)}")
        return result
    return validate


def _array(validate, *, nonempty=False, discard_items=False):
    def checked(value, path):
        if not isinstance(value, list):
            raise ValueError(f"{path} must be an array")
        result = []
        for index, item in enumerate(value):
            item_path = f"{path}[{index}]"
            try:
                result.append(validate(item, item_path))
            except ValueError as error:
                if not discard_items:
                    raise
                _discard(item_path, error)
        if nonempty and not result:
            raise ValueError(f"{path} requires at least one valid entry")
        return result
    return checked


_STEP = _section({
    "mode": _choices("adaptive", "fixed"),
    "adaptive_max_energy_loss_kev": _positive, "fixed_energy_loss_kev": _positive,
})
_TRANSPORT = _section({"cutoff_kev": _number, "incident": _STEP, "outgoing": _STEP,
                       "cumulant_perturbation_order": _perturbation_order,
                       "retained_cumulants": _cumulant_order,
                       "microscopic_third_rate": _choices("free_electron", "zero")})


def load_transport_settings(path, settings=None):
    """Apply validated transport options to native calculation settings."""
    calculation = _section({"transport": _TRANSPORT,
                            **{key: _table for key in _OTHER_CALCULATION_TABLES},
                            "detected_product": _text})(
        _read_project(path).get("calculation", {}), "calculation")
    n = engine()
    return _apply_transport(n, calculation.get("transport", {}), n.CalculationSettings() if settings is None else settings)


def _unsupported(_value, path):
    raise ValueError(f"{path} is unsupported")


def _disabled(value, path):
    if _boolean(value, path):
        return _unsupported(value, path)
    return value


def _angle(maximum, *, exclusive=False):
    def validate(value, path):
        value = _number(value, path, maximum=maximum)
        if exclusive and value == maximum:
            raise ValueError(f"{path} must be below {maximum} degrees")
        return value
    return validate


def _fraction(value, path):
    return _number(value, path, maximum=1)


def _finite(value, path):
    return _number(value, path, minimum=-math.inf)


def _mapping(validate):
    def checked(value, path):
        result = {}
        for key, entry in _table(value, path).items():
            entry_path = f"{path}.{key}"
            try:
                result[key] = validate(key, entry, entry_path)
            except (ValueError, RuntimeError) as error:
                _discard(entry_path, error)
        return result
    return checked


def _element(symbol):
    engine().isotope_data(symbol)


def _composition(value, path):
    def fraction(symbol, entry, entry_path):
        _element(symbol)
        return _fraction(entry, entry_path)

    result = _mapping(fraction)(value, path)
    if not math.isclose(sum(result.values()), 1, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"{path} fractions must sum to one")
    return result


def _isotopes(value, path):
    def abundances(symbol, entry, entry_path):
        supported = {item.massNumber for item in engine().isotope_data(symbol)}

        def abundance(mass, amount, mass_path):
            if not re.fullmatch(r"[1-9][0-9]*", mass) or int(mass) not in supported:
                raise ValueError("unknown isotope")
            return _fraction(amount, mass_path)

        values = _mapping(abundance)(entry, entry_path)
        if not math.isclose(sum(values.values()), 1, rel_tol=0, abs_tol=1e-6):
            raise ValueError("isotope fractions must sum to one")
        return values
    return _mapping(abundances)(value, path)


def _curve(name, value, path):
    _text(name, path)
    return _CURVE(value, path)


def _layer_data(value, path):
    result = _section({
        "areal_thickness": _number, "composition": _composition, "isotopes": _isotopes,
        "roughness": _number, "porosity_fraction": _fraction, "pore_diameter": _number,
    }, required=("areal_thickness", "composition"))(value, path)
    for symbol in result.get("isotopes", {}).keys() - result["composition"].keys():
        _discard(f"{path}.isotopes.{symbol}", "element is absent from the composition")
        del result["isotopes"][symbol]
    fraction = result.get("porosity_fraction", 0)
    if fraction == 1 or (fraction > 0 and result.get("pore_diameter", 0) <= 0):
        _discard(f"{path}.porosity_fraction", "porosity requires a fraction below one and a positive pore diameter")
        result.pop("porosity_fraction")
    return result


def _particle(value, path):
    value = _text(value, path)
    try:
        engine().Ion(value)
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"{path}: {error}") from error
    return value


def _window(value, path):
    result = _section({
        "file": _text, "collection": _text, "model": _choices("r33"),
        "energy_min_kev": _number, "energy_max_kev": _number, "use_detector_angle": _boolean,
        "assume_isotropic_cm": _boolean,
    }, required=("file",))(value, path)
    # A bad explicit bound must never silently widen a selection.
    if any(key in value and key not in result for key in ("energy_min_kev", "energy_max_kev", "collection", "model",
                                                          "use_detector_angle", "assume_isotropic_cm")):
        raise ValueError("invalid selection constraints")
    if result.get("energy_min_kev", 0) >= result.get("energy_max_kev", math.inf):
        raise ValueError("energy bounds must be increasing")
    return result


def _channels(value, path):
    def schedule(channel, entries, entry_path):
        return _array(_window, nonempty=True, discard_items=True)(
            entries if isinstance(entries, list) else [entries], entry_path)
    return _mapping(schedule)(value, path)


def _cross_elements(value, path):
    def element(symbol, definition, element_path):
        _element(symbol)

        def isotope(target, data, isotope_path):
            if target != f"nat{symbol}":
                if not re.fullmatch(r"[1-9][0-9]*" + re.escape(symbol), target):
                    raise ValueError("isotope does not belong to this element")
                _particle(target, isotope_path)
            return _section({"channels": _channels}, required=("channels",))(data, isotope_path)

        return _section({"isotopes": _mapping(isotope)}, required=("isotopes",))(definition, element_path)
    return _mapping(element)(value, path)


_SMALL_ANGLE_MODEL_KEY = "multiple_scattering_small_angle_model"
_SMALL_ANGLE_MODELS = {"none": "None", "amsel": "Amsel", "szilagyi": "Szilagyi"}


def _small_angle_model(value, path):
    key = _text(value, path).casefold().replace("?", "a")
    if key not in _SMALL_ANGLE_MODELS:
        raise ValueError(f"{path} must be None, Amsel, or Szilagyi")
    return _SMALL_ANGLE_MODELS[key]


_OTHER_CALCULATION_TABLES = {
    "stopping": _section({"electronic_model": _choices("none", "elemental_table", "andersen_ziegler",
                                                        "ziegler_biersack", "zb_kkk", "srim"),
                          "electronic_file": _text, "srim_folder": _text, "nuclear_model": _choices("none", "tabulated")}),
    "straggling": _section({"model": _choices("none", "bohr", "chu", "chu_yang"),
                            "nuclear_model": _choices("none", "bohr"),
                            "geometrical": _boolean}),
    "scattering": _section({_SMALL_ANGLE_MODEL_KEY: _small_angle_model, "dual": _disabled}),
    "detector_response": _section({
        "evaluation": _choices("lookup", "analytic"),
        "assembly": _choices("batched", "grouped"),
        "reconstruction": _choices("automatic", "gaussian", "two_piece_normal", "gaussian_mixture"),
        "group_width_kev": _number,
        "group_width_classes_per_octave": _width_classes,
        "group_width_fwhm_fraction": lambda value, path: _number(value, path, maximum=1, positive=True),
    }),
    "pileup": _section({
        "model": _choices("none", "pair_sum", "accurate"), "resolving_time_s": _number,
        "pulse_rise_time_s": _positive, "reject_overlaps": _boolean, "live_time_correction": _boolean,
    }),
    "cross_section": _section({
        "default_elastic": _choices("rutherford"), "include_elastic": _boolean, "r33_folder": _text,
        "weighting": _choices("fast", "gaussian_analytic", "gaussian_lookup"),
        "weighting_tolerance": lambda value, path: _number(value, path, maximum=1),
        "reaction_sampling_tolerance": lambda value, path: _number(value, path, maximum=1),
        "rutherford_screening": _choices("none", "lecuyer", "andersen", "universal"),
        "elements": _cross_elements, "natural_targets": _unsupported,
    }),
}
_LAYERS = _array(_layer_data, nonempty=True, discard_items=True)
_CALIBRATION = _section({
    "offset_kev": _finite, "linear_kev_per_channel": _positive, "quadratic_kev_per_channel2": _finite,
    "convention": _choices("channel_centers", "channel_lower_edges"),
}, required=("linear_kev_per_channel",))
_SETUP = _section({
    "beam": _section({"particle": _particle, "energy_kev": _positive, "energy_spread_fwhm_kev": _number},
                     required=("particle", "energy_kev")),
    "geometry": _section({"incidence_angle_deg": _angle(90, exclusive=True),
                          "exit_angle_deg": _angle(180), "scattering_angle_deg": _angle(180)},
                         required=("incidence_angle_deg", "exit_angle_deg", "scattering_angle_deg")),
    "detector": _section({"solid_angle_sr": _angle(4 * math.pi), "resolution_fwhm_kev": _number,
                          "calibration": _CALIBRATION}, required=("resolution_fwhm_kev", "calibration")),
    "acquisition": _section({key: _number for key in
                            ("incident_particles", "particles_sr", "real_time_s", "live_time_s")}),
}, required=("beam", "geometry", "detector", "acquisition"))
_CURVE = _section({"counts": _array(_number)}, required=("counts",))


def _fit_integer(value, path, *, minimum=0):
    if type(value) is not int or not minimum <= value <= 2**31 - 1:
        raise ValueError(f"{path} must be an integer between {minimum} and {2**31 - 1}")
    return value


def _fit_signed(value, path):
    return _number(value, path, minimum=-math.inf)


_FIT_BOUNDS = _section({
    "fit": _boolean, "value": _fit_signed, "low": _fit_signed, "high": _fit_signed,
}, required=("fit",))
_OPTIMIZERS = ("ARRDE", "aCMAES", "BipopACMAES", "JADE", "LSHADE", "LBFGSB",
               "NelderMead", "DualAnnealing", "RDEX", "DE")


def _optimizer_option(key, value, path):
    if type(value) is bool:
        return value
    if type(value) is int:
        return _fit_integer(value, path, minimum=-(2**31))
    if type(value) is float:
        return _fit_signed(value, path)
    if isinstance(value, str):
        return _text(value, path)
    raise ValueError(f"{path} must be a scalar Minion option")


def _confidence_level(value, path):
    value = _finite(value, path)
    if not 0 < value < 1:
        raise ValueError(f"{path} must be strictly between zero and one")
    return value


def _covariance_entry(value, path):
    if type(value) is float and math.isnan(value):
        return value
    return _fit_signed(value, path)


_UNCERTAINTY_RESULT = _section({
    "summary": _text,
    "confidence_level": _confidence_level,
    "layers": _LAYERS,
    "warnings": _array(_text),
    "parameters": _array(_section({
        "name": _text, "estimate": _fit_signed, "standard_deviation": _number,
        "lower": _fit_signed, "upper": _fit_signed,
    }, required=("name", "estimate"))),
    "covariance": _array(_array(_covariance_entry)),
}, required=("parameters",))


_FITTING = _section({
    "optimizer": _choices(*_OPTIMIZERS),
    "optimizer_settings": _section({name: _mapping(_optimizer_option) for name in _OPTIMIZERS}),
    "uncertainty": _section({
        "method": _choices("Hessian", "Bootstrap"),
        "confidence_level": _confidence_level,
        "n_replicas": lambda value, path: _fit_integer(value, path, minimum=2),
        "threads_per_replica": lambda value, path: _fit_integer(value, path, minimum=1),
        "parallel_replica_fits": lambda value, path: _fit_integer(value, path, minimum=1),
        "optimizer": _choices(*_OPTIMIZERS),
        "max_evals_per_replica": lambda value, path: _fit_integer(value, path, minimum=2),
        "result": _UNCERTAINTY_RESULT,
    }),
    "max_evals": lambda value, path: _fit_integer(value, path, minimum=1),
    "n_threads": lambda value, path: _fit_integer(value, path, minimum=1),
    "regions": _array(_section({
        "low": _fit_integer, "high": _fit_integer, "weight": _number,
        "loss": _choices("Neyman", "Poisson", "NLL", "MSE"),
    }, required=("low", "weight", "loss")), discard_items=True),
    "parameters": _mapping(lambda key, value, path: _FIT_BOUNDS(value, path)),
    "result": _section({"cost": _fit_signed, "evaluations": _fit_integer, "status": _text}),
})
_DOCUMENT = _section({
    "format": _choices("ibeamsim.project"), "format_version": lambda value, path: value,
    "setup": _SETUP,
    "sample": _section({"layers": _LAYERS, "foil": _section({
        "layers": _LAYERS, "incidence_angle_deg": _angle(90, exclusive=True),
    }, required=("layers",))}, required=("layers",)),
    "calculation": _section({"transport": _TRANSPORT, **_OTHER_CALCULATION_TABLES,
                             "detected_product": _choices("scattered_projectile", "target_recoil")}),
    "fitting": _FITTING,
    "spectra": _mapping(_curve),
}, required=("setup", "sample"))


def _apply_transport(n, transport, settings):
    if "cutoff_kev" in transport:
        settings.transport.cutoffKeV = _number(transport["cutoff_kev"], "transport.cutoff_kev")
    if "cumulant_perturbation_order" in transport:
        settings.transport.cumulantPerturbationOrder = _perturbation_order(
            transport["cumulant_perturbation_order"], "transport.cumulant_perturbation_order")
    if "retained_cumulants" in transport:
        retained = _cumulant_order(transport["retained_cumulants"], "transport.retained_cumulants")
        settings.transport.retainedCumulants = 0 if retained == "auto" else retained
    if "microscopic_third_rate" in transport:
        settings.transport.microscopicThirdRate = getattr(n.MicroscopicThirdRate, transport["microscopic_third_rate"])
    for direction in ("incident", "outgoing"):
        data = transport.get(direction, {})
        field = f"transport.{direction}"
        steps = getattr(settings.transport, direction)
        if "mode" in data:
            steps.mode = getattr(n.StepMode, _choice(data["mode"], ("adaptive", "fixed"), f"{field}.mode"))
        for key, attribute in (("adaptive_max_energy_loss_kev", "adaptiveMaxEnergyLossKeV"),
                               ("fixed_energy_loss_kev", "fixedEnergyLossKeV")):
            if key in data:
                setattr(steps, attribute, _number(data[key], f"{field}.{key}", positive=True))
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
    if abs(math.cos(math.radians(geometry.exitAngle))) < 1e-12:
        raise ValueError("setup.geometry.exit_angle_deg cannot be grazing through planar layers")
    geometry.scatteringAngle = angles["scattering_angle_deg"]
    detector = n.Detector()
    detector_data = setup["detector"]
    calibration = detector_data["calibration"]
    detector.geometry = geometry
    detector.resolution = detector_data["resolution_fwhm_kev"]
    detector.calibrationOffset = calibration.get("offset_kev", 0.0)
    detector.calibrationLinear = calibration["linear_kev_per_channel"]
    detector.calibrationQuadratic = calibration.get("quadratic_kev_per_channel2", 0.0)
    lower_edge_convention = calibration.get("convention") == "channel_lower_edges"
    x = 0.0 if lower_edge_convention else -0.5

    def edge(index):
        return detector.calibrationOffset + index * (
            detector.calibrationLinear + index * detector.calibrationQuadratic)

    first, second = edge(x), edge(x + 1)
    if not (math.isfinite(first) and math.isfinite(second) and second > first):
        raise ValueError("setup.detector.calibration must give finite, increasing channel edges")

    acquisition = n.Acquisition()
    exposure = setup["acquisition"]
    if ("particles_sr" in exposure) == ("incident_particles" in exposure):
        raise ValueError("supply exactly one of particles_sr and incident_particles")
    if "particles_sr" in exposure:
        acquisition.particlesSr = exposure["particles_sr"]
    else:
        acquisition.incidentParticles = exposure["incident_particles"]
        if "solid_angle_sr" not in detector_data:
            raise ValueError("setup.detector.solid_angle_sr is required with incident_particles")
        acquisition.solidAngle = detector_data["solid_angle_sr"]
    if exposure.get("live_time_s", 0) > exposure.get("real_time_s", 0):
        _discard("setup.acquisition.live_time_s", "live time exceeds real time")
        del exposure["live_time_s"]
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


def _cross_sections(n, directory, data, measurement):
    projectile = measurement.beam.particle
    angle = measurement.detector.geometry.scatteringAngle
    folder = directory / data.get("r33_folder", ".")
    available = None

    def selection_for(target, channel, entry):
        nonlocal available
        elastic = _elastic_channel(channel, projectile, target)
        filename = entry["file"]
        selection = n.R33Selection()
        if filename == "default_rbs":
            if not elastic:
                raise ValueError("default_rbs can only be used for elastic scattering")
            selection.file = filename
        else:
            if Path(filename).name != filename or filename in (".", "..") or Path(filename).suffix.lower() != ".r33":
                raise ValueError(f"expected an R33 filename, got {filename}")
            if available is None:
                if not folder.is_dir():
                    raise ValueError(f"cross-section folder does not exist: {folder}")
                available = {}
                for file in folder.rglob("*"):
                    if file.is_file() and file.suffix.lower() == ".r33":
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
        selection.projectile = n.Ion(projectile)
        if not target.startswith("nat"):
            selection.target = n.Ion(target)
        selection.labAngleDegrees, selection.elastic = angle, elastic
        if entry.get("use_detector_angle", False):
            selection.useDetectorAngle = True
        if entry.get("assume_isotropic_cm", False):
            selection.assumeIsotropicCM = True
        selection.reaction = channel
        return selection

    entries = []
    for element, definition in data.get("elements", {}).items():
        for target, isotope in definition["isotopes"].items():
            for channel, schedule in isotope["channels"].items():
                key = f"calculation.cross_section.elements.{element}.isotopes.{target}.channels.{channel}"
                accepted = []
                isotope["channels"][channel] = accepted
                for index, entry in enumerate(schedule):
                    path = f"{key}[{index}]"
                    try:
                        selection = selection_for(target, channel, entry)
                    except (ValueError, RuntimeError, OSError) as error:
                        _discard(path, error)
                        continue
                    entries.append((selection, entry, accepted, path))

    def build(selections):
        return n.R33CrossSection(selections) if selections else None

    try:
        provider = build([selection for selection, *_ in entries])
    except (ValueError, RuntimeError, OSError):
        # Keep valid selections in file order. Earlier selections win conflicts.
        selections = []
        provider = None
        for selection, entry, accepted, path in entries:
            try:
                candidate = build([*selections, selection])
            except (ValueError, RuntimeError, OSError) as error:
                _discard(path, error)
                continue
            provider = candidate
            selections.append(selection)
            accepted.append(entry)
    else:
        for _, entry, accepted, _ in entries:
            accepted.append(entry)

    for element in data.get("elements", {}).values():
        for isotope in element["isotopes"].values():
            channels = isotope["channels"]
            for channel in [name for name, entries in channels.items() if not entries]:
                del channels[channel]
    return provider


@dataclass
class ISimProject:
    """A loaded experiment, calculation settings and saved channel spectra."""

    experiment: object
    settings: object
    simulator: object
    spectra: dict[str, tuple[float, ...]]
    _source: Path = field(repr=False)
    _document: dict = field(repr=False)
    _providers: tuple = field(repr=False)

    def simulate(self):
        """Calculate the experiment with the simulator constructed at load time."""
        return self.simulator.simulate(self.experiment)

    def dump(self, path):
        """Save the current experiment, calculation settings and saved spectra."""
        dump_project(self, path)


def load_project(path, *, batch_workers=1):
    """Load a version 2 project, warning when invalid optional entries are discarded.

    Missing or unusable required inputs raise ValueError. Invalid optional
    settings are omitted so the engine uses its defaults.
    """
    if type(batch_workers) is not int or batch_workers < 1:
        raise ValueError("batch_workers must be a positive integer")
    path = Path(path).resolve()
    return _build_project(path, _DOCUMENT(_read_project(path), "project"), batch_workers)


def _build_project(path, document, batch_workers):
    n = engine()
    experiment, measurement = _experiment(n, document["setup"], document["sample"])
    calculation = document.setdefault("calculation", {})
    settings = _apply_transport(n, calculation.get("transport", {}), n.CalculationSettings())

    stopping = calculation.get("stopping", {})
    if stopping.get("electronic_model") == "elemental_table":
        try:
            if "electronic_file" not in stopping:
                raise ValueError("elemental_table requires electronic_file")
            settings.stopping.electronic = _load_stopping(
                n, path.parent / stopping["electronic_file"], measurement.beam.particle)
        except (ValueError, RuntimeError, OSError) as error:
            _discard("calculation.stopping.electronic_model", error)
            stopping.pop("electronic_model", None)
            stopping.pop("electronic_file", None)
    elif stopping.get("electronic_model") in ("andersen_ziegler", "ziegler_biersack", "zb_kkk"):
        settings.stopping.electronic = n.published_stopping_power(
            getattr(n.PublishedStoppingModel, stopping["electronic_model"]))
    elif "electronic_file" in stopping:
        _discard("calculation.stopping.electronic_file", "requires the elemental_table model")
        del stopping["electronic_file"]

    use_srim = stopping.get("electronic_model") == "srim"
    straggling = calculation.get("straggling", {})
    if not use_srim and settings.stopping.electronic is None:
        for name, section, key in (
            ("stopping", stopping, "nuclear_model"),
            ("straggling", straggling, "model"),
            ("straggling", straggling, "nuclear_model"),
        ):
            if section.get(key, "none") != "none":
                _discard(f"calculation.{name}.{key}", "requires a stopping-power table")
                del section[key]
        if "foil" in document["sample"]:
            raise ValueError("sample.foil requires a stopping-power table")
        if any(layer.get("porosity_fraction", 0) > 0 and layer["areal_thickness"] > 0
               for layer in document["sample"]["layers"]):
            raise ValueError("porous layers require a stopping-power table")

    settings.stopping.nuclear = getattr(n.NuclearStoppingModel, stopping.get("nuclear_model", "none"))
    settings.straggling.model = getattr(n.StragglingModel, straggling.get("model", "none"))
    settings.straggling.nuclearModel = getattr(n.NuclearStragglingModel, straggling.get("nuclear_model", "none"))
    settings.straggling.geometrical = straggling.get("geometrical")
    scattering = calculation.get("scattering", {})
    model = scattering.get(_SMALL_ANGLE_MODEL_KEY, "None")
    if model != "None" and not use_srim and settings.stopping.electronic is None:
        _discard(f"calculation.scattering.{_SMALL_ANGLE_MODEL_KEY}", "requires a stopping-power table")
        del scattering[_SMALL_ANGLE_MODEL_KEY]
        model = "None"
    settings.scattering.smallAngleModel = getattr(n.SmallAngleScatteringModel, model.lower())
    response = calculation.get("detector_response", {})
    settings.detectorResponse.evaluation = getattr(n.GaussianEvaluation, response.get("evaluation", "lookup"))
    settings.detectorResponse.assembly = getattr(n.SpectrumAssembly, response.get("assembly", "grouped"))
    reconstruction = response.get("reconstruction", "gaussian")
    settings.detectorResponse.reconstruction = getattr(
        n.SpectrumReconstruction, "gaussian" if reconstruction == "automatic" else reconstruction
    )
    settings.detectorResponse.groupWidthKeV = response.get("group_width_kev", 0.0)
    settings.detectorResponse.groupWidthClassesPerOctave = response.get("group_width_classes_per_octave", 1)
    settings.detectorResponse.groupWidthFwhmFraction = response.get("group_width_fwhm_fraction", 0.4)
    options = n.MeasurementCalculation()
    options.measurement = measurement.label
    product = calculation.get("detected_product", "scattered_projectile")
    options.detected = n.DetectedProduct.first if product == "scattered_projectile" else n.DetectedProduct.second
    convention = document["setup"]["detector"]["calibration"].get("convention", "channel_centers")
    options.calibration = getattr(n.CalibrationConvention, convention)
    pileup = calculation.get("pileup", {})
    settings.pileup.resolvingTimeS = None
    if pileup.get("model", "pair_sum") == "pair_sum":
        settings.pileup.resolvingTimeS = pileup.get("resolving_time_s", 4.5e-7)
    elif pileup.get("model") == "accurate":
        settings.pileup.resolvingTimeS = pileup.get("resolving_time_s", 4.5e-7)
        settings.pileup.pulseRiseTimeS = pileup.get("pulse_rise_time_s", 1e-6)
        settings.pileup.rejectOverlaps = pileup.get("reject_overlaps", True)
        settings.pileup.applyLiveTimeCorrection = pileup.get("live_time_correction", True)
    elif "resolving_time_s" in pileup:
        _discard("calculation.pileup.resolving_time_s", "requires an enabled pileup model")
        del pileup["resolving_time_s"]
    settings.measurements = [options]

    cross_section = calculation.get("cross_section", {})
    settings.crossSection.rutherfordScreening = getattr(
        n.RutherfordScreening, cross_section.get("rutherford_screening", "none"))
    settings.crossSection.includeElastic = cross_section.get("include_elastic", True)
    settings.crossSection.weightingTolerance = cross_section.get("weighting_tolerance", 0.0)
    settings.crossSection.reactionSamplingTolerance = cross_section.get("reaction_sampling_tolerance", 0.0)
    settings.crossSection.weighting = getattr(n.CrossSectionWeighting, cross_section.get("weighting", "fast"))
    if product == "target_recoil" and "elements" in cross_section:
        _discard("calculation.cross_section.elements", "R33 tables in .isim describe detected ejectiles")
        del cross_section["elements"]
    settings.crossSection.provider = _cross_sections(n, path.parent, cross_section, measurement)

    if use_srim:
        if not stopping.get("srim_folder"):
            raise ValueError("calculation.stopping.srim_folder is required for SRIM stopping")
        settings.stopping.electronic = n.srim_stopping_power(
            path.parent / stopping["srim_folder"], experiment, settings)

    spectra = {name: tuple(curve["counts"]) for name, curve in document.get("spectra", {}).items()}
    providers = (settings.stopping.electronic, settings.crossSection.provider)
    return ISimProject(experiment, settings, n.IBeamSimulator(settings, batch_workers), spectra,
                       path, document, providers)


def _dump_layers(layers):
    result = []
    for layer in layers:
        data = {
            "areal_thickness": layer.thickness, "roughness": layer.roughness,
            "porosity_fraction": layer.porosityFraction, "pore_diameter": layer.poreDiameter,
            "composition": {species.element: species.concentration for species in layer.species},
        }
        isotopes = {species.element: {str(item.massNumber): item.fraction for item in species.isotopes}
                    for species in layer.species if species.isotopes}
        if isotopes:
            data["isotopes"] = isotopes
        result.append(data)
    return result


def _dump_experiment(project, options):
    experiment = project.experiment
    experiment.validate()
    measurements = experiment.setup.measurements
    if len(measurements) != 1 or len(experiment.sample.foils) > 1:
        raise ValueError(".isim projects require one setup and at most one detector foil")
    measurement = measurements[0]
    beam, detector, acquisition = measurement.beam, measurement.detector, measurement.acquisition
    geometry = detector.geometry
    exposure = {"real_time_s": acquisition.realTime, "live_time_s": acquisition.liveTime}
    detector_data = {
        "resolution_fwhm_kev": detector.resolution,
        "calibration": {"offset_kev": detector.calibrationOffset,
                        "linear_kev_per_channel": detector.calibrationLinear,
                        "quadratic_kev_per_channel2": detector.calibrationQuadratic,
                        "convention": options.calibration.name},
    }
    if acquisition.incidentParticles is None:
        exposure["particles_sr"] = acquisition.particlesSr
        original = project._document["setup"]["detector"]
        if "solid_angle_sr" in original:
            detector_data["solid_angle_sr"] = original["solid_angle_sr"]
    else:
        exposure["incident_particles"] = acquisition.incidentParticles
        detector_data["solid_angle_sr"] = acquisition.solidAngle
    setup = {
        "beam": {"particle": beam.particle, "energy_kev": beam.energy, "energy_spread_fwhm_kev": beam.spread},
        "geometry": {"incidence_angle_deg": geometry.incidenceAngle, "exit_angle_deg": geometry.exitAngle,
                     "scattering_angle_deg": geometry.scatteringAngle},
        "detector": detector_data, "acquisition": exposure,
    }
    sample = {"layers": _dump_layers(experiment.sample.layers)}
    for foil in experiment.sample.foils:
        if foil.measurement != measurement.label:
            raise ValueError("detector foil must refer to the current measurement")
        sample["foil"] = {"incidence_angle_deg": foil.incidenceAngle, "layers": _dump_layers(foil.layers)}
    return setup, sample


def dump_project(project, path):
    """Write a version 2 TOML project and rebase its file-backed data paths."""
    import tomli_w

    path = Path(path).resolve()
    settings = project.settings
    options = settings.measurements
    if (len(options) != 1 or options[0].crossSection is not None or settings.channels != 0
            or settings.straggling.corrections is not None):
        raise ValueError("calculation contains settings that .isim cannot represent")
    if (settings.stopping.electronic, settings.crossSection.provider) != project._providers:
        raise ValueError("changed physics providers require a file-backed .isim selection")
    options = options[0]
    setup, sample = _dump_experiment(project, options)
    original = project._document["calculation"]
    stopping = deepcopy(original.get("stopping", {}))
    stopping["nuclear_model"] = settings.stopping.nuclear.name
    cross = deepcopy(original.get("cross_section", {}))
    cross.update(rutherford_screening=settings.crossSection.rutherfordScreening.name,
                 include_elastic=settings.crossSection.includeElastic,
                 weighting=settings.crossSection.weighting.name,
                 weighting_tolerance=settings.crossSection.weightingTolerance,
                 reaction_sampling_tolerance=settings.crossSection.reactionSamplingTolerance)
    for section, key in ((stopping, "electronic_file"), (stopping, "srim_folder"), (cross, "r33_folder")):
        if key in section or (key == "r33_folder" and cross.get("elements")):
            asset = (project._source.parent / section.get(key, ".")).resolve()
            try:
                section[key] = os.path.relpath(asset, path.parent)
            except ValueError:  # Source and destination may be on different Windows drives.
                section[key] = str(asset)
    transport = {
        "cutoff_kev": settings.transport.cutoffKeV,
        "microscopic_third_rate": settings.transport.microscopicThirdRate.name,
    }
    transport["cumulant_perturbation_order"] = settings.transport.cumulantPerturbationOrder
    transport["retained_cumulants"] = settings.transport.retainedCumulants or "auto"
    for direction in ("incident", "outgoing"):
        steps = getattr(settings.transport, direction)
        transport[direction] = {
            "mode": steps.mode.name, "adaptive_max_energy_loss_kev": steps.adaptiveMaxEnergyLossKeV,
            "fixed_energy_loss_kev": steps.fixedEnergyLossKeV,
        }
    resolving_time = options.pileupResolvingTime
    if resolving_time is None:
        resolving_time = settings.pileup.resolvingTimeS
    pileup = {"model": "none"} if resolving_time is None else {
        "model": "pair_sum", "resolving_time_s": resolving_time,
    }
    if settings.pileup.pulseRiseTimeS is not None:
        pileup.update(
            model="accurate", pulse_rise_time_s=settings.pileup.pulseRiseTimeS,
            reject_overlaps=settings.pileup.rejectOverlaps and resolving_time is not None,
            live_time_correction=settings.pileup.applyLiveTimeCorrection,
        )
    document = _DOCUMENT({
        "format": "ibeamsim.project", "format_version": 2, "setup": setup, "sample": sample,
        "calculation": {
            "transport": transport, "stopping": stopping, "cross_section": cross, "pileup": pileup,
            "straggling": {"model": settings.straggling.model.name,
                           "nuclear_model": settings.straggling.nuclearModel.name,
                           **({"geometrical": settings.straggling.geometrical} if settings.straggling.geometrical is not None else {})},
            "scattering": {
                _SMALL_ANGLE_MODEL_KEY: _SMALL_ANGLE_MODELS[settings.scattering.smallAngleModel.name],
                "dual": settings.scattering.dual,
            },
            "detector_response": {
                "evaluation": settings.detectorResponse.evaluation.name,
                "assembly": settings.detectorResponse.assembly.name,
                "reconstruction": settings.detectorResponse.reconstruction.name,
                "group_width_kev": settings.detectorResponse.groupWidthKeV,
                "group_width_classes_per_octave": settings.detectorResponse.groupWidthClassesPerOctave,
                "group_width_fwhm_fraction": settings.detectorResponse.groupWidthFwhmFraction,
            },
            "detected_product": "scattered_projectile" if options.detected == engine().DetectedProduct.first
                                else "target_recoil",
        },
        "spectra": {name: {"counts": list(counts)} for name, counts in project.spectra.items()},
        **({"fitting": project._document["fitting"]} if "fitting" in project._document else {}),
    }, "project")
    validated = _build_project(path, document, 1)
    payload = tomli_w.dumps(validated._document)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
