"""End-to-end checks against the new extension, never the legacy package."""
import sys
from pathlib import Path
import tempfile
import numpy as np
sys.path.insert(0, str(Path(sys.argv[1])))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ibeamlab import native as ibl
from ibeamlab.ibeamai import export_package
from ibeamlab.ibeamsim import ISimWarning, load_project, load_transport_settings
import warnings

def experiment():
    x = ibl.Experiment()
    species = ibl.Species(); species.element = 'Si'; species.concentration = 1
    layer = ibl.Layer(); layer.thickness = 100; layer.species = [species]
    sample = ibl.Sample(); sample.layers = [layer]; x.sample = sample
    beam = ibl.Beam(); beam.particle = 'H'; beam.energy = 2000
    measurement = ibl.Measurement(); measurement.label = 'RBS'; measurement.beam = beam
    setup = ibl.ExperimentalSetup(); setup.measurements = [measurement]; x.setup = setup
    x.validate()
    return x

x = experiment()
assert ibl.read_parameter(x, ibl.LayerThickness(0)) == 100
sim = ibl.DummySimulator(4)
assert len(sim.simulate(x).spectra[0].counts) == 4
counts = np.array([2., 4.]); edges = np.array([0., 1., 2.]); output = np.empty(2)
ibl.rebin_into(counts, edges, edges, output)
np.testing.assert_array_equal(output, counts)
try:
    ibl.rebin_into(counts.astype(np.float32), edges, edges, output)
except TypeError:
    pass
else:
    raise AssertionError('unexpected silent float64 conversion')
workspace = ibl.PileupWorkspace()
piled = np.empty(3); restored = np.empty(2)
ibl.apply_pileup_into(counts, piled, 10, 8, .01, workspace)
ibl.remove_pileup_into(piled, restored, 10, 8, .01)
np.testing.assert_allclose(restored, counts)
with tempfile.TemporaryDirectory(prefix='ibeamlab-python-test-') as directory:
    root = Path(directory)
    template = Path(__file__).resolve().parents[3] / 'isim/template.isim'
    loaded_project = load_project(template)
    defaults_project = root / 'defaults.isim'
    template_text = template.read_text(encoding='utf-8')
    (root / 'stopping.txt').write_text('Cu 0 1\nCu 4000 1\n', encoding='ascii')
    nuclear_project = root / 'nuclear-straggling.isim'
    nuclear_project.write_text(
        template_text.replace('electronic_model = "none"',
                              'electronic_model = "elemental_table"\nelectronic_file = "stopping.txt"')
        .replace('nuclear_model = "none"\ndistribution =', 'nuclear_model = "bohr"\ndistribution ='),
        encoding='utf-8',
    )
    nuclear = load_project(nuclear_project)
    assert nuclear.settings.straggling.nuclearModel == ibl.NuclearStragglingModel.bohr
    assert nuclear.settings.straggling.model == ibl.StragglingModel.none
    assert nuclear.simulate().failure is None
    internal_tables = Path(sys.argv[1]).resolve().parent / 'physics_data' / 'stopping'
    if all((internal_tables / name).is_file()
           for name in ('CHU_CORR.DAT', 'YANG_COEFF.DAT', 'SCOEF.95A')):
        internal_project = root / 'internal-straggling.isim'
        before_straggling, straggling_section = template_text.split('[calculation.straggling]', 1)
        for model in ('chu', 'chu_yang'):
            internal_project.write_text(
                before_straggling.replace('electronic_model = "none"',
                                          'electronic_model = "elemental_table"\nelectronic_file = "stopping.txt"')
                + '[calculation.straggling]'
                + straggling_section.replace('\nmodel = "none"', f'\nmodel = "{model}"', 1),
                encoding='utf-8',
            )
            result = load_project(internal_project).simulate()
            assert result.failure is None and np.sum(result.spectra[0].counts_array) > 0
    start = template_text.index('[calculation.transport]')
    end = template_text.index('[calculation.straggling]')
    defaults_project.write_text(template_text[:start] + template_text[end:], encoding='utf-8')
    defaults = load_project(defaults_project).settings.transport
    assert defaults.cutoffKeV == 10
    assert defaults.incident.mode == defaults.outgoing.mode == ibl.StepMode.adaptive
    assert defaults.incident.adaptiveMaxEnergyLossKeV == 12
    assert defaults.outgoing.adaptiveMaxEnergyLossKeV == 32
    assert defaults.incident.fixedEnergyLossKeV == defaults.outgoing.fixedEnergyLossKeV == 2
    unsupported_project = root / 'unsupported.isim'
    for selected, invalid in (
        ('nuclear_model = "none"', 'nuclear_model = "universal"'),
        ('distribution = "gaussian"', 'distribution = "asymmetric_gaussian"'),
        ('multiple_scattering_small_angle_model = "None"', 'multiple_scattering_small_angle_model = "Amsel"'),
        ('dual = false', 'dual = true'),
        ('cutoff_kev = 10.0', 'cutoff_kev = true'),
        ('fixed_energy_loss_kev = 2.0', 'fixed_energy_loss_kev = -2'),
    ):
        unsupported_project.write_text(template_text.replace(selected, invalid, 1), encoding='utf-8')
        with warnings.catch_warnings(record=True) as diagnostic:
            warnings.simplefilter("always", ISimWarning)
            recovered = load_project(unsupported_project)
        assert any(issubclass(item.category, ISimWarning) for item in diagnostic)
        assert recovered.settings.transport.cutoffKeV == 10
        assert recovered.settings.transport.incident.fixedEnergyLossKeV == 2

    roundtrip_dir = root / 'saved'
    roundtrip_dir.mkdir()
    roundtrip_path = roundtrip_dir / 'roundtrip.isim'
    nuclear.spectra["Experimental"] = (1., 2., 3.)
    nuclear.dump(roundtrip_path)
    reopened = load_project(roundtrip_path)
    assert reopened.spectra["Experimental"] == (1., 2., 3.)
    np.testing.assert_array_equal(nuclear.simulate().spectra[0].counts_array,
                                  reopened.simulate().spectra[0].counts_array)

    thick_project = root / 'thick.isim'
    thick_project.write_text(nuclear_project.read_text(encoding='utf-8').replace(
        '[spectra]', '[[sample.layers]]\nareal_thickness = 5000.0\ncomposition = { Cu = 1.0 }\n\n[spectra]'),
        encoding='utf-8')
    thick = load_project(thick_project)
    for mode in (ibl.StepMode.fixed, ibl.StepMode.adaptive):
        thick.settings.transport.incident.mode = mode
        thick.settings.transport.outgoing.mode = mode
        depth_simulator = ibl.IBeamSimulator(thick.settings, batch_workers=2)
        samples = [nuclear.experiment, thick.experiment]
        plain = depth_simulator.simulate_batch(samples)
        detailed = depth_simulator.simulate_batch(samples, save_elemental_spectra=True)
        for depth, baseline, captured in zip((1., 1990.), plain, detailed, strict=True):
            assert baseline.failure is None and captured.failure is None
            np.testing.assert_allclose(baseline.probed_depths, [depth], atol=1e-8)
            assert baseline.probed_depths == captured.probed_depths and not baseline.elemental_spectra
            spectrum = captured.get_elemental_spectrum("Simulated", "Cu")
            assert spectrum is not None and not spectrum.counts.flags.writeable
            assert captured.get_elemental_spectrum("Simulated", "Al") is None
            np.testing.assert_array_equal(spectrum.counts, baseline.spectra[0].counts_array)
        view = detailed[-1].get_elemental_spectrum("Simulated", "Cu").counts
        del detailed
        np.testing.assert_array_equal(view, plain[-1].spectra[0].counts_array)
    invalid_curves = root / 'invalid-curves.isim'
    invalid_curves.write_text(template_text.replace(
        'Experimental = { counts = [] }', 'Experimental = { counts = [1, -3, 5] }'),
        encoding='utf-8')
    with warnings.catch_warnings(record=True) as diagnostic:
        warnings.simplefilter("always", ISimWarning)
        recovered = load_project(invalid_curves)
    assert "Experimental" not in recovered.spectra and "Simulated" in recovered.spectra
    assert any("spectra.Experimental" in str(item.message) for item in diagnostic)
    unsupported_project.write_text(template_text.replace('energy_kev = 2000.0', 'energy_kev = "2000"'),
                                   encoding='utf-8')
    with warnings.catch_warnings(record=True) as diagnostic:
        warnings.simplefilter("always", ISimWarning)
        try:
            load_project(unsupported_project)
        except ValueError:
            assert any("beam.energy_kev" in str(item.message) for item in diagnostic)
        else:
            raise AssertionError("an invalid required beam energy was accepted")

    rough_path = root / 'rough.isim'
    rough_path.write_text(template_text.replace(
        'areal_thickness = 1.0', 'areal_thickness = 1.0\nroughness = 3.0'), encoding='utf-8')
    rough_project = load_project(rough_path)
    rough_result = rough_project.simulator.simulate_batch(
        [loaded_project.experiment, rough_project.experiment], save_elemental_spectra=True)
    for result in rough_result:
        assert result.failure is None
        np.testing.assert_allclose(result.probed_depths, [1.], atol=1e-13)
        np.testing.assert_allclose(result.spectra[0].counts_array,
                                   result.get_elemental_spectrum("Simulated", "Cu").counts)
    # With no stopping, the integrated yield is proportional to the thickness.
    np.testing.assert_allclose(rough_result[1].spectra[0].counts_array,
                               rough_result[0].spectra[0].counts_array, rtol=1e-12)

    foil_case = nuclear_project.read_text(encoding='utf-8').replace(
        'nuclear_model = "bohr"', 'nuclear_model = "none"').replace(
        'resolution_fwhm_kev = 15.0', 'resolution_fwhm_kev = 1.0')
    dense_foil = root / 'dense-foil.isim'
    porous_foil = root / 'porous-foil.isim'
    foil = '[sample.foil]\n[[sample.foil.layers]]\nareal_thickness = 100.0\ncomposition = { Cu = 1.0 }\n'
    dense_foil.write_text(foil_case.replace('[spectra]', foil + '\n[spectra]'), encoding='utf-8')
    porous_foil.write_text(foil_case.replace('[spectra]', foil +
        'porosity_fraction = 0.10\npore_diameter = 5.0\n\n[spectra]'), encoding='utf-8')
    dense = load_project(dense_foil)
    porous = load_project(porous_foil)
    porous.dump(roundtrip_dir / 'porous-foil.isim')
    restored_foil = load_project(roundtrip_dir / 'porous-foil.isim')
    assert restored_foil.experiment.sample.foils[0].layers[0].porosityFraction == 0.10
    foil_results = dense.simulator.simulate_batch([dense.experiment, porous.experiment])
    moments = []
    for result in foil_results:
        assert result.failure is None
        bins = result.spectra[0].counts_array
        energy = np.arange(len(bins))
        area = bins.sum()
        mean = (energy * bins).sum() / area
        variance = ((energy - mean)**2 * bins).sum() / area
        moments.append((area, mean, variance))
    np.testing.assert_allclose(moments[0][:2], moments[1][:2], rtol=2e-6)
    assert 32 < moments[1][2] - moments[0][2] < 38

    # A batch can contain a porous candidate alongside flat candidates.
    dense.settings.straggling.model = ibl.StragglingModel.bohr
    mixed_simulator = ibl.IBeamSimulator(dense.settings, batch_workers=2)
    mixed = mixed_simulator.simulate_batch([dense.experiment, porous.experiment, dense.experiment])
    for candidate, result in zip((dense.experiment, porous.experiment, dense.experiment), mixed, strict=True):
        assert result.failure is None
        np.testing.assert_array_equal(result.spectra[0].counts_array,
                                      mixed_simulator.simulate(candidate).spectra[0].counts_array)

    scattering_source = nuclear_project.read_text(encoding='utf-8').replace(
        'nuclear_model = "bohr"', 'nuclear_model = "none"').replace(
        'areal_thickness = 1.0', 'areal_thickness = 250.0')
    scattering_path = root / 'multiple-scattering.isim'
    scattering_path.write_text(scattering_source, encoding='utf-8')
    straight = load_project(scattering_path).simulate()
    assert straight.failure is None

    def energy_variance(counts):
        energies = np.arange(len(counts))
        mean = np.dot(energies, counts) / counts.sum()
        return np.dot((energies - mean)**2, counts) / counts.sum()

    straight_counts = straight.spectra[0].counts_array
    model_counts = []
    config_key = "multiple_scattering_small_angle_model"
    for model in ("Amsel", "Szilagyi"):
        selected = scattering_source.replace(f'{config_key} = "None"', f'{config_key} = "{model}"')
        scattering_path.write_text(selected, encoding='utf-8')
        scattering = load_project(scattering_path, batch_workers=2)
        assert scattering.settings.scattering.smallAngleModel.name == model.lower()
        saved = roundtrip_dir / 'multiple-scattering.isim'
        scattering.dump(saved)
        assert load_project(saved).settings.scattering.smallAngleModel.name == model.lower()
        scattered = scattering.simulator.simulate_batch([scattering.experiment] * 2)
        assert all(result.failure is None for result in scattered)
        scattered_counts = scattered[0].spectra[0].counts_array
        np.testing.assert_array_equal(scattered_counts, scattered[1].spectra[0].counts_array)
        np.testing.assert_allclose(scattered_counts.sum(), straight_counts.sum(), rtol=2e-6)
        assert energy_variance(scattered_counts) > energy_variance(straight_counts)
        assert scattered[0].probed_depths == straight.probed_depths
        model_counts.append(scattered_counts)
    assert not np.array_equal(*model_counts)

    original_spectrum = loaded_project.simulate()
    assert original_spectrum.failure is None and sum(original_spectrum.spectra[0].counts) > 0
    r33_folder = root / 'cross_sections' / 'source'
    r33_folder.mkdir(parents=True)
    (r33_folder / 'copper.r33').write_text(
        'Version: R33\nReaction: 63Cu(p,p0)63Cu\nDistribution: Energy\n'
        'Theta: 165\nUnits: rr\nData:\n1000 0 2 0\n3000 0 2 0\nEndData:\n',
        encoding='ascii',
    )
    project_text = template.read_text(encoding='utf-8').replace(
        'r33_folder = "../physics_data/cross_sections"', 'r33_folder = "cross_sections"',
    ).replace('composition = { Cu = 1.0 }', 'composition = { Cu = 1.0 }\nisotopes = { Cu = { "63" = 1.0 } }')
    copper_channel = '[[calculation.cross_section.elements.Cu.isotopes."63Cu".channels."63Cu(p,p0)63Cu"]]\n'
    selection = (copper_channel + 'file = "default_rbs"\nenergy_min_kev = 0.0\nenergy_max_kev = 1900.0\n\n'
                 + copper_channel + 'file = "copper.r33"\n'
                 'energy_min_kev = 1900.0\nenergy_max_kev = 2100.0\n\n')
    copper_project = root / 'copper.isim'
    for energy, ratio in ((1800, 1), (1900, 2), (2200, 0)):
        text = project_text.replace('energy_kev = 2000.0', f'energy_kev = {energy}.0')
        copper_project.write_text(text, encoding='utf-8')
        baseline = load_project(copper_project).simulate()
        copper_project.write_text(text.replace('[calculation.stopping]', selection + '[calculation.stopping]'),
                                  encoding='utf-8')
        result = load_project(copper_project).simulate()
        assert baseline.failure is None and result.failure is None
        if ratio:
            np.testing.assert_allclose(result.spectra[0].counts, ratio * baseline.spectra[0].counts_array)
        else:
            assert not any(result.spectra[0].counts)
        if ratio:
            for model in ('lecuyer', 'andersen', 'universal'):
                screened_text = text.replace('rutherford_screening = "none"', f'rutherford_screening = "{model}"')
                copper_project.write_text(screened_text, encoding='utf-8')
                screened = load_project(copper_project).simulate()
                assert screened.failure is None
                assert 0 < sum(screened.spectra[0].counts) < sum(baseline.spectra[0].counts)
                copper_project.write_text(
                    screened_text.replace('[calculation.stopping]', selection + '[calculation.stopping]'),
                    encoding='utf-8',
                )
                screened_r33 = load_project(copper_project).simulate()
                assert screened_r33.failure is None
                reference = screened if ratio == 1 else result
                np.testing.assert_array_equal(screened_r33.spectra[0].counts_array, reference.spectra[0].counts_array)
    copper_asset_roundtrip = roundtrip_dir / 'copper.isim'
    original_project = load_project(copper_project)
    original_project.dump(copper_asset_roundtrip)
    copied_project = load_project(copper_asset_roundtrip)
    assert copied_project.settings.crossSection.provider is not None
    np.testing.assert_array_equal(original_project.simulate().spectra[0].counts_array,
                                  copied_project.simulate().spectra[0].counts_array)
    copper_project.write_text(project_text.replace(
        '[calculation.stopping]', selection.replace('energy_max_kev = 1900.0',
                                                     'energy_max_kev = 1950.0') + '[calculation.stopping]'),
        encoding='utf-8')
    with warnings.catch_warnings(record=True) as diagnostic:
        warnings.simplefilter("always", ISimWarning)
        recovered = load_project(copper_project)
    assert any("overlapping incoming-energy ranges" in str(item.message) for item in diagnostic)
    assert not any(recovered.simulate().spectra[0].counts)

    project = root / 'transport.isim'
    project.write_text(
        'format = "ibeamsim.project"\nformat_version = 2\n'
        '[calculation.transport]\ncutoff_kev = 2500.0\n'
        '[calculation.transport.incident]\nmode = "fixed"\nfixed_energy_loss_kev = 5.0\n'
        '[calculation.transport.outgoing]\nmode = "fixed"\nfixed_energy_loss_kev = 20.0\n',
        encoding='ascii',
    )
    loaded_transport = load_transport_settings(project)
    assert loaded_transport.transport.incident.mode == ibl.StepMode.fixed
    assert loaded_transport.transport.incident.fixedEnergyLossKeV == 5 and loaded_transport.transport.outgoing.fixedEnergyLossKeV == 20
    assert loaded_transport.transport.cutoffKeV == 2500 and loaded_transport.transport.outgoing.mode == ibl.StepMode.fixed
    stopped_spectrum = ibl.IBeamSimulator(loaded_transport).simulate(x)
    assert stopped_spectrum.failure is None and not any(stopped_spectrum.spectra[0].counts)
    assert stopped_spectrum.probed_depths == [0.]
    r33 = root / 'silicon.r33'
    ratio_table = ('Version: R33\nReaction: 28Si(p,p0)28Si\nDistribution: Energy\n'
                   'Theta: 180\nUnits: rr\nData:\n1000, 0, 1, 0\n3000 0 3 0\nEndData:\n')
    r33.write_text(ratio_table, encoding='ascii')
    scattering = experiment()
    measurement = scattering.setup.measurements[0]
    acquisition = measurement.acquisition
    acquisition.particlesSr = 1e12
    measurement.acquisition = acquisition
    setup = scattering.setup
    setup.measurements = [measurement]
    scattering.setup = setup
    isotope = ibl.Isotope()
    isotope.massNumber = 28
    isotope.fraction = 1.0
    layer = scattering.sample.layers[0]
    species = layer.species[0]
    species.isotopes = [isotope]
    layer.species = [species]
    sample = scattering.sample
    sample.layers = [layer]
    scattering.sample = sample
    settings = ibl.CalculationSettings()
    assert settings.transport.incident.mode == ibl.StepMode.adaptive
    assert settings.transport.incident.adaptiveMaxEnergyLossKeV == 12
    assert settings.transport.outgoing.adaptiveMaxEnergyLossKeV == 32
    assert settings.transport.cutoffKeV == 10
    settings.channels = 4096
    rutherford = ibl.IBeamSimulator(settings)
    upper_table = root / 'silicon-high.r33'
    upper_table.write_text(ratio_table.replace('1000, 0, 1, 0\n3000 0 3 0',
                                               '3000 0 4 0\n3400 0 4 0'), encoding='ascii')
    settings.crossSection.provider = ibl.R33CrossSection([r33, upper_table])
    table_simulator = ibl.IBeamSimulator(settings, batch_workers=2)
    baseline = rutherford.simulate(scattering)
    tabulated = table_simulator.simulate(scattering)
    assert baseline.failure is None and tabulated.failure is None
    assert sum(baseline.spectra[0].counts) > 0
    np.testing.assert_allclose(tabulated.spectra[0].counts, 2 * baseline.spectra[0].counts_array)
    def at_energy(energy):
        trial = ibl.Experiment()
        trial.sample = scattering.sample
        trial.setup = scattering.setup
        trial_setup = trial.setup
        trial_measurement = trial_setup.measurements[0]
        trial_beam = trial_measurement.beam
        trial_beam.energy = energy
        trial_measurement.beam = trial_beam
        trial_setup.measurements = [trial_measurement]
        trial.setup = trial_setup
        return trial

    varied = at_energy(2500)
    boundary, outside = at_energy(3000), at_energy(3500)
    first, second, third, fourth = table_simulator.simulate_batch(
        [scattering, varied, boundary, outside]
    )
    assert all(result.failure is None for result in (first, second, third, fourth))
    np.testing.assert_array_equal(first.spectra[0].counts, tabulated.spectra[0].counts)
    varied_baseline = rutherford.simulate(varied)
    np.testing.assert_allclose(second.spectra[0].counts, 2.5 * varied_baseline.spectra[0].counts_array)
    np.testing.assert_allclose(third.spectra[0].counts,
                               4 * rutherford.simulate(boundary).spectra[0].counts_array)
    np.testing.assert_array_equal(fourth.spectra[0].counts, rutherford.simulate(outside).spectra[0].counts)
    assert str(r33.name) in table_simulator.provenance()
    try:
        ibl.R33CrossSection([r33, r33])
    except RuntimeError as error:
        assert 'overlapping incoming-energy ranges' in str(error)
    else:
        raise AssertionError('overlapping R33 ranges were accepted')

    r33.write_text(ratio_table.replace('Units: rr', 'Units: mb'), encoding='ascii')
    override = ibl.MeasurementCalculation()
    override.measurement = 'RBS'
    override.crossSection = ibl.R33CrossSection([r33])
    settings.measurements = [override]
    absolute = ibl.IBeamSimulator(settings).simulate(scattering)
    assert absolute.failure is None
    # 2 mb/sr * 100e15 atoms/cm² * 1e12 particles sr * 1e-27 cm²/mb.
    np.testing.assert_allclose(sum(absolute.spectra[0].counts), 200.0)

    # With a single nominal transport step from 3050 to 2950 keV, the
    # two tables must each receive 50 units of areal thickness.
    r33.write_text(ratio_table.replace('Units: rr', 'Units: mb').replace('1000, 0, 1, 0',
                                                                          '1000, 0, 3, 0'), encoding='ascii')
    upper_table.write_text(upper_table.read_text().replace('Units: rr', 'Units: mb'), encoding='ascii')
    transport = ibl.CalculationSettings()
    transport.transport.incident.mode = ibl.StepMode.fixed
    transport.crossSection.provider = ibl.R33CrossSection([upper_table, r33])
    transport.transport.incident.fixedEnergyLossKeV = 100.0
    transport.transport.outgoing.fixedEnergyLossKeV = 100.0
    transport.transport.outgoing.mode = ibl.StepMode.fixed
    transport.stopping.electronic = ibl.ElementalStoppingPower(
        [ibl.ElementStoppingTable(ibl.Ion('1H'), 'Si', [
            ibl.StoppingPoint(0, ibl.StoppingPower(1)),
            ibl.StoppingPoint(4000, ibl.StoppingPower(1)),
        ])], 'constant stopping',
    )
    split = ibl.IBeamSimulator(transport).simulate(at_energy(3050))
    assert split.failure is None
    np.testing.assert_allclose(sum(split.spectra[0].counts), 350.0)

    # A narrow triangular peak contributes another 20 counts over the
    # 100-count baseline. A coarse brick midpoint can miss it entirely.
    peak = root / 'silicon-resonance.r33'
    peak.write_text(ratio_table.replace('Units: rr', 'Units: mb').replace(
        '1000, 0, 1, 0\n3000 0 3 0',
        '2900 0 1 0\n3010.8 0 1 0\n3011 0 101 0\n3011.2 0 1 0\n3100 0 1 0'),
        encoding='ascii')
    transport.crossSection.provider = ibl.R33CrossSection([peak])
    transport.transport.incident.mode = ibl.StepMode.adaptive
    candidate = at_energy(3050)
    adaptive = ibl.IBeamSimulator(transport).simulate(candidate)
    assert adaptive.failure is None
    np.testing.assert_allclose(sum(adaptive.spectra[0].counts), 120.0)

    transport.straggling.model = ibl.StragglingModel.bohr
    transport.transport.outgoing.mode = ibl.StepMode.adaptive
    batch = ibl.IBeamSimulator(transport, batch_workers=2).simulate_batch([candidate] * 8)
    for result in batch:
        assert result.failure is None
        np.testing.assert_allclose(sum(result.spectra[0].counts), 120.0)

    transport.straggling.model = ibl.StragglingModel.none
    face_only = ibl.IBeamSimulator(transport).simulate(candidate)
    assert face_only.failure is None
    np.testing.assert_allclose(sum(face_only.spectra[0].counts), 120.0)
    transport.straggling.model = ibl.StragglingModel.bohr
    transport.transport.incident.mode = ibl.StepMode.fixed

    pure_28 = tabulated.spectra[0].counts_array
    isotope.massNumber = 29
    species.isotopes = [isotope]
    layer.species = [species]
    sample.layers = [layer]
    scattering.sample = sample
    baseline = rutherford.simulate(scattering)
    tabulated = table_simulator.simulate(scattering)
    assert baseline.failure is None and tabulated.failure is None
    np.testing.assert_array_equal(tabulated.spectra[0].counts, baseline.spectra[0].counts)
    isotope.fraction = 0.75
    isotope_28 = ibl.Isotope()
    isotope_28.massNumber, isotope_28.fraction = 28, 0.25
    species.isotopes = [isotope_28, isotope]
    layer.species = [species]
    sample.layers = [layer]
    scattering.sample = sample
    mixed = table_simulator.simulate(scattering)
    assert mixed.failure is None
    np.testing.assert_allclose(mixed.spectra[0].counts,
                               0.25 * pure_28 + 0.75 * tabulated.spectra[0].counts_array)

    reaction_file = root / 'nitrogen.r33'
    reaction_file.write_text(
        'Version: R33\nReaction: 14N(d,a0)12C\nDistribution: Energy\n'
        'Qvalue: 13574, 0, 0, 0, 0\nTheta: 150\nUnits: mb\n'
        'Data\n1000 0 2 0\n3000 0 2 0\nEndData:\n', encoding='ascii',
    )
    reaction = at_energy(2000)
    measurement = reaction.setup.measurements[0]
    beam = measurement.beam
    beam.particle = '2H'
    measurement.beam = beam
    detector = measurement.detector
    geometry = detector.geometry
    geometry.scatteringAngle, geometry.exitAngle = 150, 30
    detector.geometry = geometry

    def ejectile_energy(energy):
        beam_mass, ejectile_mass, residual_mass = [ibl.Ion(p).massU for p in ('2H', '4He', '12C')]
        incoming_p = np.sqrt(2 * beam_mass * energy)
        longitudinal_p = incoming_p * np.cos(np.deg2rad(150))
        a = 1 / ejectile_mass + 1 / residual_mass
        b = -longitudinal_p / residual_mass
        c = incoming_p**2 / (2 * residual_mass) - energy - 13574
        momentum = (-b + np.sqrt(b*b - 2*a*c)) / a
        return momentum**2 / (2 * ejectile_mass)

    line_energy = ejectile_energy(2000)
    detector.calibrationOffset = line_energy - 50
    detector.calibrationLinear = 0.1
    measurement.detector = detector
    setup = reaction.setup
    setup.measurements = [measurement]
    reaction.setup = setup
    nitrogen = ibl.Species()
    nitrogen.element, nitrogen.concentration = 'N', 1.0
    isotope_14 = ibl.Isotope()
    isotope_14.massNumber, isotope_14.fraction = 14, 1.0
    nitrogen.isotopes = [isotope_14]
    reaction_layer = ibl.Layer()
    reaction_layer.thickness, reaction_layer.species = 100.0, [nitrogen]
    reaction_sample = ibl.Sample()
    reaction_sample.layers = [reaction_layer]
    reaction.sample = reaction_sample
    nra = ibl.CalculationSettings()
    nra.channels = 1001
    nra.crossSection.includeElastic = False
    nra.crossSection.provider = ibl.R33CrossSection([reaction_file])
    line = ibl.IBeamSimulator(nra).simulate(reaction)
    assert line.failure is None
    np.testing.assert_allclose(sum(line.spectra[0].counts), 200.0)
    assert np.argmax(line.spectra[0].counts) == 500

    newer = root / 'nitrogen-newer.r33'
    newer.write_text(reaction_file.read_text().replace('13574,', '13574.1,').replace('0 2 0', '0 4 0'),
                     encoding='ascii')
    old_selection, new_selection = ibl.R33Selection(), ibl.R33Selection()
    old_selection.file, new_selection.file = reaction_file, newer
    old_selection.maximumKeV, new_selection.minimumKeV = 2000, 2000
    old_selection.reaction = new_selection.reaction = '14N(d,a0)12C'
    nra.crossSection.provider = ibl.R33CrossSection([old_selection, new_selection])
    combined = ibl.IBeamSimulator(nra).simulate(reaction)
    assert combined.failure is None
    np.testing.assert_allclose(combined.spectra[0].counts, 2 * line.spectra[0].counts_array)
    nra.crossSection.provider = ibl.R33CrossSection([reaction_file])

    # Alpha energies exceed the deuteron range grid and use separate
    # stopping data. Repeated exits from a thick target amortize a table.
    reaction_layer.thickness = 2000.0
    reaction_sample.layers = [reaction_layer]
    thick_reaction = ibl.Experiment()
    thick_reaction.sample = reaction_sample
    thick_setup = ibl.ExperimentalSetup()
    thick_measurement = ibl.Measurement()
    thick_measurement.label = measurement.label
    thick_measurement.beam = measurement.beam
    thick_measurement.acquisition = measurement.acquisition
    thick_measurement.detector = measurement.detector
    thick_detector = thick_measurement.detector
    thick_detector.calibrationOffset = line_energy - 1200
    thick_detector.calibrationLinear = 1.0
    thick_measurement.detector = thick_detector
    thick_setup.measurements = [thick_measurement]
    thick_reaction.setup = thick_setup
    nra.channels = 0
    nra.stopping.electronic = ibl.ElementalStoppingPower([
        ibl.ElementStoppingTable(ibl.Ion(p), 'N', [
            ibl.StoppingPoint(0, ibl.StoppingPower(power)),
            ibl.StoppingPoint(20000, ibl.StoppingPower(power)),
        ]) for p, power in (('2H', 0.1), ('4He', 0.3))
    ], 'constant deuteron and alpha stopping')
    nra.straggling.model = ibl.StragglingModel.bohr
    nra.transport.outgoing.mode = ibl.StepMode.fixed
    direct = ibl.IBeamSimulator(nra).simulate(thick_reaction)
    assert direct.failure is None
    np.testing.assert_allclose(sum(direct.spectra[0].counts), 4000.0)
    nra.transport.outgoing.mode = ibl.StepMode.adaptive
    ranged = ibl.IBeamSimulator(nra, batch_workers=2).simulate_batch([thick_reaction] * 4)
    for result in ranged:
        assert result.failure is None
        np.testing.assert_allclose(result.spectra[0].counts, direct.spectra[0].counts,
                                   rtol=1e-5, atol=1e-7)

    # The low-Q branch opens at the surface and builds the initial alpha
    # table. The high-Q branch opens deeper and requires extending it.
    low_q, high_q = root / 'nitrogen-low-q.r33', root / 'nitrogen-high-q.r33'
    alpha_table = reaction_file.read_text()
    low_q.write_text(alpha_table.replace('a0', 'a1').replace('13574,', '1500,')
                     .replace('1000 0 2 0', '1900 0 2 0'), encoding='ascii')
    high_q.write_text(alpha_table.replace('3000 0 2 0', '1900 0 2 0'), encoding='ascii')
    thick_detector.calibrationOffset = 0.0
    thick_detector.calibrationLinear = 5.0
    thick_measurement.detector = thick_detector
    thick_setup.measurements = [thick_measurement]
    thick_reaction.setup = thick_setup
    nra.crossSection.provider = ibl.R33CrossSection([low_q, high_q])
    nra.transport.outgoing.mode = ibl.StepMode.fixed
    direct = ibl.IBeamSimulator(nra).simulate(thick_reaction)
    assert direct.failure is None
    np.testing.assert_allclose(sum(direct.spectra[0].counts), 4000.0)
    nra.transport.outgoing.mode = ibl.StepMode.adaptive
    ranged = ibl.IBeamSimulator(nra, batch_workers=2).simulate_batch([thick_reaction] * 4)
    for result in ranged:
        assert result.failure is None
        np.testing.assert_allclose(result.spectra[0].counts, direct.spectra[0].counts,
                                   rtol=1e-5, atol=1e-7)
    nra.crossSection.provider = ibl.R33CrossSection([reaction_file])

    reaction_layer.thickness = 100.0
    reaction_sample.layers = [reaction_layer]
    reaction.sample = reaction_sample
    nra.channels = 1001
    nra.stopping.electronic = ibl.ElementalStoppingPower([
        ibl.ElementStoppingTable(ibl.Ion(p), 'N', [
            ibl.StoppingPoint(0, ibl.StoppingPower(0)),
            ibl.StoppingPoint(20000, ibl.StoppingPower(0)),
        ]) for p in ('2H', '4He')
    ], 'zero mean stopping')
    nra.straggling.model = ibl.StragglingModel.bohr
    with_foil = ibl.Experiment()
    with_foil.setup, with_foil.sample = reaction.setup, reaction.sample
    foil = ibl.DetectorFoil()
    foil.measurement = 'RBS'
    foil_layer = ibl.Layer()
    foil_layer.thickness, foil_layer.species = 20.0, [nitrogen]
    foil.layers = [foil_layer]
    foil_sample = with_foil.sample
    foil_sample.foils = [foil]
    with_foil.sample = foil_sample
    broadened = ibl.IBeamSimulator(nra, batch_workers=2).simulate_batch([reaction, with_foil])
    slope = (ejectile_energy(2000.01) - ejectile_energy(1999.99)) / 0.02
    expected_variance = 0.00026 * 7 * (50 * slope**2 + 4 * 50 / np.cos(np.deg2rad(30)))
    for candidate, foil_variance in zip(broadened, (0.0, 0.00026 * 7 * 4 * 20)):
        assert candidate.failure is None
        broadened_counts = candidate.spectra[0].counts_array
        np.testing.assert_allclose(broadened_counts.sum(), 200.0)
        variance = np.average(((np.arange(1001) - 500) * 0.1)**2, weights=broadened_counts)
        np.testing.assert_allclose(variance, expected_variance + foil_variance + 0.1**2 / 12, atol=0.002)

    chu_file, yang_file, fermi_file = (root / name for name in ('chu.dat', 'yang.dat', 'scoef.dat'))
    chu_file.write_text('10000 2000 1000 100\n7 1.0 0.9 0.7 0.3\n', encoding='ascii')
    yang_file.write_text('Yang fit\nTest coefficients\nZ A1 A2 A3 A4\n'
                         '7 -0.5174 -1.1930 0.5565 -1.1980\n', encoding='ascii')
    fermi_file.write_text('ZBL\nAtomic data\n7 14 14.003 14.007 1.0260 4.411E22 1.058\n',
                          encoding='ascii')
    chu = ibl.StragglingCorrections.load_chu(chu_file)
    yang = ibl.StragglingCorrections.load_chu_yang(yang_file, fermi_file)
    deuteron, alpha = ibl.Ion('2H'), ibl.Ion('4He')
    assert chu.factor(deuteron, 7, 25 * deuteron.massU) == 0.3
    np.testing.assert_allclose(chu.factor(alpha, 7, 1500 * alpha.massU), 0.8)
    assert chu.factor(alpha, 7, 20000 * alpha.massU) == 1

    def yang_expected(particle, energy):
        ev = energy / particle.massU
        e = ev / 1000
        h = 1 / (1 - 0.5174 * e**(-1.1930) + 0.5565 * e**(-1.1980))
        if particle.atomicNumber == 1:
            charge2 = 1
            amplitude, resonance, width, rate, scale = 0.1955, 0.6941, 2.522, 1.040, 1
        else:
            log_e = np.log(ev)
            p = sum(c * log_e**i for i, c in enumerate(
                (0.2865, 0.1266, -0.001429, 0.02402, -0.01135, 0.001475)))
            charge2 = (1 - np.exp(-p)) * (1 + 0.00735 * np.exp(-(7.6 - log_e)**2))**2
            e /= 2**1.5 * np.sqrt(7)
            amplitude, resonance, width, rate, scale = 0.01273, 0.03458, 0.3951, 3.812, (16/7)**(1/3)
        gamma = width * (1 - np.exp(-rate * e))
        return charge2 * h + scale * amplitude * gamma / ((e - resonance)**2 + gamma**2)

    np.testing.assert_allclose(yang.factor(deuteron, 7, 2000), yang_expected(deuteron, 2000))
    np.testing.assert_allclose(yang.factor(alpha, 7, line_energy), yang_expected(alpha, line_energy))
    for model, correction, factor in (
        (ibl.StragglingModel.chu, chu, lambda ion, energy:
            np.interp(energy / ion.massU, [100, 1000, 2000, 10000], [0.3, 0.7, 0.9, 1])),
        (ibl.StragglingModel.chu_yang, yang, yang_expected),
    ):
        nra.straggling.model, nra.straggling.corrections = model, correction
        result = ibl.IBeamSimulator(nra, batch_workers=2).simulate_batch([reaction, with_foil])[1]
        assert result.failure is None
        weights = result.spectra[0].counts_array
        predicted = 0.00026 * 7 * (50 * slope**2 * factor(deuteron, 2000) +
            4 * (50 / np.cos(np.deg2rad(30)) + 20) * factor(alpha, line_energy))
        np.testing.assert_allclose(weights.sum(), 200)
        variance = np.average(((np.arange(1001) - 500) * 0.1)**2, weights=weights)
        np.testing.assert_allclose(variance, predicted + 0.1**2 / 12, atol=0.002)

    plan = ibl.GenerationPlan(); plan.reference = x
    plan.parameters = [ibl.Parameter('thickness', ibl.LayerThickness(0), '1e15 atoms/cm2')]
    progress = []
    summary = ibl.generate(plan=plan, rows=np.array([[100.], [200.], [300.]]), simulator=sim,
                           path=root/'dataset', progress=lambda done, total: progress.append((done, total)),
                           provenance='seed=123', records_per_shard=1)
    assert summary.accepted == 3 and progress[-1] == (3, 3)
    reader = ibl.DatasetReader(root/'dataset')
    records = list(reader)
    assert [r.parameters[0] for r in records] == [100, 200, 300]
    assert 'seed=123' in reader.metadata.provenance
    if len(sys.argv) > 2 and sys.argv[2] == 'ON':
        fixtures = Path(__file__).resolve().parents[3] / 'native/ibeamai/tests/fixtures'
        forward = ibl.ForwardModelMetadata(); forward.reference_setup = x.setup
        schema = ibl.ParameterInputSchema(); schema.reference_sample = x.sample; schema.parameters = plan.parameters; forward.input_preparation = schema

        forward.output_spectra = ibl.SpectraSchema([ibl.SpectrumSpec('RBS', 4)])
        metadata = ibl.ModelMetadata(forward)
        assert metadata.direction == ibl.Direction.FORWARD
        assert isinstance(metadata.model, ibl.ForwardModelMetadata)
        package = ibl.Package.from_onnx(fixtures/'forward.onnx', metadata)
        package.write(root/'forward.ibm')
        result = ibl.ForwardModel(ibl.Package.open(root/'forward.ibm')).predict(x)
        np.testing.assert_allclose(result.spectra[0].counts, [100, 200, 300, 400])
        inverse_spec = ibl.InverseModelMetadata(); inverse_spec.reference_setup = x.setup
        inverse_spec.input_spectra = forward.output_spectra
        inverse_spec.output_preparation = ibl.EdpSchema(['Si', 'O'], 1, True)
        inverse = ibl.ModelMetadata(inverse_spec)
        assert inverse.direction == ibl.Direction.INVERSE
        assert isinstance(inverse.model, ibl.InverseModelMetadata)
        switching = ibl.ModelMetadata(forward)
        switching.model = inverse_spec
        assert switching.direction == ibl.Direction.INVERSE
        switching.validate()
        try:
            switching.direction = ibl.Direction.FORWARD
        except AttributeError:
            pass
        else:
            raise AssertionError('Direction must be derived from the model specification')
        model = ibl.InverseModel(ibl.Package.from_onnx(fixtures/'inverse.onnx', inverse))
        measured = ibl.InverseInput(); measured.setup = x.setup
        measured.spectra = [ibl.Spectrum('RBS', [1., 2., 3., 4.])]
        np.testing.assert_allclose(model.predict(measured).values, [10, 20])
        import torch
        class Forward(torch.nn.Module):
            def forward(self, values):
                return values * torch.tensor([[1., 2., 3., 4.]])
        original = Forward()
        exported = export_package(original, torch.ones(2, 1), metadata, root/'torch.ibm')
        assert original.training
        np.testing.assert_allclose(ibl.ForwardModel(exported).predict(x).spectra[0].counts,
                                   [100, 200, 300, 400])
        class Inverse(torch.nn.Module):
            def forward(self, values):
                total = values.sum(dim=1, keepdim=True)
                ones = torch.ones_like(total)
                return torch.cat((total, total*2, ones*.8, ones*.5, ones*.2, ones*.3), dim=1)
        inverse_export = export_package(Inverse(), torch.ones(2, 4), inverse, root/'inverse-torch.ibm')
        loaded_inverse = ibl.Package.open(root/'inverse-torch.ibm')
        assert isinstance(loaded_inverse.metadata.model, ibl.InverseModelMetadata)
        assert loaded_inverse.metadata.model.reference_setup.measurements[0].label == 'RBS'
        np.testing.assert_allclose(ibl.InverseModel(inverse_export).predict(measured).values, [10, 20])
        def multi_experiment(rbs_dose, nra_dose, reverse=False):
            value = experiment()
            rbs = value.setup.measurements[0]
            acquisition = ibl.Acquisition(); acquisition.particlesSr = rbs_dose
            rbs.acquisition = acquisition
            nra = ibl.Measurement(); nra.label = 'NRA'
            beam = ibl.Beam(); beam.particle = 'H'; beam.energy = 3000
            nra.beam = beam
            acquisition = ibl.Acquisition(); acquisition.particlesSr = nra_dose
            nra.acquisition = acquisition
            setup = ibl.ExperimentalSetup()
            setup.measurements = [nra, rbs] if reverse else [rbs, nra]
            value.setup = setup
            return value
        multi_ref = multi_experiment(1000, 2000)
        multi_request = multi_experiment(2000, 1000, reverse=True)
        multi_forward = ibl.ForwardModelMetadata(); multi_forward.reference_setup = multi_ref.setup
        schema = ibl.ParameterInputSchema(); schema.reference_sample = multi_ref.sample; schema.parameters = plan.parameters; multi_forward.input_preparation = schema

        multi_forward.output_spectra = ibl.SpectraSchema([ibl.SpectrumSpec('RBS', 4), ibl.SpectrumSpec('NRA', 3)])
        assert multi_forward.output_spectra.width() == 7 and multi_forward.output_spectra.offset('NRA') == 4
        multi_forward.output_preparation = [ibl.SpectrumProcessing('RBS', [ibl.ExposureScale(), ibl.Rebin()]),
                                        ibl.SpectrumProcessing('NRA', [ibl.ExposureScale(), ibl.Rebin()])]
        multi_forward.output_transform = [ibl.SpectrumTransform('NRA', ibl.TransformPipeline([ibl.MultiplyScale([.5])]))]
        multi_package = ibl.Package.from_onnx(fixtures/'forward_multi.onnx', ibl.ModelMetadata(multi_forward))
        multi_package.write(root/'multi-forward.ibm')
        predicted = ibl.ForwardModel(ibl.Package.open(root/'multi-forward.ibm')).predict(multi_request)
        assert [s.measurement for s in predicted.spectra] == ['RBS', 'NRA']
        np.testing.assert_allclose(predicted.spectra[0].counts, [200, 400, 600, 800])
        np.testing.assert_allclose(predicted.spectra[1].counts, [125, 150, 175])
        multi_inverse = ibl.InverseModelMetadata(); multi_inverse.reference_setup = multi_ref.setup
        multi_inverse.input_spectra = multi_forward.output_spectra
        multi_inverse.output_preparation = ibl.EdpSchema(['Si', 'O'], 1, True)
        multi_inverse.input_preparation = [ibl.SpectrumProcessing(label, [ibl.ExposureScale(), ibl.Rebin()]) for label in ['RBS', 'NRA']]
        multi_package = ibl.Package.from_onnx(fixtures/'inverse_multi.onnx', ibl.ModelMetadata(multi_inverse))
        multi_package.write(root/'multi-inverse.ibm')
        measured = ibl.InverseInput(); measured.setup = multi_request.setup
        measured.spectra = [ibl.Spectrum('NRA', [.5, 1, 1.5]), ibl.Spectrum('RBS', [2, 4, 6, 8])]
        np.testing.assert_allclose(ibl.InverseModel(ibl.Package.open(root/'multi-inverse.ibm')).predict(measured).values, [70, 140])
        scaling = ibl.ForwardModelMetadata(); scaling.reference_setup = x.setup
        schema = ibl.ParameterInputSchema(); schema.reference_sample = x.sample; schema.parameters = plan.parameters; scaling.input_preparation = schema
        scaling.output_spectra = forward.output_spectra
        scaling.input_transform = ibl.TransformPipeline([ibl.MinMaxScale([0], [200])])
        scaling.output_transform = [ibl.SpectrumTransform('RBS', ibl.TransformPipeline([ibl.MultiplyScale([1000])]))]
        scale_package = ibl.Package.from_onnx(fixtures/'forward.onnx', ibl.ModelMetadata(scaling))
        np.testing.assert_allclose(ibl.ForwardModel(scale_package).predict(x).spectra[0].counts, [500, 1000, 1500, 2000])
print('Independent Python API checks passed')
