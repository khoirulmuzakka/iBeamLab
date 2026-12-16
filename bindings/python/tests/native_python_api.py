"""End-to-end checks against the new extension, never the legacy package."""
import sys
from pathlib import Path
import tempfile
import numpy as np
sys.path.insert(0, str(Path(sys.argv[1])))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ibeamlab import native as ibl
from ibeamlab.ibeamai import export_package
from ibeamlab.ibeamsim import load_project, load_transport_settings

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
        'folder = "../physics_data/cross_sections"', 'folder = "cross_sections"',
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
    copper_project.write_text(project_text.replace(
        '[calculation.stopping]', selection.replace('energy_max_kev = 1900.0',
                                                     'energy_max_kev = 1950.0') + '[calculation.stopping]'),
        encoding='utf-8')
    try:
        load_project(copper_project)
    except RuntimeError as error:
        assert 'overlapping incoming-energy ranges' in str(error)
    else:
        raise AssertionError('overlapping Rutherford and R33 selections were accepted')

    project = root / 'transport.isim'
    project.write_text(
        'format = "ibeamsim.project"\nformat_version = 1\n'
        '[calculation.transport]\nincident_step_kev = 5.0\n'
        'outgoing_step_kev = 20.0\ncutoff_kev = 2500.0\nmethod = "direct"\n',
        encoding='ascii',
    )
    loaded_transport = load_transport_settings(project)
    assert loaded_transport.incidentStepKeV == 5 and loaded_transport.outgoingStepKeV == 20
    assert loaded_transport.cutoffKeV == 2500 and not loaded_transport.useRangeTransport
    stopped_spectrum = ibl.IBeamSimulator(loaded_transport).simulate(x)
    assert stopped_spectrum.failure is None and not any(stopped_spectrum.spectra[0].counts)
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
    settings.channels = 4096
    rutherford = ibl.IBeamSimulator(settings)
    upper_table = root / 'silicon-high.r33'
    upper_table.write_text(ratio_table.replace('1000, 0, 1, 0\n3000 0 3 0',
                                               '3000 0 4 0\n3400 0 4 0'), encoding='ascii')
    settings.crossSection = ibl.R33CrossSection([r33, upper_table])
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
    transport.crossSection = ibl.R33CrossSection([upper_table, r33])
    transport.incidentStepKeV = 100.0
    transport.outgoingStepKeV = 100.0
    transport.useRangeTransport = False
    transport.stopping = ibl.ElementalStoppingPower(
        [ibl.ElementStoppingTable(ibl.Ion('1H'), 'Si', [
            ibl.StoppingPoint(0, ibl.StoppingPower(1)),
            ibl.StoppingPoint(4000, ibl.StoppingPower(1)),
        ])], 'constant stopping',
    )
    split = ibl.IBeamSimulator(transport).simulate(at_energy(3050))
    assert split.failure is None
    np.testing.assert_allclose(sum(split.spectra[0].counts), 350.0)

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
    nra.includeElastic = False
    nra.crossSection = ibl.R33CrossSection([reaction_file])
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
    nra.crossSection = ibl.R33CrossSection([old_selection, new_selection])
    combined = ibl.IBeamSimulator(nra).simulate(reaction)
    assert combined.failure is None
    np.testing.assert_allclose(combined.spectra[0].counts, 2 * line.spectra[0].counts_array)
    nra.crossSection = ibl.R33CrossSection([reaction_file])

    nra.stopping = ibl.ElementalStoppingPower([
        ibl.ElementStoppingTable(ibl.Ion(p), 'N', [
            ibl.StoppingPoint(0, ibl.StoppingPower(0)),
            ibl.StoppingPoint(20000, ibl.StoppingPower(0)),
        ]) for p in ('2H', '4He')
    ], 'zero mean stopping')
    nra.straggling = ibl.StragglingModel.bohr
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
        nra.straggling, nra.stragglingCorrections = model, correction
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
