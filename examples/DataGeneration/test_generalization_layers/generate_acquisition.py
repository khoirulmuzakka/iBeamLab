"""Generate paired, noise-free SIMNRA acquisition benchmarks with pileup."""
import argparse
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import sys
import time
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SETTINGS = ((1e10, -20., 3.), (1e11, -10., 2.5),
            (1e12, 10., 2.), (1e13, 20., 1.5))
LAYERS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 13, 16, 20)


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extension-dir', type=Path, default=ROOT/'build/cuda/Release/bin')
    p.add_argument('--output', type=Path, default=HERE/'generation_acquisition_500')
    p.add_argument('--samples', type=int, default=500)
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--seed', type=int, default=31)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.samples < 1 or not 1 <= args.workers <= 256:
        p.error('Require positive samples and workers in 1..256')
    sys.path[:0] = [str(ROOT), str(args.extension_dir.resolve())]
    import numpy as np
    import ibeamlab as ibl
    from examples.DataGeneration.configuration import load_configuration
    base = load_configuration(HERE.parent/'multilayer-generation.toml')
    reference = ROOT/'xnra/Ref_RBS_LiCOFNaAlSiPSTiMnFeCoNiCuH.xnra'
    flags = [(n.text or '').strip().lower() for n in ET.parse(reference).getroot().iter()
             if n.tag.split('}')[-1].lower() == 'pileup']
    if flags != ['true']:
        raise ValueError('Reference must enable pileup')
    cfg = replace(base, maximum_layers=20, mixed_samples=args.samples, pure_samples=0,
                  seed=args.seed, thickness=replace(base.thickness,
                  minimum_total=50000., maximum_total=500000.))
    settings = [dict(particles_sr=psr, calibration_offset=offset,
                    calibration_linear=gain, real_time=psr*1.602176634e-19/(200e-9*.005))
                for psr, offset, gain in SETTINGS]
    protocol = dict(format='ibeamlab.acquisition-benchmark.npz.v1', samples=args.samples,
        layers=LAYERS, seed=args.seed, settings=settings, current_ampere=200e-9,
        solid_angle_sr=.005, dead_fraction_bounds=[.1,.3], poisson_noise=False,
        pileup=True, paired_samples_across_settings=True,
        reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
        configuration=cfg.resolved(), fast_calculation=base.fast_calculation)
    # JSON canonicalization makes resumed runs reject mismatched protocols.
    protocol = json.loads(json.dumps(protocol))
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output/'protocol.json'
    if protocol_path.exists():
        if not args.resume or json.loads(protocol_path.read_text()) != protocol:
            raise ValueError('Output exists; use --resume with an identical protocol')
    else:
        save_json(protocol_path, protocol)
    status_path = args.output/'generation-summary.json'
    status = json.loads(status_path.read_text()) if args.resume and status_path.exists() else dict(complete=False, cases={})
    start = time.perf_counter()
    measurement = next(m for m in base.setup.measurements if m.label == 'RBS')
    method = ibl.ibeamsim.SimnraMethod('RBS', reference, measurement.beam.particle)
    try:
        with ibl.ibeamsim.SimnraSimulator([method], workers=args.workers,
                multithreaded_apartment=base.multithreaded_apartment,
                fast_calculation=base.fast_calculation) as simulator:
            for layers in LAYERS:
                _, batch = cfg.rows(layers)
                dead = np.random.default_rng(np.random.SeedSequence([args.seed,layers,2003])).uniform(.1,.3,args.samples)
                samples = [ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(float(t), dict(zip(cfg.elements, c)))
                    for t,c in zip(batch.thicknesses[i], batch.concentrations[i])])
                    for i in range(args.samples)]
                for setting, setup in enumerate(settings, 1):
                    key = f'setting_{setting}/layers_{layers:02d}'
                    folder = args.output/key
                    if status['cases'].get(key, {}).get('complete'):
                        continue
                    folder.mkdir(parents=True, exist_ok=True)
                    live = setup['real_time']*(1-dead)
                    experiments = [ibl.ibeamcore.Experiment(sample, ibl.ibeamcore.ExperimentalSetup([replace(measurement,
                        detector=replace(measurement.detector, calibration_linear=setup['calibration_linear'],
                            calibration_offset=setup['calibration_offset']),
                        acquisition=ibl.ibeamcore.Acquisition(setup['particles_sr'],setup['real_time'],float(live[i])))]))
                        for i,sample in enumerate(samples)]
                    counts = []
                    for first in range(0,args.samples,args.workers):
                        results = simulator.simulate_batch(experiments[first:first+args.workers])
                        if len(results) != len(experiments[first:first+args.workers]):
                            raise RuntimeError('Incomplete SIMNRA batch')
                        for result in results:
                            if result.failed:
                                raise RuntimeError(str(result.failure))
                            y = np.array(result['RBS'].counts, dtype=np.float64)
                            if not np.isfinite(y).all() or (y<0).any() or y.sum()<=0:
                                raise ValueError('Invalid SIMNRA counts')
                            counts.append(y)
                        print(f'{key}: {len(counts)}/{args.samples}', flush=True)
                    lengths = np.array([len(y) for y in counts])
                    np.savez_compressed(folder/'expected.npz',
                        counts=np.concatenate(counts), offsets=np.r_[0,np.cumsum(lengths)],
                        thicknesses=batch.thicknesses, concentrations=batch.concentrations,
                        elements=np.array(list(cfg.elements)), live_time=live, dead_fraction=dead,
                        sample_index=np.arange(args.samples), **setup)
                    save_json(folder/'sampling-summary.json',batch.report)
                    status['cases'][key] = dict(complete=True,accepted=len(counts),
                        sha256=hashlib.sha256((folder/'expected.npz').read_bytes()).hexdigest())
                    save_json(status_path,status)
        status['complete'] = True
        status['accepted'] = sum(c['accepted'] for c in status['cases'].values())
    finally:
        status['elapsed_seconds_this_run'] = time.perf_counter()-start
        save_json(status_path,status)


if __name__ == '__main__':
    main()
