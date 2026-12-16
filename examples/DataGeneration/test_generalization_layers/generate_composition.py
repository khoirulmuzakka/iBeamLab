"""Generate and verify noise-free SIMNRA benchmarks of elemental complexity."""
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COUNTS = (2,4,6,8,10,11,12,13)
REGIMES = ('balanced','host_trace')


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path,value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def composition_arrays(n,k,regime,seed):
    # Nested memberships across K, paired between regimes; uniform subsets.
    membership_rng = np.random.default_rng(np.random.SeedSequence([seed,3001]))
    permutations = np.array([membership_rng.permutation(13) for _ in range(n)])
    rng = np.random.default_rng(np.random.SeedSequence([seed,k,3002]))
    active = np.zeros((n,13),dtype=bool)
    dominant = np.zeros_like(active)
    concentrations = np.zeros((n,4,13))
    trace_total = np.zeros((n,4))
    dominant_count = np.zeros(n,dtype=np.int64)
    for i in range(n):
        selected = permutations[i,:k]
        active[i,selected] = True
        if regime == 'balanced' or k == 2:
            # Lower bound is imposed after normalization, not on raw weights.
            values = .01+(1-.01*k)*rng.dirichlet(np.full(k,2.),size=4)
            concentrations[i][:,selected] = values
            if regime == 'host_trace':
                dominant[i,selected] = True
                dominant_count[i] = k
        else:
            d = int(rng.integers(2,min(5,k-1)+1))
            dominant_count[i] = d
            # Conditional on the active set, this is a uniform dominant subset.
            host,trace = selected[:d],selected[d:]
            dominant[i,host] = True
            fraction = rng.uniform(.01,.05,size=4)
            trace_total[i] = fraction
            host_values = .05+(1-fraction[:,None]-.05*d)*rng.dirichlet(np.full(d,2.),size=4)
            trace_values = fraction[:,None]*rng.dirichlet(np.ones(k-d),size=4)
            concentrations[i][:,host] = host_values
            concentrations[i][:,trace] = trace_values
    return dict(concentrations=concentrations,active_mask=active,
                dominant_mask=dominant,dominant_count=dominant_count,trace_total=trace_total)


def verify(root):
    protocol = json.loads((root/'protocol.json').read_text())
    summary = json.loads((root/'generation-summary.json').read_text())
    assert summary['complete']
    paired = None
    memberships = {}
    baseline = None
    total = 0
    for regime in REGIMES:
        for k in COUNTS:
            key = f'{regime}/elements_{k:02d}'
            path = root/key/'expected.npz'
            assert checksum(path) == summary['cases'][key]['sha256']
            with np.load(path,allow_pickle=False) as a:
                d = {name:a[name] for name in a.files}
            n = protocol['samples']
            c = d['concentrations']
            assert c.shape == (n,4,13) and np.isfinite(c).all() and (c>=0).all()
            np.testing.assert_allclose(c.sum(axis=2),1,atol=1e-12)
            assert ((c>0).sum(axis=2)==k).all()
            assert np.array_equal(c>0,np.broadcast_to(d['active_mask'][:,None,:],c.shape))
            if regime == 'balanced':
                assert (c[c>0]>=.01-1e-12).all()
                memberships[k] = d['active_mask']
                if k == 2: baseline = c
            else:
                np.testing.assert_array_equal(memberships[k],d['active_mask'])
                if k == 2:
                    np.testing.assert_array_equal(c,baseline)
                    assert (d['dominant_count']==2).all() and (d['trace_total']==0).all()
                else:
                    assert ((d['dominant_count']>=2)&(d['dominant_count']<=min(5,k-1))).all()
                    dm = np.broadcast_to(d['dominant_mask'][:,None,:],c.shape)
                    assert (c[dm]>=.05-1e-12).all()
                    trace = (c*np.logical_and(~dm,c>0)).sum(axis=2)
                    np.testing.assert_allclose(trace,d['trace_total'])
                    assert ((trace>=.01-1e-12)&(trace<=.05+1e-12)).all()
            assert ((d['dead_fraction']>=.1)&(d['dead_fraction']<=.3)).all()
            np.testing.assert_allclose(d['live_time'],d['real_time']*(1-d['dead_fraction']))
            for name,value in protocol['acquisition'].items():
                assert float(d[name]) == value
            values = [d[name] for name in ('thicknesses','live_time','dead_fraction','sample_index')]
            if paired is None: paired = values
            else:
                for a,b in zip(paired,values): np.testing.assert_array_equal(a,b)
            assert d['offsets'][0]==0 and d['offsets'][-1]==len(d['counts'])
            assert len(d['offsets'])==n+1 and (np.diff(d['offsets'])>0).all()
            assert np.isfinite(d['counts']).all() and (d['counts']>=0).all()
            assert (np.add.reduceat(d['counts'],d['offsets'][:-1])>0).all()
            total += n
    report = dict(complete=True,verified_spectra=total,composition_rules_verified=True,
        paired_thicknesses_and_times=True,paired_element_membership=True,checksums_verified=True)
    save_json(root/'verification.json',report)
    print(json.dumps(report,indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'generation_composition_500')
    p.add_argument('--extension-dir',type=Path,default=ROOT/'build/cuda/Release/bin')
    p.add_argument('--workers',type=int,default=64)
    p.add_argument('--seed',type=int,default=47)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--verify-only',action='store_true')
    args = p.parse_args()
    if args.verify_only:
        verify(args.output)
        return
    if not 1<=args.workers<=256 or args.seed<0: p.error('Invalid workers or seed')
    sys.path[:0] = [str(ROOT),str(args.extension_dir.resolve())]
    import ibeamlab as ibl
    from examples.DataGeneration.configuration import load_configuration
    source = HERE/'generation_acquisition_500/setting_4/layers_04/expected.npz'
    with np.load(source,allow_pickle=False) as a:
        shared = {name:a[name] for name in ('thicknesses','elements','live_time','dead_fraction','sample_index')}
        acquisition = {name:float(a[name]) for name in ('particles_sr','calibration_offset','calibration_linear','real_time')}
    n = len(shared['sample_index'])
    assert n==500 and shared['thicknesses'].shape==(n,4)
    base = load_configuration(HERE.parent/'multilayer-generation.toml')
    reference = ROOT/'xnra/Ref_RBS_LiCOFNaAlSiPSTiMnFeCoNiCuH.xnra'
    tags = [(x.text or '').strip().lower() for x in ET.parse(reference).getroot().iter()
            if x.tag.split('}')[-1].lower() in ('pileup','livetime')]
    assert tags.count('true')==2
    protocol = dict(format='ibeamlab.composition-benchmark.npz.v1',samples=n,layers=4,
        active_elements=COUNTS,regimes=REGIMES,seed=args.seed,acquisition=acquisition,
        current_ampere=200e-9,solid_angle_sr=.005,dead_fraction_bounds=[.1,.3],
        poisson_noise=False,pileup=True,source_acquisition_sha256=checksum(source),
        reference_sha256=checksum(reference),configuration=base.resolved(),
        balanced='0.01 + (1-0.01*K)*Dirichlet(alpha=2)',
        host_trace=dict(dominant_count='Uniform integers 2..min(5,K-1)',
            dominant_per_element_minimum=.05,trace_total_bounds=[.01,.05],
            host_allocation='0.05 + (1-trace_total-0.05*D)*Dirichlet(alpha=2)',
            trace_allocation='trace_total*Dirichlet(alpha=1)',
            two_element_baseline='Identical to balanced K=2, with two hosts and no traces'),
        membership='Uniform nested subsets shared across layers and regimes',
        concentrations='Independent between layers conditional on shared membership and roles',
        thickness_and_acquisition='Paired across every group; inherited four-layer generalization draws')
    protocol = json.loads(json.dumps(protocol))
    args.output.mkdir(parents=True,exist_ok=True)
    pp = args.output/'protocol.json'
    if pp.exists():
        if not args.resume or json.loads(pp.read_text())!=protocol:
            raise ValueError('Output exists; --resume requires identical protocol')
    else: save_json(pp,protocol)
    sp = args.output/'generation-summary.json'
    status = json.loads(sp.read_text()) if args.resume and sp.exists() else dict(complete=False,cases={})
    measurement = next(m for m in base.setup.measurements if m.label=='RBS')
    measurement = replace(measurement,detector=replace(measurement.detector,
        calibration_offset=acquisition['calibration_offset'],calibration_linear=acquisition['calibration_linear']))
    method = ibl.ibeamsim.SimnraMethod('RBS',reference,measurement.beam.particle)
    start = time.perf_counter()
    try:
        with ibl.ibeamsim.SimnraSimulator([method],workers=args.workers,
            multithreaded_apartment=base.multithreaded_apartment,fast_calculation=base.fast_calculation) as simulator:
            for regime in REGIMES:
                for k in COUNTS:
                    key = f'{regime}/elements_{k:02d}'
                    if status['cases'].get(key,{}).get('complete'): continue
                    arrays = composition_arrays(n,k,regime,args.seed)
                    counts = []
                    for first in range(0,n,args.workers):
                        experiments = []
                        for i in range(first,min(first+args.workers,n)):
                            sample = ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(float(t),dict(zip(shared['elements'].tolist(),c)))
                                for t,c in zip(shared['thicknesses'][i],arrays['concentrations'][i])])
                            m = replace(measurement,acquisition=ibl.ibeamcore.Acquisition(acquisition['particles_sr'],
                                acquisition['real_time'],float(shared['live_time'][i])))
                            experiments.append(ibl.ibeamcore.Experiment(sample,ibl.ibeamcore.ExperimentalSetup([m])))
                        results = simulator.simulate_batch(experiments)
                        assert len(results)==len(experiments)
                        for result in results:
                            if result.failed: raise RuntimeError(str(result.failure))
                            y = np.array(result['RBS'].counts,dtype=np.float64)
                            assert np.isfinite(y).all() and (y>=0).all() and y.sum()>0
                            counts.append(y)
                        print(f'{key}: {len(counts)}/{n}',flush=True)
                    folder = args.output/key
                    folder.mkdir(parents=True,exist_ok=True)
                    path = folder/'expected.npz'
                    np.savez_compressed(path,counts=np.concatenate(counts),
                        offsets=np.r_[0,np.cumsum([len(y) for y in counts])],
                        **shared,**arrays,**acquisition)
                    status['cases'][key] = dict(complete=True,accepted=n,sha256=checksum(path))
                    save_json(sp,status)
        status.update(complete=True,accepted=sum(c['accepted'] for c in status['cases'].values()))
    finally:
        status['elapsed_seconds_this_run'] = time.perf_counter()-start
        save_json(sp,status)
    verify(args.output)


if __name__=='__main__':
    main()
