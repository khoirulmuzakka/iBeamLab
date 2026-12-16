"""Composition-distribution shift with independent per-layer roles and residual allocation."""
from pathlib import Path
from dataclasses import replace
import argparse,json,sys,time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
COUNTS=(2,4,6,8,10,11,12,13)

def composition_arrays(n,k,seed):
    membership=np.random.default_rng(np.random.SeedSequence([seed,4001]))
    permutations=np.array([membership.permutation(13) for _ in range(n)])
    rng=np.random.default_rng(np.random.SeedSequence([seed,k,4002]))
    feasible=[(a,b,c,k-a-b-c) for a in (0,1) for b in range(1,6)
              for c in range(1,4) if a+b+c<=k]
    concentration=np.zeros((n,4,13)); raw=np.zeros_like(concentration)
    remaining=np.zeros_like(concentration)
    roles=np.full((n,4,13),-1,dtype=np.int8)
    group_counts=np.zeros((n,4,4),dtype=np.int64)
    active=np.zeros((n,13),dtype=bool)
    for i in range(n):
        active[i,permutations[i,:k]]=True
        for layer in range(4):
            counts=feasible[int(rng.integers(len(feasible)))]
            group_counts[i,layer]=counts
            selected=rng.permutation(permutations[i,:k])
            start=0
            for group,size in enumerate(counts):
                indices=selected[start:start+size];start+=size
                roles[i,layer,indices]=group
                if group==0:raw[i,layer,indices]=rng.uniform(.3,1.,size)
                elif group==1:raw[i,layer,indices]=rng.uniform(.1,.3,size)
                elif group==2:raw[i,layer,indices]=rng.uniform(np.finfo(float).eps,.01,size)
                elif size:remaining[i,layer,indices]=rng.dirichlet(np.ones(size))
            total=raw[i,layer].sum()
            if counts[3]==0:
                concentration[i,layer]=raw[i,layer]/total
            elif total>=1:
                concentration[i,layer]=.9*raw[i,layer]/total+.1*remaining[i,layer]
            else:
                concentration[i,layer]=raw[i,layer]+(1-total)*remaining[i,layer]
    return dict(concentrations=concentration,raw_concentrations=raw,group_codes=roles,
        group_counts=group_counts,remaining_weights=remaining,active_mask=active,
        rescaled_to_90=(raw.sum(axis=2)>=1)&(group_counts[:,:,3]>0),
        normalized_without_remaining=group_counts[:,:,3]==0,
        dominant_count=group_counts[:,:,0],trace_total=(concentration*(roles==2)).sum(axis=2))

def verify(root):
    from generate_composition import checksum,save_json
    p=json.loads((root/'protocol.json').read_text());s=json.loads((root/'generation-summary.json').read_text())
    assert s['complete']; paired=None;total=0; stats=[]
    for k in COUNTS:
        key=f'layerwise_groups/elements_{k:02d}';path=root/key/'expected.npz'
        assert checksum(path)==s['cases'][key]['sha256']
        with np.load(path,allow_pickle=False) as a:d={key:a[key] for key in a.files}
        c=d['concentrations'];raw=d['raw_concentrations'];roles=d['group_codes'];gc=d['group_counts']
        assert c.shape==(500,4,13) and np.isfinite(c).all() and (c>=0).all()
        np.testing.assert_allclose(c.sum(axis=2),1,atol=1e-12)
        assert ((c>0).sum(axis=2)==k).all()
        np.testing.assert_array_equal(c>0,np.broadcast_to(d['active_mask'][:,None,:],c.shape))
        for group in range(4):np.testing.assert_array_equal((roles==group).sum(axis=2),gc[:,:,group])
        assert ((gc[:,:,0]>=0)&(gc[:,:,0]<=1)).all()
        assert ((gc[:,:,1]>=1)&(gc[:,:,1]<=5)).all()
        assert ((gc[:,:,2]>=1)&(gc[:,:,2]<=3)).all()
        assert (gc.sum(axis=2)==k).all()
        assert ((raw[roles==0]>=.3)&(raw[roles==0]<=1)).all()
        assert ((raw[roles==1]>=.1)&(raw[roles==1]<=.3)).all()
        assert ((raw[roles==2]>0)&(raw[roles==2]<.01)).all()
        sums=raw.sum(axis=2);nr=gc[:,:,3]>0
        scale=np.where(nr,np.where(sums>=1,.9/sums,1),1/sums)
        residual=np.where(nr,np.where(sums>=1,.1,1-sums),0)
        np.testing.assert_allclose(c,raw*scale[:,:,None]+d['remaining_weights']*residual[:,:,None],atol=1e-12)
        np.testing.assert_allclose(d['live_time'],d['real_time']*(1-d['dead_fraction']))
        for key,value in p['acquisition'].items():assert float(d[key])==value
        values=[d[key] for key in ('thicknesses','live_time','dead_fraction','sample_index')]
        if paired is None:paired=values
        else:
            for a,b in zip(paired,values):np.testing.assert_array_equal(a,b)
        assert d['offsets'][0]==0 and len(d['offsets'])==501 and d['offsets'][-1]==len(d['counts'])
        assert (np.diff(d['offsets'])>0).all() and np.isfinite(d['counts']).all() and (d['counts']>=0).all()
        assert (np.add.reduceat(d['counts'],d['offsets'][:-1])>0).all()
        stats.append(dict(active_elements=k,mean_effective_elements=float((1/(c*c).sum(axis=2)).mean()),
            mean_largest_fraction=float(c.max(axis=2).mean()),
            fraction_layers_rescaled_to_90=float(d['rescaled_to_90'].mean()),
            fraction_samples_with_changed_roles=float(np.any(roles[:,1:]!=roles[:,:1],axis=(1,2)).mean())))
        total+=500
    report=dict(complete=True,verified_spectra=total,exact_allocation_verified=True,
        paired_thickness_and_acquisition=True,checksums_verified=True,composition_statistics=stats)
    save_json(root/'verification.json',report);print(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'generation_composition_layerwise_500')
    p.add_argument('--extension-dir',type=Path,default=ROOT/'build/cuda/Release/bin')
    p.add_argument('--workers',type=int,default=64);p.add_argument('--seed',type=int,default=53)
    p.add_argument('--resume',action='store_true');p.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    from generate_composition import checksum,save_json
    if args.verify_only:verify(args.output);return
    if not 1<=args.workers<=256 or args.seed<0:p.error('Invalid workers or seed')
    sys.path[:0]=[str(ROOT),str(args.extension_dir.resolve())]
    import ibeamlab as ibl
    from examples.DataGeneration.configuration import load_configuration
    source=HERE/'generation_acquisition_500/setting_4/layers_04/expected.npz'
    with np.load(source,allow_pickle=False) as a:
        shared={name:a[name] for name in ('thicknesses','elements','live_time','dead_fraction','sample_index')}
        acq={name:float(a[name]) for name in ('particles_sr','calibration_offset','calibration_linear','real_time')}
    base=load_configuration(HERE.parent/'multilayer-generation.toml')
    reference=ROOT/'xnra/Ref_RBS_LiCOFNaAlSiPSTiMnFeCoNiCuH.xnra'
    protocol=dict(format='ibeamlab.layerwise-composition.npz.v1',samples=500,layers=4,
        active_elements=COUNTS,regimes=['layerwise_groups'],seed=args.seed,acquisition=acq,
        current_ampere=200e-9,solid_angle_sr=.005,poisson_noise=False,pileup=True,
        source_acquisition_sha256=checksum(source),configuration=base.resolved(),reference_sha256=checksum(reference),
        groups=['dominant','major','trace','remaining'],
        group_counts='Uniform over all tuples: dominant 0..1, major 1..5, trace 1..3, remaining K-sum >=0',
        raw_fraction_bounds=dict(dominant=[.3,1.],major=[.1,.3],trace=[0,.01]),
        membership='Nested random subsets shared across layers; roles and fractions independent per layer',
        allocation='If remaining>0 and sum<1, allocate residual using Dirichlet(1); if sum>=1, scale drawn fractions to .9 and give .1 to remaining; without remaining, normalize drawn fractions to 1',
        interpretation='Groups describe initial sampling roles, not guaranteed final concentration bounds; shifted sampling distribution, not proven outside training support')
    protocol=json.loads(json.dumps(protocol));args.output.mkdir(parents=True,exist_ok=True)
    pp=args.output/'protocol.json';sp=args.output/'generation-summary.json'
    if pp.exists():
        if not args.resume or json.loads(pp.read_text())!=protocol:raise ValueError('Use new output or matching --resume')
    else:save_json(pp,protocol)
    status=json.loads(sp.read_text()) if args.resume and sp.exists() else dict(complete=False,cases={})
    m=next(m for m in base.setup.measurements if m.label=='RBS')
    m=replace(m,detector=replace(m.detector,calibration_linear=acq['calibration_linear'],calibration_offset=acq['calibration_offset']))
    start=time.perf_counter()
    try:
        with ibl.ibeamsim.SimnraSimulator([ibl.ibeamsim.SimnraMethod('RBS',reference,m.beam.particle)],workers=args.workers,
            multithreaded_apartment=base.multithreaded_apartment,fast_calculation=base.fast_calculation) as simulator:
            for k in COUNTS:
                key=f'layerwise_groups/elements_{k:02d}'
                if status['cases'].get(key,{}).get('complete'):continue
                arrays=composition_arrays(500,k,args.seed);counts=[]
                for first in range(0,500,args.workers):
                    experiments=[]
                    for i in range(first,min(first+args.workers,500)):
                        sample=ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(float(t),dict(zip(shared['elements'].tolist(),c)))
                            for t,c in zip(shared['thicknesses'][i],arrays['concentrations'][i])])
                        measurement=replace(m,acquisition=ibl.ibeamcore.Acquisition(acq['particles_sr'],acq['real_time'],float(shared['live_time'][i])))
                        experiments.append(ibl.ibeamcore.Experiment(sample,ibl.ibeamcore.ExperimentalSetup([measurement])))
                    results=simulator.simulate_batch(experiments);assert len(results)==len(experiments)
                    for result in results:
                        if result.failed:raise RuntimeError(str(result.failure))
                        y=np.array(result['RBS'].counts,dtype=float)
                        assert np.isfinite(y).all() and (y>=0).all() and y.sum()>0
                        counts.append(y)
                    print(f'{key}: {len(counts)}/500',flush=True)
                folder=args.output/key;folder.mkdir(parents=True,exist_ok=True);path=folder/'expected.npz'
                np.savez_compressed(path,counts=np.concatenate(counts),offsets=np.r_[0,np.cumsum([len(y) for y in counts])],
                                    **shared,**arrays,**acq)
                status['cases'][key]=dict(complete=True,accepted=500,sha256=checksum(path));save_json(sp,status)
        status.update(complete=True,accepted=sum(c['accepted'] for c in status['cases'].values()))
    finally:status['elapsed_seconds_this_run']=time.perf_counter()-start;save_json(sp,status)
    verify(args.output)

if __name__=='__main__':main()
