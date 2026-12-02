"""Verify all noise-free acquisition benchmark files, pairing, and physical times."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path, nargs='?',
        default=Path(__file__).resolve().parent/'generation_acquisition_500')
    root = p.parse_args().output
    protocol = json.loads((root/'protocol.json').read_text())
    status = json.loads((root/'generation-summary.json').read_text())
    assert status['complete'], 'Generation incomplete'
    total = 0
    for layers in protocol['layers']:
        baseline = None
        for setting, setup in enumerate(protocol['settings'],1):
            key = f'setting_{setting}/layers_{layers:02d}'
            path = root/key/'expected.npz'
            assert hashlib.sha256(path.read_bytes()).hexdigest() == status['cases'][key]['sha256']
            with np.load(path,allow_pickle=False) as d:
                n = protocol['samples']
                assert d['thicknesses'].shape == (n,layers)
                assert d['concentrations'].shape == (n,layers,len(d['elements']))
                np.testing.assert_allclose(d['concentrations'].sum(axis=2),1,atol=1e-12)
                assert (d['thicknesses'] >= 0).all()
                assert len(d['offsets']) == n+1 and d['offsets'][0] == 0
                assert d['offsets'][-1] == len(d['counts']) and (np.diff(d['offsets'])>0).all()
                assert np.isfinite(d['counts']).all() and (d['counts']>=0).all()
                assert (np.add.reduceat(d['counts'],d['offsets'][:-1])>0).all()
                assert ((d['dead_fraction']>=.1)&(d['dead_fraction']<=.3)).all()
                for name,value in setup.items():
                    assert float(d[name]) == value
                np.testing.assert_allclose(d['live_time'],d['real_time']*(1-d['dead_fraction']))
                np.testing.assert_allclose(float(d['particles_sr']),
                    protocol['current_ampere']*float(d['real_time'])/1.602176634e-19*protocol['solid_angle_sr'])
                paired = [d[name].copy() for name in ('thicknesses','concentrations','dead_fraction','sample_index')]
                if baseline is None:
                    baseline = paired
                else:
                    for a,b in zip(baseline,paired):
                        np.testing.assert_array_equal(a,b)
                total += n
    assert total == protocol['samples']*len(protocol['layers'])*len(protocol['settings'])
    report = dict(complete=True, verified_spectra=total, paired=True,
                  finite_nonnegative_counts=True, acquisition_times_verified=True,
                  checksums_verified=True, poisson_noise=False)
    (root/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
