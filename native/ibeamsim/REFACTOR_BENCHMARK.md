# Integral transport refactor benchmark

The baseline is the native engine at commit `276e59a`. Both versions used the same benchmark driver, MSVC Release builds, SRIM2003 stopping tables, 2.974 MeV protons, and 4,096 channels on a 64-core Threadripper PRO 5995WX. The throughput test used one native worker per fit, 128 candidates per batch, and five batches per fit in each timed run. Run medians are used where three runs were completed.

The five-layer NMC sample has five layers of 20,000 × 10¹⁵ atoms/cm² with varying concentrations. The thin and substrate samples have a nominal film thickness of 5,000 × 10¹⁵ atoms/cm² with thickness variation across candidates. The substrate sample adds 500,000 × 10¹⁵ atoms/cm² of aluminum. The repeated-layer workload changes thickness across 24 layers that all share one composition.

## Accuracy

Each row compares default adaptive transport with the pre-refactor engine at fixed 0.5 keV incident and outgoing steps for eight candidates. Relative L1 is the sum of absolute channel differences divided by the reference total counts. Values below are percentages over the full spectrum.

| Sample | Straggling | Old median / worst | Refactor median / worst |
|---|---|---:|---:|
| Five-layer NMC | Off | 0.0365 / 0.0397 | 0.0021 / 0.0022 |
| Five-layer NMC | Bohr | 0.0246 / 0.0248 | 0.0243 / 0.0247 |
| Five-layer NMC | Chu–Yang | 0.0246 / 0.0248 | 0.0241 / 0.0243 |
| Thin film | Off | 0.0738 / 0.0752 | 0.0031 / 0.0046 |
| Thin film | Bohr | 0.0278 / 0.0286 | 0.0272 / 0.0283 |
| Thin film | Chu–Yang | 0.0272 / 0.0283 | 0.0270 / 0.0281 |
| Film on aluminum | Off | 0.3330 / 0.3404 | 0.2639 / 0.2685 |
| Film on aluminum | Bohr | 0.1604 / 0.1613 | 0.1847 / 0.1863 |
| Film on aluminum | Chu–Yang | 0.1738 / 0.1742 | 0.1848 / 0.1862 |

These are Rutherford workloads. The native regression suite separately covers reaction kinematics, cross-section windows, cutoff clipping, foil and recoil transport, porosity, multiple scattering, parallel results, and material-table reuse. The figures are numerical comparisons with a finer step, without an experimental accuracy claim.

## Adaptive throughput

Values are aggregate spectra per second. Each parallel fit uses its own one-worker engine.

| Sample | Straggling | One fit, old → refactor | 64 fits, old → refactor |
|---|---|---:|---:|
| Five-layer NMC | Off | 3,303 → 3,520 (1.07×) | 92,802 → 94,622 (1.02×) |
| Five-layer NMC | Bohr | 1,833 → 2,443 (1.33×) | 61,316 → 69,013 (1.13×) |
| Five-layer NMC | Chu–Yang | 1,424 → 2,417 (1.70×) | 53,086 → 63,865 (1.20×) |
| Thin film | Off | 11,692 → 17,406 (1.49×) | 217,987 → 238,947 (1.10×) |
| Thin film | Bohr | 12,534 → 16,103 (1.28×) | 203,757 → 226,092 (1.11×) |
| Thin film | Chu–Yang | 7,265 → 11,229 (1.55×) | 185,929 → 233,368 (1.26×) |
| Film on aluminum | Off | 5,527 → 7,641 (1.38×) | 133,126 → 166,269 (1.25×) |
| Film on aluminum | Bohr | 3,973 → 6,582 (1.66×) | 109,507 → 149,037 (1.36×) |
| Film on aluminum | Chu–Yang | 2,527 → 4,354 (1.72×) | 106,448 → 147,134 (1.38×) |
| Repeated material | Off | 431 → 644 (1.49×) | 20,152 → 23,472 (1.16×) |
| Repeated material | Bohr | 326 → 550 (1.69×) | 11,724 → 18,961 (1.62×) |
| Repeated material | Chu–Yang | 367 → 545 (1.48×) | 12,488 → 19,080 (1.53×) |

### Combining adjacent identical materials

The table above measures the common integral kernel before combining adjacent
layers into a single outgoing range translation. A follow-up run used the
same layered sample and candidate count with the final grouped transport.

| Straggling | One fit, grouped | 64 fits, grouped |
|---|---:|---:|
| Off | 1,267 | 40,722 |
| Bohr | 916 | 30,787 |
| Chu–Yang | 891 | 30,214 |

For the 128 repeated-layer candidates, the largest relative L1 change from
grouping was 1.34 × 10⁻¹²% across the three straggling settings.
The final build also reproduced the original refactor's Chu–Yang spectra
bit for bit on the three other workloads.

### Fixed-step control

On the five-layer NMC sample with Chu–Yang straggling, a single-worker run
of 128 candidates at fixed 2 keV incoming and outgoing settings went from
4.34 to 427.93 spectra/s, a 98.6× speedup. Fixed-step outgoing transport in
the baseline used direct integration. The refactor uses the same range
integrals in both step modes. The fixed-step spectra changed by a median
relative L1 of 0.00104% and a maximum of 0.00194% against the baseline
at the same step. A separate one-batch adaptive check on the final build
went from 1,194 to 1,567 spectra/s (1.31×).

### Ordered R33 interpolation

The SigmaCalc proton-on-oxygen-16 table at 150° was evaluated over descending
0.25 keV bricks from 2950 to 1200 keV. Across five runs of approximately
3.15 million queries each, the median took 165 ms with binary searches
and 151 ms with per-stream hints (1.09× faster). The accumulated values
matched exactly. These timings cover cross-section evaluation alone.

The whole-spectrum follow-up uses the same adaptive Chu–Yang workloads,
128 candidates per fit, five batches per timed run, and either one or 64
concurrent single-worker fits. Both binaries use the current transport
kernel. The control calls the regular cross-section lookup and the second
binary calls the ordered lookup. The R33 cases use the 150° SigmaCalc
oxygen-16 table, with the aluminum-27 table added for the substrate.

Median whole-spectrum throughput over three paired runs, in spectra/s. All paired
count files were byte-identical with and without the ordered lookup.

| Workload | One fit, regular → cursor | 64 fits, regular → cursor |
|---|---:|---:|
| Five-layer NMC | 1,906 → 1,956 (+2.7%) | 65,017 → 66,379 (+2.1%) |
| Thin film | 16,333 → 16,266 (-0.4%) | 234,380 → 230,875 (-1.5%) |
| Film on aluminum | 4,354 → 5,250 (+20.6%) | 128,661 → 132,799 (+3.2%) |
| Repeated material | 792 → 815 (+3.0%) | 30,176 → 27,526 (-8.8%) |
| Five-layer NMC, Rutherford | 2,401 → 2,422 (+0.9%) | 79,044 → 77,827 (-1.5%) |

The one-worker substrate result varied across the short runs. At 50
batches per run (6,400 spectra), the three-run median was 5,393 spectra/s
with regular lookup and 5,398 spectra/s with the cursor (+0.1%).
The longer runs also produced byte-identical paired spectra.

## Gaussian cross-section weighting

The saved `isim/batt.isim` project uses SRIM, Chu–Yang electronic and
Bohr nuclear straggling, Amsel scattering, and its saved R33 selections.
On one worker, 32 warmed evaluations ran at 479.8 spectra/s in Fast and
44.8 spectra/s in Accurate (Gaussian). Fast counts matched the counts
from before the Accurate-path optimizations bit for bit.

| Zero-based channel or region | Fast counts | Accurate counts | Measured counts |
|---|---:|---:|---:|
| 800 | 1,548.12 | 1,548.28 | 1,552 |
| 800–900 | 52,330.27 | 52,330.17 | 51,398 |
| 2750 | 0.96 | 0.90 | 40 |

Over channels 800–900, the sum of absolute residuals increased from
2,902.42 to 2,944.95 counts. This project did not reproduce a substantial
reduction near channel 800 when switching to Accurate. An independent
quadrature test verified the yield, conditional mean, and variance of a
narrow resonance, and a separate test verified the physical Rutherford
ratio normalization.

### Gaussian Lookup on the same project

After one nominal warm-up per mode, the benchmark evaluated 32 candidates
on one worker. The varied batch changes the layer thicknesses by up to
5% in opposite directions and keeps beam, detector, composition and cross
sections fixed.

| Candidate batch | Fast spectra/s | Gaussian Analytic spectra/s | Gaussian Lookup spectra/s | Lookup speedup over Analytic |
|---|---:|---:|---:|---:|
| Repeated nominal candidate | 515.1 | 45.9 | 233.1 | 5.07× |
| Varied layer thicknesses | 507.0 | 47.3 | 172.1 | 3.64× |

The first nominal evaluation took about 22 ms with Gaussian Analytic
and 85 ms with a cold Gaussian Lookup cache. Over the varied batch,
the worst full-spectrum relative L1 difference against Gaussian
Analytic was 0.001234%. At channel 800 of the nominal spectrum,
Gaussian Analytic gave 1548.2826 counts and Gaussian Lookup gave
1548.2870 counts.

### Two-piece Gaussian straggling

On the saved `batt.isim`, one worker ran 16 warmed spectra for each setting.
All acquisition and sample settings were held fixed.

| Cross-section weighting | Gaussian spectra/s | Asymmetric Gaussian spectra/s |
|---|---:|---:|
| Fast | 449.2 | 124.0 |
| Gaussian Analytic | 41.0 | 23.8 |

With Fast weighting, Gaussian and asymmetric Gaussian gave 1548.12 and
1548.75 counts in channel 800, respectively, against 1552 measured.
The default Gaussian spectrum matched the pre-asymmetric implementation
bit for bit. Native tests verified the conditional moments, interval
response, and electronic low-energy tail through a foil.

## Adaptive fitting and bootstrap on batt.isim

The pre-refactor engine at `276e59a` and the current engine used the
same saved adaptive transport (12/32 keV caps), SRIM, Chu–Yang and nuclear
straggling, Amsel scattering, pileup, and R33 selections. Both used Fast
cross-section weighting and Gaussian straggling. The ARRDE comparison
used the saved fitting parameters and channel regions and limited each
trial to 2,048 evaluations on eight workers. The bootstrap check used the
saved simulated spectrum to generate the same seeded Poisson replicas
for both engines and limited each of 64 concurrent one-worker replicas
to 256 evaluations. These are short throughput checks, rather than a
replay of the full 100,000-evaluation fit or 10,000-evaluation replica
budget. Project calculation setup took about 1.1 seconds and was timed
outside both runs.

| Workload | Pre-refactor spectra/s | Current spectra/s | Change |
|---|---:|---:|---:|
| ARRDE fit, median of three runs | 2,059 | 2,296 | +11.5% |
| First bootstrap run | 1,532 | 1,567 | +2.3% |
| Bootstrap, mean of two subsequent runs | 15,757 | 19,592 | +24.3% |

The first short bootstrap took 10.70 seconds before and 10.45 seconds
after the refactor. The comparison did not isolate the first-run overhead.
In a separate one-worker forward check using identical perturbed fit
candidates, throughput rose from 476 to 541 spectra/s. With the current
engine, turning off Amsel or turning off pileup independently gave
620 spectra/s in either case. Those checks change the physics and measure
sensitivity to each component. The earlier 98.6× result measured a
fixed-step NMC workload where the baseline used direct outgoing stepping.
The baseline already used outgoing range integrals in adaptive mode.
