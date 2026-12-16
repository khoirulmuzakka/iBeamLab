# RBS generalization across layer counts

## Elemental-complexity benchmark

### Revised layerwise group sampler

`generate_layerwise_composition.py` implements the revised residual-allocation
scheme, with 500 four-layer samples at each of 2, 4, 6, 8, 10, 11, 12 and 13
active elements (4,000 samples). Membership stays fixed within a sample, but each
layer independently chooses group counts, assigns elements to roles, and samples
fractions. Counts are uniform over feasible tuples of 0--1 dominant, 1--5 major,
1--3 trace, and the remaining number of elements. Initial draws are uniform over
30--100%, 10--30%, and greater than zero but less than 1%, respectively.

When remaining elements exist, they receive the positive residual, split by
Dirichlet(1) weights. If the initial sum is at least one, the initial draws are
scaled to 90% and the remaining elements receive 10%. Without remaining elements,
the draws are normalized to one. The initial groups do not impose hard bounds
on final fractions. At K=2 the only feasible counts are one major and one trace,
with no dominant or remaining group. Original draws, roles, final fractions and
scaling flags are saved; verification reconstructs the exact allocation.

This changes the sampling distribution relative to training; it does not prove
that the samples lie outside the support of the random training sampler.
Thicknesses and acquisition times match the earlier four-layer setting-4 cases,
including pileup and live-time losses with no Poisson noise. Earlier balanced and
host-plus-trace datasets are retained for comparison.

```powershell
python3.11 examples/DataGeneration/test_generalization_layers/generate_layerwise_composition.py --workers 64
python3.11 examples/DataGeneration/test_generalization_layers/generate_layerwise_composition.py --verify-only
```

Outputs are in `generation_composition_layerwise_500/`. Section 8 of
`evaluate_generalization.ipynb` evaluates the stored data with batched ONNX
inference and reports relative L1, RMSLE and composition-heterogeneity diagnostics.

### Earlier balanced and shared-role sampler

`generate_composition.py` generates and verifies 500 four-layer samples for each
of 2, 4, 6, 8, 10, 11, 12 and 13 active elements in balanced and host-plus-trace
regimes. It uses acquisition setting 4, including pileup and live-time losses,
without Poisson noise. The two-element host-only baseline is identical between
regimes (8,000 records, 7,500 distinct inputs). Element membership is shared across
layers and paired between regimes; dominant/trace roles are shared across layers,
while concentrations vary independently. Thicknesses and acquisition times are
paired across all groups using the existing four-layer acquisition benchmark.

Balanced fractions have a final 1 at.% floor. For host-plus-trace mixtures,
the number of hosts is uniform over 2 through min(5, K-1), with each host at least
5 at.%; traces share a uniformly drawn 1--5 at.% per layer. Full sampling rules,
source checksums and reference settings are recorded in `protocol.json`.
This measures compositional complexity within the model's element vocabulary,
not exclusion of those combinations from random training generation.

```powershell
python3.11 examples/DataGeneration/test_generalization_layers/generate_composition.py --workers 64
python3.11 examples/DataGeneration/test_generalization_layers/generate_composition.py --verify-only
```

Data are saved to `generation_composition_500/REGIME/elements_KK/expected.npz`.
The archive format extends the acquisition benchmark with `active_mask`,
`dominant_mask`, `dominant_count`, and per-layer `trace_total`. The generator
supports `--resume` with matching provenance. Composition evaluation and plots
are appended to `examples/ibeamnet/evaluate/evaluate_generalization.ipynb`.

## Noise-free acquisition benchmark

`generate_acquisition.py` generates 500 samples for each of 1--8, 10, 13,
16 and 20 layers at four fixed settings `(PSr, offset keV, gain keV/channel)`:
`(1e10, -20, 3.0)`, `(1e11, -10, 2.5)`, `(1e12, 10, 2.0)`,
and `(1e13, 20, 1.5)`. It uses a fixed 200 nA singly charged beam and
5 msr solid angle. Real time is `PSr * e / (I * Omega)`; each sample has
an independently uniform 10--30% dead-time fraction, with live time equal
to real time times one minus that fraction. Composition, thickness and
dead-time draws are paired across the four settings at each layer count.
SIMNRA computes pileup-enabled expected counts without any Poisson draw.
The legacy composition and thickness sampling below is retained.

```powershell
python3.11 examples/DataGeneration/test_generalization_layers/generate_acquisition.py --workers 64
python3.11 examples/DataGeneration/test_generalization_layers/verify_acquisition.py
```

Outputs are in `generation_acquisition_500/setting_N/layers_LL/expected.npz`.
Each archive stores concatenated variable-length spectra (`counts`, `offsets`),
physical thicknesses, concentrations, element order, sample indices, calibration,
PSr and both acquisition times. Spectrum i is `counts[offsets[i]:offsets[i+1]]`.
`protocol.json` records reference checksum, sampler configuration and assumptions;
the completion summary records a checksum for every archive. `--resume` skips
completed cases only when the protocol matches. Existing legacy datasets and
their Poisson-based comparison notebook are preserved; that notebook does not
read this new archive format.

## Legacy Poisson benchmark

`generate.py` defaults to 1,000 samples each for **1-8, 10, 13, 16 and 20
layers**, stored in `generation_training_rules_1000/`. Independent uniform setup
ranges are particlesSr **[1e10, 1e12]**, linear calibration **[1.0, 3.0]
keV/channel**, and calibration offset **[-10, 10] keV**.

The training compound/shared-random/layerwise-random composition mixture and
concentration rules are retained. The training thickness sampler uses a shared
maximum layer count of 20 and an envelope range of 50,000-500,000. The total upper
envelope is `50000 + (layers - 1) / 19 * 450000`; exponential layer allocation
(growth ratio 1.6) and uniform draws within each layer envelope are unchanged. No extra
pure-element samples are generated. SIMNRA includes pileup; independent Poisson
noise is drawn afterward. Composition, setup and noise use separate reproducible
random streams.

Run from the repository root with the Python environment matching the extension:

```powershell
python3.11 examples/DataGeneration/test_generalization_layers/generate.py --extension-dir build/cuda/Release/bin
python3.11 examples/DataGeneration/test_generalization_layers/verify.py --extension-dir build/cuda/Release/bin
```

The base configuration is `../multilayer-generation.toml`. It supplies the
composition/thickness method, MTA setting, calculation mode, batch size and shard
size. Generation uses 64 persistent SIMNRA workers by default and the pileup-enabled
reference `xnra/Ref_RBS_LiCOFNaAlSiPSTiMnFeCoNiCuH.xnra`.

Use a new `--output` path for another run; existing case folders are refused.
`--layers`, `--samples`, `--workers`, `--seed`, `--particles-sr-range`,
`--calibration-linear-range`, `--calibration-offset-range` and
`--thickness-envelope-range` override defaults. The thickness upper envelope
is interpolated using the largest requested layer count, as in training.
`--validate-only` checks configuration and references without starting SIMNRA.
For example, the current default setup ranges can be given explicitly as:

```powershell
python3.11 examples/DataGeneration/test_generalization_layers/generate.py --extension-dir build/cuda/Release/bin --output NEW_OUTPUT --layers 1 2 3 4 5 6 7 8 10 13 16 20 --samples 1000 --particles-sr-range 1e10 1e12 --calibration-linear-range 1 3 --calibration-offset-range -10 10
```

Each generation contains `generalization-summary.json`, `verification.json`, and
one `layers_NN/` folder per system. Each case contains:

- `expected/`: native sharded SIMNRA expected counts, including pileup.
- `noisy/`: paired spectra with independent Poisson observations.
- `generation.resolved.json`: reference checksum, setup bounds and resolved settings.
- `sampling-summary.json` and a copy of the base TOML.

Read datasets with `ibeamlab.ibeamai.Dataset(path)`. The verifier streams paired rows,
checks identity, setup bounds, counts and aggregate Poisson statistics without
running SIMNRA again. Pass `--output` to verify another generation.

## Surrogate comparison

Open `compare_surrogate.ipynb` in a fresh kernel with an ONNX-enabled extension.
Set `GENERATION_PATH` to choose `generation_training_rules_1000/` (default),
another completed generation.
Layer counts, sample counts, setup bounds and dataset fingerprints are read from
the selected run. 

The notebook evaluates all samples by default in bounded batches through native
inference, using stored samples, exposure and calibration. Geometry is ignored
by using package geometry. An in-memory package copy adjusts rebin capacity and
coverage for recorded channels; weights, transforms and pileup time are preserved.

Results go into a timestamped `comparisons/` folder inside the selected generation.
Outputs include per-spectrum scores, summary statistics, distribution curves,
histograms with means and approximate ideal reduced chi-square silhouettes, and
spectrum overlays/residuals for seven score quantiles per layer count. Histograms
use focused x-axis limits with hidden-tail counts. Overlays and residuals are split
into groups of up to four layer systems per figure.

Scores use `sum((data-prediction)^2/(1+data))` on the expected-count ROI. Normalized
scores divide by valid-channel count, with no fitted-parameter correction. The
noise baseline uses the same ROI and denominator. The default valid-channel
threshold remains expected counts >=1.
