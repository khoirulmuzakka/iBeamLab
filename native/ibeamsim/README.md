# iBeamSim

iBeamSim is the headless RBS and ERDA simulation engine. It uses the shared
sample types, isotope database, and pileup model in `native/ibeamcore/`. The
standalone build needs a C++20 compiler and CMake 3.24 or newer.

```sh
cmake -S native/ibeamsim -B build/ibeamsim
cmake --build build/ibeamsim --config Release
ctest --test-dir build/ibeamsim -C Release --output-on-failure
```

In a standalone consumer, add this directory with `add_subdirectory` and link
`ibeamsim::engine`. Include `<ibeamsim/engine.h>` to use
`ibeamsim::IBeamEngine`. The engine accepts caller-owned output
buffers for native parallel batches.

Batch workers claim candidates independently and write to their assigned
result slots. Each worker reuses its transport and detector scratch buffers.
The engine evaluates active isotope and reaction branches for each brick
and skips outgoing transport for zero-yield contributions. A measurement's
channel-based pileup runs once after all its contributions are accumulated.

Adaptive outgoing transport can reuse an integral of `G / S^3` alongside the
range integral of `1 / S`. Reaction products use tables indexed by moving ion
and traversed layer. Ejectiles from exothermic reactions can use a grid above
the incident beam energy. Higher-energy branches extend the grid in 128 keV
blocks and reuse its integrated prefix. If an extension exceeds the stopping
data or grid limit, direct transport covers that path and the existing grid
remains available. Elemental stopping providers build grids by mixing cached,
immutable elemental grid blocks.

The point-response lookup integrates channels within 5.5 standard
deviations of each contribution, omitting at most about 3.8e-8 of its
Gaussian area. Analytic evaluation and dynamic channel sizing keep their
eight-standard-deviation extent.

To benchmark five 20,000-unit NMC layers, configure the
standalone build with `-DIBEAMSIM_BUILD_BENCHMARK=ON` and run the benchmark
from the repository root.

```sh
ibeamsim_batch_benchmark builtin bohr adaptive 10 120 adaptive-counts.bin
ibeamsim_batch_benchmark builtin bohr fixed 10 120 fixed-counts.bin
```

The benchmark accepts `none`, `bohr`, `chu`, and `chu_yang`. It reports
the channel count range and writes native float64 counts in candidate order.
The optional arguments after the output path set the number of parallel
batches, channel count, energy step in keV (or `default`), workload
(`nmc`, `thin`, `substrate`, or `repeated`), and number of batches
per engine. An explicit fixed step applies to both transport settings.
The [refactor benchmark](REFACTOR_BENCHMARK.md) records the before-and-after
throughput and the comparison with fine-step spectra.

The engine sizes each measurement from the highest detector response energy
and its calibration when `CalculationSettings::channels` is zero. Set a
positive count for a fixed acquisition window, such as a measured spectrum
used for fitting.

## Batch results

Each result owns the areal depth measured along the surface normal reached by the incident beam
in each measurement, in units of 10^15 atoms/cm?. Read `result.probed_depths` in
measurement order. A fully traversed sample reports its total layer thickness.
Failed candidates have no depth or element data.

Python callers can pass `save_elemental_spectra=True` to `simulate_batch`.
C++ callers can use the batch overload taking a boolean. With capture enabled,
`result.get_elemental_spectrum("Simulated", "Cu")` returns the Cu component when
present. Its Python `counts` array is a read-only view that retains the result.
The components include detector response and are on the detector channel grid
before pileup. They sum to the pre-pileup total within floating-point precision.
In grouped assembly, each element receives its yield share of the same
grouped detector response used for the total. Capturing elements leaves the
total calculation unchanged.

## Rough and porous layers

Sample and foil layers accept `roughness` (Gaussian-equivalent thickness FWHM),
`porosity_fraction` (pore volume fraction), and `pore_diameter` (diameter
converted to areal density using the solid matrix density). Both dimensional
values use 10^15 atoms/cm?. The nominal areal thickness counts solid atoms.

For roughness, the engine averages planar spectra over a Gamma-distributed
layer thickness. It samples 24 thickness intervals, or 50 for broad
distributions, using each interval's conditional mean. For several rough
layers it uses 128 stratified combinations with independent layer thicknesses.
The reported probed depth is the mean over the sampled columns. Pileup runs
once on the combined spectrum. The model describes rough films on a smooth
substrate and omits local slopes, interfaces with correlated roughness, and
multiple surface crossings at grazing angles.

Porosity adds Gaussian energy variance to both paths through randomly placed,
overlapping spherical voids. The variance uses the integrated two-point
covariance of the solid fraction. At dilute porosity it approaches
`3 * porosity_fraction * pore_diameter / 4` per unit of solid areal path.
Stopping power converts path variance into energy variance. The model assumes
small pores, paths through several pores, and independent incident and exit
paths. Near 180 degrees the paths can be correlated, and for paths through
only a few pores the distribution can be non-Gaussian.

Adaptive outgoing transport includes porosity variance in the range integrals.
For a single measurement with elemental stopping, roughness realizations reuse
those tables when only the layer thicknesses vary.

## Small-angle multiple scattering

Select the angular width model under `[calculation.scattering]`.

```toml
[calculation.scattering]
multiple_scattering_small_angle_model = "Amsel"
```

The other choices are `"Szilagyi"` and `"None"` (default). Both models require
stopping data. The Amsel projected half-widths are tabulated by numerically
inverting the Thomas?Fermi characteristic function in equations 24 and 44.
The Szil?gyi projected widths come from `TAUFI.DAT` in the 1998 DEPTH data,
which tabulates reduced thickness against the logarithm of the reduced FWHM.
The engine uses element-specific reduced paths and local energies to convert
widths to lab angles. [Amsel equation sheet](https://web.archive.org/web/20090424011341id_/http://www.mfa.kfki.hu/ms/Basic_MS_Equations.pdf)
? [DEPTH documentation and data](https://www.kfki.hu/~ionhp/doc/prog/wdepth.htm)

Both options use iBeamSim's linearized Gaussian projection to combine
angular and path-length broadening and propagate their covariance through
the reaction and stopping layers. This is a Gaussian approximation to the
published angular and chord-angle combination. It uses bare light ions and
neutral heavy-ion screening radii, central cross sections, and independent
incident and outgoing deflections. Foil stopping propagates the width
generated in the sample. Angular diffusion in the foil, acceptance losses,
and non-Gaussian wings are outside this model.

Scattering variance is evaluated at transported brick faces and averaged
for the rendered interval. Ejectiles with the same charge and material path
reuse the angular integrals. The disabled transport loop skips scattering
calculations.

## Calculation settings

Version 2 projects group calculation settings into transport, stopping,
straggling, scattering, detector response, pileup, and cross sections.
The Python and C++ `CalculationSettings` APIs expose the same groups.
Omitted transport keys inherit the native defaults.

- `transport.cutoff_kev` defaults to 10 keV and applies to both paths.
- `transport.incident` and `transport.outgoing` each select `adaptive` or
  `fixed`. Adaptive nominal caps default to 12 and 32 keV, respectively.
  The fixed energy-loss steps both default to 2 keV.
- Adaptive incident stepping controls collision brick size from local energy
  spread and cross-section features. Both fixed and adaptive steps render
  each brick across its transported face interval. Cutoff crossings integrate
  the visible fraction.
- Incoming and outgoing transport share cumulative integrals of
  `1 / S(E)` and `G(E) / S(E)^3`, where `S` is stopping power and
  `G` is the local variance production rate. For a homogeneous segment,
  range decreases by the path areal density and `V / S(E)^2 + J(E)`
  stays constant. At a material interface, the engine carries physical
  energy and variance into the next material.
- The incident step selects the brick's rear energy. The range difference
  gives its path length. A layer boundary instead fixes the path length
  and the engine inverts the range table for the rear energy.
- The integral grid spacing is limited by both configured step values
  and capped at 8 keV without variance or 4 keV with variance.
  Incoming, outgoing, recoil, and foil paths can reuse the same material
  table within a worker. For example, thickness-only changes in a fit
  reuse the table as long as it covers the requested energy. With small-angle
  scattering disabled, adjacent layers of the same material can also share a
  single outgoing range translation. Direct
  stepping remains available when the integral grid cannot be built.

- Select `stopping.electronic_model = "srim"` and set `stopping.srim_folder`
  to the SRIM installation folder on Windows. Project setup generates stopping
  cross sections for required ions and elemental targets, including the foil,
  through SR Module in a temporary directory. The process caches generated
  tables and the engine interpolates them in memory. Layer stopping uses
  atomic-fraction additivity of the elemental tables.
- File-based stopping can also use `elemental_table`, and `none` disables stopping.
  `nuclear_model = "tabulated"` includes nuclear stopping from the provider.
  Native callers can supply other stopping providers through the API.
- Straggling supports `none`, `bohr`, `chu`, and `chu_yang`. The default
  `straggling.distribution = "gaussian"` can be changed to
  `"asymmetric_gaussian"` to carry the electronic third moment and render
  a two-piece normal. Set `straggling.nuclear_model = "bohr"`
  to add Bohr nuclear energy-loss variance.
  The nuclear term uses the layer's isotope fractions and the moving ion's mass
  on each path. The default `none` matches the current SIMNRA convention of
  omitting the non-Gaussian nuclear tail. See
  [SIMNRA User's Guide, §4.8.3](https://mam.home.ipp.mpg.de/SIMNRA-Users-Guide.pdf#page=124).
  The Chu models load their correction tables automatically. Chu–Yang
  uses the mean of the propagated face variances for full intervals.
- Select `lookup` or `analytic` under `detector_response.evaluation`.
  The lookup integrates interval tails out to five standard deviations.
  Broad responses on a linear calibration interpolate alternate channel
  edges. Very narrow intervals use analytic convolution.
- Pileup supports `none`, `pair_sum`, and `accurate`. Accurate mode
  implements the parabolic pulse model in SIMNRA §4.13.2. It uses
  `pulse_rise_time_s`, `reject_overlaps`, `resolving_time_s` for the
  optional rejector, and `live_time_correction`. It assumes ADC pulse
  heights are proportional to one-based channel numbers.
  Pair-sum mode uses `resolving_time_s` for its convolution coefficient.
- R33 filenames are resolved under `cross_section.r33_folder`. Select
  `none`, `lecuyer`, `andersen`, or `universal` for Rutherford screening.
  Screening applies to analytic Rutherford yields, including R33 fallback
  windows. File-backed yields retain the table's normalization.
  L’Ecuyer uses Andersen for recoil detection. Universal evaluates the
  classical scattering integral for the ZBL potential at all energies.
  See [SIMNRA User's Guide, section 4.3.2](https://mam.home.ipp.mpg.de/SIMNRA-Users-Guide.pdf#page=97).
- Universal nuclear stopping and dual
  scattering are unsupported. The project reader warns and uses defaults
  when it discards these settings.

Cumulant order 3 and 4 can carry electronic energy-loss skewness. The
microscopic third rate defaults to the free-electron model. Geometry, porosity,
nuclear straggling, and small-angle scattering supply additional variance.

### Cross-section weighting

Set `calculation.cross_section.weighting` to `fast` (the default),
`gaussian_analytic`, or `gaussian_lookup`. Both weighted modes condition the incident
cumulants on the cross section, with a quadratic approximation in eligible
smooth regions and quadrature near sharp features and physical limits.
Gaussian Lookup enables smooth-brick reuse by default.

Weighted screened Rutherford branches reuse a quadratic only when the
sample's incident-energy support fits inside a checked interval and lies
within a Rutherford region. The previous local fit and integration remain
available when the interval is too broad or clipped. Set the native
`crossSection.reuseRutherfordQuadratics` to false for a reference comparison.

To run a project directly from Python, pass its path to
`ibeamlab.ibeamsim.load_project("isim/template.isim")` and call
`project.simulate()`. The loaded project also exposes its native
`experiment`, `settings`, `simulator`, and saved `spectra`. File paths in
the project resolve relative to the project file. Invalid optional entries
emit `ISimWarning` and are discarded. Unusable required inputs raise
`ValueError`. Call `project.dump(path)` to write the current experiment,
supported calculation settings, and saved spectra. File-backed paths are
rebased to the new project's directory. R33 selections must match the
projectile and detector angle. The loader applies each energy interval within
the table's coverage. Natural-target averages and unresolved reaction groups
require additional engine support.

Use arrays under `calculation.cross_section.elements.<element>.isotopes.<isotope>.channels.<reaction>`
to select several files for one reaction. Channel names use the R33
`Reaction` notation. Each entry can set its own energy bounds. The engine
uses the next interval at shared endpoints and uses the first file's Q-value
for that branch. When two windows overlap, the project reader keeps the
earlier selection and warns about the discarded window. A `file = "default_rbs"`
entry supplies Rutherford within the declared elastic interval. When an
elastic schedule includes `default_rbs`, gaps in that schedule contribute zero.

The repository root build embeds the same engine in iBeamLab. `IBeamEngine`
implements the shared `ibeamcore::simulation::Simulator` interface used by
fitting and dataset generation.

The [physics reference](../../docs/ibeamsim/ibeamsim_docs.tex) describes the equations.

For R33 data, include `<ibeamsim/r33.h>` and assign an
`ibeamsim::R33CrossSection` constructed from file paths to
`CalculationSettings::crossSection`. In Python, assign
`ibeamlab.native.R33CrossSection([path])` to `CalculationSettings.crossSection`.
The engine shares the provider across `simulate` and `simulate_batch`.
`MeasurementCalculation.crossSection` can override it for one named
measurement in a multi-measurement workflow. An elastic table replaces
Rutherford for its reaction and laboratory angle within the file's
incoming-energy range. Tables of the same reaction and angle may cover separate
intervals. Overlapping ranges are rejected. At a shared endpoint the table
starting there takes precedence. Uncovered elastic collisions use Rutherford.
Transport steps split at coverage boundaries before the engine evaluates and
weights each isotope's contribution. An absolute nonelastic table adds a
two-body ejectile spectrum using the products and Q-value in its R33 header.
Set `CalculationSettings.crossSection.includeElastic` to false for reaction-only spectra.
Each file must describe one isotope-specific reaction branch and an energy
distribution at one lab angle. Natural-target averages, non-identity scale
factors, unresolved product groups, and ambiguous kinematic branches require
additional support.

Set `CalculationSettings.straggling.model` to `bohr`, `chu`, or
`chu_yang` to propagate Gaussian electronic energy-loss variance through
the incident path, outgoing path, and foil. These models require an
electronic stopping provider. Built-in stopping and straggling load
`physics_data/stopping` next to the executable or shared library that contains
the engine. For example, with `bin/ibeamlab.dll`, ship the tables in
`bin/physics_data/stopping`. For static linking, copy that directory next to
the consuming executable. CMake stages the built-in tables when the source
data is available. The SRIM provider generates stopping tables from the
external SRIM installation.
The Chu–Yang parameterization is for solid targets. Ions heavier than helium
require a Fermi velocity entry for each contributing target element.
The [SIMNRA comparison script](../../tools/simnra/ibeamsim_simnra.py) takes an XNRA
reference and the `ibeamsim_benchmark` executable. Build that target in the
repository root project with `IBEAMLAB_ENABLE_SIMNRA=ON` and
`IBEAMLAB_BUILD_BENCHMARKS=ON`. Pass `--sample nmc` for the five-layer
spectrum comparison, transport convergence, and throughput measurements.

## Spectrum assembly

Projects can select the assembly method in the Detector response settings or in TOML.

```toml
[calculation.detector_response]
assembly = "grouped"
group_width_fwhm_fraction = 0.4
# group_width_kev = 8.0  # Optional absolute override.
```

Batched assembly deposits one response per contribution. Grouped assembly
pools compatible contributions by detected mean energy, width class, and
destination spectrum. It accumulates yield-weighted moments through the
configured order and adds detector resolution in the final response pass.
Zero absolute width uses FWHM scaling. With zero FWHM and no override,
contributions use the batched pass.

The native `detectorResponse.groupWidthClassesPerOctave` setting accepts 1,
2, or 3. The default uses the original factor-of-two width bands. Higher
values split each band into narrower classes. The desktop app uses one class
per octave.

Automatic reconstruction selects a Gaussian or two-piece normal using the
variance and skewness. Select `gaussian_mixture` explicitly to use the fourth
cumulant. A symmetric spectrum with positive fourth cumulant uses two
centered components with different variances to represent heavier tails.

Run `ibeamsim_assembly_benchmark` from a standalone Release build to compare
grouped assembly to the batched reference.

### Cumulant-first calculation

Native and project defaults select perturbation order 0, Auto retained cumulants, grouped
assembly, fast weighting, and pair-sum pileup with a 450 ns resolving time.
Pair-sum is skipped when both acquisition times are absent.

```cpp
ibeamsim::CalculationSettings settings;
settings.transport.cumulantPerturbationOrder = 2;
settings.transport.retainedCumulants = 4;
settings.detectorResponse.reconstruction = ibeamsim::SpectrumReconstruction::gaussian_mixture;
// Supply the stopping and straggling providers for the experiment.
ibeamsim::IBeamEngine simulator(settings);
```

- Perturbation order controls the expansion of energy-dependent stopping and stochastic rates around the deterministic trajectory. Zero uses linear stopping and frozen local rates; one adds stopping curvature and rate gradients. Retained cumulants independently controls spectrum reconstruction and the state passed between material traversals. The standalone operator table requests microscopic rates through the sum of those two settings. iBeamSim assumes zero for unspecified incident auxiliary cumulants and uses its free-electron model for higher microscopic rates when enabled. The expansion uses positive stopping on a cumulative range grid above the cutoff. The local range or step solution is used where a perturbation table or a usable corrected state is unavailable.
- Yield-weighted depth samples produce one intrinsic cumulant contribution per accepted segment. Grouped mode stores one set of moments per occupied energy, width, and element group, with separate records for ungroupable contributions. Detector variance is added after grouping. Gaussian-mixture reconstruction accepts order three and four. Order three uses a shared-width closure with between-component variance capped at half of the total variance. Order four targets the supplied fourth cumulant. Both fall back to the two-piece normal or Gaussian when the requested moments cannot be matched.

Native cumulant weighting reuses a shared face across smooth and quadrature callers when the local weighting method agrees. A rejected smooth-brick attempt can also reuse the samples it already evaluated when processing the same brick with subdivision. Narrow affine table intervals with valid local kinematics have a dedicated two-node integration path.

`CrossSectionSettings::weightingTolerance` defaults to zero. A positive value enables nominal cross sections on eligible narrow screened-Rutherford states when a local screening-derivative estimate finds small changes to both yield and the retained cumulants. The estimate is normalized by yield and powers of the incident standard deviation. This is a local criterion. It does not impose a bound on the final channel error. The shortcut is disabled across clipped support and tabulated reaction features.

`CrossSectionSettings::reactionSamplingTolerance` independently controls adaptive reaction-depth sampling. It defaults to zero. Positive values enable it for eligible weighted Rutherford backscattering without a foil. The engine joins up to eight incident bricks within a layer and compares three-point and five-point Simpson estimates of yield and outgoing energy cumulants. It normalizes the energy errors using the detector-convolved spread and subdivides intervals that exceed the tolerance, cross sampled support, or span too much detected energy. This tolerance applies to the interval estimates. Spectrum agreement depends on the workload and reconstruction.
