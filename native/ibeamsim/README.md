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

`CalculationSettings::batchKernel` selects the native batch calculation.
`automatic` uses blocks of candidates when straggling and range tables are
enabled. `packed` forces the block calculation, and `candidate` schedules
independent candidates. In packed mode, active incident bricks and outgoing
particles use contiguous energy and variance buffers. Transport produces
arrival energies and variances before the detector renders the block. The
existing channel-based pileup runs once per finished measurement.

Packed transport can reuse an integral of `G / S^3` alongside the range
integral of `1 / S` for outgoing elastic projectiles with straggling.
When the lookup is unavailable, the engine uses direct transport.

To benchmark five 20,000-unit NMC layers, configure the
standalone build with `-DIBEAMSIM_BUILD_BENCHMARK=ON` and run the benchmark
from the repository root.

```sh
ibeamsim_batch_benchmark physics_data/stopping bohr packed 10 120 packed-counts.bin
ibeamsim_batch_benchmark physics_data/stopping bohr candidate 10 120 candidate-counts.bin
```

The benchmark accepts `none` for straggling-free spectra and `packed-direct`
to measure the packed kernel with direct transport. It reports the channel
count range and writes native float64 counts in candidate order. To use a
fixed channel count, pass the parallel batch count and then the channel count
as the final two arguments.

The engine sizes each measurement from the highest detector response energy
and its calibration when `CalculationSettings::channels` is zero. Set a
positive count for a fixed acquisition window, such as a measured spectrum
used for fitting.

The project transport section sets `incident_step_kev`, `outgoing_step_kev`,
and `cutoff_kev`. The two stepwidths are nominal energy-loss caps. The
incident cap controls brick size, and the outgoing cap controls direct
transport through the sample and foil. The range grid uses the outgoing
cap with finer spacing when needed. The cutoff applies to both directions.
In Python, `ibeamlab.ibeamsim.load_transport_settings(path, settings)`
reads these fields and the transport method into native calculation
settings before constructing the engine.

To run a project directly from Python, pass its path to
`ibeamlab.ibeamsim.load_project("isim/template.isim")` and call
`project.simulate()`. The loaded project also exposes its native
`experiment`, `settings`, `simulator`, and saved `spectra`. File paths in
the project resolve relative to the project file. Select an R33 preset with
`calculation.cross_section.preset` and match its projectile and detector
angle. The loader applies each selected energy interval within the file's
coverage. Preset entries for isotopes absent from the sample are skipped.
Natural-target averages and unresolved reaction groups require additional
engine support.

Use arrays under `calculation.cross_section.elements.<element>.isotopes.<isotope>.channels.<reaction>`
to select several files for one reaction. Channel names use the R33
`Reaction` notation. Each entry can set its own energy bounds. The engine
rejects overlaps within a channel, uses the next interval at shared endpoints,
and uses the first file's Q-value for that branch. A `file = "default_rbs"`
entry supplies Rutherford within the declared elastic interval. When an
elastic schedule includes `default_rbs`, gaps in that schedule contribute zero.

The repository root build embeds the same engine in iBeamLab. `IBeamEngine`
implements the shared `ibeamcore::simulation::Simulator` interface used by
fitting and dataset generation.

The [physics reference](../../docs/ibeamsim/physics.tex) describes the equations.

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
Set `CalculationSettings.includeElastic` to false for reaction-only spectra.
Each file must describe one isotope-specific reaction branch and an energy
distribution at one lab angle. Natural-target averages, non-identity scale
factors, unresolved product groups, and ambiguous kinematic branches require
additional support.

Set `CalculationSettings.straggling` to `bohr`, `chu`, or `chu_yang` to
propagate Gaussian electronic energy-loss variance through the incident path,
outgoing path, and foil. The models require a stopping-power provider and
use direct outgoing transport to propagate the variance. For `chu`, assign
the result of `StragglingCorrections::load_chu(CHU_CORR.DAT)` to
`CalculationSettings::stragglingCorrections`. For `chu_yang`, use
`StragglingCorrections::load_chu_yang(YANG_COEFF.DAT, SCOEF.95A)`.
Python exposes the same settings and loaders in `ibeamlab.native`.
The Chu–Yang parameterization is for solid targets. Ions heavier than helium
require a Fermi velocity entry for each contributing target element.
The [SIMNRA comparison script](../../tools/simnra/ibeamsim_simnra.py) takes an XNRA
reference and the `ibeamsim_benchmark` executable. Build that target in the
repository root project with `IBEAMLAB_ENABLE_SIMNRA=ON` and
`IBEAMLAB_BUILD_BENCHMARKS=ON`. Pass `--sample nmc` for the five-layer
spectrum comparison, transport convergence, and throughput measurements.
