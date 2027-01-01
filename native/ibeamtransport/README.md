# iBeamTransport

`ibeamtransport` is a C++20 library for energy transport through a homogeneous segment. Use the CMake target `ibeamtransport::transport`. Its shared range and endpoint operations are used by the existing incoming and outgoing transport in `ibeamsim`. The simulation engine supplies its stopping and straggling data and owns the layer paths, reactions, and detector response. The full energy-bin reference uses a differential collision kernel. The current `ibeamsim` providers supply stopping and straggling rates for the cumulant path.

The module follows [the transport reference](../../fast_stochastic_energy_transport.tex).

| API | Model and output |
| --- | --- |
| `FullEnergyBins` | Full state-dependent gain?loss equation on physical-energy cells, propagated by sparse uniformization. The last state holds absorbed mass. Accuracy depends on energy binning, kernel quadrature, and solver tolerance. |
| `CumulantTable` | Cumulative second through fourth cumulants. `reconstruct` optionally produces a positive common-width Gaussian mixture, with a Gaussian fallback flagged when the higher orders cannot be matched. |
| `CumulantPerturbationTable` | Operator expansion with independent perturbation order K and retained count N. Its span interface reads up to N+K input cumulants and returns up to N output cumulants. The rate provider supplies signed rates from g? through g_(N+K). |

`CumulantPerturbationTable` takes a provider that returns positive stopping power
and fills the signed rates from `g_2` through `g_(k+2)`. For a diffusion model,
the provider fills the higher rates with zero. Preparation generates and integrates
only the populated polynomial coefficients. Warm queries use the range lookup
and endpoint differences. The method uses parity-compatible entrance data and
requires smooth rates and sufficient grid resolution for their derivatives. Table
construction cost and storage increase with the retained perturbation order.

A collision provider supplies weighted transfers at a requested energy. For a continuous kernel, refine the transfer quadrature independently of the transport grids. The full solver uses midpoint source-energy quadrature and finite-volume overlap for each discrete transfer. Mark explicitly absorbing collisions with `Collision::stops`. Cumulant transport requires positive stopping along the reference trajectory. It signals when that trajectory reaches the table minimum, though the distribution can reach zero energy earlier.

## Thin, thick, and near-stopping comparison

```sh
cmake -S native/ibeamtransport -B build/ibeamtransport -DIBEAMTRANSPORT_BUILD_BENCHMARK=ON
cmake --build build/ibeamtransport --config Release
ctest --test-dir build/ibeamtransport -C Release --output-on-failure
# Run ibeamtransport_benchmark from the build directory (Release/ on Visual Studio).
```

The benchmark uses a homogeneous slab, a synthetic energy-dependent three-transfer kernel, and an asymmetric 100 keV incident beam. Both solvers use the same input distribution and the same collision rates. Thickness uses the kernel's path units. The samples remove approximately 0.34%, 74%, and 90% of the incoming mean energy, respectively, including stopped mass at zero in the full-solver mean. The output comparison uses 320 physical-energy channels of width 0.5 keV. CDF error is the largest absolute probability difference at a channel edge. The first cumulative edge includes the reference's absorbed mass and any below-zero tail from the reduced solution, so this is a distribution diagnostic.

One Release run on an AMD Ryzen Threadripper PRO 5995WX using MSVC 19.44 gave the following results. Timings are microseconds per warm query, including materialization and the common channel diagnostic. They exclude one-time table preparation. Cumulant propagation alone took 0.034–0.039 µs.

| Method | Thin µs | Thin CDF error | Thick µs | Thick CDF error | Near stopping µs | Near stopping CDF error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full bins, timed grid | 196 | 1.02e-8 | 8,318 | 1.00e-7 | 11,366 | 1.02e-7 |
| Cumulative cumulants | 15.3 | 3.506% | 6.46 | 2.689% | 5.88 | 2.820% |

| Method | Preparation ms | Table storage bytes |
| --- | ---: | ---: |
| Full bins, timed grid | 0.57 | 373,240 |
| Cumulative cumulants | 0.028 | 19,240 |

The full reference used 0.015625 keV cells. The timed solver used 0.03125 keV cells. Successive reference runs at 0.0625, 0.03125, and 0.015625 keV reduced the CDF differences by about fourfold. Tightening the timed solver's uniformization tolerance from 1e-12 to 1e-14 changed the CDF by less than 1e-12.

For the thin sample, the cumulant variance error was about 0.000065 keV?. Reconstructing the shape from four moments gave a larger CDF error. Near stopping, the full solver absorbed 13.78% of the beam. The local cumulant reconstruction put about 13% below zero. These timings compare the displayed accuracy levels for a single slab with one kernel.

## Optional weak-noise correction

Construct `CumulantTable(grid, rates, CumulantModel::weak_noise)` to use the leading stopping-curvature correction to the mean and the variance-rate-gradient and stopping-curvature corrections to the third cumulant. Let `V` be the variance from the local model along the reference trajectory. The added forcing terms are `-S'' V/2` for the mean and `3 g2' V - 3 S'' V²` for the third cumulant. The affine transport factors for these two cumulants are retained. The variance and fourth cumulant still use the local model. The correction evaluates the forcing on the leading solution, so five extra cumulative integrals suffice for endpoint queries. Derivatives come from the supplied energy grid and require smooth, resolved rates.

In the same slab benchmark, the corrected path took about 44–47 ns per propagation query, versus 35–36 ns for the local path. Table storage grew from 19,240 to 38,480 bytes. iBeamSim enables these endpoint corrections by default for incoming and outgoing range tables that carry variance. Its Transport panel exposes the Gridding quadratic deviation checkbox. For project files, set `gridding_quadratic_deviation = false` under `[calculation.transport]` to select the previous calculation. The native `CumulantTable` API defaults to `CumulantModel::local` and accepts `CumulantModel::weak_noise` explicitly.

| Slab | Local maximum CDF error | Corrected maximum CDF error | Local and corrected third cumulant error (keV³) |
| --- | ---: | ---: | ---: |
| Thin | 3.506% | 3.443% | -0.152, +0.001 |
| Very thick | 2.689% | 0.494% | -95.04, -8.33 |
| Near stopping | 2.820% | 0.455% | -347.22, -274.72 |

On the very thick slab the mean error fell from +0.207 keV to -0.004 keV. Halving the corrected table spacing changed the CDF by less than 0.0003 percentage points there. For the thin slab, the third cumulant improved substantially while the reconstructed CDF changed little.

Near stopping, the full solver transmitted 86.22%. Keeping only positive energies at the reduced model's endpoint gave 86.55% with the correction and a 0.623% maximum CDF error conditional on positive energy. This is an endpoint-clipping diagnostic. The corrected model still lacks absorption along the path and its mean error worsened from -0.350 to -0.653 keV in that case.
