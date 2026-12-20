# iBeamSim refactor checklist

Simplify the forward engine around a single particle transport model. Preserve the existing physics while simplifying internal interfaces. Defer asymmetric straggling, geometric straggling, and new straggling-weighted cross-section calculations until the refactored engine has a verified baseline.

## 0. Establish the baseline

- [ ] Record the current revision, build settings, physics data, and benchmark inputs. Capture spectra and timings for thin and thick samples, multilayers, repeated-material sublayers, films on thick substrates, and foil and recoil cases.
- [ ] Cover fixed and adaptive stepping, straggling off, Bohr, Chu, and Chu–Yang, Rutherford and R33 reactions, roughness, porosity, and small-angle scattering. Include linear and quadratic calibrations.
- [ ] Record spectra/s for one worker and 64 parallel fits, with cold and warm caches. Measure table builds and hits, brick counts, rendering and transport time, allocations, and peak memory. Include batches with thickness-only changes and batches with composition changes.
- [ ] Set acceptance tolerances before changing the engine. Compare spectra against fine-step iBeamSim runs using relative L1, integrated yield, edge and peak positions, and local residuals near sharp features and the transport cutoff. Keep representative SIMNRA runs as an independent comparison.

## 1. Unify particle transport

- [x] Extract the outgoing integral-table machinery into a common transport kernel for homogeneous materials. With stopping power `S(E)` and variance production rate `G(E)`, tabulate `R(E) = ∫ dE/S(E)` and `J(E) = ∫ G(E) dE/S(E)^3`. Use the same kernel for the incoming projectile, outgoing particles, recoils, and detector foils.
- [x] Provide two operations on the same table. Given an energy pair, compute the path as `R(E_start) − R(E_end)`. Given a path, invert the remaining range to find the final energy. Route direct integration through the same transport interface and retain it for validation and required fallback cases.
- [x] Make incident brick generation energy-driven. Choose the next energy from the step policy, reaction-window boundaries, and cutoff. Convert the chosen energy loss to path length, using range inversion when the layer boundary falls inside the proposed brick. Preserve fixed and adaptive step settings and convert between path length and areal depth consistently.
- [x] Use the homogeneous-material invariant `q = V/S² + J` alongside range `r = R(E)`. Advance `r` by subtracting the path length and recover variance at brick faces. Carry physical energy and variance across interfaces and recompute `r` and `q` for the next material. Test short segments and use a stable local integral difference where cancellation matters.
- [x] Validate energy and variance against direct integration. Cover constant stopping and variance rates, zero path, exact material interfaces, cutoff crossings, and results composed from several segments.

## 2. Share tables and simplify straggling

- [x] Separate material physics from layer geometry inside the engine. Key reusable tables by moving ion, canonical material composition, stopping provider and configuration, straggling settings, porosity-dependent variance rate, and grid configuration. Treat incident energy as a coverage requirement.
- [x] Share worker-local tables across incoming and outgoing elastic paths, recoils, foils, and equal-composition layers. Reuse them across thickness-only fitting updates. Verify that provider and composition changes invalidate the appropriate tables and that batch results match serial results.
- [x] Have Bohr, Chu, and Chu–Yang supply local variance rates. Combine enabled electronic, nuclear, and porosity rates in the common transport calculation, using `G_porosity = S² × pore_path_variance_rate`. Keep small-angle scattering in its separate angular covariance calculation.
- [ ] Build stopping, range, and variance integrals on one common energy grid. Profile whether fusing elemental mixing and cumulative integration reduces allocations and memory traffic for composition-varying fits.

## 3. Simplify brick generation, reactions, and cutoffs

- [x] Define a shared brick representation with front and rear particle states and areal thickness. Reuse the rear face as the next front face within each continuous path. Validate face-based variance for Bohr and Chu before removing their midpoint paths.
- [x] Evaluate cross sections and yield before outgoing transport. Skip zero-yield branches whenever yield can be determined at that stage. Resolve kinematics earlier where the cross-section calculation requires it. Preserve R33 energy-window selection and interval-averaged yields.
- [x] Add per-reaction R33 interpolation cursors for ordered incident queries. Preserve point values and interval integrals across knots and table changes.
- [ ] Benchmark further incident range-grid cursor reuse and an auxiliary inverse-range index for outgoing transport.
- [x] Propagate the detector-side cutoff backward through fixed exit paths to compute per-ion interface thresholds. Use these thresholds to reject unreachable trajectories and tighten crossing brackets. Verify partial-brick treatment at the cutoff against fine-step runs.
- [ ] Prototype cached outgoing maps through overlying layers for many-sublayer samples. Compose the energy map and the affine variance map `V_out = A(E_in) V_in + B(E_in)`. Key these maps on the full relevant path and retain them only if reuse pays for setup, interpolation error, and invalidation during fitting.

## 4. Optimize the measured rendering and batch bottlenecks

- [ ] Benchmark a linear-calibration Gaussian renderer that increments the normalized bin-edge coordinate. Keep a general path for quadratic calibration and verify tail mass and channel integration.
- [ ] Compare smaller Gaussian lookup tables with higher-order interpolation. Check narrow-brick accuracy and cancellation before changing precision or table size.
- [ ] Benchmark dedicated paths for near-point response, narrow intervals, and wide intervals. Try range-add deposition for sufficiently flat interiors and validate channel-by-channel agreement and integrated yield.
- [ ] Profile native batch execution after transport simplification. Prioritize reusable workspaces, contiguous material data, and fewer copies. Evaluate SIMD, batched transport queries, loop specialization, and cache- or NUMA-aware scheduling where measurements justify them. Revisit GPU work after the CPU profile stabilizes.

## 5. Finish the refactor

- [ ] Finish separating the four responsibilities in the code: material physics providers, particle transport, collision and brick generation, and spectrum rendering. Keep channel integration and pileup in the rendering pipeline.
- [x] Remove the separate midpoint straggling renderer and the separate incident and outgoing table ownership. Document the equations, table identity and lifetime, cutoff semantics, and fallback integration.
- [ ] Rerun the baseline matrix through the normal simulation and batch entry points. Report before-and-after accuracy, throughput, startup cost, and memory use, including cases with slower results. Use the measured results to decide which experimental optimizations to keep.

## Implementation status

The integral transport, face-based collision bricks, material cache, cutoff thresholds, and smaller linear-calibration Gaussian renderer are in use. The [benchmark report](REFACTOR_BENCHMARK.md) records the first performance and accuracy comparison.

The open experiments include composed maps for long outgoing paths and lower-level SIMD and scheduling work. The incident loop advances through active reaction windows and carries R33 knot hints per reaction. The inverse range lookup handles same-interval and adjacent-interval queries before searching the remaining prefix.

Adjacent equal-material layers use an exact compositional shortcut on outgoing paths with small-angle scattering disabled. A shared range translation across the run avoids the additional inverse lookups and interpolation error of a separately tabulated multilayer map.
