# iBeamSim desktop

The Qt Widgets application links directly to the GUI-free C++ simulator in
`native/ibeamsim`. The app uses the v2 `.isim` TOML format. Qt and TOML parsing
are application dependencies and are outside the simulation engine.

## Build on Windows

Install Qt 6 for MSVC 2022 x64 and Visual Studio 2022 Build Tools. Run
`ibeamsim_gui\compile.bat` from the repository root. Set `Qt6_DIR` to override
discovery. The script configures a separate CMake build, links Qt's imported
targets, and deploys the matching DLLs and plugins with `windeployqt`.
CMake uses an installed toml++ 3.4 package when available and fetches v3.4.0
otherwise. Fitting uses Minion 2.0.1 from the repository dependency directory
or a CMake package selected with `Minion_DIR`. The output is
`build\ibeamsim-gui\Release\iBeamSim.exe`.

Run the executable with a path to an `.isim` file or open one from File.
The About menu opens the bundled PDF and checks for stable releases on GitHub.
Use a tag such as `v1.2.0` for a release, matching this app's `version.txt`.
F6 simulates the current sample. Check **Elemental spectra** before simulating
to capture the pre-pileup element contributions. Smoothing affects display
only. CSV export writes the original counts.

The **Calculation** tab uses cumulant-first transport. The project template
defaults to perturbation order 0 and Auto retained cumulants. Set
`cumulant_perturbation_order` and `retained_cumulants` independently in the
Calculation tab or in `isim/template.isim`. Auto selects two cumulants for Gaussian reconstruction, three for
two-piece normal, and four for Gaussian mixture. The desktop also supports
explicit counts of two, three, or four. Gaussian mixture reconstruction requires
at least three retained cumulants.

The desktop app always uses grouped assembly. It combines compatible contributions by detected energy,
width, and spectrum, then reconstructs one response per group. It can reduce
deposition work and introduces a grouping approximation. The default group
width is 0.4 times the detector FWHM.

Load an experimental spectrum and use the **Fitting** tab to set channel
regions, losses, weights, optimizer, evaluation budget, and parameter bounds.
The **Optimizer** tab exposes the linked Minion version's defaults. Edits are
saved per algorithm under `fitting.optimizer_settings` and applied when that
algorithm is selected in **Fitting**.
After a fit, use **Calculate → Calculate uncertainty**. Hessian analysis
reports local curvature in physical parameter units. Bootstrap draws
independent Poisson replicas from the fitted spectrum and refits them in
parallel. The report includes percentile intervals, covariance, correlation,
and warnings for failed replicas, with XLSX export.
Set **N_threads** to control the number of native workers for candidate batches.
ROI endpoints are zero-based and inclusive. Select at least two elemental
fractions to vary a layer composition while preserving its sum. **Calculate →
Start fit** (F7) runs the fit and displays the best spectrum and
parameters at most once per second. **Stop fit** retains the best evaluated
candidate. **File → Save** stores the settings and fit result in `.isim`.

**Manage cross sections** indexes the R33 folder and caches the metadata locally.
The Calculation summary follows the active sample isotopes. Checked entries use
the selected energy ranges, and elastic scattering uses screened Rutherford in
uncovered ranges. Auto-select fills those ranges using SigmaCalc tables first
and then newer sources within the angle filter. Selecting a different source
angle reuses that table's values at the detector angle without angular
interpolation. The selected list shows the source angle when it differs.
**Check selections** runs the native preflight and distinguishes blocking errors
from approximation warnings. Results retain those warnings.

The **Natural** group shows differential elastic tables measured on natural
targets. They provide a common Rutherford correction for isotope-resolved
kinematics where an isotope-specific table is unavailable. An enriched sample
produces an additional composition warning when natural-target tables are used.
Tables marked `Composition: Natural` use the natural isotope ratios directly.
Tables marked `Enriched up to 99%` estimate 99% abundance for the reaction
isotope and distribute the remaining 1% in natural-isotope ratios; using one
produces a preflight warning. A total cross section for an
identified two-body channel can be selected with explicit isotropic CM
conversion. The engine converts its angle-integrated value using the lab
Jacobian for each branch. Auto-select uses these estimates only when enabled.
Inclusive totals and mixture reactions without resolved branches appear in
**Scan diagnostics**.

To test a deployed executable, run `iBeamSim.exe --smoke-test`. It renders the
window, runs a native simulation, and checks an `.isim` round trip.
