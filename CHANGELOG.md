## GitHub GUI update (v5.2.13 scientific model, 2026-12-01)

- Added a one-click **Download / Verify Kimura–Ikoma data** GUI action to the main Run & Modes tab and COPT & Geophysics data-path control.
- Connected the GUI to the repository's existing commit-pinned, hash-validated upstream downloader.
- Downloads and verification now run in a background thread, with progress and error reporting in the GUI.
- Existing archives are verified locally; invalid archives can be replaced only after user confirmation.
- The GUI updates the portable data path after success without changing the selected scientific water model.
- Added offline integration tests and revised third-party-data documentation. No underlying scientific equations or parameters were changed.

## GitHub publication and plotting add-on (2026-12-01)

- Kimura–Ikoma downloader now pins upstream commit `7abb392`, verifies all four Git source blob IDs and nested ZIP integrity, and downloads data directly from the original repository.
- Added seven data-driven scientific PNG/SVG figure types, with automatic omission of plots lacking supporting data, and a machine-readable gallery manifest.
- CLI/GUI include configurable figure gallery location and PNG-only / skip options.
- Added `export_github_figures.py` to copy completed results into a reproducible GitHub Markdown gallery.
- Fixed legacy overview plotting of unresolved (`NaN`) alive-now estimates. Scientific simulation assumptions are unchanged.

# Changelog

## v5.2.16 — 2026-12-13

- Unified extinction recovery for implicit and explicit clocks. Rejected extinction candidates can no longer add duplicate biodiversity recovery.
- Integrated partial tectonic cycles in the geological windows, heat transport and recycling calculations.
- Preserved past habitable intervals on expired hosts and excluded future births when future star formation is disabled.
- Replaced clipped disk migration with truncated sampling. Intermediate disk excursions reflect at the boundaries. Bulge and halo stars keep their reference radii.
- Updated the two Ultra Strict settings files and the named GUI preset to use 152 billion surviving stars, a declining recent formation rate and one planet-mass prior. The baseline defaults remain available. See [the calibration assumptions](MODEL_METHODS.md).
- Kept scenario priors distinct when switching from a single saved scenario to a comparison. Explicit command-line parameters retain priority.
- Corrected developmental stage labels and the Earth-history proxy label. Saved per-run stellar budgets, trend diagnostics and warnings in summary JSON. Added a warning for poorly sampled nearest distances.
- Start a new run. Earlier checkpoints are incompatible.

## Unreleased — project renamed to Galactic Census

- Renamed the project from "Forgan MCR" to "Galactic Census". The README credits the Forgan (2009) and Forgan & Rice (2010) papers it builds on and states that the project is independent.
- Files renamed: `forgan_mcr_copt_physics_fixed.py` to `galactic_census.py`, `forgan_mcr_gui.py` to `galactic_census_gui.py`, `forgan_gui_help.py` to `galactic_census_gui_help.py`, `forgan_gui_settings.json` to `galactic_census_gui_settings.json`, `forgan_gallery.py` to `galactic_census_gallery.py`, and the matching test file.
- Default checkpoint prefix and results image are now `galactic_census` and `galactic_census_results.png`. Checkpoints written under the old name cannot be resumed, and should not be anyway across code changes.
- Added an MIT license and documented the provenance of `stellar_track_grid.npz`. No scientific equations or parameters changed.

## v5.2.15 — 2026-12-02

- Evolution accumulates biological time from local environmental rates. Extinction recovery uses calendar time, and the pace after an observation date has no effect on evolution up to that date.
- The origin hazard counts intervals suitable for abiogenesis. An existing biosphere can survive a bridged interruption without accumulating new origin exposure.
- The coupled emergence filter considers each qualifying continents–oceans–tectonics window. The land–ocean requirement also applies when the tectonic requirement is disabled.
- Technological counts use a phase-limited survival calculation in the selected estimator. CLI, JSON and figures use the same per-run values.
- Galactic hazard histories respect the radial migration switch. Broad parameter draws respect fixed `f_life` settings, including the shipped Ultra Strict settings.
- Start new runs with v5.2.15. Checkpoints from previous physics versions are incompatible.

## v5.2.14 — 2026-12-01 (scientific review response)

- Climate: weathering shuts off on frozen surfaces and the bar-level CO2 response is calibrated to the Kopparapu maximum-greenhouse edge; the reference planet now freezes at 0.352 S⊕ instead of 0.64 S⊕. Upper pCO2 bound (8 bar) is a physical saturation, not unresolved.
- Extinctions: collapses roll back the latest stage instead of resetting to zero (`extinction_reset_mode`); Big-Five rates start at the animal-grade stage (n_steps-1) instead of stage 2; optional niche-opening speed-up; reset threshold now sampled.
- Outer loop: `uncertainty_prior_mode=broad_epistemic` samples step durations, f_life, lifetimes, reset rule/threshold and escape threshold over orders of magnitude; summaries include a variance attribution.
- New Earth-history diagnostic per experiment and `--earth_history_report`.
- Rare Earth strict f_life 0.73 → 0.025 so strict ≤ moderate ≤ loose.
- Bulk escape: Earth-calibrated quiet loss (~1 kg/s) plus hydrodynamic loss above a sampled XUV threshold (central 250×), integrated from disk dispersal with sub-steps; legacy law selectable. Background-gas mantle inventory 11 → 1 bar to keep the Earth benchmark at ~1 bar.
- Water cycling at Earth-like rates with a Cowan & Abbot sea-level feedback; radial migration 0.45 → 1.27 kpc/√Gyr (Frankel et al. 2018); radiogenic budget follows Galactic chemical evolution plus 0.15-dex scatter.
- Timestep convergence fixed (50 vs 25 Myr now <0.5%); origin draws no longer depend on step count.
- Labels: alive-now species count vs technological count separated in figures and docs; documentation drift (linear f_life scaling, 200-kyr floor) corrected.
- Rare-event importance sampling for the biology (`importance_sampling`, default on): life origins and fast stage waits are oversampled and every history is reweighted by its exact likelihood ratio (defensive mixture, weights ≤ 2). Removes the one-cell resolution floor for small f_life and hard-step regimes; matches the exact Gamma tail down to 2×10⁻⁸. All accounting paths take per-history weights.
- Follow-up bias review: snowball limit cycles with ice-albedo hysteresis (default `duty_cycle`, star-dependent ice albedo); M-dwarf hazards (tidal locking with atmospheric collapse, stellar-wind/CME ion escape, prebiotic UV, photosynthetic light); escape threshold anchored to Earth's survival (floor ~113x, central 336x) with background-gas inventory 1.2 bar; metallicity-dependent rocky-planet occurrence; environment-tied bridging of short habitability gaps and no hard 100-Myr origin window; Earth-chronology habitat labels; serial cross-check uses the Galactic hazard; the five old test failures fixed; all new knobs sampled.
- New regression tests: `test_v5214_review_fixes.py`. Checkpoints from earlier versions are incompatible.
- Second review pass:
  - **Bug fix, gap bridging:** the start and end of each non-viable run were paired off by one whenever the record began non-viable (nearly every planet), so no gap was ever bridged while the counter reported ~half of all planets. Bridging now works (~1% of planets); regression test added.
  - **Double count removed, escape energy:** background gas is no longer stripped while the planet is in the runaway-greenhouse phase, whose XUV energy the water-loss model already spends on H/O escape.
  - **Snowball assumptions revised:**
    - The 50% warm-time cut is replaced by a warm-time evolution clock (`climate_limit_cycle_warm_clock`, `climate_snowball_evolution_rate`). It is exact under importance sampling. Under-ice evolution runs at 0.3 of the warm pace by default, after Earth's Cryogenian record.
    - Cycling planets survive while each snowball phase lasts ≤ `habitability_gap_tolerance_gyr`, using an absolute CO2 supply (`climate_co2_outgassing_bar_gyr`, 60 bar/Gyr).
    - Reducing-gas warming at bar-level CO2 (`climate_reducing_gas_warming_k`, 10 K).
    - Sun-like snowball albedo 0.60 → 0.57, calibrated to cloud- and dust-inclusive GCM deglaciation thresholds.
    - New regression tests.

## v5.2.13 — 2026-12-01

- Added a reduced-order carbon cycle with explicit atmospheric CO2, temperature-dependent silicate weathering, and volcanic outgassing.
- Added distinct biological origin histories after complete sterilization within an otherwise continuously habitable interval.
- Updated extinction-hazard accounting to avoid double counting pre-sampled sterilizations.
- Aggregated habitat-state statistics by parent planet and preserved distinct independent civilization events.
- Added sensitivity parameters for uncertain carbon-cycle and sterilization processes.

## v5.2.12

- Added a composition-aware oxygen/pressure climate approximation and an Earth-reference energy balance.
- Calibrated stellar-population sampling to the configured mixture of surviving Galactic components.
- Supported independent biological origin attempts following disconnected habitable intervals.

## v5.2.11

- Corrected water reservoir accounting and restricted Kimura–Ikoma-based water sampling to its published M-dwarf domain.
- Separated hypothetical intelligent-species longevity from technological lifetime.
- Corrected multiple coupled geological and evolutionary timing assumptions.

## v5.2.10

- Added trend-adjusted alive-now estimation and explicit low-support diagnostics.
- Corrected high-oxygen population/spatial recombination and checkpoint reporting.

Earlier history is available in previous private release archives. Those snapshots are not part of this source distribution because their physics and checkpoint state are incompatible with v5.2.13.
