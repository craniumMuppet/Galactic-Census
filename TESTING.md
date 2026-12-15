# Testing and limitations

The test modules check numerical invariants, configuration handling, and selected simulation pathways. They do **not** validate the unknown astrophysical or biological probabilities against observations.

Release verification for v5.2.15 on Windows ran all 242 discovered tests. 238 passed and four skipped because the optional Kimura–Ikoma data was absent. The coupled baseline and Ultra Strict each completed a 1,500-cell CLI smoke run. The recent birth samples left their present-day population estimates unresolved.

## Ultra Strict checks in v5.2.16

The following command tests recovery with and without a slowed neighbor, rejection of extinction candidates, tectonic phase coverage and recycling, past habitable intervals, radial migration, the Galactic mass budget, settings and exported warnings.

```bash
python -m unittest -v test_recovery_consistency test_tectonic_integration test_population_history_fixes test_ultra_strict_calibration test_v5_corrections.GUIState
```

For an end-to-end check, run the following command from the repository root.

```bash
python galactic_census.py --settings_file settings_ultra_strict_stress_test.json --n_cells 25000 --n_mcr 4 --workers 4 --no_serial_validation --no_plot --summary_json results/ultra_check.json
```

The reduced run checks that the solver and exported diagnostics agree. The four realizations with seeds 0–3 all reported low recent support and sparse samples for the nearest distance. The stellar mass regression uses a separate 400,000-cell stellar sample. Inspect `runs[].run_diagnostics[]` for the seed, fitted window, effective sample sizes, warnings and stellar budget. A calibration to mass and star formation cannot validate the evolutionary assumptions.

## Earlier scientific checks

```bash
python -m unittest -q test_v5215_science.py test_v5214_review_fixes.py test_v5213_science.py test_v5212_science.py test_v5211_science.py test_v5210_alive.py test_v529_adaptive_alive.py
```

Complete historical discovery:

```bash
python -m unittest discover -p 'test*.py'
```

`test_v5215_science.py` checks horizon invariance for a fixed origin and draws, extinction recovery under the new clock, later geological windows, the land gate, origin exposure across interruptions, technological phase counts and the migration and prior switches. Tests requiring raw Kimura–Ikoma data skip when that optional dataset is absent.

The original full-scale run checkpoints, per-user GUI settings, reanalysis results, and generated validation logs are intentionally not included in the repository. They are also excluded by `.gitignore`.

## Plotting and distribution checks (GitHub export)

```bash
python -m unittest -q test_github_outputs.py
```

This test uses deterministic **synthetic arrays only to verify figure rendering**; no simulated values from the fixture are included in the repository as scientific example results. The actual CLI smoke check uses `--n_cells` and `--n_mcr` explicitly and verifies PNG/SVG creation and honest omission of missing data. The optional raw Kimura download can be verified offline against a copy of the authors' archive using `install_kimura_data.validate_archive(...)`.

## Kimura–Ikoma GUI downloader

The GUI installer can be tested without Internet access or the authors' data (requires Tk and a display):

```bash
python -m unittest -q test_gui_kimura_download.py
```

On headless Linux with Xvfb:

```bash
xvfb-run -a python -m unittest -q test_gui_kimura_download.py
```

The tests exercise two GUI entry points, nonblocking installation, verification of existing files, repair after failed validation, and handling of network errors. The model's existing physical and simulation code has not been changed by this GUI addition.
