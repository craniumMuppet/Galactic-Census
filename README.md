# Galactic Census

**A Monte Carlo simulator of life, intelligence and civilizations in the Milky Way.**

Galactic Census builds a synthetic Milky Way star by star (or cell by cell), gives those stars planets, evolves each planet's climate, water, atmosphere and geology through time, and then asks — under assumptions you choose — whether life starts, whether it evolves to intelligence, and whether that intelligent species is still around today. Repeating this many times gives a distribution of outcomes rather than a single Drake-equation number.

> **Current model: v5.2.16** · [Methods and limitations](MODEL_METHODS.md) · [Science notes](SCIENCE_NOTES.md) · [Changelog](CHANGELOG.md) · [Known issues](KNOWN_ISSUES.md)
>
> The results are **conditional scenario counts**. They depend on astrophysical and biological assumptions that nobody can currently measure (for example, how likely life is to start). The model tells you what follows *if* those assumptions hold; it does not tell you how many civilizations actually exist.

---

## Contents

- [What it does](#what-it-does)
- [How the model works](#how-the-model-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [How to run it](#how-to-run-it)
- [Variables](#variables)
- [Settings presets](#settings-presets)
- [Outputs and figures](#outputs-and-figures)
- [Testing](#testing)
- [Scientific limits](#scientific-limits)
- [Sources and references](#sources-and-references)
- [Repository layout](#repository-layout)
- [License](#license)

---

## What it does

- Samples a realistic Milky Way stellar population: star-formation history, initial mass function, metallicity, Galactic components (thin/thick disk, bulge, halo) and radial migration of stars.
- Places rocky planets in the habitable zone using exoplanet occurrence rates and the Kopparapu et al. habitable-zone limits.
- Evolves each planet through time: stellar brightening, pre-main-sequence water loss, atmospheric escape, volcanic outgassing, plate tectonics, water reservoirs, and a reduced-order CO₂/silicate-weathering climate (including snowball episodes).
- Runs biology on top of that environment: the origin of life, a series of difficult evolutionary steps ("hard steps"), mass extinctions, sterilizing events and new origins after sterilization.
- Optionally applies **Rare Earth** filters (large moon, giant planet architecture, narrow star/planet masses) and **COPT** filters (continents, oceans, plate tectonics).
- Estimates how many intelligent species have ever arisen, how many are alive now, how far away the nearest one is likely to be, and how sensitive those answers are to each uncertain input.
- Comes with a desktop GUI (with plain-language help on every control), JSON presets, checkpoint/resume for long runs, and automatic publication-ready figures.

### Origins

The project builds on the **Monte Carlo Realisation (MCR)** approach introduced by Duncan Forgan:

- Forgan, D. H. (2009). A numerical testbed for hypotheses of extraterrestrial life and intelligence. *International Journal of Astrobiology*, 8(2), 121–131. [doi:10.1017/S1473550408004321](https://doi.org/10.1017/S1473550408004321) · [arXiv:0810.2222](https://arxiv.org/abs/0810.2222)
- Forgan, D. H. & Rice, K. (2010). Numerical testing of the Rare Earth Hypothesis using Monte Carlo realisation techniques. *International Journal of Astrobiology*, 9(2), 73–80. [doi:10.1017/S1473550410000030](https://doi.org/10.1017/S1473550410000030) · [arXiv:1001.1680](https://arxiv.org/abs/1001.1680)

This is an independent implementation. It is not affiliated with or endorsed by Duncan Forgan or his co-authors, and its physics, parameters and results are its own and should not be attributed to them.

---

## How the model works

Each **Monte Carlo realisation (MCR)** is one complete synthetic Galaxy. A run repeats several MCRs to show random scatter, and can repeat the whole thing over several **parameter sets** to show how much the answer depends on the uncertain assumptions.

```
 Stars ──► Planets ──► Environment through time ──► Biology ──► Civilizations ──► Galaxy totals
 (age,      (rocky HZ    (climate, CO₂, water,      (origin,     (lifetime,        (N_intelligent,
  mass,      planets,     atmosphere, tectonics,     hard steps,  alive now?,       N_alive_now,
  [Fe/H],    moons,       XUV escape, Galactic       extinctions, technological    nearest distance,
  position)  giants)      hazards)                   sterilization) phase)          figures, JSON)
```

1. **Stellar population.** Stars are drawn with ages from a Galactic star-formation history, masses from an initial mass function, metallicities and radii in the Galaxy. Luminosity and temperature evolve along stellar tracks (`stellar_track_grid.npz`).
2. **Planets.** Rocky habitable-zone planets are assigned using occurrence rates by spectral type (`eta_hz_*`), binary stability, and (in Rare Earth scenarios) moon and giant-planet architecture.
3. **Environment.** In the default *coupled* mode each planet is stepped through time: the habitable zone moves as the star brightens, the atmosphere is outgassed and stripped, water is lost or exchanged with the mantle, tectonics switch between mobile, episodic and stagnant lids, and the carbon cycle sets the surface temperature.
4. **Biology.** Life can originate during habitable intervals (`f_life` is a probability per reference window). Evolution to intelligence needs `n_steps` successive advances whose timing is set by the chosen evolutionary clock. Extinctions can set progress back; sterilization can end a biosphere and allow a new, independent origin.
5. **Civilizations.** Each intelligent species gets a lifetime drawn from a distribution (`t_civ`, `t_civ_std`). Several estimators turn the sampled birth history into an "alive now" count.
6. **Weighting.** In `weighted_galaxy` mode every synthetic cell carries the number of real Milky Way stars it stands for. Rare outcomes are resolved with **importance sampling** so they are not rounded to zero.

The full mathematical description is in [MODEL_METHODS.md](MODEL_METHODS.md) and [SCIENCE_NOTES.md](SCIENCE_NOTES.md).

---

## Requirements

| Requirement | Details |
| --- | --- |
| Python | CPython **3.10 or later** (tested up to 3.14) |
| Python packages | `numpy >= 1.24`, `matplotlib >= 3.7` (see [requirements.txt](requirements.txt)) |
| GUI | Tkinter (included with the python.org installers on Windows/macOS; on Linux install e.g. `python3-tk`) |
| Data file | `stellar_track_grid.npz` — included, must stay next to `galactic_census.py` |
| Optional data | Kimura & Ikoma (2022) M-dwarf water tables — **not included**, downloaded from the authors (see below) |
| Hardware | Any modern machine for quick runs. Production runs (tens of millions of cells × several MCRs) benefit from multiple cores and several GB of RAM; use `--workers` to control parallelism. |

---

## Installation

```bash
git clone <this repository URL>
cd galactic_census
python -m pip install -r requirements.txt
```

A virtual environment is recommended but not required:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Optional: Kimura–Ikoma water data

Only needed if you want `copt_water_model = kimura_ikoma_approx`. The default `lognormal` water model needs no extra data. The tables are downloaded **directly from the original authors** and are not redistributed here.

- **GUI:** open **Run & Modes** and click **Download / Verify data** next to *Kimura–Ikoma M-dwarf water tables* (also available under **COPT & Geophysics**). The download runs in the background, validates the archive and saves it beside the model. Downloading does **not** switch the water model; select `kimura_ikoma_approx` yourself.
- **Command line:**

  ```bash
  python install_kimura_data.py
  ```

  The installer is pinned to upstream commit `7abb392` and checks the Git blob hashes of all four archives. See [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md).

---

## How to run it

### 1. Desktop GUI (recommended)

- **Windows:** double-click `run_gui.bat`, or run `python galactic_census_gui.py`
- **Linux/macOS:** `sh run_gui.sh`, or `python3 galactic_census_gui.py`

Pick a preset (for example **Coupled environment + hybrid evolution** or **Quick test - baseline**), adjust any values, and press Run. Every field has a help tooltip explaining what it means. Settings can be saved to and loaded from JSON. Checkpointed runs can be resumed with **Resume previous run…**.

### 2. Command line

Quick functionality check (seconds to minutes):

```bash
python galactic_census.py --settings_file settings_coupled_hybrid.json --n_cells 1500 --n_mcr 1 --no_serial_validation --no_plot --summary_json smoke_summary.json
```

Earth-history consistency check (no Galaxy simulation):

```bash
python galactic_census.py --earth_history_report --hypothesis all_plus_ultra
```

Weighted Ultra Strict production run (demanding; pick a cell count that suits your machine):

```bash
python galactic_census.py --settings_file settings_ultra_strict_stress_test.json --n_cells 25000000 --n_mcr 8 --workers 4 --checkpoint --summary_json results/ultra_strict_summary.json --gallery_dir results/figures --outfile results/figures/combined_results.png
```

Broad uncertainty run with variance attribution (use at least 8 parameter sets; more for stable shares):

```bash
python galactic_census.py --settings_file settings_coupled_hybrid.json --hypothesis baseline --sample_uncertain_params --param_sets 40 --uncertainty_prior_mode broad_epistemic --n_cells 200000 --n_mcr 2 --summary_json results/broad_summary.json --no_plot
```

Show every command-line option:

```bash
python galactic_census.py --help
```

**Tips**

- `--settings_file` loads a GUI/preset JSON; flags given after it override individual values.
- Selecting **Ultra Strict realistic stress test** in the GUI (or its settings file) loads the matching Galactic and biological settings together. Choosing the hypothesis alone changes only the scenario-specific subset. For the earlier Galactic inputs on the updated solver, append `--n_stars_mw 250000000000 --recent_sfr_fraction 1 --copt_apply_mass_filter`.
- Check `run_diagnostics` in the summary JSON (stellar budget and warnings) before quoting any present-day count or distance. Fewer than ~8 effective births in the last 100 Myr means the recent history is unresolved.

---

## Variables

The model has several hundred parameters. The most important ones are listed below; **every** parameter has a plain-language description in the GUI (hover/help) and in [`galactic_census_gui_help.py`](galactic_census_gui_help.py). Times are in **Gyr** (billions of years) unless stated.

### Run controls

| Variable (CLI flag) | Default | Meaning |
| --- | --- | --- |
| `galaxy_mode` | `sampled_monte_carlo` | `sampled_monte_carlo`: simulate a sample of stars and scale up afterwards (quick). `weighted_galaxy`: each synthetic cell carries its Milky Way weight throughout (for final estimates). |
| `hypothesis` | `both` | Scenario: `baseline`, `rare_earth_loose` / `_moderate` / `_strict` / `_ultra_strict`, or comparison sets such as `compare`, `all`, `all_plus_ultra`. |
| `n_mcr` | 10 | Number of Monte Carlo realisations (complete synthetic Galaxies). More = better estimate of random scatter. |
| `workers` | 0 | Parallel worker processes; 0 = automatic (up to 4). |
| `n_stars` | 500 000 | Stars per MCR in sampled mode. |
| `n_cells` | 2 000 000 | Synthetic cells per MCR in weighted mode. More cells resolve rarer outcomes. |
| `n_stars_mw` | 2.5 × 10¹¹ | Number of Milky Way stars represented (Ultra Strict uses 1.52 × 10¹¹). |
| `seed_offset` | 0 | Random seed; the same settings + seed reproduce the same run. |
| `settings_file` | — | JSON preset/GUI settings to load. |
| `summary_json` | — | Write machine-readable results here. |
| `checkpoint` / `resume` | off | Save resumable state after each stellar chunk / resume a matching run. |
| `no_plot`, `no_gallery`, `gallery_dir`, `gallery_png_only` | — | Control figure output. |

### Biology and civilizations

| Variable | Default | Meaning |
| --- | --- | --- |
| `f_life` | 0.04 | Probability that life originates on a planet that passed the physical filters, per reference window (`abiogenesis_reference_window_gyr`, 4.5 Gyr) with the default `time_hazard` clock. Deeply uncertain. |
| `n_steps` | 5 | Number of major evolutionary advances needed to reach a technological species. |
| `evolution_clock_model` | `legacy_normal` (presets use `hybrid`) | How step timing works: `hard_steps` (independent exponential waits), `environmental_windows` (environment readiness gates), `hybrid` (both, recommended), `legacy_normal` (older normal waits). |
| `life_model` | `full_extinction_model` | Whether mass extinctions can pause or reset evolutionary progress (`fast_no_extinction_effect` ignores them). |
| `abiogenesis_restart_mode` | `after_sterilization` | Whether a new, independent origin of life can happen after a sterilizing event or climate shutdown. |
| `t_civ` (`t_civ_mean`) | 0.00035 | Mean lifetime of an intelligent species in Gyr (0.00035 = 350 000 years). This is species survival, not radio-detectability. |
| `t_civ_std`, `t_civ_min` | 0.0006, 0.0001 | Spread and minimum of the lifetime distribution. |
| `lifetime_model` | `lognormal` | Lifetime distribution shape (`lognormal` or `normal_clamped`). |
| `alive_now_estimator` | `trend_adjusted_birth_history` | Method for turning the birth history into an "alive now" count; older estimators are kept for comparison. |
| `importance_sampling` | on | Simulates rare biology more often and down-weights it exactly, so rare outcomes are resolved instead of reading as zero. |

### Planets, climate and geology

| Variable | Default | Meaning |
| --- | --- | --- |
| `planet_occurrence_model` | `hz_occurrence` | Occurrence-rate-based rocky habitable-zone planets (or `legacy_system`). |
| `eta_hz_m`, `eta_hz_k`, `eta_hz_g`, `eta_hz_f` | see `--help` | Fraction of M/K/G/F stars with a rocky habitable-zone planet. |
| `hz_model` | `kopparapu` | Habitable-zone limits from Kopparapu et al. (or `legacy_distance`). |
| `environment_model` | `coupled` | `coupled` evolves atmosphere, water, land and interior together through time; `legacy` applies one-time screens. |
| `climate_model` | `carbon_cycle_0d` | Reduced-order CO₂ greenhouse + silicate-weathering thermostat (alternatives: `grey_energy_balance`, `hz_only_legacy`). |
| `atmosphere_escape_hydro_threshold_xuv` | 336 | XUV flux (× present Earth) above which an Earth-mass atmosphere blows off. Very uncertain and strongly controls M-dwarf results; sample it. |
| `copt_mode` | `none` | Continents–oceans–plate-tectonics filter: `none`, `conditional` (recommended), `drake_proxy`. |
| `copt_water_model` | `lognormal` | Water-inventory distribution; `kimura_ikoma_approx` needs the optional data. |
| `copt_apply_mass_filter` | depends on preset | Extra planet-mass prior for tectonics. |

### Galaxy and hazards

| Variable | Default | Meaning |
| --- | --- | --- |
| `recent_sfr_fraction` | 1.0 | Star-formation rate in the last Gyr relative to the 8-Gyr mean (Ultra Strict: 0.324). |
| `radial_migration_sigma_kpc_sqrt_gyr` | 1.27 | Strength of stellar radial migration (≈ 3.6 kpc after 8 Gyr). |
| `galactic_extinction_fraction`, `sterilization_probability_per_event` | see `--help` | Share of extinctions from Galactic sources (supernovae, GRBs) and the chance an event sterilizes a planet. |
| `westby` | `both` | Optional age/metallicity screen after Westby & Conselice (`none`, `weak`, `strong`, `both`). |

### Uncertainty analysis

| Variable | Default | Meaning |
| --- | --- | --- |
| `sample_uncertain_params` | off | Draw uncertain inputs anew for each parameter set instead of treating them as exact. |
| `param_sets` | 1 | Number of outer parameter sets. |
| `uncertainty_prior_mode` | `scenario_narrow` | `broad_epistemic` samples poorly known biology over orders of magnitude and reports which inputs drive the variance. |
| `science_suite` | `none` | `clocks` / `structure`: run alternative evolutionary clocks or tectonic structures side by side. |

Some advanced parameters are only set through the settings JSON (`model_params` block) or the GUI, not the command line.

### Output variables

| Output | Meaning |
| --- | --- |
| `N_intelligent` | Intelligent species born in the Milky Way up to the present. |
| `N_ever` | Births including the configured future horizon (5 Gyr beyond today by default). |
| `N_alive_now` | Expected intelligent species alive today, integrated over the lifetime distribution. |
| `N_technological_now` | Of those, how many are in the assumed technological phase (10 kyr by default) × adoption probability. |
| Nearest-civilization distance | Conditional distance to the nearest surviving civilization, plus the probability that any exists. |
| `run_diagnostics` | One entry per MCR: stellar budget, effective sample sizes and warnings. Read these before quoting results. |
| Variance attribution | With `broad_epistemic`: share of the spread in log₁₀ counts explained by each uncertain input. |

Unresolved estimates are reported as unresolved, **not** as zero.

---

## Settings presets

| File | Scenario |
| --- | --- |
| `galactic_census_gui_settings.json` | Standard GUI settings |
| `settings_coupled_hybrid.json` | Coupled environment with hybrid evolutionary clocks (recommended central setup) |
| `settings_ultra_strict_stress_test.json` | Restrictive Rare Earth stress test calibrated to the Milky Way's stellar mass and star-formation rate |
| `settings_ultra_strict_sterilization_sensitivity.json` | Hypothetical nonzero sterilization-rate sensitivity |
| `settings_legacy_comparison.json` | Older physical assumptions, for comparison with earlier versions |

The standard presets use the `lognormal` water model and need no external dataset.

---

## Outputs and figures

Every finished run with plotting enabled writes individual PNG and SVG figures built from that run's numbers (no illustrative or invented data). Files go to `results/figures/` by default, or a unique `gui_runs/figures_*/` folder from the GUI.

- **Population outcomes:** intelligent-species births, historical births, alive-now and technological-phase counts, with 5th–95th percentile Monte Carlo spreads.
- **Alive-now diagnostics:** comparison of estimators and recent-birth sampling support.
- **Civilization birth history:** recent-lookback histogram when enough birth events exist.
- **Habitability states:** model-defined planetary habitation categories.
- **Galactic radial distribution:** sampled civilization host radii (not a fabricated 2-D map).
- **Nearest extant civilization:** conditional distances and the probability of any survivor.
- **Co-temporal pairs:** sampled separations where pair data exist.

Figures without supporting data are skipped. `gallery_manifest.json` lists all figures and their numerical coverage. Use `--no_gallery` to skip the gallery, `--no_plot` to skip all images, `--gallery_png_only` to skip SVG.

To publish figures on GitHub:

```bash
python export_github_figures.py
```

This copies the newest completed gallery (or `--source PATH`) to `docs/figures/` and regenerates [docs/FIGURES.md](docs/FIGURES.md). Don't publish tiny smoke-test runs as scientific results.

**Checkpoints and resuming.** JSON summaries, plots, GUI run folders and checkpoints are generated locally and ignored by Git. Checkpoints use Python pickle — only load ones you trust. Resuming requires matching source, settings and run metadata; start fresh runs after upgrading the model.

---

## Testing

Targeted checks for the current model:

```bash
python -m unittest -q test_v5214_review_fixes.py test_v5213_science.py test_v5212_science.py test_v5211_science.py test_v5210_alive.py test_v529_adaptive_alive.py
```

Ultra Strict stellar calibration check:

```bash
python -m unittest -v test_ultra_strict_calibration
```

Raw Kimura–Ikoma tests are skipped if that optional data isn't downloaded. Some older tests contain historical assertions not yet updated for the current model; see [TESTING.md](TESTING.md) and [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

---

## Scientific limits

- The default `carbon_cycle_0d` climate is a reduced-order greenhouse and silicate-weathering proxy, **not** a photochemical, radiative-convective or 3-D climate model. Since v5.2.14 its bar-level CO₂ response is calibrated to reach the Kopparapu maximum-greenhouse edge.
- M-dwarf results depend strongly on the uncertain hydrodynamic-escape threshold (`atmosphere_escape_hydro_threshold_xuv`); sample it rather than relying on the central value.
- The probability of abiogenesis, evolutionary step timings, extinction risks and civilization lifetimes are **scenario assumptions**. None of the cited papers supplies a measured universal `f_life`, technological lifetime or probability of intelligence.
- Validation checks numerical consistency and reproducibility. It does not show that the biological assumptions are true.

---

## Sources and references

Detailed discussion of how each source is used is in [SCIENCE_NOTES.md](SCIENCE_NOTES.md), [MODEL_METHODS.md](MODEL_METHODS.md) and [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md). Citing a paper here means it informed a modelling choice; it does not mean its authors endorse this model.

### Monte Carlo framework

- Forgan, D. H. (2009). *International Journal of Astrobiology* 8, 121. [doi:10.1017/S1473550408004321](https://doi.org/10.1017/S1473550408004321)
- Forgan, D. H. & Rice, K. (2010). *International Journal of Astrobiology* 9, 73. [doi:10.1017/S1473550410000030](https://doi.org/10.1017/S1473550410000030)

### Stars and the Galaxy

- Hurley, Pols & Tout (2000). Comprehensive analytic formulae for stellar evolution (SSE main-sequence tracks). *MNRAS* 315, 543. [doi:10.1046/j.1365-8711.2000.03426.x](https://doi.org/10.1046/j.1365-8711.2000.03426.x)
- Baraffe, Homeier, Allard & Chabrier (2015). BHAC15 low-mass pre-main-sequence tracks. *A&A* 577, A42. [doi:10.1051/0004-6361/201425481](https://doi.org/10.1051/0004-6361/201425481) · [data](https://perso.ens-lyon.fr/isabelle.baraffe/BHAC15dir/)
- Siess, Dufour & Forestini (2000). Pre-main-sequence metallicity scaling. *A&A* 358, 593.
- Licquia & Newman (2015). Milky Way stellar mass and star-formation rate. *ApJ* 806, 96. [arXiv:1407.1078](https://arxiv.org/abs/1407.1078)
- Hasani Zonoozi et al. (2019), section 2.4 — summary of the Renzini & Ciotti remnant-mass prescription. *MNRAS* 483, 46. [link](https://academic.oup.com/mnras/article/483/1/46/5144227)
- Frankel et al. (2018). Radial migration in the Milky Way disk. *ApJ* 865, 96.
- Wood et al. (2005; 2014). Stellar wind mass-loss and activity relations. *ApJ*.
- Westby & Conselice (2020). The Astrobiological Copernican Weak and Strong Limits for Intelligent Life. *ApJ* 896, 58.

### Planets and habitable zones

- Kopparapu et al. (2013). Habitable zones around main-sequence stars. *ApJ* 765, 131.
- Kopparapu et al. (2014). Habitable zones: dependence on planetary mass. *ApJL* 787, L29. [doi:10.1088/2041-8205/787/2/L29](https://doi.org/10.1088/2041-8205/787/2/L29)
- Bergsten et al. (2026). Unresolved stellar companions and Kepler small-planet occurrence rates. [arXiv:2601.16031](https://arxiv.org/abs/2601.16031)
- Horner & Jones (2008). Jupiter – friend or foe? I: The asteroids. *International Journal of Astrobiology* 7. [doi:10.1017/S1473550408004187](https://doi.org/10.1017/S1473550408004187)
- Kimura & Ikoma (2022). Predicted diversity in water content of terrestrial exoplanets orbiting M dwarfs. *Nature Astronomy*. [doi:10.1038/s41550-022-01781-1](https://doi.org/10.1038/s41550-022-01781-1) · [data](https://github.com/TadahiroKimura/Kimura-Ikoma2022)
- Gladman et al. (1996). Tidal spin-down / synchronous rotation. *Icarus* 122, 166.
- Joshi, Haberle & Reynolds (1997); Wordsworth (2015). Atmospheric collapse on tidally locked planets.

### Climate and the carbon cycle

- Walker, Hays & Kasting (1981). A negative feedback mechanism for the long-term stabilization of Earth's surface temperature. *JGR* 86, 9776. [doi:10.1029/JC086iC10p09776](https://doi.org/10.1029/JC086iC10p09776)
- Graham et al. (2024). Substantial extension of the lifetime of the terrestrial biosphere. *Planetary Science Journal*. [doi:10.3847/PSJ/ad7856](https://doi.org/10.3847/PSJ/ad7856)
- Menou (2015). *EPSL* 429, 20 — climate limit cycles on habitable planets.
- Haqq-Misra et al. (2016). *ApJ* 827, 120 — limit-cycle climates in the habitable zone.
- Kadoya & Tajika (2014). Conditions for oceans on Earth-like planets orbiting within the habitable zone.
- Pierrehumbert (2005); Hu et al. (2011); Abbot & Pierrehumbert (2010); Abbot et al. (2012). Snowball Earth deglaciation thresholds.
- Shields et al. (2013). Ice-albedo feedback for planets around cool stars. *Astrobiology*.
- Ramirez et al. (2014); Wordsworth et al. (2017); Ramirez & Kaltenegger (2017). H₂/CH₄ collision-induced warming in CO₂ atmospheres.
- Glaser et al. (2025). Continental orientation and the climate of land-dominated, arid planets. *PSJ* 6, 111. [doi:10.3847/PSJ/adccb6](https://doi.org/10.3847/PSJ/adccb6)
- Johnson & Goldblatt (2015). *Earth-Science Reviews* 148, 150.

### Atmospheric escape and stellar activity

- Tian et al. (2008). *JGR* 113, E05008 — thermospheric response to high XUV.
- Johnstone et al. (2019). *A&A* 624, L10 — hydrodynamic escape thresholds.
- Nakayama, Ikoma & Terada (2022). *ApJ* 937, 72 — atmospheres under extreme XUV.
- Garcia-Sage et al. (2017); Dong et al. (2017). Ion escape from Proxima b-like planets. *ApJL*.

### Geology, water and interiors

- Cowan & Abbot (2014). *ApJ* 781, 27 — water cycling between ocean and mantle.
- Unterborn et al. (2015). *ApJ* 806, 139 — radiogenic heating variation between planets.
- Valley et al. (2026). Contemporaneous mobile- and stagnant-lid tectonics on the Hadean Earth. *Nature*. [doi:10.1038/s41586-025-10066-2](https://doi.org/10.1038/s41586-025-10066-2)
- Hill, Kane, Foley & Schaefer (2026). Smaller Than Earth Habitability Model (STEHM). [arXiv:2605.00170](https://arxiv.org/abs/2605.00170)
- Spohn et al. (2026). Exo-geoscience perspectives beyond habitability. *Space Science Reviews* 222, 9. [doi:10.1007/s11214-026-01265-y](https://doi.org/10.1007/s11214-026-01265-y)

### Origin of life and evolution

- Carter (1983). *Phil. Trans. R. Soc. A* 310, 347 — the hard-steps argument.
- Watson (2008). *Astrobiology* 8, 175 — implications of an anthropic model of evolution.
- Snyder-Beattie et al. (2021). *Astrobiology* 21, 265 — timing of evolutionary transitions.
- Spiegel & Turner (2012). *PNAS* 109, 395 — Bayesian analysis of the early emergence of life.
- Mills et al. (2025). *Science Advances* 11, eads5698 — environmental windows vs. hard steps. [doi:10.1126/sciadv.ads5698](https://doi.org/10.1126/sciadv.ads5698) · [arXiv:2408.10293](https://arxiv.org/abs/2408.10293)
- Ranjan et al. (2017); Rimmer et al. (2018). Prebiotic UV around cool stars.
- Lehmer et al. (2018). Photosynthesis and stellar light.
- Love et al. (2009). Cryogenian sponge biomarkers. *Nature*.

### Data credits

- `stellar_track_grid.npz` is a resampled grid derived from Hurley, Pols & Tout (2000) and Baraffe et al. (2015). If you reuse it, cite them. See [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md).
- Kimura–Ikoma data are downloaded from the authors and remain governed by their rights.

---

## Repository layout

| Path | Contents |
| --- | --- |
| `galactic_census.py` | The model and command-line interface |
| `galactic_census_gui.py` | Tkinter desktop GUI |
| `galactic_census_gui_help.py` | Plain-language help for every GUI control and parameter |
| `galactic_census_gallery.py` | Figure gallery generation |
| `export_github_figures.py` | Copies a finished gallery into `docs/` for GitHub |
| `install_kimura_data.py` | Pinned downloader for the optional Kimura–Ikoma data |
| `stellar_track_grid.npz` | Stellar evolution grid (required) |
| `settings_*.json` | Scenario presets |
| `test_*.py`, `validation/` | Tests and validation scripts |
| `MODEL_METHODS.md`, `SCIENCE_NOTES.md` | Methods, assumptions and literature |
| `CHANGELOG.md`, `KNOWN_ISSUES.md`, `TESTING.md`, `THIRD_PARTY_DATA.md` | Project notes |

---

## License

The code and documentation are released under the [MIT License](LICENSE). The license covers this project's own work. It does not change the terms of the cited scientific sources and does not cover the separately downloaded Kimura–Ikoma data. If you reuse `stellar_track_grid.npz`, please cite its sources as listed in [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md).
