# Known limitations and outstanding checks

## Test status

See [TESTING.md](TESTING.md) for the full suite and targeted regression checks.

## Timestep convergence (fixed in v5.2.14)

The 50- vs 25-Myr comparison agrees to <0.5% in pressure and heat flow. Escape is integrated from disk dispersal over log-spaced sub-steps, and origin draws no longer depend on the step count. A 100-Myr step still under-resolves the earliest escape phase of sub-Earth planets, so keep `environment_step_gyr <= 0.05`.

## Scientific limits that remain

- The [Ultra Strict calibration](MODEL_METHODS.md) matches integrated mass and recent formation rate approximately. Its decline shape, remnant prescription and radial distribution remain uncertain. Other presets may use different Galactic inputs.
- Stellar interpolation still clamps metallicities outside the packaged grid. The extrapolation of planet occurrence on these hosts remains a source of uncertainty.
- The nearest-distance warning is a sampling check based on the fitted intensity and temporal effective sample size. A sufficient local sample still requires separate validation.

- **Climate model:** the reduced-order climate is not a radiative-convective or photochemical simulation, and it has no clouds. Two pieces are calibrations rather than spectroscopy:
  - the bar-level CO2 response is calibrated to the Kopparapu maximum-greenhouse edge;
  - the ice-albedo hysteresis uses one snowball albedo per stellar temperature.
- **Limit cycles:** the climate model averages the warm and frozen portions of each cycle within a climate step. Evolution accumulates biological time from those local rates. The under-ice rate (`climate_snowball_evolution_rate`, default 0.3) remains a scenario parameter. The fixed snowball albedo can overstate how hard it is to thaw under a dense CO2 atmosphere.
- **M-dwarf hazards are reduced-order:**
  - stellar-wind ion escape uses an activity scaling with an uncertain exponent;
  - the prebiotic-UV and photosynthesis factors are scenario values.
  
  All are sampled. With the defaults, M-dwarf HZ planets lose their background atmospheres during their stars' active phase. Published studies disagree on this.
- **Escape threshold:** the hydrodynamic-escape threshold is floored by Earth's own survival (~113× present XUV). Without CO2 thermospheric cooling the model cannot represent lower thresholds for CO2-poor atmospheres.
- **Biology is still assumption-driven:** abiogenesis, hard-step durations, species lifetime (central mean 350 kyr), technological adoption (default 1, an upper bound; GUI Biology tab) and the extinction-collapse rule remain assumptions. Use `uncertainty_prior_mode=broad_epistemic` with enough parameter sets (≥40 recommended).
- **Resolution:** rare biological outcomes are resolved by importance sampling. The environment still has a floor: if no sampled planet is habitable at all, the count is zero. `N_alive_now` needs enough recent births; increase `n_cells` or `n_mcr` if it reports low support.
- **Alive-now estimate:** today's birth rate is inferred by fitting a smooth trend through births over the past 3–8 Gyr, and a sharp recent change would be missed. The last 100 Myr is checked where support allows, and a mismatch is flagged.
- **Land and tectonics:**
  - continental growth is not modelled;
  - `tectonic_regime=mixture` stacks a random tectonic-style prior on Korenaga's mobile-lid test, though that had no detectable effect in testing.
- **Galactic hazards:** they are 5% of extinctions, a scenario choice.
- **Checkpoints** require a fresh run for v5.2.16. Earlier physics results and checkpoints belong to their original versions.
- **Data rights:** third-party numerical-grid rights need independent review before a public repository is released. The optional Kimura–Ikoma source archive is excluded.
