# Model methods and limitations — v5.2.16

## Ultra Strict calibration and changes in v5.2.16

The named GUI stress test and both Ultra Strict JSON files use a joint calibration to the present stellar mass and formation rate from [Licquia & Newman (2015)](https://arxiv.org/abs/1407.1078). The targets are 60.8 ± 11.4 billion solar masses and 1.65 ± 0.19 solar masses per year. Their [stellar mass definition](https://arxiv.org/pdf/1407.1078#page=9) includes remnants. This calibration fixes two integrated quantities. Many formation histories can satisfy them.

**Star counts and history.** The stellar sampler normalizes to 152 billion living stars, including the small pre-main-sequence population. The adopted initial mass function and ages then determine the number of past births. The last 8 Gyr retain their original total formation weight. With lookback time in Gyr, the relative rate is 0.324 for ages 0–1, rises linearly to 1.4056 at age 5 and stays there to age 8. The older history is unchanged. The breakpoints are scenario assumptions. The same rate history drives the component calibration, epoch-dependent hazards and radiogenic production. Future formation scales from the new recent rate.

**Mass budget.** Living stars retain their initial mass in this approximation. At main-sequence exit we assign a remnant using the [Renzini & Ciotti prescription summarized in section 2.4 of Hasani Zonoozi et al.](https://academic.oup.com/mnras/article/483/1/46/5144227). In solar units a progenitor of mass M leaves 0.077 M + 0.48 below 8.5, 1.4 between 8.5 and 40, and 0.5 M at and above 40. This neglects winds before exit, post-main-sequence lifetimes, ejected remnants and metallicity-dependent remnant masses. Future stars contribute nothing. The recent rate sums the *birth* masses formed within 1 Gyr, including those already dead, then divides by a billion years.

**Reproducing the calibration.** Run `python -m unittest -v test_ultra_strict_calibration` for the stellar-only check. To recalibrate, scale the number of surviving stars by the target mass divided by the simulated total mass. Scale `recent_sfr_fraction` by the target rate divided by the rate after that mass correction. Repeat with independent seeds because survival depends on age. The 152 billion and 0.324 inputs are rounded calibration choices. The general defaults of 250 billion and 1.0 remain available for other scenarios.

**Mass filters.** The named stress test sets `copt_apply_mass_filter=false` to avoid a second probabilistic selection on the same planet mass. The Rare Earth mass window retains its soft edges. Mass still affects the physical evolution, including gravity, heat, water and atmospheric loss. Use `--copt_apply_mass_filter` to test the second prior independently.

**Timing and space.** Extinction recovery pauses the remaining biological work while environmental readiness continues. Rejected events leave the recovery state unchanged. Episodic motion is integrated at the actual lid transitions, including fractional steps at entry and reset. Climate and rheology still use the chosen numerical step. Past habitable-zone calculations use elapsed stellar ages even for dead hosts. Disk migration draws a Gaussian conditioned on 0.2–30 kpc, with reflected intermediate excursions. This choice removes boundary pileups without calibrating the full radial profile.

**Reading the output.** Each `run_diagnostics` entry corresponds to the same position in the metric arrays. The stellar budget is available for full-history runs. Fewer than eight effective births within 100 Myr leaves recent variation unresolved. For a fitted population N the conditional Poisson median probes the fraction −ln[(1 + exp(−N))/2] / N of spatial intensity. Multiplying this fraction by the effective number of eligible births gives a rough sampling check. A value below one triggers a warning. A larger value alone cannot validate a local spatial distribution.

The habitation figures include only histories with a valid snapshot in the current episode. An episode whose sampled origin lies in the future can be absent. Zero completed stages can include a confirmed origin. A recorded final stage can persist after a species or its technological phase ends. Use the separate survival and technological-phase estimators for current occupancy. The Earth-history product uses a fixed origin at 0.4 Gyr as a proxy and does not marginalize over possible early origin times.

## Timing and population accounting in v5.2.15

- **Evolutionary progress.** Each stage wait uses biological time accumulated over the local warm and frozen conditions at each environmental step, beginning at the sampled origin. The model still averages individual snowball–thaw cycles within each step. Hybrid readiness gates and extinction events use calendar time. An extinction setback pauses or restarts the pending stage, and the optional radiation speed-up acts on the remaining biological wait. Extending an already specified climate history leaves the evolutionary progress on its earlier segment unchanged when the origin, event times and stage draws are held fixed.
- **Origins and continuity.** A bridged interruption can preserve an existing biosphere. Abiogenesis instead runs on the cumulative duration of eligible intervals, with the origin event mapped back to calendar time. Each sterilization resets the exposure for the subsequent attempt.
- **Geological eligibility.** In coupled `through_emergence` mode, the model retains all qualifying windows after the origin. A lineage ready outside a qualifying interval may emerge in a later one, provided it survives to that window. Eligibility resets when the underlying climate or geological requirements fail. Turning off the tectonic filter retains the specified land–ocean or water-inventory constraint. The existing survival cutoff at the end of the qualifying window still applies.
- **Technological phase.** The conditional phase begins at emergence. The direct estimator counts survival only for births within that phase and on worlds whose qualifying environment supports them at the present. The convolution estimator integrates the truncated survival function within each birth-age bin. The trend estimator weights the same truncated survival function by its fitted birth history. The adaptive and legacy rate estimators use their current-rate approximation. The result is multiplied by the adoption probability.
- **Controls.** Turning off radial migration removes radial displacement in the Galactic hazard calculation. Setting `sample_f_life_uncertainty=false` fixes the specified probability under either parameter prior.

## v5.2.14 changes to the methods below

The v5.2.13 description below still applies, with these review-driven replacements. Full rationale, measured effects and references are in the v5.2.14 section of `SCIENCE_NOTES.md`.

- **CO2 response (section 1).** `DeltaT_CO2 = s*x + k*max(x,0)^2`, with `x = ln(pCO2/p0)` and `s = lambda_T*5.35`. The coefficient `k` is set per planet and time step so that a 1-bar-background planet with that planet's albedo and opacity reaches 273.15 K + 0.5 K at its star's Kopparapu maximum-greenhouse flux when pCO2 = `climate_co2_max_bar` (8 bar).
- **Equilibrium pCO2.** The equilibrium is the stable root of the resulting quadratic. If that root is below freezing and `climate_weathering_freeze_mode=shutoff`, pCO2 rises until the planet reaches the freezing target (freeze-regulated) or the maximum greenhouse.
- **Domain bounds.** Only the lower pCO2 bound is "unresolved". The upper bound is physical saturation. Pre-v5.2.14 behaviour: `climate_co2_response_model=earth_log_linear`, `climate_weathering_freeze_mode=continuous`, `climate_co2_max_bar=1`.
- **Bulk escape.** The rate is `quiet*x/R + eps*max(F_XUV - x_c*(M/R)*F_XUV,E, 0)/(4e5 Pa * R)` in bar/s, where `x = F_XUV/F_XUV,E`. It is integrated from disk dispersal over log-spaced sub-steps in the first Gyr, skipping sub-steps in which the planet is inside the runaway-greenhouse limit (that XUV energy drives the H/O escape of `_pms_escape_history` instead).
- **Water exchange.** Exchange runs at 0.25/Gyr, with regassing × f^κ and degassing × f^−κ, where f is basin fullness relative to Earth.
- **Radiogenic heat.** Each isotope's abundance is scaled by its star-formation-weighted, decay-corrected formation abundance relative to the Solar System, plus lognormal scatter.
- **Extinction collapse.** A collapse removes at most `extinction_rollback_steps` recent stages (floor `extinction_rollback_floor_steps`). Phanerozoic rates apply from `extinction_complex_onset_steps` (default n_steps-1).
- **Outer loop.** `uncertainty_prior_mode=broad_epistemic` adds log-uniform biological priors, and summaries add a first-order variance attribution on log10 counts.
- **Earth-history diagnostic.** A per-experiment check reports P(origin ≤ 0.5 Gyr), P(intelligence by Earth's age | Earth-like origin), Earth's timing quantile and the joint probability.

# Model methods and limitations — v5.2.13 (retained description)

## Scope

This version implements two **scientifically motivated structural changes**: a separate atmospheric CO2/weathering feedback and an independent life-origin process after complete sterilization even when climate remained habitable. Neither improvement establishes an observed value for the probability of life, intelligence, the survival of a technological phase, or the number of Galactic civilizations. Historical v5.2.8–v5.2.12 checkpoints are not interchangeable with these physics and must **not** be resumed under v5.2.13.

## 1. Composition-aware 0-D CO2 thermostat

The climate calculation continues to obtain incident bolometric flux from stellar tracks and orbital distance. In `climate_model=carbon_cycle_0d` (default), it tracks three independently named atmospheric terms: background gas pressure `P_bg`, retained abiotic oxygen `P_O2` (unknown oxygen is left unresolved), and new carbon-dioxide partial pressure `pCO2`. Total atmospheric pressure includes all known terms. The background grey optical-depth proxy is **not** interpreted as carbon dioxide concentration.

The new CO2-specific terms are deliberately reduced order:

- Atmospheric temperature shift relative to the background model: `DeltaT_CO2 = lambda_T * 5.35 W m^-2 * ln(pCO2/p0)`, where `lambda_T=0.8 K/(W m^-2)` is a **scenario parameter**, `p0=2.8e-4 bar`. This empirical logarithmic forcing is locally Earth-like, not globally validated up to bars of CO2.
- Silicate-weathering proxy: `Fweather/Fweather,0 = land_factor*(pCO2/p0)^beta*exp[(Tsurface - 288.15 K)/Te]`, `beta=0.3`, `Te=13.7 K`. `land_factor=floor+(1-floor)*(exposed_land/0.30)^0.5`; positive floor approximates seafloor/noncontinental removal.
- Degassing proxy: `Fvolc/Fvolc,0 = mantle convective heat flux relative to Earth`, using the existing coupled mantle calculation.
- Solve the equilibrium `Fvolc = Fweather` in **log-pCO2 space** algebraically, with `Tsurface=Tbackground+DeltaT_CO2`. Update `pCO2` toward the equilibrium over the effective relaxation time `0.01 Gyr`, avoiding unstable explicit carbon integration over default 50-Myr climate time steps.
- Bounds (`climate_co2_min_bar`, `climate_co2_max_bar`) are model-domain limits, not physically established habitability boundaries. When pCO2 saturates one of these limits, both the central and high-oxygen-optimistic climates mark the corresponding interval unresolved rather than counting a successful civilization. The diagnostic `environment_carbon_cycle_out_of_domain_planets_equivalent` is reported.

**Important scientific limits:** This is not a self-consistent carbon-conserving mantle/ocean/crust chemistry network; weathering is treated by a quasi-steady effective reservoir. It does not solve atmospheric photochemistry, CO2 spectral saturation, clouds, H2O-vapor transfer, atmospheric vertical structure, oxygen-dependent chemistry, ocean alkalinity/pH, feedback hysteresis, or GCM-scale climate. The 5.35-coefficient extrapolates beyond its most secure Earth-like range; the coarse high-pCO2 domain is *hypothetical*. Therefore this model is a more informative habitability filter, not an empirically validated exoplanet atmospheric simulation. The grey-only and Kopparapu-orbit-only modes remain selectable for controlled structural sensitivity runs.

## 2. Biological origins following sterilization

`abiogenesis_restart_mode=after_sterilization` is now the default. It includes all of the v5.2.12 independent origins after environmental interruptions **plus** complete sterilization within an uninterrupted viable habitat.

1. The model calculates the **early-biosphere candidate hazard** with existing planetary and time-dependent Galactic terms along each sampled stellar orbit (Galactic position/time). The number of catastrophic sterilizations is an independently sampled Poisson thinning with parameter `sterilization_probability_per_event` times the integrated candidate hazard; actual reset times follow that hazard's nonstationary temporal distribution.
2. Each reset becomes a boundary between otherwise-habitable biological episodes. The existing constant-hazard origin process, contingent on the time available in each segment, samples a new Bernoulli event and a conditional first-origin time. Each new organism history separately undergoes evolutionary stage delays, ordinary mass extinctions, and extinction-driven setbacks. A civilization's environmental survival cannot cross the reset boundary.
3. Because catastrophes were **already sampled**, their contribution is subtracted from the ordinary candidate-extinction process before the vectorized full-extinction solver. This prevents a second draw of the same share of catastrophic hazards. Direct calls into the unsplit extinction simulator retain their original semantics.
4. More than one independent CETI birth **can** occur on the same planet across sterilization episodes. Planet-level habitable-state histograms are aggregated at each observation epoch and cannot count an extinct ancient biosphere as alive merely because it was historically complex.

**Important scientific limits:** The catastrophic hazard is taken from the early-biosphere candidate event frequency even if more complex ecosystems later develop, since a stage-specific complete-sterilization rate has not been measured. Catastrophe events are independent of abiogenesis waiting times except through available time; simultaneous independent abiogenesis lineages within one surviving biosphere are not modeled. The default catastrophe fraction remains `0.0` to avoid declaring an unsupported universal rate. `settings_ultra_strict_sterilization_sensitivity.json` provides **one explicitly hypothetical 1% sensitivity case** (not a probability derived from measurements). When the fraction is zero, the default restarts are only those caused by environmental interruptions, as in v5.2.12.

## 3. What cannot be fixed by source code alone

The following cannot be given unique scientific values from currently available evidence: the universal probability/rate of abiogenesis, five ``hard-step'' waiting-time scales, large-Moon necessity, technological adoption, species extinction hazard, and CETI longevity. The outer-parameter draw distributions are **scenario sensitivities, not observational posteriors**. Replacing them with seemingly precise constants would be scientifically misleading. Fully coupled 1D/3D radiative-convective climate and photochemistry would require a separately sourced and validated physical solver, gas-species opacities, boundary conditions, and (for population inference) a model of atmosphere formation and observational constraints. No such solver is claimed by this release.

## 4. Consistency checks used during development

- Exact analytic recovery of Earth-reference pCO2 at reference degassing, weathering, exposed land and 288.15 K background climate. Confirmed correct monotonic response to doubled/halved degassing and larger land/weathering exposure; independent substitution in the weathering equation returns the configured volcanic flux.
- The independent stellar-oxygen / background-gas / CO2 pressure terms sum consistently. The high-oxygen test changes climate and pCO2 equilibrium, not just a habitability gate. Legacy grey-only climate can be selected and retains its unchanged CO2 trace diagnostic.
- Explicit numerical comparisons of 100/50/25-Myr climate time steps show finite positive CO2 without unstable Euler oscillations; the residual differences in background atmospheric evolution are still visible rather than hidden.
- Randomized sterilization counts across 4,000 planets agree with the specified Poisson hazard to within test sampling error. Reset times are sorted and within the specified event window.
- A constant-irradiation planet can now have multiple biological segments without a climate interruption; the sum of segment time intervals equals the original habitable duration. Their independent origin probabilities compose to the expected total under a Poisson clock.
- A synthetic ancient completed civilization and an extant microbial lineage on the same planet are counted as one current microbial state—not an extinct high-complexity state carried into the present.
- The previously vulnerable direct full-extinction simulator still sterilizes life when no external environmental segmentation was performed.
- v5.2.13 targeted scientific + estimator checks and small baseline / Ultra Strict complete execution were run. The older `test_v5_corrections.py` file contains five specific pre-existing failing tests under the unchanged v5.2.12 source, as separately verified; they are not represented as a clean full historical regression pass. The targeted checks for the new features pass.

All numerical checks establish internal consistency with these equations and scenario assumptions, **not a validated astronomical prediction or credible interval**.

## Sources for the physical functional forms

- Walker, Hays & Kasting (1981), *A negative feedback mechanism for the long-term stabilization of Earth's surface temperature*, JGR 86(C10), 9776–9782, https://doi.org/10.1029/JC086iC10p09776
- Graham et al. (2024), *Substantial Extension of the Lifetime of the Terrestrial Biosphere*, Planetary Science Journal, https://doi.org/10.3847/PSJ/ad7856
- Kopparapu et al. (2014), ApJL 787 L29, stellar-dependent orbital habitable-zone fit, https://doi.org/10.1088/2041-8205/787/2/L29

These papers support the use of silicate-weathering feedback and orbital HZ modeling, **not** the extrapolated numbers of civilizations produced by the model.
