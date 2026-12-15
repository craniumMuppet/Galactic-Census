# v5.2.15 — timing and estimator corrections

See [MODEL_METHODS.md](MODEL_METHODS.md) for the time-varying evolutionary clock, origin exposure, emergence windows and technological phase calculation. The results and sensitivity magnitudes below refer to their respective historical model versions.

# v5.2.14 — response to the external scientific review

These changes address a review that probed the v5.2.13 source numerically. Each item gives the problem, the fix, and the measured effect. Regression tests are in `test_v5214_review_fixes.py`.

## Issues that changed the answer

1. **The climate could not reach its own habitable-zone edge.** Earth's present sensitivity (`lambda*5.35 ≈ 4.3 K` per e-fold) was applied to bar-level CO2, and weathering continued below freezing. An Earth twin around today's Sun froze at 0.64 S⊕ (1.25 AU) with only ~0.01 bar CO2. The Kopparapu et al. (2014) maximum-greenhouse edge is 0.355 S⊕ (1.67 AU), so about half the HZ in log distance was silently removed.
   - *Fix (a):* `climate_weathering_freeze_mode=shutoff`. Silicate weathering stops on a frozen surface, so CO2 accumulates until the planet is held at the freezing point or reaches the maximum greenhouse. The held state is the time-mean of the snowball/limit-cycle regime (Menou 2015; Haqq-Misra et al. 2016).
   - *Fix (b):* `climate_co2_response_model=kopparapu_calibrated`. Earth's sensitivity is kept near present CO2. A quadratic term in ln(pCO2) represents bar-level warming (pressure broadening, collision-induced absorption, water-vapour feedback). Its coefficient is calibrated per planet so that the planet reaches the freezing target exactly at its star's Kopparapu maximum-greenhouse flux when pCO2 reaches `climate_co2_max_bar=8` bar (about the Kopparapu et al. 2013 maximum-greenhouse pressure).
   - The climate and the HZ edge now coincide instead of filtering twice. Reaching 8 bar is a physical maximum-greenhouse saturation, not "unresolved".
   - *Effect:* the reference planet now freezes at 0.352 S⊕, matching the edge. Present Earth is unchanged (288 K, 280 ppm).
   - `climate_limit_cycle_policy=uninhabitable` gives the pessimistic alternative, in which freeze-regulated worlds are excluded. The bar-level term is a calibration to 1-D radiative-convective results, not an independent prediction.
2. **Mass extinctions reset evolution to zero, and one unsampled threshold controlled how often.** A collapse below `biodiv_reset_threshold=0.02` erased every stage. Phanerozoic Big-Five rates and severities applied from stage 2 of 5, which corresponds to a Proterozoic biosphere. Under Ultra Strict biology, P(intelligence within 12 Gyr of origin) fell from 0.99 to 0.30, and was 0.72 at threshold 0.005.
   - *Fix:* `extinction_reset_mode=rollback` restarts the in-progress stage and removes at most `extinction_rollback_steps=1` of the most recent stages, never below `extinction_rollback_floor_steps=2`. Losing species is not losing innovations: the end-Permian did not undo eukaryotes or animals. Total erasure stays with explicit sterilization.
   - Big-Five rates now start at `extinction_complex_onset_steps=-1`, meaning n_steps-1: the animal-grade stage just before intelligence.
   - The optional `extinction_radiation_speedup` lets extinctions open niches.
   - The threshold is now sampled in the outer loop.
   - *Effect:* 0.92 with extinctions and 0.97 at threshold 0.005, a 1.05× swing instead of 2.6×. `full_reset` remains selectable.
3. **The "hard steps" were not hard.** Five ~1-Gyr stages, varied by ±28%, gave a 5-Gyr median and 97% success within 10 Gyr. That excludes the classic regime (Carter 1983; Watson 2008; Snyder-Beattie et al. 2021) in which stage waits exceed the habitable window.
   - *Fix:* `uncertainty_prior_mode=broad_epistemic` samples, for each outer parameter set:

     | Input | Range |
     | --- | --- |
     | Stage duration | 0.3–100 Gyr (log-uniform) |
     | `f_life` | 1e-4–1 |
     | Species lifetime | 0.15–10 Myr |
     | Technological phase | 100 yr–1 Myr |
     | Reset rule | rollback or full reset |
     | Reset threshold | 1e-3–0.05 |
     | Niche-opening speed-up | 0–0.5 |
     | Escape threshold | 5–1000× |

   - Runs with at least 8 parameter sets now print and store a **variance attribution** (`variance_attribution_by_scenario` in the summary JSON). For each sampled input it gives the first-order share of var(log10 N) and the Spearman correlation.
   - The central defaults are unchanged. The broad prior is opt-in because its ranges are not posteriors.
4. **The origin-of-life prior sat uneasily with Earth's history, and the presets were out of order.**
   - *Fix:* every experiment now reports `earth_history_diagnostic` with four numbers: P(origin within 0.5 Gyr), P(intelligence by Earth's age given an Earth-like origin), Earth's timing quantile among successful worlds, and the joint probability (the first two multiplied).
   - `--earth_history_report` tabulates the same numbers for the selected presets without a Galaxy run.
   - Selection effects (Spiegel & Turner 2012) weaken any inference from one history, so this is a consistency check, not a likelihood to condition on.
   - Rare Earth `f_life` now rises as the presets loosen: strict 0.025, moderate 0.05, loose 0.10. Strict was 0.73.
5. **The species-lifetime count was labelled as civilizations.** `N_alive_now` integrates the *species* lifetime (`t_civ_mean`, 350 kyr). That is the age of Homo sapiens so far, a lower bound on species duration.
   - *Fix:* figures and docs now call it "intelligent species alive now".
   - The separately computed technological count (10-kyr phase, ~35× smaller) is plotted alongside it.
   - The central 350 kyr is kept for continuity. The broad prior samples 0.15–10 Myr.
6. **An illustrative escape law decided M-dwarf habitability.**
   - The old law removed ~41 kg/s from present Earth, which actually loses a few kg/s, mostly hydrogen. It could strip ~15–18 bar in the first Gyr around a 0.3 M☉ star.
   - It also stripped the Earth benchmark to ~0 bar for its first 1.5 Gyr. The 11-bar mantle reservoir was what restored ~1 bar today.
   - *Fix:* `atmosphere_escape_model=xuv_threshold`. Quiet loss is calibrated to ~1 kg/s of heavy species at present Earth and scales with XUV. Energy-limited hydrodynamic loss applies only above a threshold XUV scaled by escape energy (M/R). Exposure starts at disk dispersal, and the young-star XUV is integrated over log-spaced sub-steps. While the planet is inside the runaway-greenhouse limit, no background gas is removed: its upper atmosphere is steam, and that XUV energy is already spent on H/O escape in the pre-main-sequence water model. (Before this was corrected, the same energy was spent twice, which cut baseline births by ~1.5×.)
   - The threshold is deeply uncertain: ~5× present without atomic-line cooling (Tian et al. 2008), blow-off at 60× (Johnstone et al. 2019), and still nearly hydrostatic at ~1000× (Nakayama et al. 2022). The central value is 250× (log-midpoint of the last two), and it is sampled.
   - Saturated M-dwarf HZs sit near 65× in this model. The M-dwarf outcome is therefore an explicit, sampled assumption rather than a hidden one. `environment_bulk_escape_hydrodynamic_planets_equivalent` counts the affected planets.
   - The degassable background-gas reservoir was re-tuned from 11 to 1 bar. The Earth benchmark now gives 1.06 bar and 289 K at 4.55 Gyr, with a near-constant history.

## Resolving rare outcomes at low cell counts (importance sampling)

In weighted-Galaxy mode every synthetic cell stands for `n_stars_mw/n_cells` stars, and each candidate planet's biology used to be a single 0/1 draw. Rare outcomes therefore read as exactly zero below one cell's weight: about 6 million births at 40,000 cells. That floor hides precisely the regimes the review asked about (small `f_life`, classic hard steps). In the 72-set broad-prior run, half the sets were censored at zero for this reason.

`importance_sampling=True` (default) removes the floor without changing any expectation:

- **Life origin.** Life is simulated with probability `q = max(p, importance_life_min_probability)` (default 0.5). Each history is weighted by `p/q` if life arose and `(1-p)/(1-q)` if not. When `p` is already above the floor, nothing changes.
- **Stage waits.** For each history, a fraction `importance_stage_tilt_fraction` (default 0.5) draws its waits from a faster distribution sized so the stages fit inside that history's window. That means an exponential excess wait with mean (window − n·min)/(n+1), or a Gaussian mean shifted to window/(n+1). Every history is weighted by `p/((1−b)p + b q)` over the stage waits that actually started. This defensive mixture caps every weight at 1/(1−b) = 2. The tilt is applied only where it is faster than the model, so common regimes are untouched.
- **Accounting.** Weights flow into every count and histogram: births, alive-now birth histories, spatial intensities, habitat-state tallies (per planet, as the product over its episodes), the no-extinction comparison and the high-O2 bracket. The capped radius and civilization reservoirs are filled from an importance-thinned stream so they remain representative samples.

Checks, recorded in `test_v5214_review_fixes.py`:

- For five hard steps with no extinctions, estimates match the exact Gamma tail from P = 0.56 down to P = 2×10⁻⁸ to ~1%, with ~14,000 successful histories where plain sampling found none.
- With life probability 10⁻⁴ the estimate is within 0.4% of p × P(intelligence | life).
- With extinctions, it agrees with plain sampling wherever plain sampling resolves the answer, including the habitat-state fractions.
- Runtime is essentially unchanged.

`importance_sampling=False` reproduces the plain sampler exactly. The serial cross-check path always runs unweighted.

**Broad-prior comparison.** 48 identical parameter sets (broad epistemic prior, baseline coupled-hybrid scenario) were run twice: plain sampling at 40,000 cells, then importance sampling at 10,000 cells.

| | Plain, 40,000 cells | Importance-sampled, 10,000 cells |
| --- | --- | --- |
| Sets with zero births | 22 of 48 | 0 of 48 |
| Sets with alive-now resolved | 13 of 48 | 32 of 48 |

- Where both runs resolved births, they agree: the median log10 ratio is −0.01, with a 16–84% range of −0.28 to +0.11.
- Resolved births per galaxy now span 10^-0.3 to 10^9.9.
- With the censoring gone, stage duration explains about 0.74 of the spread in log10 births, and `f_life` about 0.13.
- Physics inputs are at the noise level (bias-corrected shares ≲ 0.1–0.15 for 48 sets). The biology-only success probability cannot depend on the escape threshold, yet the escape threshold still shows a 0.14 share there; that is an empirical measure of this noise level.

## Follow-up review: remaining biases

**Snowball limit cycles with ice-albedo hysteresis** (`climate_limit_cycle_policy=duty_cycle`, default). Some planets' warm weathering equilibrium lies below freezing. Such a planet freezes, and with weathering shut off, CO2 builds up at the outgassing rate. Thawing an ice-covered planet needs more CO2 than keeping a warm one warm, because ice reflects more light (`climate_ice_albedo`, 0.57 for Sun-like stars). Once thawed, weathering draws CO2 back down until the planet refreezes. The warm-time fraction follows from those two rates. A planet never counts if even the maximum greenhouse cannot thaw an icy surface; it then stays locked in snowball until its star brightens enough.

- **Survival and pace (second review pass).** A cycling planet stays habitable while each snowball phase is no longer than the interruptions a biosphere survives elsewhere (`habitability_gap_tolerance_gyr`, 0.1 Gyr). Phase length is the CO2 rise from refreeze to thaw divided by the volcanic supply (`climate_co2_outgassing_bar_gyr`, 60 bar/Gyr at present Earth, ~7 Tmol C/yr). With `climate_limit_cycle_warm_clock` (default on), evolution advances only in warm time. Each stage wait and environmental stage gate stretches by 1/(f + (1−f)·r), where f is the warm fraction averaged over the episode and r = `climate_snowball_evolution_rate` is the progress made under ice. Its default of 0.3 follows Earth's history. Life survived the Cryogenian snowballs (~717–635 Ma) in refugia and kept diversifying: molecular clocks place early animal divergences in or near this interval, and possible sponge biomarkers appear in Cryogenian rocks (Love et al. 2009, debated). So progress did not stop, but with habitable area and productivity collapsed it cannot have kept full pace. 0.3 is a judgement within that range, not a measurement. It is sampled (±0.15 narrow, 0–1 broad); 0 is the strict bound. The stretch acts on biological time inside the stage sampler, so importance-sampling weights stay exact. This replaces the earlier hard cut at 50% warm time (`climate_limit_cycle_min_warm_fraction`, now 0 = off).
- **Calibration of the snowball albedo.** 0.57 makes a CO2-only snowball Earth at Neoproterozoic insolation (0.94 S⊕) thaw at ~0.04 bar. That is mid-range of GCMs that include cloud warming and dust (0.01–0.1 bar; Abbot & Pierrehumbert 2010; Abbot et al. 2012). Clean-ice GCMs without those effects need 0.2–0.45 bar (Pierrehumbert 2005; Hu et al. 2011). The earlier 0.6 gave ~0.09 bar.
- **Reducing gases.** `climate_reducing_gas_warming_k` (10 K at the maximum-CO2 level) adds collision-induced warming from a few percent H2 or CH4 in dense CO2 (Ramirez et al. 2014; Wordsworth et al. 2017; Ramirez & Kaltenegger 2017). It scales like the bar-level CO2 term (x²). It is therefore negligible at present-Earth CO2 and largest near the outer edge, where it makes snowballs easier to thaw. Viability stays bounded by the Kopparapu CO2–H2O HZ window, so it does not extend the HZ. Set it to 0 for a pure CO2 climate.
- **Sun-like stars:** with Earth-like outgassing and pure CO2 this locks planets beyond about 0.62 S⊕ (≈1.27 AU). That is consistent with Kadoya & Tajika (2014); higher outgassing keeps outer planets warm.
- **Cool stars:** ice absorbs red and near-IR light, so snowball albedo falls to `climate_ice_albedo_cool_star` (0.4) at 3,400 K (Shields et al. 2013). M-dwarf planets are much less prone to the trap.
- **Effect:** this replaces the earlier default that counted every CO2-regulated frozen world as habitable at full speed. `habitable` and `uninhabitable` remain as bracketing options. The policy, ice albedo, reducing-gas warming, under-ice evolution rate and optional warm-fraction cut are all sampled.
- **Net effect of the second pass, baseline, quick runs:**
  - the warm-time clock alone is ~3× stricter than the old 50% cut, because planets that are warm 50–99% of the time now evolve more slowly;
  - the reducing gases give back ~3.6×;
  - the calibrated ice albedo barely matters;
  - the net change is ~0.
  
  Relative to an under-ice rate of 0, rates of 0.3 (the default), 0.5 and 1 give ~1.5×, ~2.7× and ~5× more births.

**M-dwarf hazards** (previously not modelled):

- **Tidal locking:** spin-down time follows Gladman et al. (1996), using the existing k2 and Q. A locked planet needs at least `tidal_lock_min_pressure_bar` (0.1 bar) of atmosphere to avoid night-side collapse (Joshi et al. 1997; Wordsworth 2015).
- **Stellar wind and CME ion pickup:** the quiet (ion/Jeans) escape is now driven by a blend of X-ray/UV flux and wind dynamic pressure, (XUV/XUV_Earth)^0.5 × (P_wind/P_wind,Earth)^0.5. Mass loss follows the Wood et al. (2005) activity relation, capped at 10 solar mass-loss rates (the most active stars' winds saturate; Wood et al. 2014).
  - Both drivers scale with activity and dilute as 1/a², so they are blended rather than multiplied. An earlier multiplicative version counted the dilution twice and stripped K-dwarf planets entirely.
  - With the blend, Earth and K-dwarf habitable-zone planets keep their atmospheres. Close-in planets of active M dwarfs, with wind pressures ~100–300× Earth's for Gyr, do not.
  - That agrees with ion-escape studies of planets like Proxima b (Garcia-Sage et al. 2017; Dong et al. 2017), but the literature is divided, so the exponent is sampled from 0 to 1.
- **Prebiotic UV:** the origin probability is multiplied by 0.3 for hosts at or below 3,500 K, ramping to 1 at 4,400 K (Ranjan et al. 2017; Rimmer et al. 2018). Sampled from 0.01 to 1.
- **Photosynthetic light:** the oxygenation-readiness delay scales as (400–700 nm photon flux relative to Earth)^−0.5, computed from a blackbody at the host temperature (cf. Lehmer et al. 2018). Sampled.
- **Flares:** not added separately, because the saturated X-ray/UV calibrations are time averages that include typical flaring.

**Escape threshold anchored to Earth.** At 1 AU the young Sun's X-ray/UV peaks at about 113× present in this model. Any lower effective hydrodynamic threshold strips the Earth benchmark. Thermospheric cooling by CO2, which is what let Earth survive at lower published thresholds, is not modelled. The prior therefore runs from that Earth-consistent floor to ~1000× (Nakayama et al. 2022), with the central value at its log-midpoint, 336×.

**Background-gas inventory re-tuned for the stronger escape.** The degassable background-gas inventory is now 1.2 bar. The Earth benchmark gives ~1.03 bar and ~289 K at 4.55 Gyr.

**Metallicity and rocky planets.** eta_HZ is multiplied by 10^(0.3[Fe/H]), capped at 2. A star at [Fe/H] = −1.5 gets ~35% of the solar rocky-planet rate, rather than the same rate as before. The slope is sampled from 0 to 0.6.

**Habitability continuity tied to the environment.** Interruptions up to 0.1 Gyr (`habitability_gap_tolerance_gyr`) are bridged, but only if the biosphere could survive them:
- surface water remains, possibly frozen;
- no boiling;
- pressure stays above water's triple point;
- the planet is still inside its HZ window.

Ocean loss, boiling or atmospheric loss still end the episode. The hard-coded 100-Myr minimum window for an origin of life is now `abiogenesis_min_episode_gyr` (default 0). The time-hazard origin probability already scales with window length.

**Other fixes in this round:**
- **Labels:** habitat categories are relabelled to Earth's chronology for five stages: early microbial, Proterozoic-grade, animal/complex, CETI. Phanerozoic extinctions begin at the animal/complex grade.
- **Serial cross-check:** extinction times now follow the same Galactic time-dependent hazard as the main solver.
- **Old tests:** the five old test failures now pass, each still testing its original intent under the current design.
- **GUI:** `technological_adoption_probability` (default 1, an upper bound) moved to the GUI's Biology tab.

## Smaller items

- **Land:** ocean–mantle water exchange now runs at Earth-like rates: 0.25/Gyr instead of 0.04/Gyr, which was a 25-Gyr e-fold. A Cowan & Abbot (2014) sea-level feedback (`water_sea_level_feedback_exponent=1`) makes fuller basins take up water faster and release less. Initially flooded Earth analogs now expose land over ~1–2 Gyr. Continental growth is still not modelled.
- **Radial migration:** `radial_migration_sigma_kpc_sqrt_gyr` changed from 0.45 to 1.27, giving 3.6 kpc after 8 Gyr (Frankel et al. 2018).
- **Radiogenic heating:** each isotope's initial abundance now follows the model's star-formation history with decay (`radiogenic_galactic_evolution`), so early-forming planets start hotter and late ones cooler. A 0.15-dex planet-to-planet scatter is added (`radiogenic_scatter_dex`; cf. Unterborn et al. 2015).
- **Timestep convergence:** the 50- vs 25-Myr comparison now agrees to <0.5% in pressure and heat flow (previously 8%). Two causes were fixed:
  - the young-star XUV was sampled at a single midpoint per step;
  - an origin random draw's position depended on the number of steps.
- **Not changed:**
  - The Galactic-hazard fraction (5%) is a scenario choice.
  - `tectonic_regime=mixture` deliberately stacks a style prior on Korenaga's mobile-lid test. Use `tectonic_regime=mobile` to let the Korenaga test decide alone.

## References added in v5.2.14

Menou (2015) EPSL 429, 20; Haqq-Misra et al. (2016) ApJ 827, 120; Kopparapu et al. (2013) ApJ 765, 131; Tian et al. (2008) JGR 113, E05008; Johnstone et al. (2019) A&A 624, L10; Nakayama, Ikoma & Terada (2022) ApJ 937, 72; Cowan & Abbot (2014) ApJ 781, 27; Frankel et al. (2018) ApJ 865, 96; Unterborn et al. (2015) ApJ 806, 139; Carter (1983) Phil. Trans. R. Soc. A 310, 347; Watson (2008) Astrobiology 8, 175; Snyder-Beattie et al. (2021) Astrobiology 21, 265; Spiegel & Turner (2012) PNAS 109, 395; Johnson & Goldblatt (2015) Earth-Sci. Rev. 148, 150.

---

# Historical v5.2.13 notes: limits of the CO2 thermostat and biological restarts (not current defaults)

- **Energy balance:** background-grey equilibrium radiation is combined with an explicitly sampled pCO2; CO2 forcing is `5.35*ln(pCO2/p0)` W/m² multiplied by a scenario temperature-response coefficient. O2 is independently tracked in total atmospheric pressure and weak pressure broadening. This has *no* clouds, CO2 spectral saturation, aerosol chemistry, photochemistry, atmospheric escape fractionation for carbon or ocean-pH solution. Out-of-domain extreme pCO2 is flagged as unresolved, not labeled habitable.
- **Weathering:** volcanic activity and land availability couple to a Walker–Hays–Kasting-style weathering thermostat; equilibrium pCO2 has an analytic solution after linearization in ln(pCO2/p0). An exponential response with effective relaxation time stabilizes 50-Myr steps. The CO2 proxy is not a mass-conserving multi-reservoir geochemical solver; the background gas and planetary water models retain their separately documented budgets.
- **Biological restarts:** complete sterilization is an independent thinning of the early-biosphere candidate hazard, sampled on the Galactic time-and-position path. Each catastrophe splits the same physically viable episode. Every segment independently samples an origin and evolution and cannot live past the reset. The ordinary extinction simulator subtracts already sampled sterilizations from its residual hazard. This assumes a stage-independent catastrophic hazard; realistic stage-dependence requires empirical constraints. If `sterilization_probability_per_event=0`, only climate-driven restarts remain.
- **Accounting:** habitable-planet histograms combine multiple historical segments by parent planet, while CETI births can occur more than once over one planet's full history. The `fast_no_extinction_effect` comparison shares pre-sampled catastrophic intervals but omits normal mass-extinction delays, so its label should be interpreted accordingly.
- **Epistemic uncertainty:** `f_life`, hard-step waiting times, species longevity, technology and sterilization rates are not empirically inferred. Outer-loop parameter draws and the supplied 1% sterilization scenario are sensitivity experiments, not posterior credible intervals.

## Scientific references

- Walker, Hays & Kasting (1981), JGR, doi:10.1029/JC086iC10p09776; negative silicate weathering feedback.
- Graham et al. (2024), Planetary Science Journal, doi:10.3847/PSJ/ad7856; modern carbonate–silicate weathering and biosphere habitability sensitivity.
- Kopparapu et al. (2014), ApJL 787 L29, doi:10.1088/2041-8205/787/2/L29; habitable-zone orbital limits, not an arbitrary exoplanet atmosphere solution.

---

## Historical v5.2.12 notes (not descriptions of new defaults)

# v5.2.12 scope: atmospheric composition, Galactic survivor mixture, ecological resets

This version adds a known atmospheric oxygen partial-pressure state to the total pressure and the water boiling calculation. It also exposes a weak oxygen pressure-broadening coefficient in the grey radiative balance; this coefficient is a scenario parameter and is **not** oxygen spectroscopy or explicit CO2/N2/H2O radiative transfer. Unknown oxygen pressure is never replaced with a known zero in the central estimate.

The default Galactic mixture target is imposed **only among main-sequence survivors at T_NOW**, not at formation. The calibration solves for epoch-specific odds under the same star-formation history and a deterministic IMF/survival prepass; the target fractions 84/11/4/1 percent are input assumptions, not validated Galaxy-wide population fractions. For alternative Galactic star-formation science, select `epoch_only` and compare rather than interpreting one prior as established truth.

When `abiogenesis_clock=time_hazard` and `abiogenesis_restart_mode=independent_episodes`, each **disjoint viable environmental interval** is assigned its own constant-hazard origin probability, conditional first-origin time, and independent evolutionary trajectory. This avoids silently discarding later habitable episodes after a planetary climate interruption. Full sterilization events within uninterrupted viable environments do not yet trigger a second abiogenesis process; those require a more detailed competing-lineage model and empirical rate constraints.

A controlled solar/Earth setup with 1 Earth-mass planet, 1 AU, 4.55 Gyr, two initial total Earth oceans and one exposed ocean, no surviving abiotic oxygen, and zero imposed scatter yields ~1.09 bar and 289 K. This is a deliberately constrained **benchmark**; real Earth evolved changing CO2, biological O2, clouds and hydrology which remain unresolved. The habitability estimate is explicitly scenario-conditional.

## v5.2.11 revision note — overrides older sections below

The old sections describing a KI22-based default, externally added mantle inventory, inherited historical oxygenation times, the technology interpretation of `t_civ_mean`, and linear `f_life` sensitivity are **historical**. The current model uses primordial total-water conservation, published M-dwarf data boundaries, a reduced-order climate proxy and explicitly separated biological and technological scenario priors; see `MODEL_METHODS.md` for current details. The eight inherited checkpoint results are old-physics results and cannot provide a v5.2.11 population forecast.

---

# Scientific scope and implementation — v5

Reviewed against selected relevant literature available through 2 October 2026. This is a reduced population-synthesis model. It is not an empirically validated estimate of the number of technological civilisations. New options expose competing assumptions; they do not establish which assumption nature follows.

## Corrections with a direct mathematical basis

### Emergence and COPT

The configured useful-tectonics delay is a floor on the completion of the civilisation threshold stage, inside the biological event solver. Extinction and sterilisation remain active while a world waits. Failed geology cannot be counted as a civilisation merely because the selected habitation threshold is lower than the failed-world cap. The accounting paths recheck the emergence time against the environmental end.

In the coupled `through_emergence` scenario, the underlying atmosphere/water/land/thermal COPT state must remain continuously viable through emergence. In v5.2.5, an explicitly episodic-lid planet may accumulate the configured amount of active mobile/recycling time across multiple episodes while that broader COPT state remains viable; the accumulation resets if the broader COPT state fails. Permanently stagnant-lid worlds do not satisfy the mobile/recycling requirement. The represented technological lifetime is conservatively truncated at the end of the qualifying environmental interval. Requiring continued geological/land suitability after emergence is a modelling assumption; artificial habitats and technological survival after environmental failure are absent.

### Trend-adjusted extant-civilization estimate and spatial recombination (v5.2.10)

The current default extends the eligible-birth framework below without requiring the historical rate to be constant over 3–8 Gyr. For lookback age `a` (Gyr), it approximates the present-eligible birth intensity as `b(a) = b0 * exp(beta*a)`. The estimator fits `b0` and `beta` to the existing weighted eligible-birth age histogram using integrated age moments, then computes `E[N_alive_now] = integral b(a)*S(a) da` with the chosen lifetime survival curve. In the tiny-lifetime regime the expected count is very close to `b0 * E[lifetime]`. The resulting estimate integrates expected survival instead of asking for a rare lucky extant survivor draw. It retains sampling noise from the underlying draws of first emergence and weighted habitat eligibility. Confidence flags, alternate lookback windows, and a separate 100-Myr sampling check describe when this extrapolation is underresolved. In particular, a sudden unseen recent birth-rate change *cannot* be inferred from older history; such results are model-dependent forecasts rather than direct estimates of an observed present intensity. Zero or low eligible sample counts now produce missing/unresolved outputs rather than a numerical zero.

For new simulation runs, base, removed, and added high-abiotic-O2 subsets each accumulate additive eligible-birth `age x Solar-distance` histograms, then combine them for the optimistic high-O2 spatial estimate. This fixes the previous inconsistent spatial reservoir, while preserving the old full-state checkpoints via a clearly flagged approximate pre-v5.2.10 mixture when exact new histograms are unavailable. The nearest-civilization result remains conditional on a Poisson spatial model and the selected Galactic spatial assumptions.

### Alive-now birth history, temporal smoothing, and legacy convolution (v5.2.9)

Let `b_eligible(t)` be the rate of first CETI births on worlds whose habitable environmental interval reaches the present (`t_hab_end >= T_NOW`). For lifetime survival `S(a)=P(L>=a)`, the theoretical expected present population is

`E[N_alive(T)] = integral_{a=0..T} b_eligible(T-a) S(a) da`.

The former default estimated this integral by holding birth density constant *within* fixed 0.02 Gyr histogram bins and integrating survival exactly over those bins. This is mathematically consistent for a well-resolved density but statistically ineffective when 0.00035 Gyr technological lifetimes are ~57 times shorter than an age bin. For the Ultra Strict 25M-cell run, direct estimates had an effective sample size of ~1–4 and alternated between nearly zero and ~14 Galactic civilizations. The legacy `birth_history_convolution` method is retained so users can see this effect.

The **v5.2.9 adaptive estimator** uses only already-born, present-eligible first CETI births. It estimates the present eligible birth rate `b(0)` using a one-sided triangular temporal kernel `K(a,H) = max(1-a/H,0)` on lookback ages `a >= 0`. For histogram event weights `w_i` and kernel bin means `K_i`, `b_hat(0) = (sum w_i*K_i)/(H/2)`. The kernel is analytically integrated over each age-bin interval, not evaluated only at the bin center. Its width starts at 3 Gyr by default and widens (up to 8 Gyr) until `N_eff = (sum w_i*K_i)^2 / (sum w_i^2*K_i^2)` reaches the target effective birth count (30 by default). The expectation then uses `b_hat(0) * integral S(a) da` over the finite Galactic age, with the configured clamped-normal or calibrated lognormal lifetime and its `t_civ_min` floor (100 kyr in the current defaults; an earlier release used 200 kyr). For the default 350-kyr mean lifetime, the integral is essentially the mean lifetime. Approximate Poissonized variance is `sum w_i^2*K_i^2/(H/2)^2` times the squared survival integral.

The estimator does **not** make absent short-lived civilizations magically observable. It trades a high-variance, undersampled lifetime-scale integral for a smoother birth-rate assumption over several gigayears. Sudden recent changes in CETI emergence, long-lasting evolutionary clustering, or selection correlated with environment lifespan can make this estimate biased. It flags low ESS, missing recent eligible births and >35% differences when using a wider lookback. These flags should be considered before interpreting a small expected population. A zero direct survivor draw never proves a zero expected population.

The nearest-CETI diagnostic now uses the same eligible temporal kernel to weight the stored CETI reservoir and reconstructs stellar azimuths at `T_NOW`; it no longer uses extremely sparse survival weights when the adaptive estimate is selected and reservoir support exists. If no eligible reservoir supports the spatial estimate, the diagnostic labels its sparse fallback. The spatial intensity is normalized to the chosen scalar expected population and interpreted as a conditional median in a Poisson spatial model, not a precise observed nearest distance.

### Heat budget

The mantle energy equation includes radiogenic, core and tidal sources, and subtracts outgoing convective heat. The returned surface heat flux is that convective loss. There is no second instantaneous tidal addition. The coupled integrator reports energy discarded by its temperature bounds as `thermal_clipping_j`; once a planet requires clamping, its later coupled history is classified as unresolved and cannot license habitability or a new civilisation. This conservative treatment does not attempt to reconstruct a later recovery from an unresolved magma-ocean/overheated or numerical state. Review timestep sensitivity and the unresolved population rather than interpreting the clamped continuation as physics.

## New exploratory models

### Biological clocks

`legacy_normal` retains the original minimum-clamped Gaussian stage durations. `hard_steps` uses unconditioned shifted-exponential waiting times. It does not condition on eventual success or infer a rate from Earth's one observed history. `environmental_windows` opens age-dependent stage-readiness windows and then draws shorter exponential waits. `hybrid` combines readiness windows with the longer exponential stage waits.

Readiness is a phenomenological oxygenation-window proxy, not a chemical oxygen-production solver. For stage fraction f, its delay is D*f + R*f^2, where D includes an optional planet-to-planet lognormal scatter. The default D=2.4 Gyr and R=0.6 Gyr are illustrative inputs, not a fitted exoplanet distribution. Life initiation still uses the existing `f_life` parameter. Oxygenation feedback from an evolving biosphere, nutrients and metabolism is not explicitly solved.

Mills et al. (2025) motivate testing environmental opportunity alongside intrinsic difficulty. Their work does not determine the default numbers used here and does not prove that technological life is common.

### Atmospheric and water reservoirs

The atmospheric surrogate evolves atmosphere, mantle, crust and escaped inventories in equivalent-bar units for each fixed-gravity planet. Outgassing transfers mantle inventory to atmosphere; weathering transfers it to crust; recycling returns crust to mantle; XUV-driven loss transfers atmosphere to escaped inventory. Exponential bounded transfers and inventory-limited escape prevent extracting more material than exists. Their total is numerically conserved.

The illustrative escape law scales with XUV flux and inverse radius to a configurable power (default six). Default outgassing, weathering, recycling, pressure thresholds, initial inventory and escape coefficients are **scenario priors**. They do not reproduce STEHM's chemistry or the paper's size boundary. Pressure alone does not demonstrate a habitable climate: this screen supplements the retained Kopparapu envelope; it does not solve composition, radiative balance or a carbonate-silicate feedback climate.

The primordial surface-water inventory is drawn once from the selected PMS or COPT controls and passes through the existing early escape calculation. An explicitly assumed separate mantle reservoir can subsequently exchange with it. Surface plus mantle water is conserved after that early loss. The early escape state is a boundary approximation: simultaneous PMS loss and interior degassing are not integrated as one chemical model. The KI22 evolved-water branch still bypasses primordial re-escape; its missing initial inventory/O2 requires additional assumptions in the coupled branch and is not a fully constrained history.

Abiotic O2 continues to decline under the configured surface sink. Thus a water-bearing world can enter the Earth-like climate domain later; high initial O2 need not be a permanent exclusion. This sink is distinct from the biological oxygenation-window proxy.

Hill et al. (2026) support considering atmosphere loss and replenishment together, with formation inventories and interior evolution. Their results are conditional on a stagnant-lid, solar-analog model, not a universal radius cutoff.

### Tectonics and land

Mobile, episodic, stagnant and mixture scenarios alter transport/recycling and qualifying tectonic windows. The mixture fractions, episode period and duty cycle are explicit priors. Version 5.2.3 no longer forces an episodic-lid planet to maintain one uninterrupted 0.5-Gyr mobile interval in the Ultra Strict preset: active episodes accumulate toward the duration requirement while the broader COPT state remains viable. This follows the exo-geoscience literature's emphasis on long-term material recycling rather than literal modern plate boundaries as the only potentially useful tectonic style. The model still does not predict regime transitions from a full convection calculation, and permanently stagnant-lid worlds remain excluded by the Ultra Strict mobile/recycling hypothesis.

The basin-capacity option approximates land fraction as clip(1-W/C,0,1), with C scaling as radius squared divided by surface gravity and an optional lognormal scatter. The illustrative Earth-sized default C=1.41 oceans gives about 29% land when surface water is one ocean, before reservoir exchange. This reference does not constrain the distribution of exoplanet basin capacities. Basin geometry, dynamic topography and continental orientation are not computed. The older water-window criterion remains selectable for comparisons.

### Hybrid biological timing

The hybrid clock retains stochastic intrinsic evolutionary waiting times and sampled environmental readiness windows, but v5.2.5 makes those clocks concurrent rather than additive. For each stage the completion time is `max(previous_completion + intrinsic_wait, environmental_ready_time)`. The earlier implementation used `max(previous_completion, environmental_ready_time) + intrinsic_wait`, which imposed a full intrinsic delay only after the environment became ready and could double-count a historical delay that was already represented by environmental gating. This change does not assume that the five biological transitions are easy; it only avoids forcing the two competing explanations for Earth's chronology to act sequentially. Mills et al. (2025) motivate treating environmental-window explanations as a live alternative to classical hard-step timing rather than an additional independent penalty.


Valley et al. (2026) report evidence for contemporaneous mobile and stagnant lids on early Earth; this motivates keeping several regimes rather than asserting a unique onset date. Glaser et al. (2025) show that land geometry can affect climate. A scalar land fraction is an incremental proxy, not their 3-D climate model.

### Occurrence and binaries

`field_stars` interprets eta_HZ as a field-primary average. A fixed-seed calibration estimates the average formation/stability retention in the model's binary population, and normalizes the underlying period distribution accordingly. `single_stars` retains the isolated-primary interpretation. Calibration uses solar metallicity and a reference stellar age, interpolated over primary mass; it is approximate, and is not a substitute for a survey-specific hierarchical occurrence posterior. Secondary-star populations are not separately counted as independent survey targets by this correction.

Bergsten et al. (2026) examine unresolved-companion effects on Kepler detectability. Their inferred correction is survey and model dependent. No universal multiplicative factor or precise new eta_HZ measurement from that study has been hard-coded here.

## Uncertainty and remaining limits

Outer sampling now includes selected water inventories/widths, basin capacity, atmospheric loss/outgassing/inventory, radiogenic/core heat, mantle temperature, oxygenation times and occurrence by spectral type. The chosen widths are sensitivity priors, not published posterior covariances. Shared outer deviates and seed schedules aid comparison; different stochastic branches need not preserve planet-by-planet paired realizations.

Structural outputs remain separate. Parameter quantiles retain finite-sample noise and are not a formal variance decomposition. Only the first represented viable episode is evolved biologically; repeated independent origins after a later recovery are not summed. Environmental event boundaries have grid resolution, so closely spaced transitions require a smaller timestep. Several ingredients inherited from v4 remain reduced approximations, including stellar-track interpolation, HZ domain limits, escape, Galactic hazard/migration, moon/giant requirements and a fixed biological stage taxonomy.

## Primary references

- Mills et al. (2025), *Science Advances* 11, eads5698: https://doi.org/10.1126/sciadv.ads5698 ; author manuscript https://arxiv.org/abs/2408.10293
- Spohn et al. (2026), *Exo-Geoscience Perspectives Beyond Habitability*, *Space Science Reviews* 222, 9: https://doi.org/10.1007/s11214-026-01265-y
- Horner & Jones (2008), *Jupiter - friend or foe? I: The asteroids*, *International Journal of Astrobiology* 7: https://doi.org/10.1017/S1473550408004187
- Hill, Kane, Foley & Schaefer (2026), *Smaller Than Earth Habitability Model (STEHM)*, accepted for PSJ as stated in the author record: https://arxiv.org/abs/2605.00170
- Valley et al. (2026), *Contemporaneous mobile- and stagnant-lid tectonics on the Hadean Earth*, *Nature*: https://doi.org/10.1038/s41586-025-10066-2
- Glaser et al. (2025), *Continental orientation and the climate of land-dominated, arid planets*, *The Planetary Science Journal* 6, 111: https://doi.org/10.3847/PSJ/adccb6 ; NASA record https://www.giss.nasa.gov/pubs/abs/gl05100p.html
- Bergsten et al. (2026), *Modeling the Impact of Unresolved Stellar Companions on Detection Sensitivity in Kepler's Small Planet Occurrence Rates*: https://arxiv.org/abs/2601.16031

Earlier physical source references are documented in the literature list above. None of the cited papers supplies a measured universal `f_life`, technological lifetime or probability of intelligence.

## Ultra Strict Moon, giant and architecture treatment (v5.2.5)

The Ultra Strict scenario treats a qualifying large Moon as a mandatory Rare-Earth architecture gate with an adopted 8% occurrence probability. This is a conservative scenario assumption, not a demonstrated biological necessity.

Outer giants are not treated as a sterility requirement in Ultra Strict. In v5.2.5 the central scenario is neutral: the generated system architecture is retained as a diagnostic, but presence or absence of an outer giant does not modify `f_life`. The older `life_penalty` mode remains available for explicit sensitivity experiments. This reflects dynamical studies showing that giant planets can reduce some impactor populations while increasing others; neither the sign nor magnitude of a universal biological benefit is established.

The Ultra Strict Rare-Earth mass windows are broadened to 0.6–2.0 Earth masses and 0.6–1.2 solar masses. This is intentionally less duplicative: PMS water loss, HZ evolution, atmospheric escape, gravity and mantle evolution already impose mass-dependent physics. The Ultra Strict basin-capacity land window is 5–90% exposed land rather than 1–95%; these remain broad scenario limits, not an empirical optimum or a claimed universal productivity curve.

The end-of-run nearest-extant-CETI diagnostic uses the selected `N_alive_now` estimator for the total Galactic Poisson intensity and the simulation's present-day spatial distribution for distance. It reports the median nearest distance from the Solar position conditional on at least one modeled extant CETI existing. It is therefore an approximate spatial diagnostic, not the literal minimum of a finite synthetic catalogue.


## v5.2.5 bias-control changes

**CETI lifetime.** `t_civ_mean=0.00035` Gyr is interpreted as the desired mean lifetime of a Homo-sapiens-like CETI species, not merely as the mean of an underlying distribution before truncation. The model solves for the hidden lognormal/normal parameters so that the hard `t_civ_min` floor does not silently raise the requested post-floor mean or standard deviation. The Ultra Strict central effective mean is therefore exactly 0.350 Myr.

**Abiogenesis uncertainty.** Ultra Strict retains `f_life=0.5` as an explicit central scenario assumption but sets `sample_f_life_uncertainty=False`. Current data do not justify a narrow probability distribution for the absolute conditional abiogenesis fraction. Every run reports sensitivity at `f_life={0.10,0.25,0.50,0.75,1.00}`. Linear rescaling of counts is valid only under `abiogenesis_clock=legacy_per_planet`, where `f_life` is an independent Bernoulli gate. Under the default `time_hazard` clock, `f_life` also changes *when* life starts, and so the time left for later stages. The report therefore marks those entries `requires_paired_rerun_for_time_hazard` instead of scaling them. This sentence was corrected in v5.2.14; the code already behaved this way.

**Stage-dependent extinctions.** `extinction_rate_earth` is now the early/simple-biosphere disturbance normalization (1/Gyr by default). `extinction_complex_rate_earth` is a separate animal/complex-biosphere rate (9.2/Gyr in Ultra Strict, corresponding numerically to five major Phanerozoic extinctions over about 541 Myr). Before the animal-level stage, events use a milder `extinction_early_severity_mean=0.25` rather than the Big-Five species-loss severities. After animal/complex life appears, the Earth Big-Five severity distribution is used when `use_earth_extinctions=True`. This is a stress-test calibration, not evidence that extinction events are a stationary Poisson process over Earth history. Setting `extinction_rate_earth=0` remains the master switch that disables the process for controlled tests.

**Galactic hazards.** The Galactic contribution keeps an absolute normalization tied to the early Solar-neighbourhood rate and is not multiplied by the Phanerozoic complex-life event rate. Ultra Strict uses a 0.05 central fraction and samples approximately 0-0.20. Thus volcanism, climate reorganisation and ordinary impacts remain planet-local, while only the smaller transient component follows Galactic radius, height and epoch.

**High-O2 bracket.** `pms_high_o2_mode=unresolved` remains the central Earth-like climate treatment. The environment integrator now carries a second climate-relaxed viability mask through the *same* atmosphere/water/interior trajectory. Only initially high-O2 unresolved planets are substituted by the optimistic branch, after which the full biological clock, extinction model, CETI accounting, `P(any)` and nearest-distance diagnostic are recomputed. This produces a scenario bracket at the final CETI level without doubling the expensive geophysical integration.

**Large Moon weighting.** Ultra Strict still treats a qualifying large Moon as required and uses an exact 0.08 central expectation weight rather than Bernoulli rejection. The outer uncertainty draw is deliberately broad (approximately 0.02-0.25) because formation frequency is not well constrained. The biological necessity of a large Moon remains a Rare-Earth assumption rather than a demonstrated fact.

**Outer giants and tectonics.** Outer giants remain neutral in the central Ultra Strict model and are retained as generated diagnostics. The mobile/episodic/stagnant tectonic mixture remains uncertainty-sampled rather than treated as observed frequencies.
