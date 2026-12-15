# -*- coding: utf-8 -*-
"""
galactic_census.py
================================
Monte Carlo realisation of ETI distributions in the Milky Way.

Version 5 adds corrected emergence timing, finite-bin survival convolution,
field-occurrence normalization, and exploratory coupled environmental scenarios.
Atmospheric rates, basin capacity and oxygenation windows are scenario priors,
not a fitted model or a reproduction of STEHM. See SCIENCE_NOTES.md.

This physics-fixed revision retains the package's biological/Drake priors while
replacing the principal physical shortcuts identified in review:
  - Metallicity-dependent main-sequence luminosity, radius, temperature, and
    lifetime from an interpolated Hurley-Pols-Tout SSE track grid, joined to
    BHAC15 PMS tracks with a Siess-anchored, mass-dependent Kelvin-Helmholtz metallicity correction on one continuous age-since-formation clock.
  - Exact Kopparapu (2014) conservative-HZ runaway-greenhouse coefficients
    interpolated across 0.1, 1, and 5 Earth masses; continuous-HZ episodes are searched only where the published 2600-7200 K climate fit is represented, without erasing earlier valid intervals.
  - Rocky orbital periods are drawn independently of HZ membership; eta_HZ is
    used only to normalize the fixed-period occurrence distribution.
  - PMS runaway-greenhouse escape explicitly follows hydrogen/oxygen
    fractionation, oxygen retention/sinks, diffusion-limited H supply, XUV
    evolution, planet gravity, eccentric-orbit mean irradiation, and the actual
    orbit until runaway conditions end. Initial water is sampled once and the
    post-escape water/O2 state is conserved into COPT.
  - Ordinary mass extinctions impose continuous evolutionary recovery delays;
    near-total resets and explicit sterilisation remain separate processes.
  - COPT tectonic eligibility uses forward mantle thermal evolution with the
    dimensional Korenaga (2010) internal-Rayleigh, lithospheric-viscosity-contrast,
    Nusselt and mobile-lid scalings, plus radiogenic and tidal heating.
  - Field binaries use mass-dependent multiplicity/period distributions,
    empirical close-binary S-type planet suppression, Holman-Wiegert stability,
    and companion bolometric/XUV irradiation in HZ and escape calculations.
  - Galactic extinction hazards are integrated along a stochastic radial
    migration bridge and oscillatory vertical disk orbit rather than a linear
    birth-to-current interpolation, and vary with Galactic epoch.
  - Full-history disk stars undergo age-dependent radial migration before
    present/future spatial and contact diagnostics are evaluated.

All earlier accounting/state-consistency corrections are retained, including
full stellar birth-history normalisation, multi-HZ systems, shared biological
trajectories, first-CETI threshold accounting, checkpoint resume, and paired
uncertainty comparisons.

The default future simulation horizon is 5 Gyr beyond T_NOW. N_ever therefore
means all civilisation births represented through that configured horizon.

The file ``stellar_track_grid.npz`` is required beside this script. It contains
compact numeric SSE main-sequence and BHAC15 low-mass PMS grids so runtime
remains pure Python.

Usage examples:
  run_gui.bat
  python galactic_census_gui.py
  python galactic_census.py --settings_file galactic_census_gui_settings.json
  python galactic_census.py --no_plot
  python galactic_census.py --n_mcr 30 --n_stars 1000000 --no_plot
  python galactic_census.py --galaxy_mode weighted_galaxy --n_cells 2000000 --no_plot
  python galactic_census.py --hypothesis rare_earth --westby weak --checkpoint
  python galactic_census.py --copt_mode conditional --copt_stage pre_civilisation --no_plot
  python galactic_census.py --sample_uncertain_params --param_sets 20 --no_plot
"""

import argparse
import concurrent.futures
import copy
import io
import json
import math
import multiprocessing
import os
import pickle
import time
import warnings
import zipfile
import hashlib
import sys
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

warnings.simplefilter("default")

# ==============================================================================
# Fixed physical / Galactic constants
# ==============================================================================

T_NOW = 13.5                    # Gyr - current age of Galaxy in this model
PACKAGE_DIR = Path(__file__).resolve().parent
BUNDLED_KI22_FILENAME = "Kimura-Ikoma2022-main.zip"
MODEL_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
MODEL_VERSION = "5.2.16"
# Physics/biology semantics changed in 5.2.11. Do not resume historical
# 5.2.8-5.2.10 stellar chunks with a different physical model.
_PROGRESS_COMPATIBLE_SOURCE_SHA256: Dict[str, str] = {}
N_STARS_MW_DEFAULT = 2.5e11     # default number of stars represented by MW mode

# Bound the largest two-dimensional HZ work array in each worker. A catalogue
# can contain several rocky planets per stellar cell, so batching only the
# stars is insufficient: a 500,000-cell chunk can expand to millions of planet
# rows. At the default 32 HZ checkpoints this cap keeps each float64 matrix to
# about 6 MiB instead of allowing individual matrices near or above 1 GiB.
_HZ_MAX_GRID_ELEMENTS = 800_000

# End-of-run extragalactic scaling defaults. These are intentionally simple
# Milky-Way-equivalent multipliers, not new simulations of other galaxy types.
LOCAL_SUPERCLUSTER_MW_EQUIV_DEFAULT = 47_000.0
OBSERVABLE_UNIVERSE_STARS_DEFAULT = 2.0e23

R_SUN = 8.0                     # kpc - Galactocentric radius of Sun
C_KPC = 306_601.0               # kpc/Gyr - speed of light
V_CIRC_KPC_GYR = 220.0 * 1.0227121650537077  # 220 km/s in kpc/Gyr
KPC_TO_LY = 3261.56
# Log-spaced Solar-distance bins used for the end-of-run nearest-extant-CETI
# estimate. The first non-zero edge is ~0.033 ly and the final edge is
# 326,156 ly, comfortably covering the modeled Milky Way.
ALIVE_DISTANCE_BIN_EDGES_KPC = np.concatenate(([0.0], np.geomspace(1.0e-5, 100.0, 2048)))
# Compact full-age spatial moments are additive across paired high-O2 subsets,
# unlike separately reservoir-sampled civilization catalogues.
ALIVE_AGE_DISTANCE_BIN_EDGES_GYR = np.linspace(0., T_NOW, int(math.ceil(T_NOW / 0.10)) + 1)
ALIVE_COARSE_DISTANCE_BIN_EDGES_KPC = ALIVE_DISTANCE_BIN_EDGES_KPC[::8]

# Juric+2008 Table 10, bias-corrected disk parameters
H1, L1 = 0.300, 2.600           # kpc - thin disk scale height, scale length
H2, L2 = 0.900, 3.600           # kpc - thick disk scale height, scale length
F_THICK = 0.12                  # thick-to-thin density normalisation at Sun

EARTH_EXTINCTION_SEVERITIES_DEFAULT = np.array([0.85, 0.75, 0.96, 0.80, 0.76])

# Solar reference values and constants used by the physical stellar/escape model.
SUN_PRESENT_AGE_GYR = 4.57
SOLAR_CONSTANT_W_M2 = 1361.0
G_SI = 6.67430e-11
M_SUN_KG = 1.98847e30
M_EARTH_KG = 5.9722e24
R_EARTH_M = 6.371e6
AU_M = 1.495978707e11
EARTH_OCEAN_KG = 1.4e21
GYR_S = 365.25 * 86400.0 * 1.0e9
K_BOLTZMANN_CGS = 1.380649e-16       # erg/K
M_H_KG = 1.6735575e-27
M_H_G = 1.6735575e-24
M_O_G = 15.999 * M_H_G
SIGMA_SB = 5.670374419e-8
EARTH_CONVECTIVE_FLUX_W_M2 = 38.0e12 / (4.0 * np.pi * R_EARTH_M ** 2)


# ==============================================================================
# Model parameters
# ==============================================================================

@dataclass
class ModelParams:
    # CETI/intelligent-species lifetime. ``t_civ_mean`` and ``t_civ_std`` are
    # the desired mean and standard deviation *after* applying ``t_civ_min``.
    # The underlying normal/lognormal distribution is calibrated internally so
    # the floor does not silently raise the requested 0.35-Myr mean.
    # Values are in Gyr: 0.00035 Gyr = 0.35 Myr.
    t_civ_mean: float = 0.00035
    t_civ_std: float = 0.0006
    t_civ_min: float = 0.0001
    lifetime_model: str = "lognormal"  # lognormal or normal_clamped
    # Intelligent-species survival is not technological detectability. The
    # latter is a separately labelled, CONDITIONAL hypothetical scenario.
    technological_adoption_probability: float = 1.0  # conditional upper bound
    technological_phase_duration_gyr: float = 0.00001  # 10 kyr, illustrative

    # What counts as a civilisation/CETI in the accounting.
    civilisation_hab_min: float = 4.0

    # Alive-now estimation.
    alive_now_estimator: str = "trend_adjusted_birth_history"
    alive_rate_window_gyr: float = 3.0
    alive_rate_max_window_gyr: float = 8.0
    alive_rate_min_unweighted_births: int = 30
    alive_rate_bin_width_gyr: float = 0.01
    alive_rate_fallback_to_galactic: bool = True

    # Finite-volume birth-history convolution. Legacy rate modes are retained
    # explicitly, never selected as a fallback by the new estimator.
    alive_convolution_bin_gyr: float = 0.02

    # Scientific scenarios, not measured probabilities. The comparison preset
    # preserves the original normal waiting-time hypothesis.
    evolution_clock_model: str = "legacy_normal"
    bio_oxygenation_delay_gyr: float = 2.4
    bio_oxygenation_rise_gyr: float = 0.6
    bio_oxygenation_scatter_dex: float = 0.25
    bio_post_window_mean_gyr: float = 0.1
    environment_model: str = "coupled"
    environment_step_gyr: float = 0.05
    environment_chunk: int = 2048
    atmosphere_initial_bar: float = 1.0
    # v5.2.14: 1 bar-equivalent of degassable background gas (low end of
    # Earth's N budget estimates, e.g. Johnson & Goldblatt 2015). The old
    # 11 bar only reproduced present Earth because the illustrative escape
    # law removed ~41 kg/s (and stripped the benchmark Earth to ~0 bar for
    # its first 1.5 Gyr). 1.2 bar reproduces ~1.03 bar and ~289 K at 4.55 Gyr
    # with the Earth-calibrated escape and the young-Sun wind included.
    atmosphere_mantle_inventory_bar: float = 1.2
    atmosphere_min_bar: float = 0.05
    atmosphere_outgassing_rate_gyr: float = 0.15
    # Bulk (N2/background) atmospheric escape. v5.2.14 default
    # ``xuv_threshold``: a quiet ion/Jeans term calibrated to present Earth
    # (~1 kg/s of heavy species; Earth's total loss is ~3 kg/s, mostly H) plus
    # energy-limited hydrodynamic loss only above an XUV threshold. The
    # threshold is deeply uncertain in the literature (~5x present without
    # atomic-line cooling, Tian et al. 2008; blow-off at 60x, Johnstone et al.
    # 2019; still nearly hydrostatic at ~1000x with line cooling, Nakayama et
    # al. 2022) and is therefore sampled in the outer loop. The pre-v5.2.14
    # ``illustrative_power_law`` (41 kg/s for present Earth) stays selectable.
    atmosphere_escape_model: str = "xuv_threshold"  # xuv_threshold / illustrative_power_law
    atmosphere_escape_quiet_kg_s: float = 1.0
    # Earth kept a ~1-bar N2 atmosphere through the young Sun's active phase,
    # whose XUV at 1 AU peaks at ~113x present in this model. Without CO2
    # thermospheric cooling (not modelled) a lower effective threshold strips
    # the Earth benchmark, so the prior runs from that Earth-consistent floor
    # to the ~1000x of Nakayama et al. (2022); the central 336x is the
    # log-midpoint. Lower published values (~5-60x) apply to CO2-poor
    # atmospheres, which this reduced model does not distinguish.
    atmosphere_escape_hydro_threshold_xuv: float = 336.0  # present-Earth XUV units, Earth-mass planet
    atmosphere_escape_hydro_efficiency: float = 0.15
    # Stellar-wind and CME ion pickup scale with the wind dynamic pressure at
    # the planet, P_sw ~ Mdot/a^2. Mdot follows the activity relation of
    # Wood et al. (2005): mass loss per unit surface ~ F_X^1.34, capped at
    # ``stellar_wind_mass_loss_cap`` solar values (the most active stars have
    # weaker winds than the relation implies; Wood et al. 2014). The quiet
    # escape driver becomes (XUV/XUV_E)^(1-g) * (P_sw/P_sw,E)^g with g this
    # exponent: one blended driver, so the 1/a^2 dilution is counted once.
    # 0 recovers pure XUV scaling.
    # Close-in M-dwarf planets see wind pressures ~100-300x Earth's for Gyr;
    # K-dwarf HZ planets ~30-100x early on. Both values are sampled.
    stellar_wind_escape_exponent: float = 0.5
    stellar_wind_mass_loss_cap: float = 10.0
    # Tidal locking: spin-down time (Gladman et al. 1996) from the existing
    # k2/Q and an initial spin period. A locked planet must keep enough
    # atmosphere to carry heat to its night side or it collapses there
    # (Joshi et al. 1997; Wordsworth 2015).
    tidal_locking: bool = True
    tidal_initial_spin_period_hr: float = 10.0
    tidal_lock_min_pressure_bar: float = 0.1
    atmosphere_escape_bar_gyr: float = 2.0       # illustrative_power_law only
    atmosphere_escape_radius_power: float = 6.0  # illustrative_power_law only
    atmosphere_escape_xuv_reference: float = 0.1 # illustrative_power_law only
    atmosphere_weathering_rate_gyr: float = 0.15
    atmosphere_recycling_rate_gyr: float = 0.1
    # Primordial inventory denotes TOTAL H2O: mantle + surface-accessible.
    # The fraction is a mass partition, not an extra reservoir added on top.
    mantle_water_fraction: float = 0.5
    # Gross ocean-mantle exchange of order one ocean per few Gyr (Earth's
    # subduction water input is ~1e12 kg/yr; cf. Hirschmann 2006; Parai &
    # Mukhopadhyay 2012). Pre-v5.2.14 used 0.04/Gyr, a 25-Gyr e-fold, so the
    # primordial 50/50 split fixed land fraction for the whole history.
    water_regassing_rate_gyr: float = 0.25
    water_degassing_rate_gyr: float = 0.25
    # Sea-level regulation by water cycling (Cowan & Abbot 2014): deeper
    # oceans raise seafloor pressure, increasing regassing and suppressing
    # ridge degassing. Exponent on basin fullness (W/C relative to Earth)
    # applied to both fluxes. 0 disables the feedback (pre-v5.2.14).
    water_sea_level_feedback_exponent: float = 1.0
    land_model: str = "basin_capacity"
    basin_capacity_oceans: float = 1.41
    basin_capacity_scatter_dex: float = 0.25
    land_fraction_min: float = 0.01
    land_fraction_max: float = 0.95
    # Explicit reduced-order radiative/energy balance. The IR optical-depth
    # law is a scenario proxy, not atmospheric chemistry or 3-D climate.
    climate_model: str = "carbon_cycle_0d"  # carbon_cycle_0d / grey_energy_balance / hz_only_legacy
    climate_bond_albedo: float = 0.30
    climate_bond_albedo_sigma: float = 0.04
    climate_ir_optical_depth_earth: float = 0.85
    climate_ir_optical_depth_scatter_dex: float = 0.20
    climate_ir_pressure_power: float = 0.65
    # O2 is a weak direct thermal infrared absorber. Its explicitly separated
    # inventory affects total pressure, water boiling and an uncertain *small*
    # pressure-broadening correction, rather than acting as CO2-like opacity.
    climate_o2_pressure_broadening_fraction: float = 0.05
    # Reduced-order CO2/volcanic weathering thermostat. These are exploratory
    # parameter priors; effective relaxation integrates over ocean buffering,
    # NOT a complete atmosphere-ocean geochemistry or photochemical solution.
    climate_co2_reference_bar: float = 2.8e-4
    climate_co2_initial_bar: float = 2.8e-4
    climate_co2_min_bar: float = 1.0e-8
    # Maximum-greenhouse CO2 pressure (several bar; ~8 bar for the Sun in
    # Kopparapu et al. 2013). Beyond it, extra CO2 adds Rayleigh scattering
    # faster than greenhouse warming, so reaching this bound is a physical
    # maximum-greenhouse saturation, not an out-of-domain state.
    climate_co2_max_bar: float = 8.0
    # ``kopparapu_calibrated``: Earth's present sensitivity near p0, plus a
    # quadratic-in-ln(pCO2) term (pressure broadening, CIA, water-vapour
    # feedback) calibrated per planet so the climate reaches the freezing
    # target exactly at the Kopparapu maximum-greenhouse flux when pCO2 hits
    # climate_co2_max_bar. ``earth_log_linear`` is the pre-v5.2.14 response.
    climate_co2_response_model: str = "kopparapu_calibrated"  # / earth_log_linear
    # Silicate weathering needs liquid runoff. ``shutoff``: weathering stops on
    # a frozen surface, so CO2 accumulates until the planet is held at the
    # freezing point (time-mean of the snowball/limit-cycle regime of Menou
    # 2015; Haqq-Misra et al. 2016) or the maximum greenhouse is reached.
    # ``continuous`` is the pre-v5.2.14 behaviour (weathering below freezing).
    climate_weathering_freeze_mode: str = "shutoff"  # / continuous
    climate_freeze_regulation_margin_k: float = 0.5
    # Freeze-regulated (limit-cycle) worlds. ``duty_cycle`` (default) follows
    # the snowball/thaw cycle explicitly: CO2 builds at the outgassing rate
    # while ice-covered (albedo ``climate_ice_albedo``, so thawing needs more
    # CO2 than refreezing: ice-albedo hysteresis), then weathering draws it
    # down while warm. The warm-time fraction follows from those two rates.
    # A cycling planet stays habitable while each snowball phase is short
    # enough for a biosphere to survive (<= habitability_gap_tolerance_gyr;
    # Earth's Cryogenian snowballs lasted ~15-60 Myr) and it is warm at least
    # ``climate_limit_cycle_min_warm_fraction`` of the time (default 0: no
    # extra cut). With ``climate_limit_cycle_warm_clock`` evolution advances
    # only in warm time, so its stages take 1/warm-fraction longer. If even
    # the maximum greenhouse cannot thaw an ice-covered planet it stays locked
    # in snowball until the star brightens enough. ``habitable`` counts every
    # regulated world at full speed (the Kopparapu warm-state view);
    # ``uninhabitable`` excludes them all.
    climate_limit_cycle_policy: str = "duty_cycle"  # duty_cycle / habitable / uninhabitable
    # Snowball planetary albedo around a Sun-like star. Calibrated so that a
    # CO2-only snowball Earth at Neoproterozoic insolation (0.94 S_earth)
    # thaws at ~0.04 bar, mid-range of GCMs that include cloud warming and
    # dust (0.01-0.1 bar; Abbot & Pierrehumbert 2010; Abbot et al. 2012).
    # Clean-ice GCMs without those effects need 0.2-0.45 bar.
    climate_ice_albedo: float = 0.57
    # Ice and snow absorb red/near-IR light, so an ice-covered planet around a
    # cool star reflects much less (Shields et al. 2013). The snowball albedo
    # ramps linearly in Teff from this value at <= 3400 K to the solar value.
    climate_ice_albedo_cool_star: float = 0.40
    climate_limit_cycle_min_warm_fraction: float = 0.0
    climate_limit_cycle_warm_clock: bool = True
    # Evolutionary progress while ice-covered, relative to warm periods (0 =
    # none; 1 = refugia sustain full progress, equivalent to no slow-down).
    # Why 0.3 (Earth's evidence, not a measurement):
    # - Not 0: Earth froze over in the Cryogenian (Sturtian ~717-660 Ma,
    #   Marinoan ~650-635 Ma), and life did not merely survive in refugia
    #   (sub-ice and hydrothermal settings, meltwater ponds, thin-ice or
    #   open-water oases). Eukaryotic lineages persisted and kept diversifying.
    #   Molecular clocks put early animal divergences in or near this interval,
    #   and possible sponge biomarkers appear in Cryogenian rocks (Love et al.
    #   2009; debated).
    # - Well below 1: habitable area and primary productivity collapsed, so a
    #   full warm-period pace is implausible.
    # 0.3 is a minority of the warm pace consistent with both. It is sampled
    # (+/-0.15 narrow, 0-1 broad). 0 is the strict bound (no progress under ice).
    climate_snowball_evolution_rate: float = 0.3
    # Present-Earth volcanic CO2 supply (~7 Tmol C/yr) in bar of CO2 per Gyr;
    # sets how long a snowball phase lasts before CO2 thaws it.
    climate_co2_outgassing_bar_gyr: float = 60.0
    # Extra warming from reducing gases (collision-induced absorption by a few
    # percent H2 or CH4 in a dense CO2 atmosphere; Ramirez et al. 2014;
    # Wordsworth et al. 2017; Ramirez & Kaltenegger 2017), in K at pCO2 =
    # climate_co2_max_bar. It scales like the bar-level CO2 term (x^2), so it
    # is negligible at present-Earth CO2 and largest near the outer edge.
    # Viability is still bounded by the Kopparapu CO2-H2O HZ window.
    climate_reducing_gas_warming_k: float = 10.0
    climate_co2_outgassing_reference: float = 1.0
    climate_co2_weathering_reference: float = 1.0
    climate_weathering_land_reference: float = 0.30
    climate_weathering_land_floor: float = 0.05
    climate_weathering_land_power: float = 0.5
    climate_weathering_co2_exponent: float = 0.30
    climate_weathering_temperature_efold_k: float = 13.7
    climate_co2_forcing_wm2_per_ln: float = 5.35
    climate_co2_temperature_response_k_per_wm2: float = 0.80
    climate_carbon_relaxation_gyr: float = 0.01
    climate_min_surface_temp_k: float = 273.15
    climate_max_surface_temp_k: float = 373.15
    # Prebiotic UV: the cyanosulfidic origin-of-life pathway needs near-UV that
    # quiescent cool stars lack (Ranjan et al. 2017; Rimmer et al. 2018). The
    # origin probability is multiplied by this factor for host Teff <= 3500 K,
    # ramping linearly to 1 at 4400 K. 1 disables. Scenario value, sampled.
    abiogenesis_cool_star_uv_factor: float = 0.3
    # Oxygenic photosynthesis: the oxygenation-readiness delay scales as
    # (PAR photon flux relative to Earth)^-exponent, where PAR = 400-700 nm
    # photons at the planet's orbit (cool stars emit few; cf. Lehmer et al.
    # 2018). Applies to the hybrid and environmental-window clocks; 0 disables.
    photosynthesis_par_delay_exponent: float = 0.5
    # f_life is a probability of origin in a reference continuously habitable
    # interval; origins in separate episodes follow a constant-hazard clock.
    abiogenesis_clock: str = "time_hazard"  # time_hazard / legacy_per_planet
    abiogenesis_reference_window_gyr: float = 4.5
    # Independent life-origin opportunities follow environmental shutdowns.
    # The old single-origin approximation remains for controlled comparison.
    # When a true sterilization draw occurs, a viable environment may support
    # a *new* independent origin. Zero sterilization probability means zero
    # forced restarts; it is NOT evidence that sterilization never happens.
    abiogenesis_restart_mode: str = "after_sterilization"  # independent_episodes / first_origin_only
    # Brief interruptions of habitability are bridged when a biosphere could
    # plausibly ride them out: surface water remains (possibly frozen), the
    # surface stays below the boiling limit, pressure stays above water's
    # triple point and the planet is still inside its HZ window. Ocean loss,
    # boiling or atmospheric loss still end the episode. 0 disables bridging.
    habitability_gap_tolerance_gyr: float = 0.1
    # Shortest habitable window that can host an origin of life. 0 admits any
    # window: the time-hazard origin probability already scales with length.
    abiogenesis_min_episode_gyr: float = 0.0
    tectonic_regime: str = "mobile"
    tectonic_mobile_fraction: float = 0.5
    tectonic_episodic_fraction: float = 0.25
    tectonic_stagnant_flux_factor: float = 0.65
    tectonic_episode_period_gyr: float = 0.5
    tectonic_episode_duty: float = 0.25
    copt_require_mobile_lid: bool = True
    # When enabled, an episodic-lid planet may satisfy the mobile-lid requirement
    # by accumulating the configured duration across separate active episodes.
    # Permanent stagnant-lid worlds still fail this requirement.
    copt_allow_episodic_lid: bool = False
    copt_assessment: str = "through_emergence"
    # eta values refer to a population of field target stars by default.
    occurrence_reference: str = "field_stars"
    occurrence_binary_calibration_draws: int = 20000
    sample_geophysical_uncertainty: bool = True
    water_inventory_source: str = "pms_parameters"

    # Abiogenesis and hard evolutionary steps.
    f_life: float = 0.04
    # Ultra Strict treats f_life as an unresolved scenario axis rather than a
    # measured statistical uncertainty. When false, outer-uncertainty draws
    # keep f_life fixed and the report supplies explicit sensitivity values.
    sample_f_life_uncertainty: bool = True
    n_steps: int = 5
    tau_step_mu: float = 1.0
    tau_step_sigma: float = 0.5
    min_step_duration: float = 0.05

    # Extinction / reset events. Extinction severity is beta-distributed and
    # never silently clipped to exactly one. True sterilisation is a separate,
    # explicit event probability.
    extinction_rate_earth: float = 1.0
    # Once an animal/complex biosphere exists, use the Phanerozoic Big-Five
    # frequency scale for candidate mass-extinction events. Earlier biospheres
    # retain the lower generic disturbance rate above and a reduced severity.
    extinction_complex_rate_earth: float = 1.0
    extinction_early_severity_mean: float = 0.25
    # Fraction of the Solar-neighbourhood major-extinction rate assigned to
    # genuinely Galactic hazards (e.g. nearby energetic transients). The
    # complementary fraction is a position-independent planetary baseline.
    # This preserves the configured total rate at the Solar position today
    # without incorrectly making volcanism/climate/ordinary impacts scale with
    # Galactic radius or height.
    galactic_extinction_fraction: float = 0.05
    use_earth_extinctions: bool = True
    extinction_noise: float = 0.05
    extinction_beta_concentration: float = 80.0
    sterilization_probability_per_event: float = 0.0
    recovery_rate: float = 100.0
    biodiv_reset_threshold: float = 0.02
    # What a non-sterilizing biodiversity collapse does to evolutionary
    # progress. Losing species is not losing innovations: the end-Permian
    # (~80-96% species loss) did not undo eukaryotes or animals. ``rollback``
    # (v5.2.14 default) restarts the in-progress stage and removes at most
    # ``extinction_rollback_steps`` of the most recent completed stages, never
    # below ``extinction_rollback_floor_steps``. ``full_reset`` is the
    # pre-v5.2.14 reset-to-zero; complete erasure belongs to sterilization.
    extinction_reset_mode: str = "rollback"  # rollback / full_reset
    extinction_rollback_steps: int = 1
    extinction_rollback_floor_steps: int = 2
    # Completed-stage count at which the Phanerozoic (Big-Five) rate and
    # severities apply. -1 = n_steps-1, i.e. the animal-grade stage immediately
    # before intelligence. The old value (stage 2 of 5) applied animal-era
    # extinctions to Proterozoic-equivalent biospheres.
    extinction_complex_onset_steps: int = -1
    # Optional post-extinction adaptive radiation: an ordinary extinction of
    # severity s shortens the remaining in-progress stage wait by a*s.
    extinction_radiation_speedup: float = 0.0
    # Ordinary mass extinctions pause hard-step progress until biodiversity has
    # recovered to this fraction; true sterilisation remains a separate event.
    extinction_progress_recovery_target: float = 0.90
    extinction_max_events: int = 192
    # Galactic hazard intensity follows the time-varying star-formation field
    # and declines away from the disk plane. The Solar-neighbourhood rate above
    # remains the present-day normalization.
    galactic_hazard_time_dependence: bool = True
    galactic_hazard_sfr_weight: float = 0.75
    galactic_hazard_floor: float = 0.25
    galactic_hazard_vertical_scale_kpc: float = 0.30
    galactic_hazard_trajectory_bins: int = 24
    galactic_vertical_period_gyr: float = 0.084
    galactic_migration_bridge_fraction: float = 0.55

    # Present-day Galactic stellar population synthesis. Components are sampled
    # jointly with age, position, and metallicity; stars are then conditioned on
    # still being on the main sequence at T_NOW.
    stellar_population_model: str = "component_conditioned"  # component_conditioned or legacy_independent
    # The epoch priors below are p(component | birth epoch), not odds to be
    # multiplied by a present-day component fraction a second time.
    birth_component_prior: str = "calibrated_present_day"  # / epoch_only / legacy_double_weight
    stellar_accounting_scope: str = "full_history"  # full_history or present_day_cohort
    recent_sfr_fraction: float = 1.0  # last Gyr / mean rate over the last 8 Gyr
    future_sfr_relative: float = 1.0
    birth_history_batch_factor: float = 1.35
    thin_disk_fraction: float = 0.84
    thick_disk_fraction: float = 0.11
    bulge_fraction: float = 0.04
    halo_fraction: float = 0.01
    # Secular disk churning: sigma_R grows approximately as sqrt(stellar age).
    include_radial_migration: bool = True
    # Frankel et al. (2018): sigma_RM ~ 3.6 kpc for 8-Gyr-old disk stars,
    # i.e. 3.6/sqrt(8) = 1.27 kpc/sqrt(Gyr). (Pre-v5.2.14: 0.45 -> 1.3 kpc.)
    radial_migration_sigma_kpc_sqrt_gyr: float = 1.27

    # Planetary occurrence model. hz_occurrence draws rocky periods independently
    # of HZ membership and uses empirical eta_HZ only to normalize the all-rocky
    # occurrence rate. legacy_system retains the old generator.
    planet_occurrence_model: str = "hz_occurrence"  # hz_occurrence or legacy_system
    n_planets_mean: float = 3.0
    m_giant_thresh: float = 10.0
    moon_probability: float = 0.25
    eta_hz_m: float = 0.45
    eta_hz_k: float = 0.55
    eta_hz_g: float = 0.45
    eta_hz_f: float = 0.20
    eta_hz_hot: float = 0.05
    rocky_radius_min: float = 0.5
    rocky_radius_max: float = 1.5
    rocky_radius_power: float = -1.5
    hz_flux_power: float = -1.0
    rocky_mass_scatter_dex: float = 0.12
    # Individual rocky orbits are drawn independently of HZ membership.  The
    # overall rocky occurrence normalization is inferred from eta_HZ and the
    # probability that this fixed period distribution intersects the reference HZ.
    rocky_period_min_days: float = 0.5
    rocky_period_max_days: float = 3000.0
    rocky_period_power: float = -1.0
    rocky_occurrence_max_mean: float = 12.0
    # Small-planet occurrence falls with stellar metallicity, mildly in the
    # thin disk and more clearly for metal-poor thick-disk/halo stars. eta_HZ
    # (a field-star average near solar [Fe/H]) is multiplied by
    # 10^(slope*[Fe/H]), capped at ``rocky_occurrence_feh_max_factor``.
    rocky_occurrence_feh_slope: float = 0.3
    rocky_occurrence_feh_max_factor: float = 2.0
    outer_giant_base: float = 0.08
    outer_giant_feh_slope: float = 1.2
    # Binary companions are sampled with empirical close-binary planet suppression;
    # surviving HZ planets must also lie inside the Holman-Wiegert S-type boundary.
    include_binary_stability: bool = True

    # Legacy rocky-system host relation, used only by legacy_system.
    rocky_host_base: float = 0.85
    rocky_host_feh_slope: float = 0.15

    # Continuous habitable-zone treatment. Kopparapu effective-flux limits are
    # the default; legacy_distance uses the old fixed AU-at-L=1 bounds.
    hz_model: str = "kopparapu"  # kopparapu or legacy_distance
    hz_inner: float = 0.95
    hz_outer: float = 1.67
    include_pre_main_sequence_water_loss: bool = True
    # ``pms_water_loss_strength`` is retained for CLI/backward compatibility;
    # 0.75 corresponds to the nominal 0.15 XUV heating efficiency below.
    pms_water_loss_strength: float = 0.75
    pms_min_retention_probability: float = 0.0
    pms_xuv_heating_efficiency: float = 0.15
    pms_disk_dispersal_gyr: float = 0.005
    pms_initial_water_median_oceans: float = 3.0
    pms_initial_water_sigma_dex: float = 0.50
    pms_min_surface_water_oceans: float = 0.10
    pms_thermosphere_temperature_k: float = 400.0
    pms_oxygen_surface_sink_bar_per_gyr: float = 150.0
    pms_diffusion_limit_o2_bar: float = 1.0
    pms_escape_max_age_gyr: float = 3.0
    # Kopparapu's Earth-like climate parameterization is not extrapolated through
    # extremely massive abiotic-O2 atmospheres. Such worlds are retained as an
    # unresolved climate-domain state rather than reclassified as physically dry
    # or uninhabitable. The central Earth-like estimate excludes unresolved worlds
    # while counters preserve their population for explicit upper-bound reporting.
    # Central 0-D climate is restricted to relatively low abiotic O2; oxygen-
    # rich atmospheres are uncertain and evaluated in the separate optimistic
    # bracket, not licensed by Kopparapu's N2/H2O/CO2 terrestrial fit.
    pms_kopparapu_max_o2_bar: float = 1.0
    pms_high_o2_mode: str = "unresolved"  # unresolved, optimistic, or reject
    hz_search_points: int = 32
    # PMS metallicity scaling: Siess 1-Msun multi-Z anchors are combined with a
    # mass-dependent Kelvin-Helmholtz correction from the metallicity-dependent
    # SSE ZAMS state; the BHAC15 shape is phase-warped and endpoint-matched.
    # Rocky-planet eccentricities and equilibrium-tide parameters.
    planet_eccentricity_sigma: float = 0.05
    planet_eccentricity_max: float = 0.50
    tidal_love_k2: float = 0.30
    tidal_quality_factor: float = 100.0
    include_tidal_heating: bool = True
    future_simulation_horizon_gyr: float = 5.0

    # Rare Earth preset controls.
    rare_planet_mass_min: float = 0.75
    rare_planet_mass_max: float = 1.5
    rare_star_mass_min: float = 0.75
    rare_star_mass_max: float = 1.5
    rare_moon_mode: str = "probabilistic"
    rare_outer_giant_mode: str = "probabilistic"
    rare_outer_giant_probability: float = 0.10
    # In life_penalty mode, systems without a generated outer giant remain
    # viable but their abiogenesis probability is multiplied by this factor.
    # This is a scenario prior, not a measured effect size.
    rare_outer_giant_no_giant_life_multiplier: float = 0.50
    rare_scenario_name: str = "strict"

    # Legacy expected geology filters.
    geological_complexity_factor: float = 1.0
    geological_complexity_name: str = "none"
    strict_geology_probability: float = 0.000076
    ultra_geology_probability: float = 0.040909

    # Continents-oceans-plate-tectonics (COPT) model.
    copt_mode: str = "none"
    copt_stage: str = "pre_civilisation"
    copt_water_model: str = "lognormal"
    copt_water_min_oceans: float = 0.3
    copt_water_max_oceans: float = 3.0
    copt_water_median_oceans: float = 1.0
    copt_water_sigma_dex: float = 0.8
    copt_water_smooth_width_dex: float = 0.15
    copt_scale_water_window_by_radius: bool = True
    copt_tectonics_mode: str = "archean_permissive"
    copt_tectonics_manual_probability: float = 1.0
    copt_tectonics_required_duration_gyr: float = 0.5
    copt_tectonics_onset_delay_gyr: float = 0.0
    copt_apply_mass_filter: bool = True
    copt_tectonics_planet_mass_min: float = 0.5
    copt_tectonics_planet_mass_max: float = 2.5
    copt_tectonics_mass_width: float = 0.25
    # Parameterised mantle-heat longevity model, normalised to present Earth.
    # The allowed interval is deliberately broad because mobile-lid thresholds
    # are uncertain; unlike the previous implementation, thermal evolution is
    # now explicit rather than represented only by a planet-mass gate.
    copt_tectonics_min_heat_flux_earth: float = 0.35
    copt_tectonics_max_heat_flux_earth: float = 6.0
    copt_tectonics_heat_width: float = 0.12
    # Parameterised pseudoplastic mantle evolution.  Present Earth is the
    # normalization point (T_p=1623 K, Q_conv=38 TW, H_m=8.5 TW), while the
    # trajectory is integrated causally forward from formation and calibrated to
    # the 2.5-3.0 Ga petrological mantle-temperature envelope.
    copt_mantle_reference_temp_k: float = 1623.0
    copt_mantle_activation_energy_kj_mol: float = 300.0
    copt_mantle_present_radiogenic_tw: float = 8.5
    copt_mantle_present_convective_tw: float = 38.0
    copt_mantle_core_heat_tw: float = 8.0
    # Korenaga worked-Earth normalization: eta_r~1e19 Pa s corresponds to
    # Ra_i~2.58e9 for the dimensional constants below.  The reference
    # pseudoplastic contrast is the gamma=0.8, Tp=1623 K value (~187.5);
    # shallow dehydration stiffening raises the effective present contrast.
    copt_mantle_reference_rayleigh: float = 2.583083378e9
    copt_mantle_reference_lithosphere_contrast: float = 187.534813675
    copt_mantle_critical_rayleigh: float = 1.0e3
    copt_mantle_initial_temp_k: float = 1870.7832804
    copt_mantle_dehydration_viscosity_contrast: float = 100.0
    copt_mantle_dehydration_chi: float = 6.0
    copt_mantle_dry_transition_temp_k: float = 1823.0
    copt_mantle_thermal_expansivity_k_inv: float = 2.0e-5
    copt_mantle_density_kg_m3: float = 4000.0
    copt_mantle_diffusivity_m2_s: float = 1.0e-6
    copt_mantle_depth_earth_m: float = 2.90e6
    copt_failed_hab_cap: float = 2.0
    copt_drake_proxy_factor: float = 0.002
    copt_kimura_ikoma_data_path: str = BUNDLED_KI22_FILENAME

    # Westby & Conselice style filter thresholds.
    westby_age_min: float = 4.5
    westby_feh_min: float = -0.15

    # Smooth threshold filters.
    filter_mode: str = "smooth"
    mass_width_planet: float = 0.15
    mass_width_star: float = 0.10
    age_width: float = 0.35
    feh_width: float = 0.10

    # Runtime / memory controls.
    star_chunk: int = 500_000
    life_chunk: int = 100_000
    max_civs_for_icp: int = 50_000
    icp_sample: int = 500
    max_radial_samples: int = 200_000
    max_icp_pairs_store: int = 1_000_000

    # Radiogenic (U/Th/K) budget. Planets forming earlier in Galactic history
    # inherit more 40K/235U relative to stable elements; the abundance at
    # formation follows the model star-formation history with decay (a closed
    # chemical-evolution approximation, normalised to the Solar System). A
    # planet-to-planet lognormal scatter represents stellar Th/U/K variation
    # (Unterborn et al. 2015 find Th/Si of 59-251% solar in solar twins).
    radiogenic_galactic_evolution: bool = True
    radiogenic_scatter_dex: float = 0.15

    # Rare-event importance sampling for the biology. Every expectation stays
    # exactly unbiased; only the Monte Carlo variance changes. Without it each
    # simulated planet is a 0/1 draw, so rare outcomes (small f_life, hard
    # steps) read as zero below one cell's weight (n_stars/n_cells births).
    #  * Life origin is simulated with probability max(p, floor) and each
    #    history is reweighted by p/q (alive) or (1-p)/(1-q) (lifeless).
    #  * Stage waits are drawn, for a random ``importance_stage_tilt_fraction``
    #    of histories, from a faster distribution sized to the history's
    #    available time; all histories are weighted by p/((1-b)p + b q), a
    #    defensive mixture that caps every weight at 1/(1-b).
    importance_sampling: bool = True
    importance_life_min_probability: float = 0.5
    importance_stage_tilt_fraction: float = 0.5

    # Outer-loop prior family. ``scenario_narrow`` keeps the historical
    # +/-25-35% sensitivity widths. ``broad_epistemic`` samples the poorly
    # constrained biology over orders of magnitude (stage durations, f_life,
    # lifetimes, reset rule/threshold, escape threshold) so that a variance
    # attribution can show which inputs drive the answer.
    uncertainty_prior_mode: str = "scenario_narrow"  # / broad_epistemic

    # Diagnostics.
    serial_validation_subset: int = 1000
    compare_fast_when_full: bool = True
    # Probability of Earth's own history (early origin, intelligence by
    # Earth's age) under each preset. Cheap; runs once per experiment.
    earth_history_diagnostic_samples: int = 20000


MODEL_ENUMS = {'alive_now_estimator': ['trend_adjusted_birth_history', 'adaptive_birth_history', 'birth_history_convolution', 'recent_rate', 'galactic_average_rate', 'survival_sample'], 'evolution_clock_model': ['legacy_normal', 'hard_steps', 'environmental_windows', 'hybrid'], 'environment_model': ['coupled', 'legacy'], 'climate_model': ['carbon_cycle_0d', 'grey_energy_balance', 'hz_only_legacy'], 'abiogenesis_clock': ['time_hazard', 'legacy_per_planet'], 'abiogenesis_restart_mode': ['after_sterilization', 'independent_episodes', 'first_origin_only'], 'birth_component_prior': ['calibrated_present_day', 'epoch_only', 'legacy_double_weight'], 'land_model': ['basin_capacity', 'water_window'], 'tectonic_regime': ['mobile', 'episodic', 'stagnant', 'mixture'], 'copt_assessment': ['through_emergence', 'early_interval'], 'occurrence_reference': ['field_stars', 'single_stars'], 'water_inventory_source': ['pms_parameters', 'copt_parameters'], 'lifetime_model': ['lognormal', 'normal_clamped'], 'pms_high_o2_mode': ['unresolved', 'optimistic', 'reject'], 'copt_tectonics_mode': ['none', 'archean_permissive', 'manual', 'stern_delayed'], 'copt_mode': ['none', 'conditional', 'drake_proxy'], 'copt_stage': ['pre_life', 'pre_civilisation'], 'copt_water_model': ['lognormal', 'kimura_ikoma_approx'], 'filter_mode': ['smooth', 'hard'], 'atmosphere_escape_model': ['xuv_threshold', 'illustrative_power_law'], 'climate_co2_response_model': ['kopparapu_calibrated', 'earth_log_linear'], 'climate_weathering_freeze_mode': ['shutoff', 'continuous'], 'climate_limit_cycle_policy': ['duty_cycle', 'habitable', 'uninhabitable'], 'extinction_reset_mode': ['rollback', 'full_reset'], 'uncertainty_prior_mode': ['scenario_narrow', 'broad_epistemic']}


@dataclass
class MCRResult:
    n_intelligent: float = 0.0       # civs born by T_NOW
    n_alive_now: float = 0.0         # civs extant at T_NOW, or expected count
    n_ever: float = 0.0              # all civs in simulated catalogue, incl. future

    hab_counts: Dict[str, float] = field(default_factory=lambda: {
        "-1": 0.0, "0": 0.0, "0.5": 0.0, "1": 0.0, "2": 0.0, "4": 0.0
    })
    hab_counts_present: Dict[str, float] = field(default_factory=lambda: {
        "-1": 0.0, "0": 0.0, "0.5": 0.0, "1": 0.0, "2": 0.0, "4": 0.0
    })
    hab_counts_horizon: Dict[str, float] = field(default_factory=lambda: {
        "-1": 0.0, "0": 0.0, "0.5": 0.0, "1": 0.0, "2": 0.0, "4": 0.0
    })
    filter_counts: Dict[str, float] = field(default_factory=dict)
    comparison_fast: Dict[str, object] = field(default_factory=dict)
    validation: Dict[str, object] = field(default_factory=dict)

    r_intelligent: List[float] = field(default_factory=list)
    civs: List[dict] = field(default_factory=list)
    civs_seen: int = 0

    time_since_last_death: Optional[float] = None
    time_until_next_birth: Optional[float] = None
    event_gap_method: Optional[str] = None
    catalogue_weight_factor: float = 1.0
    present_day_star_equivalent: float = 0.0
    birth_history_star_equivalent: float = 0.0

    _t_life_sum: float = 0.0
    _t_life_count: float = 0.0

    # Alive-now diagnostics. n_alive_now is overwritten at the end of each MCR
    # according to params.alive_now_estimator. The direct value is kept only as a
    # noisy diagnostic, especially in sampled_monte_carlo mode where direct
    # rare-event scaling can produce misleading zeroes.
    n_alive_now_direct: float = 0.0
    n_alive_now_survival: float = 0.0
    n_alive_now_rate: float = 0.0
    _technological_survival_sum: float = 0.0
    n_technological_now_scenario: Optional[float] = None
    n_technological_now_upper_bound: Optional[float] = None
    n_alive_now_recent_rate: float = 0.0
    n_alive_now_recent_birth_rate: float = 0.0
    n_alive_now_recent_method: Optional[str] = None
    n_alive_now_convolution: float = 0.0
    alive_convolution_mc_se: float = 0.0
    alive_convolution_effective_cells: float = 0.0
    convolution_recent_birth_rate: float = 0.0
    # v5.2.9: boundary-corrected, adaptive lookback-rate estimate based solely
    # on civilisation births whose habitable environment persists to T_NOW.
    # The original finite-bin convolution remains available as a diagnostic.
    n_alive_now_adaptive: float = 0.0
    alive_adaptive_mc_se: float = 0.0
    alive_adaptive_effective_cells: float = 0.0
    alive_adaptive_birth_rate: float = 0.0
    alive_adaptive_window_gyr: float = 0.0
    alive_adaptive_eligible_births: float = 0.0
    alive_adaptive_bandwidth_sensitivity: Optional[float] = None
    alive_adaptive_method: str = "not_evaluated"
    # v5.2.10: weighted exponential-trend likelihood on the entire eligible
    # birth history, estimated at the present. The trend is identified from
    # the age moments, not an arbitrary stationary 3-8 Gyr average.
    n_alive_now_trend: float = float("nan")
    alive_trend_mc_se: float = float("nan")
    alive_trend_effective_cells: float = 0.0
    alive_trend_birth_rate: float = float("nan")
    alive_trend_window_gyr: float = 0.0
    alive_trend_eligible_births: float = 0.0
    alive_trend_slope_per_gyr: float = float("nan")
    alive_trend_bandwidth_sensitivity: Optional[float] = None
    alive_trend_method: str = "not_evaluated"
    alive_trend_recent_support: float = 0.0
    alive_trend_recent_window_gyr: float = 0.1
    alive_trend_recent_rate_ratio: Optional[float] = None

    # Approximate Solar-distance diagnostic for the nearest extant CETI.
    # The reported distance is the conditional median nearest-neighbour
    # distance given that at least one modeled CETI is alive in the Galaxy.
    nearest_alive_civ_ly: Optional[float] = None
    probability_any_alive_civ: float = 0.0
    nearest_alive_civ_method: Optional[str] = None
    _alive_distance_hist_weighted: Optional[np.ndarray] = None
    # Exact additive age x Solar-distance tally of already-born, eligible
    # first CETI events; all input events are counted, not a capped reservoir.
    _alive_eligible_age_distance_hist: Optional[np.ndarray] = None
    # Explicit abiogenesis sensitivity (not a posterior/CI).
    f_life_sensitivity: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)

    # Optimistic high-abiotic-O2 branch. The ordinary result remains the
    # conservative/resolved treatment; these fields replace only the initially
    # unresolved high-O2 subset with an otherwise paired optimistic climate run.
    high_o2_upper_n_intelligent: Optional[float] = None
    high_o2_upper_n_alive_now: Optional[float] = None
    high_o2_upper_n_ever: Optional[float] = None
    high_o2_upper_nearest_alive_civ_ly: Optional[float] = None
    high_o2_upper_probability_any_alive_civ: Optional[float] = None
    high_o2_bracket_method: Optional[str] = None

    # Internal histograms used by alive-now recent-rate estimation in both
    # weighted_galaxy and sampled_monte_carlo modes.
    _birth_age_hist_weighted: Optional[np.ndarray] = None
    _birth_age_hist_unweighted: Optional[np.ndarray] = None
    _birth_convolution_weighted: Optional[np.ndarray] = None
    _birth_convolution_weight2: Optional[np.ndarray] = None
    _birth_convolution_unweighted: Optional[np.ndarray] = None
    _alive_recent_window_gyr: Optional[float] = None
    _alive_recent_births_weighted: float = 0.0
    _alive_recent_births_unweighted: float = 0.0


@dataclass
class LifeEvolutionResult:
    """One stochastic biological history evaluated at two epochs.

    Times are measured from the biological start of the planet. The first-CETI
    time records the first crossing of ``civilisation_hab_min`` even if a later
    extinction reset lowers the terminal habitation state.
    """

    hab_horizon: np.ndarray
    t_elapsed_horizon: np.ndarray
    hab_snapshot: np.ndarray
    t_elapsed_snapshot: np.ndarray
    first_ceti_time: np.ndarray
    snapshot_valid: np.ndarray
    # Per-history importance weight (likelihood ratio of the simulated history
    # under the model versus the rare-event sampling distribution). None = 1.
    importance_weight: Optional[np.ndarray] = None


# ==============================================================================
# Precomputed stellar position CDF - Juric et al. density
# ==============================================================================

_POS_NR, _POS_NZ = 400, 200
_POS_R_MAX, _POS_Z_MAX = 20.0, 4.0
_pos_r_grid = np.linspace(0.0, _POS_R_MAX, _POS_NR)
_pos_z_grid = np.linspace(-_POS_Z_MAX, _POS_Z_MAX, _POS_NZ)
_pos_R, _pos_Z = np.meshgrid(_pos_r_grid, _pos_z_grid, indexing="ij")


def _disk_density(r: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Double-exponential disk, Juric+2008 eq. 22-23, unnormalised."""
    rho_thin = np.exp(-r / L1) * np.exp(-np.abs(z) / H1)
    rho_thick = F_THICK * np.exp(-r / L2) * np.exp(-np.abs(z) / H2)
    return rho_thin + rho_thick


_pos_weights = _disk_density(_pos_R, _pos_Z) * _pos_R
_pos_weights_flat = _pos_weights.ravel()
_pos_weights_flat = _pos_weights_flat / _pos_weights_flat.sum()
_pos_cdf = np.cumsum(_pos_weights_flat)

# IMF table is static, so build it once.
_IMF_M_GRID = np.logspace(np.log10(0.1), np.log10(50.0), 50_000)
_IMF_P_GRID = np.where(
    _IMF_M_GRID < 0.5,
    _IMF_M_GRID ** -1.3,
    0.5 ** (-1.3 + 2.35) * _IMF_M_GRID ** -2.35,
)
_IMF_CDF = np.cumsum(_IMF_P_GRID * np.gradient(_IMF_M_GRID))
_IMF_CDF /= _IMF_CDF[-1]


# ==============================================================================
# Basic samplers and stellar physics
# ==============================================================================


def _sample_imf(n: int, m_min: float = 0.1, m_max: float = 50.0, rng=None) -> np.ndarray:
    """Kroupa-like broken power-law IMF via inverse CDF on a precomputed grid."""
    if rng is None:
        rng = np.random.default_rng()
    if m_min != 0.1 or m_max != 50.0:
        m_grid = np.logspace(np.log10(m_min), np.log10(m_max), 50_000)
        p_grid = np.where(m_grid < 0.5, m_grid ** -1.3, 0.5 ** (-1.3 + 2.35) * m_grid ** -2.35)
        cdf = np.cumsum(p_grid * np.gradient(m_grid))
        cdf /= cdf[-1]
    else:
        m_grid = _IMF_M_GRID
        cdf = _IMF_CDF
    u = rng.uniform(0, 1, n)
    idx = np.searchsorted(cdf, u)
    idx = np.clip(idx, 0, len(m_grid) - 1)
    return m_grid[idx]


_STELLAR_TRACK_CACHE: Optional[Dict[str, np.ndarray]] = None


def _stellar_track_data() -> Dict[str, np.ndarray]:
    """Load the compact Hurley-Pols-Tout SSE main-sequence track table lazily."""
    global _STELLAR_TRACK_CACHE
    if _STELLAR_TRACK_CACHE is None:
        path = Path(__file__).with_name("stellar_track_grid.npz")
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required stellar track grid: {path}. "
                "Keep stellar_track_grid.npz beside this script."
            )
        with np.load(path, allow_pickle=False) as data:
            _STELLAR_TRACK_CACHE = {k: np.asarray(data[k]) for k in data.files if k != "source"}
    return _STELLAR_TRACK_CACHE


def _axis_bracket(values: np.ndarray, grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.clip(np.asarray(values, dtype=float), float(grid[0]), float(grid[-1]))
    hi = np.searchsorted(grid, v, side="right")
    hi = np.clip(hi, 1, len(grid) - 1)
    lo = hi - 1
    den = np.maximum(grid[hi] - grid[lo], 1e-30)
    w = (v - grid[lo]) / den
    return lo, hi, np.clip(w, 0.0, 1.0)


def _stellar_mass_metallicity_weights(
    m_star: np.ndarray, feh: np.ndarray
) -> Tuple[Tuple[int, ...], np.ndarray, ...]:
    data = _stellar_track_data()
    m_arr, z_arr = np.broadcast_arrays(np.asarray(m_star, dtype=float), np.asarray(feh, dtype=float))
    shape = m_arr.shape
    logm_grid = np.log(np.asarray(data["mass"], dtype=float))
    im0, im1, wm = _axis_bracket(np.log(np.maximum(m_arr.ravel(), 1e-6)), logm_grid)
    iz0, iz1, wz = _axis_bracket(z_arr.ravel(), np.asarray(data["feh"], dtype=float))
    return shape, im0, im1, wm, iz0, iz1, wz


def ms_lifetime(m_star: np.ndarray, feh: Optional[np.ndarray] = None) -> np.ndarray:
    """Metallicity-dependent main-sequence lifetime from interpolated SSE tracks."""
    m = np.asarray(m_star, dtype=float)
    z = np.zeros_like(m) if feh is None else np.asarray(feh, dtype=float)
    shape, im0, im1, wm, iz0, iz1, wz = _stellar_mass_metallicity_weights(m, z)
    table = np.log(np.maximum(_stellar_track_data()["t_ms_gyr"], 1e-12))
    v00 = table[iz0, im0]
    v01 = table[iz0, im1]
    v10 = table[iz1, im0]
    v11 = table[iz1, im1]
    low = v00 * (1.0 - wm) + v01 * wm
    high = v10 * (1.0 - wm) + v11 * wm
    return np.exp(low * (1.0 - wz) + high * wz).reshape(shape)


def _sample_positions(n: int, rng=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Legacy independent double-exponential disk sampler."""
    if rng is None:
        rng = np.random.default_rng()
    dr = _POS_R_MAX / (_POS_NR - 1)
    dz = 2.0 * _POS_Z_MAX / (_POS_NZ - 1)
    u = rng.uniform(0.0, 1.0, n)
    flat_idx = np.searchsorted(_pos_cdf, u)
    flat_idx = np.clip(flat_idx, 0, len(_pos_weights_flat) - 1)
    ri = flat_idx // _POS_NZ
    zi = flat_idx % _POS_NZ
    r = np.clip(_pos_r_grid[ri] + rng.uniform(-dr / 2, dr / 2, n), 0.0, _POS_R_MAX)
    z = _pos_z_grid[zi] + rng.uniform(-dz / 2, dz / 2, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    return r, phi, z


def _snaith_sfh(t_lookback: np.ndarray, recent_sfr_fraction: float = 1.) -> np.ndarray:
    """Relative formation rate with an optional decline toward the present.

    Preserve the integral over ages 0–8 Gyr. A unit ramp over 1–5 Gyr,
    flat thereafter, has area 5 Gyr. The timing is a scenario choice.
    """
    t_lookback = np.asarray(t_lookback, dtype=float)
    sfr = np.zeros_like(t_lookback, dtype=float)
    thin = (t_lookback >= 0) & (t_lookback < 8.0)
    sfr[thin] = recent_sfr_fraction
    if recent_sfr_fraction != 1.:
        ramp = np.clip((t_lookback[thin] - 1.) / 4., 0., 1.)
        sfr[thin] += (1. - recent_sfr_fraction) * (8. / 5.) * ramp
    dip = (t_lookback >= 8.0) & (t_lookback < 9.0)
    sfr[dip] = 0.3
    thick = (t_lookback >= 9.0) & (t_lookback <= 13.0)
    sfr[thick] = 3.5 * np.exp(-0.5 * ((t_lookback[thick] - 11.0) / 1.5) ** 2)
    return sfr


def _stellar_mass_budget(mass, age, alive):
    """Present mass and recent SFR per unscaled sample in solar units.

    Use birth mass on the main sequence and the Renzini & Ciotti (1993)
    remnant approximation afterwards. Neglect winds on the main sequence,
    post-MS lifetimes and remnant ejection. Exclude all future stars.
    """
    dead = mass[(age >= 0.) & ~alive]
    remnants = np.where(dead < 8.5, 0.077 * dead + 0.48,
                         np.where(dead < 40., 1.4, 0.5 * dead))
    recent = (age >= 0.) & (age < 1.)
    return {
        "living_mass_msun": float(mass[alive].sum()),
        "remnant_mass_msun": float(remnants.sum()),
        "sfr_last_gyr_msun_per_year": float(mass[recent].sum()) / 1e9,
    }


def _sample_star_ages(n: int, rng=None) -> np.ndarray:
    """Legacy independent stellar-age sampler."""
    if rng is None:
        rng = np.random.default_rng()
    t_grid = np.linspace(0.0, T_NOW, 5000)
    sfr = _snaith_sfh(t_grid)
    sfr /= sfr.sum()
    cdf = np.cumsum(sfr)
    idx = np.searchsorted(cdf, rng.uniform(0.0, 1.0, n))
    idx = np.clip(idx, 0, len(t_grid) - 1)
    return np.clip(t_grid[idx] + rng.uniform(-0.00135, 0.00135, n), 0.0, T_NOW)


def _sample_truncated_gamma_radius(n: int, scale: float, rng: np.random.Generator, r_max: float = 20.0) -> np.ndarray:
    """Sample cylindrical radius for an exponential disk (p(R) proportional to R exp(-R/L))."""
    out = np.empty(n, dtype=float)
    filled = 0
    while filled < n:
        draw = rng.gamma(shape=2.0, scale=scale, size=max(64, int((n - filled) * 1.2)))
        draw = draw[draw <= r_max]
        take = min(len(draw), n - filled)
        if take:
            out[filled:filled + take] = draw[:take]
            filled += take
    return out


def _sample_component_population(n: int, rng: np.random.Generator, params: ModelParams) -> Tuple[np.ndarray, ...]:
    """Draw correlated component, age, position, and metallicity for formed stars."""
    fractions = np.array([
        params.thin_disk_fraction,
        params.thick_disk_fraction,
        params.bulge_fraction,
        params.halo_fraction,
    ], dtype=float)
    fractions = fractions / fractions.sum()
    component = rng.choice(4, size=n, p=fractions)
    age = np.empty(n, dtype=float)
    r = np.empty(n, dtype=float)
    z = np.empty(n, dtype=float)

    for comp in range(4):
        mask = component == comp
        count = int(np.sum(mask))
        if count == 0:
            continue
        if comp == 0:  # thin disk
            u = rng.random(count)
            age[mask] = np.clip(-6.0 * np.log1p(-u * (1.0 - np.exp(-10.0 / 6.0))), 0.0, 10.0)
            r[mask] = _sample_truncated_gamma_radius(count, L1, rng)
            local_age = age[mask]
            h = 0.10 + 0.035 * local_age
            z[mask] = rng.choice([-1.0, 1.0], count) * rng.exponential(h)
        elif comp == 1:  # thick disk
            age[mask] = np.clip(rng.normal(10.5, 1.1, count), 8.0, 13.2)
            r[mask] = _sample_truncated_gamma_radius(count, L2, rng)
            z[mask] = rng.choice([-1.0, 1.0], count) * rng.exponential(H2)
        elif comp == 2:  # bulge/bar, approximated axisymmetrically
            age[mask] = np.clip(rng.normal(10.0, 1.5, count), 5.0, 13.3)
            r[mask] = np.clip(rng.gamma(2.0, 0.75, count), 0.0, 5.0)
            z[mask] = np.clip(rng.normal(0.0, 0.45, count), -2.5, 2.5)
        else:  # stellar halo
            age[mask] = np.clip(rng.normal(12.0, 0.8, count), 9.0, 13.45)
            r[mask] = np.clip(rng.gamma(2.0, 4.5, count), 0.1, 30.0)
            z[mask] = rng.normal(0.0, np.maximum(1.0, 0.45 * r[mask]), count)

    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    mean_feh = np.empty(n, dtype=float)
    sigma_feh = np.empty(n, dtype=float)
    thin = component == 0
    thick = component == 1
    bulge = component == 2
    halo = component == 3
    mean_feh[thin] = 0.16 - 0.045 * age[thin] - 0.055 * (r[thin] - R_SUN)
    sigma_feh[thin] = 0.18
    mean_feh[thick] = -0.42 - 0.025 * (age[thick] - 9.0) - 0.020 * (r[thick] - R_SUN)
    sigma_feh[thick] = 0.22
    mean_feh[bulge] = 0.05 - 0.030 * (age[bulge] - 8.0) - 0.025 * (r[bulge] - 2.0)
    sigma_feh[bulge] = 0.32
    mean_feh[halo] = -1.45 - 0.040 * (age[halo] - 11.0)
    sigma_feh[halo] = 0.35
    feh = np.clip(mean_feh + rng.normal(0.0, sigma_feh), -3.0, 0.8)
    return component, age, r, phi, z, feh


def _sample_present_day_stars(n: int, rng: np.random.Generator, params: ModelParams) -> Tuple[np.ndarray, ...]:
    """Sample exactly n present-day main-sequence stars.

    Component, age, position, and metallicity are drawn first. Stellar masses are
    then sampled from the IMF conditional on surviving to the drawn age. This
    preserves the requested present-day component mixture instead of deleting old
    high-mass stars and biasing the normalization.
    """
    if n <= 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty, empty, empty, empty, empty, np.array([], dtype=np.int8)

    if params.stellar_population_model == "legacy_independent":
        age = _sample_star_ages(n, rng=rng)
        r, phi, z = _sample_positions(n, rng=rng)
        mean_feh = 0.12 - 0.045 * age - 0.045 * (r - R_SUN)
        feh = np.clip(mean_feh + rng.normal(0.0, 0.22, n), -3.0, 0.8)
        component = np.zeros(n, dtype=np.int8)
    else:
        component, age, r, phi, z, feh = _sample_component_population(n, rng, params)
        component = component.astype(np.int8)

    m = _sample_imf(n, rng=rng)
    dead = age >= _stellar_main_sequence_end_age(m, feh)
    attempts = 0
    while np.any(dead):
        m[dead] = _sample_imf(int(np.sum(dead)), rng=rng)
        dead = age >= _stellar_main_sequence_end_age(m, feh)
        attempts += 1
        if attempts > 1000:
            raise RuntimeError("Could not sample a surviving present-day stellar mass distribution")
    t_form = T_NOW - age
    return m, r, phi, z, age, t_form, feh, component


def _sample_formation_times(n: int, rng: np.random.Generator, params: ModelParams) -> np.ndarray:
    """Sample stellar formation times through the configured analysis horizon.

    Historical formation follows the same Snaith-style lookback-time shape used
    elsewhere in the model. Future formation is an explicit continuation of the
    recent rate, scaled by ``future_sfr_relative``.
    """
    if n <= 0:
        return np.array([], dtype=float)
    # Keep cell jitter on the historical side when future births are disabled.
    t_end = T_NOW + (float(params.future_simulation_horizon_gyr) if params.future_sfr_relative > 0 else 0.)
    grid = np.linspace(0.0, t_end, 8000)
    lookback = T_NOW - grid
    weights = np.empty_like(grid)
    past = grid <= T_NOW
    weights[past] = _snaith_sfh(np.maximum(lookback[past], 0.0), params.recent_sfr_fraction)
    recent_rate = params.recent_sfr_fraction
    weights[~past] = recent_rate * float(params.future_sfr_relative)
    weights = np.maximum(weights, 0.0)
    if not np.any(weights > 0.0):
        raise ValueError("The configured star-formation history has zero total weight")
    cdf = np.cumsum(weights)
    cdf /= cdf[-1]
    u = rng.random(n)
    idx = np.searchsorted(cdf, u)
    idx = np.clip(idx, 0, len(grid) - 1)
    dt = t_end / max(len(grid) - 1, 1)
    return np.clip(grid[idx] + rng.uniform(-0.5 * dt, 0.5 * dt, n), 0.0, t_end)


def _epoch_component_probabilities(lookback: np.ndarray) -> np.ndarray:
    """Conditional component probabilities at formation, *before* calibration."""
    lookback = np.asarray(lookback, dtype=float)
    probs = np.zeros((len(lookback), 4), dtype=float)
    future = lookback < 0.0
    young = (lookback >= 0.0) & (lookback < 8.0)
    transition = (lookback >= 8.0) & (lookback < 9.0)
    old = lookback >= 9.0
    probs[future] = (0.96, 0.02, 0.02, 0.00)
    probs[young] = (0.94, 0.04, 0.02, 0.00)
    probs[transition] = (0.55, 0.30, 0.12, 0.03)
    probs[old] = (0.15, 0.55, 0.20, 0.10)
    return probs


@lru_cache(maxsize=32)
def _present_day_component_calibration(
    thin: float, thick: float, bulge: float, halo: float,
    future_sfr_relative: float, recent_sfr_fraction: float = 1.,
) -> tuple:
    """Calibrate birth-epoch odds to *surviving present-day* population shares.

    Draw a deterministic, independent prepass from the configured formation
    history and IMF. For each birth, marginalise four component-specific
    main-sequence survival probabilities. Iterative proportional fitting solves
    for epoch-independent component odds. The present-day proportions are NOT
    imposed at every birth epoch (which would corrupt the thick-disk history).

    Fractions are scenario constraints, not measured Galaxy-wide truth.
    """
    target = np.asarray((thin, thick, bulge, halo), dtype=float)
    if np.any(target <= 0.) or not np.isfinite(target).all():
        raise ValueError('calibrated component targets must all be positive')
    target /= target.sum()
    rng = np.random.default_rng(52122026)
    settings = ModelParams(future_sfr_relative=future_sfr_relative,
                           recent_sfr_fraction=recent_sfr_fraction)
    formation = _sample_formation_times(130000, rng, settings)
    mass = _sample_imf(len(formation), rng=rng)
    age = T_NOW - formation
    base = _epoch_component_probabilities(age)
    survival = np.empty_like(base)
    approximate_feh = (
        0.16 - .045*np.maximum(age, 0.),
        -.42 - .025*np.maximum(age-9., 0.),
        .05 - .03*np.maximum(age-8., 0.),
        -1.45 - .04*np.maximum(age-11., 0.),
    )
    for component, feh in enumerate(approximate_feh):
        survival[:, component] = ((age >= 0.)
            & (age < _stellar_main_sequence_end_age(mass, feh)))
    odds = np.ones(4)
    for _ in range(120):
        p = base*odds[None,:]
        p /= np.maximum(p.sum(axis=1,keepdims=True),1e-30)
        survivors = np.sum(p*survival,axis=0)
        predicted = survivors/max(np.sum(survivors), 1e-30)
        if np.max(np.abs(predicted-target)) < 0.00005:
            break
        odds *= np.clip(target/np.maximum(predicted,1e-9),.1,10.)**0.7
        odds /= np.exp(np.mean(np.log(np.maximum(odds,1e-100))))
    return tuple(float(x) for x in odds)


_MIGRATION_R_MIN, _MIGRATION_R_MAX = 0.2, 30.0  # kpc, migrated disk endpoints


def _sample_migrated_disk_radii(
    birth: np.ndarray, sigma: np.ndarray, rng: np.random.Generator,
) -> np.ndarray:
    """Draw R ~ N(R_birth, sigma²) conditional on the disk's radial limits.

    Birth radii come from the disk sampler (0–20 kpc). Zero diffusion leaves
    them untouched, including stars not yet formed at the reference epoch.
    """
    lo, hi = _MIGRATION_R_MIN, _MIGRATION_R_MAX
    radius = birth.copy()
    pending = np.flatnonzero(sigma > 0.0)
    while len(pending):
        mean, sd = birth[pending], sigma[pending]
        draw = rng.normal(mean, sd)
        # A very young star born inside the inner limit can have essentially
        # zero acceptance under direct rejection. Propose an exponential
        # excess x above lo with rate (lo - mean) / sd². The residual
        # Gaussian factor is exp(-x² / (2 sd²)).
        tail = lo - mean > sd
        if np.any(tail):
            excess = rng.exponential(sd[tail] ** 2 / (lo - mean[tail]))
            keep = rng.random(len(excess)) < np.exp(-0.5 * (excess / sd[tail]) ** 2)
            draw[tail] = np.where(keep, lo + excess, np.nan)
        # For arbitrarily large user-supplied diffusion, a uniform proposal
        # on the interval avoids an arbitrarily slow rejection loop.
        wide = sd > hi - lo
        if np.any(wide):
            trial = rng.uniform(lo, hi, np.count_nonzero(wide))
            keep = rng.random(len(trial)) < np.exp(-0.5 * ((trial - mean[wide]) / sd[wide]) ** 2)
            draw[wide] = np.where(keep, trial, np.nan)
        accepted = (lo <= draw) & (draw <= hi)
        radius[pending[accepted]] = draw[accepted]
        pending = pending[~accepted]
    return radius


def _sample_birth_components(
    t_form: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
    return_birth_radius: bool = False,
) -> Tuple[np.ndarray, ...]:
    """Sample component, reference position, and metallicity at formation.

    Component probabilities vary with formation epoch. The returned azimuth is
    defined at ``T_NOW`` by circularly propagating a random birth azimuth, which
    gives the catalogue one consistent reference epoch for past and future stars.
    """
    t_form = np.asarray(t_form, dtype=float)
    n = len(t_form)
    lookback = T_NOW - t_form

    if params.stellar_population_model == "legacy_independent":
        r, phi_ref, z = _sample_positions(n, rng=rng)
        age_for_metallicity = np.maximum(lookback, 0.0)
        feh = _metallicity(age_for_metallicity, rng=rng, r_gal=r)
        component = np.zeros(n, dtype=np.int8)
        result = (component, r, phi_ref, z, feh)
        return (*result, r.copy()) if return_birth_radius else result

    probs = _epoch_component_probabilities(lookback)
    if params.birth_component_prior == "calibrated_present_day":
        odds = _present_day_component_calibration(
            params.thin_disk_fraction, params.thick_disk_fraction,
            params.bulge_fraction, params.halo_fraction,
            params.future_sfr_relative, params.recent_sfr_fraction,
        )
        probs *= np.asarray(odds)[None,:]
    # Do not multiply p(component | formation epoch) by today's component
    # fractions: doing so applies the prior twice and erases old thick-disk
    # births. The historical behavior remains explicitly selectable.
    if params.birth_component_prior == "legacy_double_weight":
        global_mix = np.array([
            params.thin_disk_fraction, params.thick_disk_fraction,
            params.bulge_fraction, params.halo_fraction,
        ], dtype=float)
        probs *= np.maximum(global_mix, 0.0)[None, :]
    row_sum = probs.sum(axis=1)
    bad = row_sum <= 0.0
    if np.any(bad):
        probs[bad] = np.array([1.0, 0.0, 0.0, 0.0])
        row_sum[bad] = 1.0
    probs /= row_sum[:, None]
    u = rng.random(n)
    component = np.sum(u[:, None] > np.cumsum(probs, axis=1), axis=1).astype(np.int8)
    component = np.clip(component, 0, 3)

    r = np.empty(n, dtype=float)
    z = np.empty(n, dtype=float)
    for comp in range(4):
        mask = component == comp
        count = int(np.sum(mask))
        if count == 0:
            continue
        if comp == 0:
            r[mask] = _sample_truncated_gamma_radius(count, L1, rng)
            age_for_height = np.clip(lookback[mask], 0.0, 10.0)
            h = 0.10 + 0.035 * age_for_height
            z[mask] = rng.choice([-1.0, 1.0], count) * rng.exponential(h)
        elif comp == 1:
            r[mask] = _sample_truncated_gamma_radius(count, L2, rng)
            z[mask] = rng.choice([-1.0, 1.0], count) * rng.exponential(H2)
        elif comp == 2:
            r[mask] = np.clip(rng.gamma(2.0, 0.75, count), 0.0, 5.0)
            z[mask] = np.clip(rng.normal(0.0, 0.45, count), -2.5, 2.5)
        else:
            r[mask] = np.clip(rng.gamma(2.0, 4.5, count), 0.1, 30.0)
            z[mask] = rng.normal(0.0, np.maximum(1.0, 0.45 * r[mask]), count)

    phi_birth = rng.uniform(0.0, 2.0 * np.pi, n)
    omega = V_CIRC_KPC_GYR / np.maximum(r, 0.2)
    phi_ref = (phi_birth + omega * (T_NOW - t_form)) % (2.0 * np.pi)

    epoch_age = np.clip(lookback, -float(params.future_simulation_horizon_gyr), T_NOW)
    mean_feh = np.empty(n, dtype=float)
    sigma = np.empty(n, dtype=float)
    thin = component == 0
    thick = component == 1
    bulge = component == 2
    halo = component == 3
    mean_feh[thin] = 0.16 - 0.045 * np.maximum(epoch_age[thin], 0.0) - 0.055 * (r[thin] - R_SUN)
    mean_feh[thick] = -0.42 - 0.025 * (np.maximum(epoch_age[thick], 9.0) - 9.0) - 0.020 * (r[thick] - R_SUN)
    mean_feh[bulge] = 0.05 - 0.030 * (np.maximum(epoch_age[bulge], 8.0) - 8.0) - 0.025 * (r[bulge] - 2.0)
    mean_feh[halo] = -1.45 - 0.040 * (np.maximum(epoch_age[halo], 11.0) - 11.0)
    sigma[thin], sigma[thick], sigma[bulge], sigma[halo] = 0.18, 0.22, 0.32, 0.35
    feh = np.clip(mean_feh + rng.normal(0.0, sigma), -3.0, 0.8)
    r_birth = r.copy()

    if params.include_radial_migration:
        elapsed = np.maximum(T_NOW - t_form, 0.0)
        disk = (component == 0) | (component == 1)
        sigma_r = max(float(params.radial_migration_sigma_kpc_sqrt_gyr), 0.0) * np.sqrt(elapsed)
        r[disk] = _sample_migrated_disk_radii(r_birth[disk], sigma_r[disk], rng)
        # Integrate the circular phase using the mean guiding radius between
        # formation and the T_NOW reference epoch. Future stars have zero
        # migration before formation but are propagated backwards consistently.
        r_phase = np.maximum(0.5 * (r_birth + r), 0.2)
        phi_ref = (phi_birth + (V_CIRC_KPC_GYR / r_phase) * (T_NOW - t_form)) % (2.0 * np.pi)

    result = (component, r, phi_ref, z, feh)
    return (*result, r_birth) if return_birth_radius else result


def _sample_full_history_stars(
    n_current_target: int,
    rng: np.random.Generator,
    params: ModelParams,
) -> Tuple[np.ndarray, ...]:
    """Sample a full birth-history population normalised to current stars.

    The catalogue includes stars formed before the present and within the future
    horizon. A single population weight makes its surviving stars at ``T_NOW``
    equivalent to exactly ``n_current_target`` present-day stars.
    """
    if n_current_target <= 0:
        raise ValueError("n_current_target must be positive")
    arrays: List[List[np.ndarray]] = [[] for _ in range(9)]
    current_survivors = 0
    total_drawn = 0
    batch = max(1000, int(math.ceil(n_current_target * max(params.birth_history_batch_factor, 1.05))))
    while current_survivors < n_current_target:
        t_form = _sample_formation_times(batch, rng, params)
        m = _sample_imf(batch, rng=rng)
        component, r, phi, z, feh, r_birth = _sample_birth_components(
            t_form, rng, params, return_birth_radius=True
        )
        age_now = T_NOW - t_form
        current = (t_form <= T_NOW) & (age_now >= 0.0) & (age_now < _stellar_main_sequence_end_age(m, feh))
        current_survivors += int(np.sum(current))
        total_drawn += batch
        for store, value in zip(arrays, (m, r, phi, z, age_now, t_form, feh, component, r_birth)):
            store.append(value)
        if total_drawn > max(100 * n_current_target, 100_000_000):
            raise RuntimeError("Could not obtain enough present-day survivors from birth history")
        if current_survivors < n_current_target:
            survivor_fraction = max(current_survivors / max(total_drawn, 1), 0.05)
            deficit = n_current_target - current_survivors
            batch = max(256, int(math.ceil(1.08 * deficit / survivor_fraction)))
    merged = [np.concatenate(parts) for parts in arrays]
    population_weight = float(n_current_target) / float(current_survivors)
    return (*merged, population_weight)


def _sample_model_stars(n_current_target: int, rng: np.random.Generator, params: ModelParams) -> Tuple[np.ndarray, ...]:
    """Dispatch the configured stellar accounting scope."""
    if params.stellar_accounting_scope == "present_day_cohort":
        values = _sample_present_day_stars(n_current_target, rng, params)
        # A present-day-only cohort has no sampled migration history; use the
        # current guiding radius as its birth-radius fallback.
        return (*values, np.asarray(values[1], dtype=float).copy(), 1.0)
    return _sample_full_history_stars(n_current_target, rng, params)


def _metallicity(age_gyr: np.ndarray, rng=None, r_gal: Optional[np.ndarray] = None) -> np.ndarray:
    """Continuous fallback age-metallicity relation retained for compatibility."""
    if rng is None:
        rng = np.random.default_rng()
    age = np.asarray(age_gyr, dtype=float)
    r = np.full_like(age, R_SUN) if r_gal is None else np.asarray(r_gal, dtype=float)
    mean_feh = 0.12 - 0.045 * age - 0.045 * (r - R_SUN)
    return np.clip(mean_feh + rng.normal(0.0, 0.22, len(age)), -3.0, 0.8)


def _stellar_properties(
    m_star: np.ndarray,
    star_age_gyr: np.ndarray,
    feh: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return SSE-interpolated luminosity, radius and effective temperature.

    Interpolation is in log mass, [Fe/H], fractional main-sequence age, and
    log(L/R). The packaged table spans 0.1--50 Msun and Z=0.0001--0.03.
    Values outside the metallicity grid are held at the nearest supported track
    rather than extrapolated into unvalidated stellar physics.
    """
    m, age = np.broadcast_arrays(np.asarray(m_star, dtype=float), np.asarray(star_age_gyr, dtype=float))
    z = np.zeros_like(m) if feh is None else np.broadcast_to(np.asarray(feh, dtype=float), m.shape)
    shape, im0, im1, wm, iz0, iz1, wz = _stellar_mass_metallicity_weights(m, z)
    data = _stellar_track_data()
    tms = ms_lifetime(m, z).ravel()
    frac = np.clip(age.ravel() / np.maximum(tms, 1e-12), 0.0, float(data["frac"][-1]))
    jf0, jf1, wf = _axis_bracket(frac, np.asarray(data["frac"], dtype=float))

    def interp(field_name: str) -> np.ndarray:
        field = np.asarray(data[field_name], dtype=float)
        c000 = field[iz0, im0, jf0]
        c001 = field[iz0, im0, jf1]
        c010 = field[iz0, im1, jf0]
        c011 = field[iz0, im1, jf1]
        c100 = field[iz1, im0, jf0]
        c101 = field[iz1, im0, jf1]
        c110 = field[iz1, im1, jf0]
        c111 = field[iz1, im1, jf1]
        f00 = c000 * (1.0 - wf) + c001 * wf
        f01 = c010 * (1.0 - wf) + c011 * wf
        f10 = c100 * (1.0 - wf) + c101 * wf
        f11 = c110 * (1.0 - wf) + c111 * wf
        fm0 = f00 * (1.0 - wm) + f01 * wm
        fm1 = f10 * (1.0 - wm) + f11 * wm
        return (fm0 * (1.0 - wz) + fm1 * wz).reshape(shape)

    lum = np.exp(interp("log_luminosity"))
    radius = np.exp(interp("log_radius"))
    teff = 5772.0 * (lum / np.maximum(radius ** 2, 1e-20)) ** 0.25
    return lum, radius, teff


def _mass_luminosity_base(m_star: np.ndarray, feh: Optional[np.ndarray] = None) -> np.ndarray:
    """Compatibility name: zero-age main-sequence luminosity from SSE tracks."""
    m = np.asarray(m_star, dtype=float)
    return _stellar_properties(m, np.zeros_like(m), feh)[0]


def _stellar_radius(
    m_star: np.ndarray,
    star_age_gyr: Optional[np.ndarray] = None,
    feh: Optional[np.ndarray] = None,
) -> np.ndarray:
    m = np.asarray(m_star, dtype=float)
    age = np.zeros_like(m) if star_age_gyr is None else np.asarray(star_age_gyr, dtype=float)
    return _stellar_properties(m, age, feh)[1]


def _luminosity(
    m_star: np.ndarray,
    star_age_gyr: np.ndarray,
    feh: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Metallicity-dependent main-sequence luminosity from SSE tracks."""
    return _stellar_properties(m_star, star_age_gyr, feh)[0]


def _stellar_teff(
    m_star: np.ndarray,
    star_age_gyr: np.ndarray,
    feh: Optional[np.ndarray] = None,
) -> np.ndarray:
    """SSE effective temperature; intentionally not clipped to HZ validity bounds."""
    return _stellar_properties(m_star, star_age_gyr, feh)[2]


# Kopparapu et al. (2014) conservative-HZ effective-flux coefficients.
# The runaway-greenhouse coefficients are explicitly mass dependent; maximum
# greenhouse is effectively mass independent over 0.1--5 Mearth.
_KOPPARAPU_RUNAWAY = (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15)
_KOPPARAPU_RUNAWAY_01 = (0.990, 1.209e-4, 1.404e-8, -7.418e-12, -1.713e-15)
_KOPPARAPU_RUNAWAY_5 = (1.188, 1.433e-4, 1.707e-8, -8.968e-12, -2.084e-15)
_KOPPARAPU_MAX_GREENHOUSE = (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16)


def _kopparapu_flux(teff: np.ndarray, coeffs: Tuple[float, float, float, float, float]) -> np.ndarray:
    teff_arr = np.asarray(teff, dtype=float)
    valid = np.isfinite(teff_arr) & (teff_arr >= 2600.0) & (teff_arr <= 7200.0)
    t = teff_arr - 5780.0
    s0, aa, bb, cc, dd = coeffs
    flux = s0 + aa * t + bb * t ** 2 + cc * t ** 3 + dd * t ** 4
    return np.where(valid, np.maximum(flux, 1e-5), np.nan)


def _kopparapu_runaway_flux(teff: np.ndarray, m_planet: np.ndarray) -> np.ndarray:
    """Runaway-greenhouse flux from the published 0.1/1/5-Mearth fits."""
    tt, mp = np.broadcast_arrays(np.asarray(teff, dtype=float), np.asarray(m_planet, dtype=float))
    f01 = _kopparapu_flux(tt, _KOPPARAPU_RUNAWAY_01)
    f1 = _kopparapu_flux(tt, _KOPPARAPU_RUNAWAY)
    f5 = _kopparapu_flux(tt, _KOPPARAPU_RUNAWAY_5)
    x = np.log10(np.clip(mp, 0.1, 5.0))
    x0, x1, x5 = np.log10(0.1), 0.0, np.log10(5.0)
    low = f01 + (f1 - f01) * (x - x0) / (x1 - x0)
    high = f1 + (f5 - f1) * (x - x1) / (x5 - x1)
    return np.where(x <= x1, low, high)


def _planet_mass_inner_hz_scale(m_planet: np.ndarray) -> np.ndarray:
    """Compatibility helper: exact mass-fit ratio at solar Teff."""
    mp = np.asarray(m_planet, dtype=float)
    return _kopparapu_runaway_flux(np.full_like(mp, 5780.0), mp) / _KOPPARAPU_RUNAWAY[0]


def _habitable_flux_limits(
    m_star: np.ndarray,
    star_age_gyr: np.ndarray,
    params: ModelParams,
    m_planet: Optional[np.ndarray] = None,
    feh: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return conservative inner/outer effective stellar-flux limits."""
    m = np.asarray(m_star, dtype=float)
    if params.hz_model == "legacy_distance":
        return (
            np.full_like(m, 1.0 / params.hz_inner ** 2),
            np.full_like(m, 1.0 / params.hz_outer ** 2),
        )
    teff = _pms_teff(m_star, star_age_gyr, feh)
    if m_planet is None:
        inner = _kopparapu_flux(teff, _KOPPARAPU_RUNAWAY)
    else:
        inner = _kopparapu_runaway_flux(teff, np.asarray(m_planet, dtype=float))
    outer = _kopparapu_flux(teff, _KOPPARAPU_MAX_GREENHOUSE)
    return inner, outer


def _habitable_zone(
    L: np.ndarray,
    m_star: np.ndarray,
    star_age_gyr: np.ndarray,
    params: ModelParams,
    m_planet: Optional[np.ndarray] = None,
    feh: Optional[np.ndarray] = None,
    companion_flux_earth: Optional[np.ndarray] = None,
    companion_teff: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Conservative HZ radii with spectrally weighted companion irradiation.

    For a companion of different Teff, its bolometric flux is converted into the
    appropriate boundary-normalized contribution using its own Kopparapu Seff.
    """
    s_inner, s_outer = _habitable_flux_limits(m_star, star_age_gyr, params, m_planet, feh)
    lum = np.maximum(np.asarray(L, dtype=float), 1e-12)
    fc = 0.0 if companion_flux_earth is None else np.asarray(companion_flux_earth, dtype=float)
    fc = np.broadcast_to(fc, np.shape(lum))
    fc_inner = fc.copy() if isinstance(fc, np.ndarray) else fc
    fc_outer = fc.copy() if isinstance(fc, np.ndarray) else fc
    if companion_teff is not None:
        ct = np.broadcast_to(np.asarray(companion_teff, dtype=float), np.shape(lum))
        mp = np.ones_like(lum) if m_planet is None else np.broadcast_to(np.asarray(m_planet, dtype=float), np.shape(lum))
        s2_inner = _kopparapu_runaway_flux(ct, mp)
        s2_outer = _kopparapu_flux(ct, _KOPPARAPU_MAX_GREENHOUSE)
        good_i = np.isfinite(s2_inner) & (s2_inner > 0.0)
        good_o = np.isfinite(s2_outer) & (s2_outer > 0.0)
        fc_inner = np.where(good_i, fc * s_inner / np.maximum(s2_inner, 1e-30), fc)
        fc_outer = np.where(good_o, fc * s_outer / np.maximum(s2_outer, 1e-30), fc)
    din = s_inner - fc_inner
    dout = s_outer - fc_outer
    inner = np.where(din > 0.0, np.sqrt(lum / np.maximum(din, 1e-30)), np.nan)
    outer = np.where(dout > 0.0, np.sqrt(lum / np.maximum(dout, 1e-30)), np.inf)
    return inner, outer


# Siess et al. (2000) 1-Msun ZAMS ages for Z=0.01, 0.02, 0.03, 0.04
# are used to warp the BHAC15 PMS clock across metallicity. The factor is
# normalized at Z=0.02 and interpolated in [Fe/H]=log10(Z/0.02).
_SIESS_PMS_FEH = np.log10(np.array([0.01, 0.02, 0.03, 0.04]) / 0.02)
_SIESS_PMS_ZAMS_GYR = np.array([0.12762254118, 0.14652201853, 0.15509211016, 0.15876786549])
_SIESS_PMS_TIME_FACTOR = _SIESS_PMS_ZAMS_GYR / _SIESS_PMS_ZAMS_GYR[1]

def _siess_1msun_time_factor(feh: np.ndarray) -> np.ndarray:
    """Relative Siess ZAMS-age calibration at one solar mass."""
    z = np.asarray(feh, dtype=float)
    clipped = np.clip(z, _SIESS_PMS_FEH[0], _SIESS_PMS_FEH[-1])
    return np.exp(np.interp(clipped, _SIESS_PMS_FEH, np.log(_SIESS_PMS_TIME_FACTOR)))


_PMS_METAL_FACTOR_CACHE = None
_PMS_SOLAR_DURATION_CACHE = None


def _pms_metallicity_factor_table():
    """Build/cache the mass x metallicity Kelvin-Helmholtz correction table."""
    global _PMS_METAL_FACTOR_CACHE
    if _PMS_METAL_FACTOR_CACHE is not None:
        return _PMS_METAL_FACTOR_CACHE
    data = _stellar_track_data()
    mass_grid = np.asarray(data["mass"], dtype=float)
    zero_age = np.zeros_like(mass_grid)
    l0, r0, _ = _stellar_properties(mass_grid, zero_age, np.zeros_like(mass_grid))
    table = np.empty((len(_SIESS_PMS_FEH), len(mass_grid)), dtype=float)
    for j, z in enumerate(_SIESS_PMS_FEH):
        zz = np.full_like(mass_grid, z)
        lz, rz, _ = _stellar_properties(mass_grid, zero_age, zz)
        kh = (r0 * l0) / np.maximum(rz * lz, 1e-30)
        l1z, r1z, _ = _stellar_properties(np.array([1.0]), np.array([0.0]), np.array([z]))
        l10, r10, _ = _stellar_properties(np.array([1.0]), np.array([0.0]), np.array([0.0]))
        kh1 = float((r10[0] * l10[0]) / max(r1z[0] * l1z[0], 1e-30))
        calibration = float(_SIESS_PMS_TIME_FACTOR[j]) / max(kh1, 1e-30)
        table[j] = np.clip(kh * calibration, 0.45, 2.2)
    _PMS_METAL_FACTOR_CACHE = (mass_grid, table)
    return _PMS_METAL_FACTOR_CACHE


def _pms_metallicity_time_factor(m_star: np.ndarray, feh: np.ndarray) -> np.ndarray:
    """Mass-dependent PMS metallicity stretch.

    Siess et al. anchor the metallicity dependence at 1 Msun. Away from one
    solar mass the correction follows the metallicity-dependent Kelvin-Helmholtz
    time of the packaged SSE ZAMS state. A cached mass-metallicity table keeps
    this correction inexpensive inside the HZ integrator.
    """
    m, z = np.broadcast_arrays(np.maximum(np.asarray(m_star, dtype=float), 0.08), np.asarray(feh, dtype=float))
    mg, table = _pms_metallicity_factor_table()
    flat_m = np.clip(m.ravel(), mg[0], mg[-1])
    flat_z = np.clip(z.ravel(), _SIESS_PMS_FEH[0], _SIESS_PMS_FEH[-1])
    im0, im1, wm = _axis_bracket(np.log(flat_m), np.log(mg))
    iz0, iz1, wz = _axis_bracket(flat_z, _SIESS_PMS_FEH)
    v0 = table[iz0, im0] * (1.0 - wm) + table[iz0, im1] * wm
    v1 = table[iz1, im0] * (1.0 - wm) + table[iz1, im1] * wm
    return (v0 * (1.0 - wz) + v1 * wz).reshape(m.shape)


def _solar_pms_duration_grid():
    """Return cached monotonic BHAC15 PMS-duration anchors."""
    global _PMS_SOLAR_DURATION_CACHE
    if _PMS_SOLAR_DURATION_CACHE is not None:
        return _PMS_SOLAR_DURATION_CACHE
    data = _stellar_track_data()
    pmass = np.asarray(data["pms_mass"], dtype=float)
    raw = np.asarray(data["pms_end_gyr"], dtype=float)
    vals = -np.log(np.maximum(raw, 1e-8))
    block_value = vals.tolist(); block_weight = [1.0] * len(vals); block_index = [[i] for i in range(len(vals))]
    i = 0
    while i < len(block_value) - 1:
        if block_value[i] <= block_value[i + 1] + 1e-15:
            i += 1; continue
        w = block_weight[i] + block_weight[i + 1]
        v = (block_weight[i] * block_value[i] + block_weight[i + 1] * block_value[i + 1]) / w
        block_value[i] = v; block_weight[i] = w; block_index[i] = block_index[i] + block_index[i + 1]
        del block_value[i + 1], block_weight[i + 1], block_index[i + 1]
        if i: i -= 1
    log_end = np.empty_like(raw)
    for value, indices in zip(block_value, block_index):
        log_end[indices] = -value
    _PMS_SOLAR_DURATION_CACHE = (pmass, np.exp(log_end))
    return _PMS_SOLAR_DURATION_CACHE

def _pre_main_sequence_duration(
    m_star: np.ndarray, feh: Optional[np.ndarray] = None
) -> np.ndarray:
    """Smooth metallicity-aware PMS contraction/ZAMS age in Gyr.

    BHAC15 supplies the high-resolution solar-composition mass dependence. Siess
    et al. (2000) multi-metallicity 1-Msun ZAMS ages at Z=0.01/0.02/0.03/0.04
    set an empirical metallicity time warp. Luminosity and Teff use that warped
    PMS phase and are endpoint-matched to the metallicity-dependent SSE ZAMS.
    """
    m = np.maximum(np.asarray(m_star, dtype=float), 0.08)
    zfe = np.zeros_like(m) if feh is None else np.broadcast_to(np.asarray(feh, dtype=float), m.shape)
    pmass, pend = _solar_pms_duration_grid()

    mc = np.clip(m, pmass[0], pmass[-1])
    low = np.exp(np.interp(np.log(mc), np.log(pmass), np.log(pend)))
    high = pend[-1] * (np.maximum(m, pmass[-1]) / pmass[-1]) ** -2.5
    solar = np.where(m <= pmass[-1], low, high)
    metal_factor = _pms_metallicity_time_factor(m, zfe)
    return np.clip(solar * metal_factor, 0.001, 2.5)

def _stellar_main_sequence_end_age(
    m_star: np.ndarray, feh: Optional[np.ndarray] = None
) -> np.ndarray:
    """Total stellar age from formation to the end of the main sequence."""
    return _pre_main_sequence_duration(m_star, feh) + ms_lifetime(m_star, feh)


def _bhac15_pms_field(m_star: np.ndarray, age_gyr: np.ndarray, field_name: str) -> np.ndarray:
    """Bilinear interpolation of a packaged solar-composition BHAC15 field."""
    m, age = np.broadcast_arrays(np.asarray(m_star, dtype=float), np.asarray(age_gyr, dtype=float))
    data = _stellar_track_data()
    pmass = np.asarray(data["pms_mass"], dtype=float)
    logage_grid = np.asarray(data["pms_log_age_gyr"], dtype=float)
    table = np.asarray(data[field_name], dtype=float)
    im0, im1, wm = _axis_bracket(np.log(np.clip(m.ravel(), pmass[0], pmass[-1])), np.log(pmass))
    la = np.log10(np.clip(age.ravel(), 10.0 ** logage_grid[0], 10.0 ** logage_grid[-1]))
    ia0, ia1, wa = _axis_bracket(la, logage_grid)
    v00 = table[im0, ia0]
    v01 = table[im0, ia1]
    v10 = table[im1, ia0]
    v11 = table[im1, ia1]
    low = v00 * (1.0 - wa) + v01 * wa
    high = v10 * (1.0 - wa) + v11 * wa
    return (low * (1.0 - wm) + high * wm).reshape(m.shape)


def _bhac15_pms_log_luminosity(m_star: np.ndarray, age_gyr: np.ndarray) -> np.ndarray:
    return _bhac15_pms_field(m_star, age_gyr, "pms_log_luminosity")


def _bhac15_pms_teff(m_star: np.ndarray, age_gyr: np.ndarray) -> np.ndarray:
    return _bhac15_pms_field(m_star, age_gyr, "pms_teff")


def _pms_luminosity(
    m_star: np.ndarray,
    age_gyr: np.ndarray,
    feh: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Pre-main-sequence luminosity from BHAC15, joined continuously to SSE.

    BHAC15 supplies the low-mass PMS luminosity shape at solar composition.
    Its luminosity is rescaled at the model's settlement/ZAMS age to the SSE
    ZAMS luminosity for the star's actual metallicity. Stars above the 1.4-Msun
    BHAC15 limit use a short Kelvin-Helmholtz-style contraction continuation.
    After the PMS endpoint the function follows the SSE main sequence.
    """
    m, age = np.broadcast_arrays(np.asarray(m_star, dtype=float), np.asarray(age_gyr, dtype=float))
    z = np.zeros_like(m) if feh is None else np.broadcast_to(np.asarray(feh, dtype=float), m.shape)
    tpms = _pre_main_sequence_duration(m, z)
    zams = _luminosity(m, np.zeros_like(m), z)
    ms_age = np.maximum(age - tpms, 0.0)
    post = _luminosity(m, ms_age, z)

    data = _stellar_track_data()
    pmax = float(np.asarray(data["pms_mass"], dtype=float)[-1])
    low_mass = m <= pmax
    pre = np.empty_like(m, dtype=float)
    if np.any(low_mass):
        phase_scale = _pms_metallicity_time_factor(m[low_mass], z[low_mass])
        phase_age = age[low_mass] / np.maximum(phase_scale, 1e-12)
        phase_end = tpms[low_mass] / np.maximum(phase_scale, 1e-12)
        bhac_now = 10.0 ** _bhac15_pms_log_luminosity(m[low_mass], phase_age)
        bhac_end = 10.0 ** _bhac15_pms_log_luminosity(m[low_mass], phase_end)
        pre[low_mass] = bhac_now * zams[low_mass] / np.maximum(bhac_end, 1e-20)
    if np.any(~low_mass):
        x = np.clip(age[~low_mass] / np.maximum(tpms[~low_mass], 1e-12), 1e-5, 1.0)
        contraction = np.minimum(x ** -0.60, 50.0)
        pre[~low_mass] = zams[~low_mass] * np.maximum(contraction, 1.0)
    return np.where(age <= tpms, pre, post)


def _pms_teff(
    m_star: np.ndarray,
    age_gyr: np.ndarray,
    feh: Optional[np.ndarray] = None,
) -> np.ndarray:
    """BHAC15 PMS effective temperature joined continuously to SSE."""
    m, age = np.broadcast_arrays(np.asarray(m_star, dtype=float), np.asarray(age_gyr, dtype=float))
    z = np.zeros_like(m) if feh is None else np.broadcast_to(np.asarray(feh, dtype=float), m.shape)
    tpms = _pre_main_sequence_duration(m, z)
    zams_teff = _stellar_teff(m, np.zeros_like(m), z)
    post = _stellar_teff(m, np.maximum(age - tpms, 0.0), z)
    data = _stellar_track_data()
    pmax = float(np.asarray(data["pms_mass"], dtype=float)[-1])
    low_mass = m <= pmax
    pre = np.empty_like(m, dtype=float)
    if np.any(low_mass):
        phase_scale = _pms_metallicity_time_factor(m[low_mass], z[low_mass])
        phase_age = age[low_mass] / np.maximum(phase_scale, 1e-12)
        phase_end = tpms[low_mass] / np.maximum(phase_scale, 1e-12)
        bhac_now = _bhac15_pms_teff(m[low_mass], phase_age)
        bhac_end = _bhac15_pms_teff(m[low_mass], phase_end)
        pre[low_mass] = bhac_now * zams_teff[low_mass] / np.maximum(bhac_end, 1.0)
    if np.any(~low_mass):
        # Massive-star PMS phases are short; use the SSE ZAMS spectral shape.
        pre[~low_mass] = zams_teff[~low_mass]
    return np.where(age <= tpms, pre, post)


def _xuv_saturation_time_gyr(m_star: np.ndarray) -> np.ndarray:
    """Mass-dependent saturated-XUV duration for a rapid escape calculation."""
    m = np.asarray(m_star, dtype=float)
    return np.interp(m, [0.1, 0.35, 0.60, 0.90, 1.20, 2.0], [1.0, 0.9, 0.6, 0.1, 0.1, 0.05])


def _xuv_luminosity_fraction(m_star: np.ndarray, age_gyr: np.ndarray) -> np.ndarray:
    """Saturated then power-law XUV evolution (L_XUV/L_bol)."""
    m, age = np.broadcast_arrays(np.asarray(m_star, dtype=float), np.asarray(age_gyr, dtype=float))
    tsat = _xuv_saturation_time_gyr(m)
    ratio = np.maximum(age, 1e-6) / np.maximum(tsat, 1e-6)
    return 1.0e-3 * np.where(ratio <= 1.0, 1.0, ratio ** -1.23)


def _rocky_radius_from_mass_earth(m_planet: np.ndarray) -> np.ndarray:
    """Inverse of the package's nominal rocky M~R^3.7 relation."""
    return np.clip(np.maximum(np.asarray(m_planet, dtype=float), 0.01) ** (1.0 / 3.7), 0.3, 1.8)


def _ctl_eccentricity_functions(ecc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Arbitrary-e constant-time-lag eccentricity functions (Hut/Leconte form)."""
    e = np.clip(np.asarray(ecc, dtype=float), 0.0, 0.80)
    e2 = e * e
    one = np.maximum(1.0 - e2, 1e-8)
    na = (1.0 + 15.5*e2 + 31.875*e2**2 + 11.5625*e2**3 + 1.328125*e2**4) / one**7.5
    nn = (1.0 + 7.5*e2 + 5.625*e2**2 + 0.3125*e2**3) / one**6.0
    omega = (1.0 + 3.0*e2 + 0.375*e2**2) / one**4.5
    ne1 = (1.0 + 3.75*e2 + 1.875*e2**2 + 0.078125*e2**3) / one**6.5
    ne2 = (1.0 + 1.5*e2 + 0.125*e2**2) / one**5.0
    return na, nn, omega, ne1, ne2


def _ctl_heating_enhancement(ecc: np.ndarray) -> np.ndarray:
    """Pseudo-synchronous CTL heating divided by its leading 7 e^2 / 2 term."""
    e = np.clip(np.asarray(ecc, dtype=float), 0.0, 0.80)
    na, nn, omega, _, _ = _ctl_eccentricity_functions(e)
    bracket = np.maximum(na - nn**2 / np.maximum(omega, 1e-30), 0.0)
    denom = 3.5 * np.maximum(e*e, 1e-14)
    return np.where(e > 1e-7, np.maximum(bracket / denom, 1.0), 1.0)


def _ctl_damping_enhancement(ecc: np.ndarray) -> np.ndarray:
    """CTL eccentricity-damping enhancement normalized to unity as e -> 0."""
    e = np.clip(np.asarray(ecc, dtype=float), 0.0, 0.80)
    _, nn, omega, ne1, ne2 = _ctl_eccentricity_functions(e)
    spin_ratio = nn / np.maximum(omega, 1e-30)  # pseudo-synchronous spin / n
    bracket = np.maximum(ne1 - (11.0/18.0) * spin_ratio * ne2, 0.0)
    return np.maximum(bracket / (7.0/18.0), 1.0)


def _tidal_eccentricity_damping_time_gyr(
    m_star: np.ndarray, m_planet: np.ndarray, a_planet: np.ndarray, params: ModelParams
) -> np.ndarray:
    """Leading-order terrestrial equilibrium-tide damping time.

    The Q/k2 normalization is retained for compatibility; arbitrary-e CTL
    corrections are applied by ``_planet_eccentricity_at_age``.
    """
    ms, mp, aa = np.broadcast_arrays(
        np.asarray(m_star, dtype=float), np.asarray(m_planet, dtype=float), np.asarray(a_planet, dtype=float)
    )
    rp = _rocky_radius_from_mass_earth(mp) * R_EARTH_M
    finite_a = np.isfinite(aa) & (aa > 0.0)
    a_safe = np.where(finite_a, np.maximum(aa, 1e-6), 1.0)
    a_m = a_safe * AU_M
    mskg = np.maximum(ms, 1e-4) * M_SUN_KG
    mpkg = np.maximum(mp, 1e-5) * M_EARTH_KG
    n = np.sqrt(G_SI * mskg / np.maximum(a_m ** 3, 1.0))
    q = max(float(params.tidal_quality_factor), 1e-3)
    k2 = max(float(params.tidal_love_k2), 1e-6)
    tau_s = (2.0 / 21.0) * (q / k2) * (mpkg / mskg) * (a_m / np.maximum(rp, 1.0)) ** 5 / np.maximum(n, 1e-30)
    tau_gyr = np.clip(tau_s / GYR_S, 1e-8, 1e12)
    return np.where(finite_a, tau_gyr, 1e12)


def _planet_eccentricity_at_age(
    e0: np.ndarray, m_star: np.ndarray, m_planet: np.ndarray, a_planet: np.ndarray,
    age_gyr: np.ndarray, params: ModelParams
) -> np.ndarray:
    """Approximate arbitrary-e CTL circularization with terrestrial Q calibration.

    The exact CTL eccentricity functions set the initial damping enhancement.
    This avoids applying the e<<1 exponential unchanged up to e=0.5 while
    remaining inexpensive enough for repeated HZ integrations.
    """
    e, ms, mp, aa, age = np.broadcast_arrays(
        np.asarray(e0, dtype=float), np.asarray(m_star, dtype=float), np.asarray(m_planet, dtype=float),
        np.asarray(a_planet, dtype=float), np.asarray(age_gyr, dtype=float)
    )
    tau0 = _tidal_eccentricity_damping_time_gyr(ms, mp, aa, params)
    enhance = _ctl_damping_enhancement(e)
    tau_eff = tau0 / np.maximum(enhance, 1.0)
    return np.clip(e * np.exp(-np.maximum(age, 0.0) / np.maximum(tau_eff, 1e-12)), 0.0, 0.80)


def _tidal_heating_power_tw(
    m_star: np.ndarray, m_planet: np.ndarray, a_planet: np.ndarray, e0: np.ndarray,
    age_gyr: np.ndarray, params: ModelParams
) -> np.ndarray:
    """Pseudo-synchronous equilibrium-tide heating with arbitrary-e CTL correction."""
    if not params.include_tidal_heating:
        return np.zeros(np.broadcast_arrays(m_star, m_planet, a_planet, e0, age_gyr)[0].shape, dtype=float)
    ms, mp, aa, ee, age = np.broadcast_arrays(
        np.asarray(m_star, dtype=float), np.asarray(m_planet, dtype=float), np.asarray(a_planet, dtype=float),
        np.asarray(e0, dtype=float), np.asarray(age_gyr, dtype=float)
    )
    e = _planet_eccentricity_at_age(ee, ms, mp, aa, age, params)
    rp = _rocky_radius_from_mass_earth(mp) * R_EARTH_M
    finite_a = np.isfinite(aa) & (aa > 0.0)
    a_safe = np.where(finite_a, np.maximum(aa, 1e-6), 1.0)
    a_m = a_safe * AU_M
    mskg = np.maximum(ms, 1e-4) * M_SUN_KG
    q = max(float(params.tidal_quality_factor), 1e-3)
    k2 = max(float(params.tidal_love_k2), 1e-6)
    leading = (21.0 / 2.0) * (k2 / q) * G_SI ** 1.5 * mskg ** 2.5 * rp ** 5 * e ** 2 / np.maximum(a_m ** 7.5, 1.0)
    power = leading * _ctl_heating_enhancement(e)
    return np.where(finite_a, np.clip(power / 1e12, 0.0, 1e12), 0.0)

def _pms_escape_history(
    m_star: np.ndarray,
    m_planet: np.ndarray,
    a_planet: np.ndarray,
    feh: Optional[np.ndarray],
    params: ModelParams,
    integration_steps: int = 96,
    companion_flux_earth: Optional[np.ndarray] = None,
    companion_mass: Optional[np.ndarray] = None,
    companion_a_binary: Optional[np.ndarray] = None,
    companion_ecc: Optional[np.ndarray] = None,
    planet_eccentricity: Optional[np.ndarray] = None,
    evaluation_age_gyr: Optional[np.ndarray] = None,
    initial_water_oceans: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate runaway-greenhouse H/O escape.

    This follows the Luger & Barnes/Hunten bookkeeping rather than treating the
    total hydrodynamic mass-loss rate as if it were water.  The energy-limited
    reference H flux determines oxygen drag through the crossover parameter
    x; the ocean-consumption rate is 9/(1+8*eta) times the reference escape
    rate.  Once retained O2 builds a substantial atmosphere, hydrogen supply is
    capped by the diffusion limit through oxygen.  A finite surface sink removes
    O2 at the configured bar/Gyr rate.  Integration continues until the planet
    actually leaves the runaway-greenhouse state (or the conservative maximum
    integration age), not merely to an assumed PMS endpoint.

    Returns (water_lost_in_Earth_oceans, retained_O2_equivalent_bar). If an initial-water reservoir is supplied, both loss and O2 production are strictly reservoir-limited.
    """
    ms, mp, a = np.broadcast_arrays(
        np.asarray(m_star, dtype=float), np.asarray(m_planet, dtype=float), np.asarray(a_planet, dtype=float)
    )
    z = np.zeros_like(ms) if feh is None else np.broadcast_to(np.asarray(feh, dtype=float), ms.shape)
    cf = np.zeros_like(ms) if companion_flux_earth is None else np.broadcast_to(
        np.asarray(companion_flux_earth, dtype=float), ms.shape
    )
    cm = np.zeros_like(ms) if companion_mass is None else np.broadcast_to(
        np.asarray(companion_mass, dtype=float), ms.shape
    )
    ca = np.full_like(ms, np.inf) if companion_a_binary is None else np.broadcast_to(
        np.asarray(companion_a_binary, dtype=float), ms.shape
    )
    ce = np.zeros_like(ms) if companion_ecc is None else np.broadcast_to(
        np.asarray(companion_ecc, dtype=float), ms.shape
    )
    ep = np.zeros_like(ms) if planet_eccentricity is None else np.broadcast_to(
        np.asarray(planet_eccentricity, dtype=float), ms.shape
    )
    eval_age = None if evaluation_age_gyr is None else np.broadcast_to(
        np.asarray(evaluation_age_gyr, dtype=float), ms.shape
    )
    initial_water = None if initial_water_oceans is None else np.broadcast_to(
        np.maximum(np.asarray(initial_water_oceans, dtype=float), 0.0), ms.shape
    )
    if not params.include_pre_main_sequence_water_loss or ms.size == 0:
        return np.zeros_like(ms, dtype=float), np.zeros_like(ms, dtype=float)

    flat_shape = ms.shape
    msf, mpf, af, zf, cff = ms.ravel(), mp.ravel(), a.ravel(), z.ravel(), cf.ravel()
    cmf, caf, cef, epf = cm.ravel(), ca.ravel(), ce.ravel(), ep.ravel()
    evalf = None if eval_age is None else eval_age.ravel()
    water_budget_kg = (
        np.full_like(msf, np.inf) if initial_water is None
        else initial_water.ravel() * EARTH_OCEAN_KG
    )
    tpms = _pre_main_sequence_duration(msf, zf)
    t0 = np.minimum(np.maximum(float(params.pms_disk_dispersal_gyr), 1e-4), 0.95 * tpms)
    tms = ms_lifetime(msf, zf)
    max_age = max(float(params.pms_escape_max_age_gyr), 0.01)
    stellar_end = tpms + 0.999 * tms
    if evalf is None:
        t1 = np.minimum(stellar_end, max_age)
    else:
        # Water escape itself remains capped at pms_escape_max_age_gyr, but the
        # O2 surface sink is followed to the requested physical evaluation age.
        t1 = np.minimum(stellar_end, np.maximum(evalf, t0 * 1.001))
    t1 = np.maximum(t1, t0 * 1.001)

    rp_re = _rocky_radius_from_mass_earth(mpf)
    rp_m = rp_re * R_EARTH_M
    mp_kg = np.maximum(mpf, 1e-4) * M_EARTH_KG
    a_m = np.maximum(af, 1e-5) * AU_M
    g_si = G_SI * mp_kg / np.maximum(rp_m ** 2, 1.0)
    g_cgs = g_si * 100.0
    xi = (a_m / np.maximum(rp_m, 1.0)) * (mp_kg / np.maximum(3.0 * msf * M_SUN_KG, 1.0)) ** (1.0 / 3.0)
    k_tide = np.clip(1.0 - 3.0 / (2.0 * np.maximum(xi, 1.01)) + 1.0 / (2.0 * np.maximum(xi, 1.01) ** 3), 0.05, 1.0)

    nominal_eff = max(float(params.pms_xuv_heating_efficiency), 0.0)
    strength_scale = max(float(params.pms_water_loss_strength), 0.0) / 0.75
    efficiency = nominal_eff * strength_scale
    therm_t = max(float(params.pms_thermosphere_temperature_k), 100.0)
    b_diff = 4.8e17 * therm_t ** 0.75  # H/O binary diffusion coefficient, cm^-1 s^-1
    x_o_over_x_h = 0.5
    f_h_diff_cgs = b_diff * g_cgs * (M_O_G - M_H_G) / (
        K_BOLTZMANN_CGS * therm_t * (1.0 + x_o_over_x_h)
    )
    h_diff_kg_s = f_h_diff_cgs * 1.0e4 * (4.0 * np.pi * rp_m ** 2) * M_H_KG
    ocean_diff_cap_kg_s = 9.0 * h_diff_kg_s

    mass_per_bar_o2 = 1.0e5 * (4.0 * np.pi * rp_m ** 2) / np.maximum(g_si, 1e-12)
    sink_kg_s = max(float(params.pms_oxygen_surface_sink_bar_per_gyr), 0.0) * mass_per_bar_o2 / GYR_S
    diffusion_threshold = max(float(params.pms_diffusion_limit_o2_bar), 0.0)

    water_lost_kg = np.zeros_like(msf)
    oxygen_atm_kg = np.zeros_like(msf)
    steps = max(int(integration_steps), 16)
    u = np.linspace(0.0, 1.0, steps + 1)
    prev_t = t0.copy()
    for j in range(1, len(u)):
        curr_t = np.exp(np.log(t0) * (1.0 - u[j]) + np.log(t1) * u[j])
        mid_t = np.sqrt(prev_t * curr_t)
        lbol = _pms_luminosity(msf, mid_t, zf)
        teff = _pms_teff(msf, mid_t, zf)
        s_inner = _kopparapu_runaway_flux(teff, mpf)
        ep_now = _planet_eccentricity_at_age(epf, msf, mpf, af, mid_t, params)
        primary_bol = lbol / (np.maximum(af ** 2, 1e-12) * np.sqrt(np.maximum(1.0 - ep_now ** 2, 1e-8)))
        dynamic_comp = (cmf > 0.0) & np.isfinite(caf) & (caf > 0.0)
        comp_bol = np.maximum(cff, 0.0).copy()
        if np.any(dynamic_comp):
            comp_alive = mid_t < _stellar_main_sequence_end_age(cmf, zf)
            use = dynamic_comp & comp_alive
            if np.any(use):
                l2 = _pms_luminosity(cmf[use], mid_t[use], zf[use])
                comp_bol[use] += l2 / (
                    np.maximum(caf[use] ** 2, 1e-20)
                    * np.sqrt(np.maximum(1.0 - cef[use] ** 2, 1e-6))
                )
        # Normalize each stellar contribution by its own runaway-greenhouse
        # spectral limit. Static flux without a companion identity uses the
        # primary spectrum for backward compatibility.
        runaway_norm = primary_bol / np.maximum(s_inner, 1e-30)
        static_comp = np.maximum(cff, 0.0)
        runaway_norm += static_comp / np.maximum(s_inner, 1e-30)
        if np.any(dynamic_comp):
            comp_alive = mid_t < _stellar_main_sequence_end_age(cmf, zf)
            use = dynamic_comp & comp_alive
            if np.any(use):
                t2 = _pms_teff(cmf[use], mid_t[use], zf[use])
                s2 = _kopparapu_runaway_flux(t2, mpf[use])
                dynamic_flux = comp_bol[use] - static_comp[use]
                good = np.isfinite(s2) & (s2 > 0.0)
                runaway_norm[use] += np.where(
                    good, dynamic_flux / np.maximum(s2, 1e-30),
                    dynamic_flux / np.maximum(s_inner[use], 1e-30),
                )
        runaway = np.isfinite(s_inner) & (runaway_norm > 1.0) & (mid_t <= max_age)

        primary_xuv = primary_bol * _xuv_luminosity_fraction(msf, mid_t)
        comp_xuv = np.zeros_like(primary_xuv)
        if np.any(dynamic_comp):
            comp_alive = mid_t < _stellar_main_sequence_end_age(cmf, zf)
            use = dynamic_comp & comp_alive
            if np.any(use):
                l2 = _pms_luminosity(cmf[use], mid_t[use], zf[use])
                comp_xuv[use] = (
                    l2 / (np.maximum(caf[use] ** 2, 1e-20) * np.sqrt(np.maximum(1.0 - cef[use] ** 2, 1e-6)))
                    * _xuv_luminosity_fraction(cmf[use], mid_t[use])
                )
        fxuv = SOLAR_CONSTANT_W_M2 * (primary_xuv + comp_xuv)
        mdot_el = efficiency * np.pi * np.maximum(fxuv, 0.0) * rp_m ** 3 / (G_SI * mp_kg * k_tide)
        # At the highest fluxes, radiative/recombination cooling limits the wind.
        fxuv_cgs = np.maximum(fxuv, 0.0) * 1000.0
        mdot_rr = 7.11e4 * np.sqrt(fxuv_cgs) * rp_re ** 1.5
        mdot_ref = np.minimum(np.maximum(mdot_el, 0.0), np.maximum(mdot_rr, 0.0))

        # Reference hydrogen particle flux at the planetary surface (cm^-2 s^-1).
        f_h_ref = mdot_ref / np.maximum(4.0 * np.pi * rp_m ** 2 * M_H_KG, 1e-30) / 1.0e4
        x = K_BOLTZMANN_CGS * therm_t * f_h_ref / np.maximum(10.0 * b_diff * g_cgs * M_H_G, 1e-40)
        eta = np.where(x >= 1.0, (x - 1.0) / np.maximum(x + 8.0, 1e-30), 0.0)
        eta = np.clip(eta, 0.0, 1.0)

        ocean_rate = (9.0 / np.maximum(1.0 + 8.0 * eta, 1e-30)) * mdot_ref
        oxygen_retained_rate = (8.0 * (1.0 - eta) / np.maximum(1.0 + 8.0 * eta, 1e-30)) * mdot_ref

        o2_bar = oxygen_atm_kg / np.maximum(mass_per_bar_o2, 1e-30)
        diffusion_limited = o2_bar >= diffusion_threshold
        if np.any(diffusion_limited):
            limited_ocean_rate = np.minimum(ocean_rate, ocean_diff_cap_kg_s)
            actually_limited = diffusion_limited & (limited_ocean_rate < ocean_rate)
            ocean_rate = np.where(diffusion_limited, limited_ocean_rate, ocean_rate)
            # In the diffusion-limited branch oxygen no longer escapes with H.
            oxygen_retained_rate = np.where(
                actually_limited, (8.0 / 9.0) * ocean_rate, oxygen_retained_rate
            )

        dt_s = np.maximum(curr_t - prev_t, 0.0) * GYR_S
        source = np.where(runaway, oxygen_retained_rate, 0.0)
        loss = np.where(runaway, ocean_rate, 0.0)
        potential_loss = loss * dt_s
        remaining_budget = np.maximum(water_budget_kg - water_lost_kg, 0.0)
        actual_loss = np.minimum(potential_loss, remaining_budget)
        loss_fraction = np.divide(
            actual_loss, potential_loss, out=np.zeros_like(actual_loss), where=potential_loss > 0.0
        )
        water_lost_kg += actual_loss
        # Oxygen production is capped by the same finite H2O reservoir. The
        # oxidation sink can continue after escape ceases, so the atmosphere is
        # evaluated at HZ entry without creating oxygen from nonexistent water.
        oxygen_source = source * dt_s * loss_fraction
        oxygen_atm_kg = np.maximum(oxygen_atm_kg + oxygen_source - sink_kg_s * dt_s, 0.0)
        prev_t = curr_t

    return (
        np.clip(water_lost_kg / EARTH_OCEAN_KG, 0.0, 1.0e6).reshape(flat_shape),
        np.clip(oxygen_atm_kg / np.maximum(mass_per_bar_o2, 1e-30), 0.0, 1.0e8).reshape(flat_shape),
    )


def _pms_water_loss_oceans(
    m_star: np.ndarray,
    m_planet: np.ndarray,
    a_planet: np.ndarray,
    feh: Optional[np.ndarray],
    params: ModelParams,
    integration_steps: int = 96,
    companion_flux_earth: Optional[np.ndarray] = None,
    companion_mass: Optional[np.ndarray] = None,
    companion_a_binary: Optional[np.ndarray] = None,
    companion_ecc: Optional[np.ndarray] = None,
    planet_eccentricity: Optional[np.ndarray] = None,
    evaluation_age_gyr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return potential runaway-greenhouse water loss in Earth oceans."""
    return _pms_escape_history(
        m_star, m_planet, a_planet, feh, params, integration_steps, companion_flux_earth,
        companion_mass, companion_a_binary, companion_ecc, planet_eccentricity, evaluation_age_gyr,
    )[0]

def _pms_water_retention_probability(
    m_star: np.ndarray,
    params: ModelParams,
    m_planet: Optional[np.ndarray] = None,
    a_planet: Optional[np.ndarray] = None,
    feh: Optional[np.ndarray] = None,
    companion_flux_earth: Optional[np.ndarray] = None,
    companion_mass: Optional[np.ndarray] = None,
    companion_a_binary: Optional[np.ndarray] = None,
    companion_ecc: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Marginal probability that enough surface water remains after PMS escape."""
    ms = np.asarray(m_star, dtype=float)
    if not params.include_pre_main_sequence_water_loss:
        return np.ones_like(ms)
    mp = np.ones_like(ms) if m_planet is None else np.broadcast_to(np.asarray(m_planet, dtype=float), ms.shape)
    if a_planet is None:
        z = np.zeros_like(ms) if feh is None else np.broadcast_to(np.asarray(feh, dtype=float), ms.shape)
        ref_age = _pre_main_sequence_duration(ms, z)
        lum0 = _pms_luminosity(ms, ref_age, z)
        si, so = _habitable_flux_limits(ms, ref_age, params, mp, z)
        a = np.sqrt(lum0 / np.sqrt(si * so))
    else:
        a = np.broadcast_to(np.asarray(a_planet, dtype=float), ms.shape)
    lost = _pms_water_loss_oceans(
        ms, mp, a, feh, params, companion_flux_earth=companion_flux_earth,
        companion_mass=companion_mass, companion_a_binary=companion_a_binary,
        companion_ecc=companion_ecc,
    )
    required = lost + max(float(params.pms_min_surface_water_oceans), 0.0)
    median = max(float(params.pms_initial_water_median_oceans), 1e-6)
    sigma = max(float(params.pms_initial_water_sigma_dex), 1e-9)
    # Lognormal water inventory; evaluate the Gaussian survival function.
    zscore = (np.log10(np.maximum(required, 1e-12)) - math.log10(median)) / (sigma * math.sqrt(2.0))
    erfc_vec = np.vectorize(math.erfc)
    p = 0.5 * erfc_vec(zscore)
    return np.clip(p, float(params.pms_min_retention_probability), 1.0)


def _sample_planet_initial_water_oceans(
    m_star: np.ndarray, m_planet: np.ndarray, rng: np.random.Generator, params: ModelParams
) -> np.ndarray:
    """Sample a primordial TOTAL water inventory, including the mantle.

    The fraction ``mantle_water_fraction`` is split off before early escape.
    KI22's post-escape output is kept separate and never used as primordial.
    """
    ms, mp = np.broadcast_arrays(np.asarray(m_star, dtype=float), np.asarray(m_planet, dtype=float))
    if ms.size == 0:
        return np.array([], dtype=float)
    use_copt = params.water_inventory_source == "copt_parameters"
    median = max(float(params.copt_water_median_oceans if use_copt else params.pms_initial_water_median_oceans), 1e-12)
    sigma = max(float(params.copt_water_sigma_dex if use_copt else params.pms_initial_water_sigma_dex), 1e-9)
    return np.maximum(10.0 ** rng.normal(math.log10(median), sigma, ms.size), 1e-12).reshape(ms.shape)


def _climate_domain_resolved(retained_o2_bar: np.ndarray, params: ModelParams) -> np.ndarray:
    """Whether the Earth-like Kopparapu atmosphere remains inside its represented domain."""
    o2 = np.asarray(retained_o2_bar, dtype=float)
    max_o2 = max(float(params.pms_kopparapu_max_o2_bar), 0.0)
    if max_o2 <= 0.0:
        return np.isfinite(o2)
    return np.isfinite(o2) & (o2 <= max_o2)


def _evolve_planet_volatile_state(
    m_star: np.ndarray, m_planet: np.ndarray, a_planet: np.ndarray, feh: np.ndarray,
    initial_water_oceans: np.ndarray, hz_entry_age_gyr: np.ndarray, params: ModelParams,
    companion_mass: Optional[np.ndarray] = None, companion_a_binary: Optional[np.ndarray] = None,
    companion_ecc: Optional[np.ndarray] = None, planet_eccentricity: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Advance one conserved primordial H2O/O2 state from formation to HZ entry.

    Returns ``(remaining_water, retained_O2_bar, water_lost, physically_valid)``.
    ``physically_valid`` means that a finite surface-water reservoir survives.
    High-O2 atmospheres are *not* relabelled as physically uninhabitable here;
    their separate climate-domain status is handled by ``_climate_domain_resolved``.
    """
    init_total = np.maximum(np.asarray(initial_water_oceans, dtype=float), 0.0)
    # Never add a second mantle reservoir after this stage. PMS escape can
    # deplete the surface-accessible fraction, not the protected mantle pool.
    initial_surface = init_total * (1. - params.mantle_water_fraction)
    if params.include_pre_main_sequence_water_loss:
        lost, o2 = _pms_escape_history(
            m_star, m_planet, a_planet, feh, params,
            companion_mass=companion_mass, companion_a_binary=companion_a_binary,
            companion_ecc=companion_ecc, planet_eccentricity=planet_eccentricity,
            evaluation_age_gyr=hz_entry_age_gyr, initial_water_oceans=initial_surface,
        )
    else:
        lost = np.zeros_like(initial_surface)
        o2 = np.zeros_like(initial_surface)
    remaining = np.maximum(initial_surface - lost, 0.0)
    retained_total = remaining + init_total * params.mantle_water_fraction
    min_water = max(float(params.pms_min_surface_water_oceans), 0.0)
    valid = (retained_total >= min_water) & np.isfinite(remaining) & np.isfinite(o2)
    return remaining, o2, lost, valid


def _planet_volatile_state(
    m_star: np.ndarray, m_planet: np.ndarray, a_planet: np.ndarray, feh: np.ndarray,
    hz_entry_age_gyr: np.ndarray, rng: np.random.Generator, params: ModelParams,
    companion_mass: Optional[np.ndarray] = None, companion_a_binary: Optional[np.ndarray] = None,
    companion_ecc: Optional[np.ndarray] = None, planet_eccentricity: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw one coherent H2O inventory with a strict source validity domain.

    Physical branch: initial TOTAL H2O, mantle/surface partition, explicit PMS
    loss, known modeled O2. KI22 M-dwarf branch: *evolved* total/core/atmos H2O
    from raw data, missing O2 (therefore unresolved climate). KI22 is never
    extrapolated to K/G/F stars or a manufactured distribution.
    """
    ms, mp, aa, zz, he = np.broadcast_arrays(
        np.asarray(m_star,dtype=float),np.asarray(m_planet,dtype=float),
        np.asarray(a_planet,dtype=float),np.asarray(feh,dtype=float),
        np.asarray(hz_entry_age_gyr,dtype=float),
    )
    init = np.full(ms.shape,np.nan)
    water = np.full(ms.shape,np.nan)
    o2 = np.full(ms.shape,np.nan)
    physical = np.zeros(ms.shape,dtype=bool)
    empirical = np.zeros(ms.shape, dtype=bool)
    if params.copt_mode == 'conditional' and params.copt_water_model == 'kimura_ikoma_approx':
        empirical = _ki22_eligible_rocky_domain(ms,mp)
    if np.any(empirical):
        total, core, condensable = _ki22_evolved_water_state(ms[empirical],mp[empirical],aa[empirical],rng,params)
        # KI22 gives no radiatively resolved *liquid* ocean or O2 abundance.
        # Core/atm H2O are the model's later mantle/surface reservoirs; the
        # climate-domain gate must remain unresolved in the central estimate.
        init[empirical] = total
        water[empirical] = np.maximum(condensable,0.)
        physical[empirical] = np.isfinite(total) & (total >= params.pms_min_surface_water_oceans)
    other = ~empirical
    if np.any(other):
        initial = _sample_planet_initial_water_oceans(ms[other],mp[other],rng,params)
        w, o, _, ok = _evolve_planet_volatile_state(
            ms[other],mp[other],aa[other],zz[other],initial,he[other],params,
            companion_mass=None if companion_mass is None else np.broadcast_to(companion_mass,ms.shape)[other],
            companion_a_binary=None if companion_a_binary is None else np.broadcast_to(companion_a_binary,ms.shape)[other],
            companion_ecc=None if companion_ecc is None else np.broadcast_to(companion_ecc,ms.shape)[other],
            planet_eccentricity=None if planet_eccentricity is None else np.broadcast_to(planet_eccentricity,ms.shape)[other],
        )
        init[other],water[other],o2[other],physical[other] = initial,w,o,ok
    climate = _climate_domain_resolved(o2,params)
    return init,water,o2,physical,climate

def _sample_planet_eccentricities(n: int, rng: np.random.Generator, params: ModelParams) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=float)
    sigma = max(float(params.planet_eccentricity_sigma), 0.0)
    if sigma == 0.0:
        return np.zeros(n, dtype=float)
    return np.clip(rng.rayleigh(sigma, n), 0.0, max(float(params.planet_eccentricity_max), 0.0))


def _hz_window(
    m_star: np.ndarray,
    a_planet: np.ndarray,
    star_age_gyr: np.ndarray,
    params: ModelParams,
    m_planet: Optional[np.ndarray] = None,
    feh: Optional[np.ndarray] = None,
    companion_flux_earth: Optional[np.ndarray] = None,
    companion_mass: Optional[np.ndarray] = None,
    companion_a_binary: Optional[np.ndarray] = None,
    companion_ecc: Optional[np.ndarray] = None,
    planet_eccentricity: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return one physically continuous conservative-HZ episode per planet.

    The solver scans the *relevant* stellar history from the end of the PMS to
    the current-age plus the configured future horizon (never an irrelevant
    multi-trillion-year endpoint for late M dwarfs).  It evaluates the actual
    inside-HZ condition on a finite time grid, detects every contiguous episode,
    and never bridges an interval in which the planet leaves the HZ or the
    Kopparapu Teff domain.  If more than one episode exists, the episode
    containing the supplied stellar age is preferred; otherwise the longest
    physically represented episode is returned.

    This deliberately treats leaving the 2600--7200 K Kopparapu domain as the
    end of the *represented* episode, not evidence that all earlier habitability
    was invalid.
    """
    m, a, age_ref = np.broadcast_arrays(
        np.asarray(m_star, dtype=float),
        np.asarray(a_planet, dtype=float),
        np.asarray(star_age_gyr, dtype=float),
    )
    shape = m.shape
    mf = m.ravel()
    af = a.ravel()
    rf = age_ref.ravel()
    mp = np.ones_like(mf) if m_planet is None else np.broadcast_to(np.asarray(m_planet, dtype=float), shape).ravel()
    z = np.zeros_like(mf) if feh is None else np.broadcast_to(np.asarray(feh, dtype=float), shape).ravel()
    fc = np.zeros_like(mf) if companion_flux_earth is None else np.broadcast_to(np.asarray(companion_flux_earth, dtype=float), shape).ravel()
    cm = np.zeros_like(mf) if companion_mass is None else np.broadcast_to(np.asarray(companion_mass, dtype=float), shape).ravel()
    ca = np.full_like(mf, np.inf) if companion_a_binary is None else np.broadcast_to(np.asarray(companion_a_binary, dtype=float), shape).ravel()
    ce = np.zeros_like(mf) if companion_ecc is None else np.broadcast_to(np.asarray(companion_ecc, dtype=float), shape).ravel()
    ep0 = np.zeros_like(mf) if planet_eccentricity is None else np.broadcast_to(np.asarray(planet_eccentricity, dtype=float), shape).ravel()

    n_grid = max(int(getattr(params, 'hz_search_points', 32)), 24)
    # A rocky catalogue may be much larger than the stellar chunk that made it.
    # Evaluate identical rows in bounded batches before any (rows x time)
    # matrices are allocated. There is no RNG in this solver, so batching is
    # numerically equivalent to the former all-at-once calculation.
    configured_batch = max(int(getattr(params, 'life_chunk', 100_000)), 1)
    grid_limited_batch = max(int(_HZ_MAX_GRID_ELEMENTS // n_grid), 1)
    hz_batch = min(configured_batch, grid_limited_batch)
    if len(mf) > hz_batch:
        entry = np.empty(len(mf), dtype=float)
        exit_age = np.empty(len(mf), dtype=float)
        for lo in range(0, len(mf), hz_batch):
            hi = min(lo + hz_batch, len(mf))
            entry[lo:hi], exit_age[lo:hi] = _hz_window(
                mf[lo:hi], af[lo:hi], rf[lo:hi], params,
                m_planet=mp[lo:hi], feh=z[lo:hi],
                companion_flux_earth=fc[lo:hi], companion_mass=cm[lo:hi],
                companion_a_binary=ca[lo:hi], companion_ecc=ce[lo:hi],
                planet_eccentricity=ep0[lo:hi],
            )
        return entry.reshape(shape), exit_age.reshape(shape)

    tpms = _pre_main_sequence_duration(mf, z)
    ms_end = tpms + 0.999999 * ms_lifetime(mf, z)
    # The simulation never needs a formal HZ exit thousands of Gyr after the
    # epoch being analysed.  Capping the search to the requested stellar age plus
    # the configured future horizon also prevents a later out-of-domain Teff
    # from erasing a valid earlier interval.
    future = max(float(params.future_simulation_horizon_gyr), 0.0)
    relevant_end = np.maximum(np.maximum(rf, tpms) + future, tpms + 0.25)
    t0 = tpms
    t1 = np.minimum(ms_end, relevant_end)
    t1 = np.maximum(t1, t0 + 1.0e-6)

    u = np.linspace(0.0, 1.0, n_grid)
    # Mild early-time concentration without sacrificing coverage later on.
    ug = 0.5 * u + 0.5 * u ** 1.7
    ages = t0[:, None] + (t1 - t0)[:, None] * ug[None, :]

    def residual_grid(age_grid: np.ndarray, inner: bool) -> np.ndarray:
        mm = np.broadcast_to(mf[:, None], age_grid.shape)
        zz = np.broadcast_to(z[:, None], age_grid.shape)
        mpp = np.broadcast_to(mp[:, None], age_grid.shape)
        aa = np.broadcast_to(af[:, None], age_grid.shape)
        e00 = np.broadcast_to(ep0[:, None], age_grid.shape)
        lum = _pms_luminosity(mm, age_grid, zz)
        si, so = _habitable_flux_limits(mm, age_grid, params, mpp, zz)
        boundary = si if inner else so
        ep = _planet_eccentricity_at_age(e00, mm, mpp, aa, age_grid, params)
        primary_flux = lum / (np.maximum(aa ** 2, 1e-20) * np.sqrt(np.maximum(1.0 - ep ** 2, 1e-8)))
        total_norm = primary_flux / np.maximum(boundary, 1e-30)
        total_norm += np.broadcast_to(fc[:, None], age_grid.shape) / np.maximum(boundary, 1e-30)

        cmm = np.broadcast_to(cm[:, None], age_grid.shape)
        caa = np.broadcast_to(ca[:, None], age_grid.shape)
        cee = np.broadcast_to(ce[:, None], age_grid.shape)
        dynamic = (cmm > 0.0) & np.isfinite(caa) & (caa > 0.0) & (age_grid < _stellar_main_sequence_end_age(cmm, zz))
        if np.any(dynamic):
            l2 = _pms_luminosity(cmm, age_grid, zz)
            t2 = _pms_teff(cmm, age_grid, zz)
            comp_flux = l2 / (np.maximum(caa ** 2, 1e-20) * np.sqrt(np.maximum(1.0 - cee ** 2, 1e-6)))
            b2 = _kopparapu_runaway_flux(t2, mpp) if inner else _kopparapu_flux(t2, _KOPPARAPU_MAX_GREENHOUSE)
            good = dynamic & np.isfinite(b2) & (b2 > 0.0)
            fallback = dynamic & ~good
            total_norm = total_norm + np.where(good, comp_flux / np.maximum(b2, 1e-30), 0.0)
            total_norm = total_norm + np.where(fallback, comp_flux / np.maximum(boundary, 1e-30), 0.0)
        return total_norm - 1.0

    go = residual_grid(ages, False)  # >=0: warm enough to be inside outer edge
    gi = residual_grid(ages, True)   # <=0: cool enough to be outside inner edge
    represented = np.isfinite(go) & np.isfinite(gi)
    inside = represented & (go >= 0.0) & (gi <= 0.0)

    entry = np.full(len(mf), np.nan, dtype=float)
    exit_age = np.full(len(mf), np.nan, dtype=float)

    prev = np.concatenate([np.zeros((len(mf), 1), dtype=bool), inside[:, :-1]], axis=1)
    nxt = np.concatenate([inside[:, 1:], np.zeros((len(mf), 1), dtype=bool)], axis=1)
    start_mask = inside & ~prev
    end_mask = inside & ~nxt
    episode_count = np.sum(start_mask, axis=1)

    def interp_zero_vec(t_a, t_b, r_a, r_b):
        denom = r_b - r_a
        w = np.where(np.isfinite(denom) & (np.abs(denom) > 1e-30), -r_a / denom, 1.0)
        return t_a + np.clip(w, 0.0, 1.0) * (t_b - t_a)

    # Fast vector path for the overwhelmingly common single-episode case.
    rows = np.flatnonzero((episode_count == 1) & np.isfinite(af))
    if len(rows):
        ss = np.argmax(start_mask[rows], axis=1)
        ee = np.argmax(end_mask[rows], axis=1)
        ts = ages[rows, ss].copy()
        te = ages[rows, ee].copy()

        has_prev = ss > 0
        if np.any(has_prev):
            rr = rows[has_prev]
            jj = ss[has_prev]
            pp = jj - 1
            good_prev = represented[rr, pp]
            if np.any(good_prev):
                rrg = rr[good_prev]; jjg = jj[good_prev]; ppg = pp[good_prev]
                outer = (go[rrg, ppg] < 0.0) & (go[rrg, jjg] >= 0.0)
                innerc = (gi[rrg, ppg] > 0.0) & (gi[rrg, jjg] <= 0.0)
                vals = ts[np.flatnonzero(has_prev)[good_prev]]
                vals = np.where(
                    outer,
                    interp_zero_vec(ages[rrg, ppg], ages[rrg, jjg], go[rrg, ppg], go[rrg, jjg]),
                    vals,
                )
                vals = np.where(
                    innerc,
                    interp_zero_vec(ages[rrg, ppg], ages[rrg, jjg], gi[rrg, ppg], gi[rrg, jjg]),
                    vals,
                )
                ts[np.flatnonzero(has_prev)[good_prev]] = vals

        has_next = ee + 1 < n_grid
        if np.any(has_next):
            rr = rows[has_next]
            jj = ee[has_next]
            nn = jj + 1
            good_next = represented[rr, nn]
            if np.any(good_next):
                rrg = rr[good_next]; jjg = jj[good_next]; nng = nn[good_next]
                innerc = (gi[rrg, jjg] <= 0.0) & (gi[rrg, nng] > 0.0)
                outer = (go[rrg, jjg] >= 0.0) & (go[rrg, nng] < 0.0)
                vals = te[np.flatnonzero(has_next)[good_next]]
                vals = np.where(
                    innerc,
                    interp_zero_vec(ages[rrg, jjg], ages[rrg, nng], gi[rrg, jjg], gi[rrg, nng]),
                    vals,
                )
                vals = np.where(
                    outer,
                    interp_zero_vec(ages[rrg, jjg], ages[rrg, nng], go[rrg, jjg], go[rrg, nng]),
                    vals,
                )
                te[np.flatnonzero(has_next)[good_next]] = vals
        good = te > ts
        entry[rows[good]] = ts[good]
        exit_age[rows[good]] = te[good]

    # Multiple HZ episodes are uncommon (typically companion evolution).  Keep a
    # small row-wise path only for those systems so invalid-domain gaps or true
    # exits are never joined into one artificial continuous interval.
    multi_rows = np.flatnonzero((episode_count > 1) & np.isfinite(af))
    for i in multi_rows:
        starts = np.flatnonzero(start_mask[i])
        ends = np.flatnonzero(end_mask[i])
        intervals = []
        for ss, ee in zip(starts, ends):
            ts = float(ages[i, ss]); te = float(ages[i, ee])
            if ss > 0 and represented[i, ss - 1]:
                if go[i, ss - 1] < 0.0 <= go[i, ss]:
                    ts = float(interp_zero_vec(ages[i, ss-1], ages[i, ss], go[i, ss-1], go[i, ss]))
                elif gi[i, ss - 1] > 0.0 >= gi[i, ss]:
                    ts = float(interp_zero_vec(ages[i, ss-1], ages[i, ss], gi[i, ss-1], gi[i, ss]))
            if ee + 1 < n_grid and represented[i, ee + 1]:
                if gi[i, ee] <= 0.0 < gi[i, ee + 1]:
                    te = float(interp_zero_vec(ages[i, ee], ages[i, ee+1], gi[i, ee], gi[i, ee+1]))
                elif go[i, ee] >= 0.0 > go[i, ee + 1]:
                    te = float(interp_zero_vec(ages[i, ee], ages[i, ee+1], go[i, ee], go[i, ee+1]))
            if te > ts:
                intervals.append((ts, te))
        if intervals:
            ref = float(np.clip(rf[i], t0[i], t1[i]))
            containing = [iv for iv in intervals if iv[0] <= ref < iv[1]]
            chosen = max(containing, key=lambda iv: iv[1]-iv[0]) if containing else max(intervals, key=lambda iv: iv[1]-iv[0])
            entry[i], exit_age[i] = chosen

    return entry.reshape(shape), exit_age.reshape(shape)

def _hz_lifetime(
    m_star: np.ndarray,
    a_planet: np.ndarray,
    params: ModelParams,
    star_age_gyr: Optional[np.ndarray] = None,
    m_planet: Optional[np.ndarray] = None,
    feh: Optional[np.ndarray] = None,
    companion_flux_earth: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compatibility wrapper returning continuous HZ duration."""
    age = np.zeros_like(np.asarray(m_star, dtype=float)) if star_age_gyr is None else np.asarray(star_age_gyr, dtype=float)
    start, end = _hz_window(
        m_star, a_planet, age, params, m_planet=m_planet, feh=feh,
        companion_flux_earth=companion_flux_earth,
    )
    return end - start

def _planet_host_prob(feh: np.ndarray, params: ModelParams) -> np.ndarray:
    """Legacy rocky-system host probability, used only by legacy_system."""
    return np.clip(params.rocky_host_base * 10.0 ** (params.rocky_host_feh_slope * feh), 0.0, 1.0)


# ==============================================================================
# Filters and planet generation
# ==============================================================================


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def _soft_window(x: np.ndarray, lo: float, hi: float, width: float) -> np.ndarray:
    width = max(width, 1e-9)
    return _sigmoid((x - lo) / width) * _sigmoid((hi - x) / width)


def _is_rare_earth_hypothesis(hypothesis: str) -> bool:
    return hypothesis in {
        "rare_earth",
        "rare_earth_strict",
        "rare_earth_moderate",
        "rare_earth_loose",
        "rare_earth_ultra_strict",
    }


def _canonical_hypothesis(hypothesis: str) -> str:
    if hypothesis == "rare_earth":
        return "rare_earth_strict"
    if hypothesis == "ultra_strict":
        return "rare_earth_ultra_strict"
    return hypothesis


def _expand_hypotheses(selection: str) -> List[str]:
    if selection == "baseline":
        return ["baseline"]
    if selection in ("rare_earth", "rare_earth_strict"):
        return ["rare_earth_strict"]
    if selection == "rare_earth_moderate":
        return ["rare_earth_moderate"]
    if selection == "rare_earth_loose":
        return ["rare_earth_loose"]
    if selection in ("rare_earth_ultra_strict", "ultra_strict"):
        return ["rare_earth_ultra_strict"]
    if selection == "rare_earth_all":
        return ["rare_earth_strict", "rare_earth_moderate", "rare_earth_loose"]
    if selection == "rare_earth_all_plus_ultra":
        return ["rare_earth_strict", "rare_earth_moderate", "rare_earth_loose", "rare_earth_ultra_strict"]
    if selection == "both":
        return ["baseline", "rare_earth_strict"]
    if selection == "all":
        return ["baseline", "rare_earth_strict", "rare_earth_moderate", "rare_earth_loose"]
    if selection == "all_plus_ultra":
        return ["baseline", "rare_earth_strict", "rare_earth_moderate", "rare_earth_loose", "rare_earth_ultra_strict"]
    raise ValueError(f"Unknown hypothesis selection: {selection}")


def _sync_copt_drake_proxy(params: ModelParams) -> ModelParams:
    """Keep the legacy expected-multiplier path isolated and explicit."""
    if params.copt_mode == "drake_proxy":
        params.geological_complexity_name = "copt_drake_proxy"
        params.geological_complexity_factor = float(np.clip(params.copt_drake_proxy_factor, 0.0, 1.0))
    return params


def apply_hypothesis_preset(params: ModelParams, hypothesis: str) -> ModelParams:
    """Return a parameter copy with the named Rare Earth scenario preset applied."""
    p = copy.deepcopy(params)
    h = _canonical_hypothesis(hypothesis)

    if h == "baseline":
        p.rare_scenario_name = "none"
        p.geological_complexity_name = "none"
        p.geological_complexity_factor = 1.0
        return _sync_copt_drake_proxy(p)

    if h == "rare_earth_strict":
        p.rare_scenario_name = "strict"
        p.rare_planet_mass_min = 0.75
        p.rare_planet_mass_max = 1.5
        p.rare_star_mass_min = 0.7
        p.rare_star_mass_max = 1.25
        p.moon_probability = 0.08
        p.rare_moon_mode = "probabilistic"
        p.rare_outer_giant_mode = "probabilistic"
        p.rare_outer_giant_probability = 0.5
        # F_LIFE remains the conditional life probability after the strict
        # physical architecture. COPT is handled separately by --copt_mode so
        # strict Rare Earth does not silently multiply by a Drake proxy.
        # v5.2.14: strict <= moderate <= loose (0.025/0.05/0.10). The old 0.73
        # made the strictest Rare-Earth preset the most life-friendly one.
        p.f_life = 0.025
        p.geological_complexity_name = "none"
        p.geological_complexity_factor = 1.0
        return _sync_copt_drake_proxy(p)

    if h == "rare_earth_moderate":
        p.rare_scenario_name = "moderate"
        p.rare_planet_mass_min = 0.75
        p.rare_planet_mass_max = 1.75
        p.rare_star_mass_min = 0.7
        p.rare_star_mass_max = 1.5
        p.moon_probability = 0.25
        p.rare_moon_mode = "probabilistic"
        p.rare_outer_giant_mode = "probabilistic"
        p.rare_outer_giant_probability = 0.25
        p.f_life = 0.05
        p.geological_complexity_name = "none"
        p.geological_complexity_factor = 1.0
        return _sync_copt_drake_proxy(p)

    if h == "rare_earth_loose":
        p.rare_scenario_name = "loose"
        p.rare_planet_mass_min = 0.7
        p.rare_planet_mass_max = 2.0
        p.rare_star_mass_min = 0.6
        p.rare_star_mass_max = 1.65
        p.moon_probability = 0.35
        p.rare_moon_mode = "probabilistic"
        p.rare_outer_giant_mode = "probabilistic"
        p.rare_outer_giant_probability = 0.5
        p.f_life = 0.1
        p.geological_complexity_name = "none"
        p.geological_complexity_factor = 1.0
        return _sync_copt_drake_proxy(p)

    if h == "rare_earth_ultra_strict":
        # A distinct geological stress test with its own architecture and
        # origin prior. The GUI and shipped JSON also configure the Galaxy.
        p.rare_scenario_name = "ultra_strict"
        # Broad terrestrial/K-G-F window. The detailed PMS, HZ, atmospheric
        # escape and interior physics then decide suitability rather than a
        # second narrow mass cut duplicating those filters.
        p.rare_planet_mass_min = 0.6
        p.rare_planet_mass_max = 2.0
        p.rare_star_mass_min = 0.6
        p.rare_star_mass_max = 1.2
        # A large Moon remains mandatory in this intentionally conservative
        # scenario; 8% is the adopted formation probability.
        p.moon_probability = 0.08
        p.rare_moon_mode = "probabilistic"
        # No generic outer-giant benefit is imposed in the central Ultra Strict
        # scenario. Dynamical work finds architecture-dependent positive and
        # negative impact effects, so the generated giant is retained as a
        # diagnostic rather than modifying abiogenesis.
        p.rare_outer_giant_mode = "optional"
        p.rare_outer_giant_no_giant_life_multiplier = 1.0
        # Match the shipped Ultra Strict stress-test preset. Older versions used
        # 0.8 here and relied on the GUI/settings preset to override it to 0.5,
        # which made CLI hypothesis-only runs silently use a different biology.
        p.f_life = 0.5
        p.sample_f_life_uncertainty = False
        p.galactic_extinction_fraction = 0.05
        p.extinction_complex_rate_earth = 9.2
        p.extinction_early_severity_mean = 0.25
        p.land_fraction_min = 0.05
        p.land_fraction_max = 0.90
        p.copt_allow_episodic_lid = True
        if p.copt_mode == "none":
            # Legacy ultra-strict proxy retained for direct comparison only.
            p.geological_complexity_name = "legacy_continents_oceans_plate_tectonics_proxy"
            p.geological_complexity_factor = float(np.clip(p.ultra_geology_probability, 0.0, 1.0))
        else:
            p.geological_complexity_name = "none"
            p.geological_complexity_factor = 1.0
        return _sync_copt_drake_proxy(p)

    raise ValueError(f"Unsupported hypothesis preset: {hypothesis}")


def _rare_earth_preset_summary(params: ModelParams) -> str:
    if params.rare_scenario_name == "none":
        return "baseline"
    outer_giant_text = (
        f"life_penalty(no-giant x{params.rare_outer_giant_no_giant_life_multiplier:g})"
        if params.rare_outer_giant_mode == "life_penalty"
        else ("neutral/generated-diagnostic" if params.rare_outer_giant_mode == "optional"
              else f"{params.rare_outer_giant_mode}({params.rare_outer_giant_probability:g})")
    )
    return (
        f"{params.rare_scenario_name}: "
        f"planet {params.rare_planet_mass_min:g}-{params.rare_planet_mass_max:g} M_earth, "
        f"star {params.rare_star_mass_min:g}-{params.rare_star_mass_max:g} M_sun, "
        f"moon=required/expected-weight({params.moon_probability:g}), "
        f"outer_giant={outer_giant_text}, "
        f"F_LIFE={params.f_life:g}, "
        f"geology_proxy={params.geological_complexity_name}({params.geological_complexity_factor:g}), "
        f"COPT={params.copt_mode}/{params.copt_stage}, "
        f"water={params.copt_water_min_oceans:g}-{params.copt_water_max_oceans:g} oceans"
    )


def _copt_summary(params: ModelParams) -> str:
    if params.copt_mode == "none":
        return "none"
    if params.copt_mode == "drake_proxy":
        return f"drake_proxy factor={params.copt_drake_proxy_factor:g}"
    if params.environment_model == "coupled" and params.copt_assessment == "through_emergence":
        tectonic_requirement = (
            "accumulated episodic/mobile recycling"
            if params.copt_require_mobile_lid and params.copt_allow_episodic_lid
            else ("continuous mobile lid" if params.copt_require_mobile_lid else "thermal/recycling window")
        )
        return (f"conditional/{params.copt_stage}; through-emergence; land={params.land_model}; "
                f"regime={params.tectonic_regime}; tectonics={tectonic_requirement}; "
                f"timing={params.copt_tectonics_mode}; extra mass filter={params.copt_apply_mass_filter}")
    radius_scale = "radius_scaled" if params.copt_scale_water_window_by_radius else "fixed_bounds"
    water_model = params.copt_water_model
    if water_model == "kimura_ikoma_approx":
        water_model += ":raw" if _resolve_ki22_data_path(params.copt_kimura_ikoma_data_path).exists() else ":fallback"
    return (
        f"conditional/{params.copt_stage}; water={water_model} "
        f"{params.copt_water_min_oceans:g}-{params.copt_water_max_oceans:g} oceans ({radius_scale}); "
        f"tectonics={params.copt_tectonics_mode}, base={params.copt_tectonics_manual_probability:g}"
    )


def _eta_hz_by_mass(m_star: np.ndarray, params: ModelParams) -> np.ndarray:
    """Piecewise-interpolated rocky conservative-HZ planets per star."""
    mass_grid = np.array([0.08, 0.35, 0.60, 0.90, 1.10, 1.40, 2.00, 5.00])
    eta_grid = np.array([
        params.eta_hz_m,
        params.eta_hz_m,
        params.eta_hz_k,
        params.eta_hz_g,
        params.eta_hz_g,
        params.eta_hz_f,
        params.eta_hz_hot,
        params.eta_hz_hot,
    ], dtype=float)
    return np.clip(np.interp(np.asarray(m_star, dtype=float), mass_grid, eta_grid), 0.0, 5.0)


def _binary_fraction_by_primary_mass(m_star: np.ndarray) -> np.ndarray:
    """Approximate field-star multiplicity fraction as a function of primary mass."""
    m = np.asarray(m_star, dtype=float)
    return np.clip(
        np.interp(m, [0.10, 0.35, 0.60, 1.00, 1.50, 3.00, 8.00],
                  [0.27, 0.27, 0.32, 0.44, 0.55, 0.68, 0.75]),
        0.0, 0.95,
    )


def _binary_planet_suppression_factor(a_binary_au: np.ndarray) -> np.ndarray:
    """Moe-Kratter circumstellar-planet occurrence suppression vs binary separation.

    The empirical anchors are S_bin=0 below 1 AU, S_bin=0.15 at 10 AU,
    and S_bin=1 beyond 200 AU, with linear interpolation in log separation.
    """
    a = np.maximum(np.asarray(a_binary_au, dtype=float), 1e-12)
    loga = np.log10(a)
    return np.clip(
        np.interp(loga, np.log10([1.0, 10.0, 200.0]), [0.0, 0.15, 1.0], left=0.0, right=1.0),
        0.0, 1.0,
    )


def _binary_period_distribution(m_primary: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mass-dependent field-binary log-period distribution (days).

    Low-mass binaries are substantially tighter than solar-type systems, while
    intermediate/high-mass primaries have broader, more companion-rich
    distributions.  The anchors are a compact interpolation of the empirical
    multiplicity trends used for population synthesis; the solar point retains
    the Raghavan log-normal (logP=5.03, sigma=2.28).
    """
    m = np.asarray(m_primary, dtype=float)
    anchors_m = np.array([0.10, 0.25, 0.50, 1.00, 1.50, 3.00, 8.00])
    anchors_mu = np.array([3.45, 3.75, 4.25, 5.03, 5.20, 5.35, 5.45])
    anchors_sig = np.array([1.15, 1.35, 1.60, 2.28, 2.35, 2.45, 2.55])
    return (
        np.interp(m, anchors_m, anchors_mu),
        np.interp(m, anchors_m, anchors_sig),
    )


def _sample_binary_environment(
    m_star: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
    return_details: bool = False,
):
    """Sample binary stability, occurrence suppression, and companion properties.

    Stability is the Holman-Wiegert S-type boundary.  The planet-formation
    suppression follows the separation-dependent Moe-Kratter relation.  Binary
    periods now depend on primary mass rather than applying the solar-type
    Raghavan distribution to every star.
    """
    m = np.asarray(m_star, dtype=float)
    n = len(m)
    limit = np.full(n, np.inf, dtype=float)
    formation = np.ones(n, dtype=float)
    companion_mass = np.zeros(n, dtype=float)
    a_binary = np.full(n, np.inf, dtype=float)
    eccentricity = np.zeros(n, dtype=float)
    is_binary = np.zeros(n, dtype=bool)
    if n == 0 or not params.include_binary_stability:
        if return_details:
            return limit, formation, companion_mass, a_binary, eccentricity, is_binary
        return limit, formation
    is_binary = rng.random(n) < _binary_fraction_by_primary_mass(m)
    if not np.any(is_binary):
        if return_details:
            return limit, formation, companion_mass, a_binary, eccentricity, is_binary
        return limit, formation
    k = int(np.sum(is_binary))
    m1 = m[is_binary]
    mu_logp, sig_logp = _binary_period_distribution(m1)
    logp_days = rng.normal(mu_logp, sig_logp)
    p_year = 10.0 ** np.clip(logp_days, -0.5, 10.0) / 365.25
    # A mild mass dependence captures the lower typical q of massive systems
    # without introducing a separate high-dimensional multiplicity model.
    q_floor = np.interp(m1, [0.1, 1.0, 8.0], [0.20, 0.10, 0.08])
    u_q = rng.random(k)
    q = q_floor + (1.0 - q_floor) * u_q
    m2 = q * m1
    a_bin = np.maximum((p_year ** 2 * (m1 + m2)) ** (1.0 / 3.0), 1e-5)
    # Period-dependent eccentricity ceiling prevents unrealistically eccentric
    # very close systems while retaining broad eccentricities for wide binaries.
    emax = 0.5 * (0.95 + np.tanh(0.6 * logp_days - 1.7))
    emax = np.clip(emax, 0.0, 0.8)
    ecc = rng.random(k) * emax
    mu = m2 / np.maximum(m1 + m2, 1e-12)
    coeff = (
        0.464 - 0.380 * mu - 0.631 * ecc + 0.586 * mu * ecc
        + 0.150 * ecc ** 2 - 0.198 * mu * ecc ** 2
    )
    limit[is_binary] = np.maximum(coeff * a_bin, 0.0)
    formation[is_binary] = _binary_planet_suppression_factor(a_bin)
    companion_mass[is_binary] = m2
    a_binary[is_binary] = a_bin
    eccentricity[is_binary] = ecc
    if return_details:
        return limit, formation, companion_mass, a_binary, eccentricity, is_binary
    return limit, formation


def _binary_companion_flux_earth(
    companion_mass: np.ndarray,
    a_binary_au: np.ndarray,
    eccentricity: np.ndarray,
    age_gyr: np.ndarray,
    feh: np.ndarray,
) -> np.ndarray:
    """Orbit-averaged companion irradiation in Earth-flux units.

    For an S-type planet whose circumprimary orbit is small compared with the
    binary separation, <1/r_bin^2> = 1/(a_bin^2 sqrt(1-e^2)).
    """
    m2, abin, ecc, age, z = np.broadcast_arrays(
        np.asarray(companion_mass, dtype=float), np.asarray(a_binary_au, dtype=float),
        np.asarray(eccentricity, dtype=float), np.asarray(age_gyr, dtype=float),
        np.asarray(feh, dtype=float),
    )
    active = (m2 > 0.0) & np.isfinite(abin) & (abin > 0.0)
    out = np.zeros_like(m2, dtype=float)
    if np.any(active):
        comp_age = np.minimum(
            np.maximum(age[active], 0.0),
            _stellar_main_sequence_end_age(m2[active], z[active]) * 0.999999,
        )
        lum2 = _pms_luminosity(m2[active], comp_age, z[active])
        out[active] = lum2 / (
            np.maximum(abin[active] ** 2, 1e-20)
            * np.sqrt(np.maximum(1.0 - ecc[active] ** 2, 1e-6))
        )
    return np.maximum(out, 0.0)


def _binary_companion_teff(
    companion_mass: np.ndarray, age_gyr: np.ndarray, feh: np.ndarray
) -> np.ndarray:
    """Companion Teff on the same total-age clock; NaN when no live companion."""
    m2, age, z = np.broadcast_arrays(
        np.asarray(companion_mass, dtype=float), np.asarray(age_gyr, dtype=float), np.asarray(feh, dtype=float)
    )
    out = np.full_like(m2, np.nan, dtype=float)
    active = (m2 > 0.0) & (age < _stellar_main_sequence_end_age(m2, z))
    if np.any(active):
        out[active] = _pms_teff(m2[active], np.maximum(age[active], 0.0), z[active])
    return out


def _sample_binary_circumprimary_stability_limit(
    m_star: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
) -> np.ndarray:
    """Compatibility wrapper returning only the S-type stability limit."""
    return _sample_binary_environment(m_star, rng, params)[0]


def _rocky_mass_from_radius(radius: np.ndarray, rng: np.random.Generator, params: ModelParams) -> np.ndarray:
    """Probabilistic rocky mass-radius conversion, capped below sub-Neptune masses."""
    r = np.asarray(radius, dtype=float)
    log_mass = 3.7 * np.log10(np.maximum(r, 0.1)) + rng.normal(0.0, params.rocky_mass_scatter_dex, len(r))
    return np.clip(10.0 ** log_mass, 0.05, 5.0)


def _sample_power_law(
    lo: np.ndarray | float,
    hi: np.ndarray | float,
    power: float,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample x with density proportional to x**power on positive bounds."""
    lo_arr = np.broadcast_to(np.asarray(lo, dtype=float), (n,))
    hi_arr = np.broadcast_to(np.asarray(hi, dtype=float), (n,))
    if np.any(lo_arr <= 0.0) or np.any(hi_arr <= lo_arr):
        raise ValueError("Power-law sampling requires 0 < lo < hi")
    u = rng.random(n)
    if abs(power + 1.0) < 1e-12:
        return np.exp(np.log(lo_arr) + u * (np.log(hi_arr) - np.log(lo_arr)))
    q = power + 1.0
    return (lo_arr ** q + u * (hi_arr ** q - lo_arr ** q)) ** (1.0 / q)


def _planet_reference_age(m_star: np.ndarray, age_now: np.ndarray, feh: Optional[np.ndarray] = None) -> np.ndarray:
    """Reference total stellar age used only to calibrate occurrence normalization.

    Planetary orbital periods are sampled independently of the HZ.  This age is
    therefore not used to *place* a planet in the HZ; it only sets the reference
    HZ width used to convert empirical eta_HZ into an all-rocky occurrence rate.
    """
    tpms = _pre_main_sequence_duration(m_star, feh)
    t_ms = ms_lifetime(m_star, feh)
    t_end = tpms + t_ms
    mid = tpms + np.minimum(SUN_PRESENT_AGE_GYR, 0.5 * t_ms)
    valid_now = (age_now >= tpms) & (age_now < t_end)
    return np.where(valid_now, age_now, np.maximum(mid, tpms + 1e-4))

def _period_days_from_axis_au(a_au: np.ndarray, m_star: np.ndarray) -> np.ndarray:
    a, m = np.broadcast_arrays(np.asarray(a_au, dtype=float), np.asarray(m_star, dtype=float))
    return 365.25 * np.sqrt(np.maximum(a, 0.0) ** 3 / np.maximum(m, 1e-6))


def _axis_au_from_period_days(period_days: np.ndarray, m_star: np.ndarray) -> np.ndarray:
    p, m = np.broadcast_arrays(np.asarray(period_days, dtype=float), np.asarray(m_star, dtype=float))
    return np.maximum(((p / 365.25) ** 2 * np.maximum(m, 1e-6)) ** (1.0 / 3.0), 1e-6)


def _power_law_interval_probability(
    lo: np.ndarray,
    hi: np.ndarray,
    global_lo: float,
    global_hi: float,
    power: float,
) -> np.ndarray:
    """Probability mass of a power-law draw falling inside [lo, hi]."""
    lo_arr, hi_arr = np.broadcast_arrays(np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
    a = np.maximum(lo_arr, float(global_lo))
    b = np.minimum(hi_arr, float(global_hi))
    good = np.isfinite(a) & (b > a) & (global_hi > global_lo > 0.0)
    out = np.zeros_like(a, dtype=float)
    if abs(power + 1.0) < 1e-12:
        denom = math.log(global_hi / global_lo)
        out[good] = np.log(b[good] / a[good]) / max(denom, 1e-30)
    else:
        q = power + 1.0
        denom = global_hi ** q - global_lo ** q
        out[good] = (b[good] ** q - a[good] ** q) / denom
    return np.clip(out, 0.0, 1.0)


_BINARY_OCCURRENCE_CACHE = {}


def _binary_occurrence_normalization(mass, params):
    """Field eta already includes binaries: normalize the suppression once.

    This corrects the model's population definition, not the numerical value of
    an observed occurrence posterior. A fixed calibration RNG is independent of
    production histories. Reference HZ is at solar metallicity and 4.57 Gyr,
    clipped to the stellar track; sensitivity remains an explicit limitation.
    """
    if params.occurrence_reference == "single_stars" or not params.include_binary_stability:
        return np.ones_like(mass, dtype=float)
    key = (params.occurrence_binary_calibration_draws, params.rocky_period_power,
           params.rocky_period_min_days, params.rocky_period_max_days, params.hz_model,
           params.hz_inner, params.hz_outer)
    if key not in _BINARY_OCCURRENCE_CACHE:
        grid = np.array([.1,.2,.35,.6,.9,1.1,1.4,2.])
        factors=[]
        for j,m in enumerate(grid):
            n=params.occurrence_binary_calibration_draws
            ms=np.full(n,m)
            z=np.zeros(n)
            age=_planet_reference_age(ms,np.full(n,4.57),z)
            limit,formation,cm,ca,ce,_=_sample_binary_environment(ms,np.random.default_rng(72371+j),params,True)
            lum=_pms_luminosity(ms,age,z)
            lo,hi=_habitable_zone(lum,ms,age,params,np.ones(n),z,
                                  companion_flux_earth=_binary_companion_flux_earth(cm,ca,ce,age,z),
                                  companion_teff=_binary_companion_teff(cm,age,z))
            pin=_period_days_from_axis_au(lo,ms)
            pout=_period_days_from_axis_au(hi,ms)
            pstable=_period_days_from_axis_au(np.minimum(hi,limit),ms)
            total=_power_law_interval_probability(pin,pout,params.rocky_period_min_days,params.rocky_period_max_days,params.rocky_period_power)
            stable=_power_law_interval_probability(pin,pstable,params.rocky_period_min_days,params.rocky_period_max_days,params.rocky_period_power)
            fraction=np.divide(stable,total,out=np.zeros(n),where=np.isfinite(total)&(total>0.))
            factors.append(max(float(np.mean(formation*fraction)),.05))
        _BINARY_OCCURRENCE_CACHE[key]=(grid,np.asarray(factors))
    grid,factors=_BINARY_OCCURRENCE_CACHE[key]
    return np.interp(mass,grid,factors)


def _sample_independent_rocky_population(
    m_star: np.ndarray,
    age_ref: np.ndarray,
    feh: np.ndarray,
    binary_planet_factor: np.ndarray,
    companion_mass: np.ndarray,
    a_binary: np.ndarray,
    eccentricity: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw rocky planets from a fixed period law, independent of HZ membership.

    The empirical eta_HZ curve is used only as a normalization: it is divided by
    the probability mass of the fixed period law that lies in a reference
    1-Mearth conservative HZ. Individual periods are then drawn without knowing
    the HZ boundaries. This removes the old circular construction in which every
    generated rocky planet was placed inside an HZ by design.
    """
    n_host = len(m_star)
    if n_host == 0:
        return (np.array([], dtype=int), np.array([]), np.array([]), np.array([]), np.array([], dtype=int))
    lum_ref = _pms_luminosity(m_star, age_ref, feh)
    comp_ref = _binary_companion_flux_earth(companion_mass, a_binary, eccentricity, age_ref, feh)
    comp_teff = _binary_companion_teff(companion_mass, age_ref, feh)
    hz_in, hz_out = _habitable_zone(
        lum_ref, m_star, age_ref, params, np.ones(n_host), feh,
        companion_flux_earth=comp_ref, companion_teff=comp_teff,
    )
    p_in = _period_days_from_axis_au(hz_in, m_star)
    p_out = _period_days_from_axis_au(hz_out, m_star)
    p_hz = _power_law_interval_probability(
        p_in, p_out, float(params.rocky_period_min_days), float(params.rocky_period_max_days),
        float(params.rocky_period_power),
    )
    valid = np.isfinite(hz_in) & (hz_out > hz_in) & (p_hz > 1e-6)
    target_eta = (_eta_hz_by_mass(m_star, params) * binary_planet_factor * valid.astype(float)
                  / _binary_occurrence_normalization(m_star, params)
                  * _rocky_metallicity_factor(feh, params))
    lam = np.where(valid, target_eta / np.maximum(p_hz, 1e-6), 0.0)
    lam = np.clip(lam, 0.0, float(params.rocky_occurrence_max_mean))
    n_rocky = rng.poisson(lam).astype(int)
    parent = np.repeat(np.arange(n_host), n_rocky)
    if len(parent) == 0:
        return parent, np.array([]), np.array([]), np.array([]), n_rocky
    radius = _sample_power_law(
        params.rocky_radius_min, params.rocky_radius_max,
        float(params.rocky_radius_power), len(parent), rng,
    )
    mass = _rocky_mass_from_radius(radius, rng, params)
    period = _sample_power_law(
        float(params.rocky_period_min_days), float(params.rocky_period_max_days),
        float(params.rocky_period_power), len(parent), rng,
    )
    axis = _axis_au_from_period_days(period, m_star[parent])
    return parent, mass, axis, period, n_rocky


def _generate_hz_planet_catalogue(
    m_star: np.ndarray,
    star_age: np.ndarray,
    feh: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
    return_binary_details: bool = False,
):
    """Generate rocky planets that genuinely intersect the conservative HZ.

    Orbits are independent of HZ membership. Each selected planet also carries
    one conserved initial-water -> post-PMS water/O2 state and a sampled orbital
    eccentricity plus a separate climate-domain resolution flag. The legacy
    five-value return is preserved unless ``return_binary_details`` is requested.
    """
    n_host = len(m_star)
    empty = (np.array([], dtype=int), np.array([]), np.array([]), np.array([], dtype=bool), np.array([], dtype=int))
    if n_host == 0:
        if return_binary_details:
            return (*empty, np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([], dtype=bool))
        return empty

    age_ref = _planet_reference_age(m_star, star_age, feh)
    lum_ref = _pms_luminosity(m_star, age_ref, feh)
    (binary_stability_limit, binary_planet_factor, companion_mass,
     a_binary, eccentricity, _) = _sample_binary_environment(m_star, rng, params, return_details=True)
    comp_ref = _binary_companion_flux_earth(companion_mass, a_binary, eccentricity, age_ref, feh)
    comp_teff_ref = _binary_companion_teff(companion_mass, age_ref, feh)
    _, hz_out_ref = _habitable_zone(
        lum_ref, m_star, age_ref, params, np.ones(n_host), feh,
        companion_flux_earth=comp_ref, companion_teff=comp_teff_ref,
    )

    if params.planet_occurrence_model == "legacy_system":
        n_planets = rng.poisson(params.n_planets_mean * binary_planet_factor).astype(int)
        total = int(n_planets.sum())
        if total == 0:
            if return_binary_details:
                return (*empty[:-1], n_planets, np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([], dtype=bool))
            return (*empty[:-1], n_planets)
        host_id = np.repeat(np.arange(n_host), n_planets)
        m_pl = np.exp(rng.uniform(np.log(0.0123), np.log(25.0 * 317.8), total))
        a_pl = 10.0 ** rng.uniform(-2.0, 1.5, total)
        e_pl = _sample_planet_eccentricities(total, rng, params)
        stable_rocky = (a_pl <= binary_stability_limit[host_id]) & (m_pl <= 5.0)
        h0, h1 = _hz_window(
            m_star[host_id], a_pl, star_age[host_id], params,
            m_planet=np.minimum(m_pl, 5.0), feh=feh[host_id],
            companion_mass=companion_mass[host_id], companion_a_binary=a_binary[host_id],
            companion_ecc=eccentricity[host_id], planet_eccentricity=e_pl,
        )
        candidate = stable_rocky & np.isfinite(h0) & np.isfinite(h1)
        outer_giant = (m_pl > params.m_giant_thresh) & (a_pl > hz_out_ref[host_id])
        has_giant_host = np.zeros(n_host, dtype=bool)
        if np.any(outer_giant):
            np.logical_or.at(has_giant_host, host_id[outer_giant], True)
        idx = np.where(candidate)[0]
        init = np.array([], dtype=float); water = np.array([], dtype=float); o2 = np.array([], dtype=float)
        climate = np.array([], dtype=bool)
        if len(idx):
            init, water, o2, ok, climate = _planet_volatile_state(
                m_star[host_id[idx]], m_pl[idx], a_pl[idx], feh[host_id[idx]], h0[idx], rng, params,
                companion_mass[host_id[idx]], a_binary[host_id[idx]], eccentricity[host_id[idx]], e_pl[idx],
            )
            idx0 = idx
            idx = idx0[ok]
            init, water, o2, climate = init[ok], water[ok], o2[ok], climate[ok]
        parent = host_id[idx]
        result = (parent, m_pl[idx], a_pl[idx], has_giant_host[parent], n_planets)
        if return_binary_details:
            return (*result, companion_mass[parent], a_binary[parent], eccentricity[parent], init, water, o2, e_pl[idx], climate)
        return result

    parent_all, mass_all, axis_all, _, n_rocky = _sample_independent_rocky_population(
        m_star, age_ref, feh, binary_planet_factor, companion_mass, a_binary, eccentricity, rng, params
    )
    p_giant = np.clip(
        params.outer_giant_base * binary_planet_factor * np.maximum(m_star, 0.1) ** 0.8
        * 10.0 ** (params.outer_giant_feh_slope * feh), 0.0, 0.8,
    )
    has_giant_host = rng.random(n_host) < p_giant
    lam_rocky_emp = np.bincount(parent_all, minlength=n_host).astype(float)
    background = rng.poisson(np.maximum(params.n_planets_mean * binary_planet_factor - lam_rocky_emp, 0.0))
    n_planets = n_rocky + background + has_giant_host.astype(int)
    if len(parent_all) == 0:
        result = (parent_all, mass_all, axis_all, np.array([], dtype=bool), n_planets.astype(int))
        if return_binary_details:
            return (*result, np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([], dtype=bool))
        return result

    e_all = _sample_planet_eccentricities(len(parent_all), rng, params)
    stable = axis_all <= binary_stability_limit[parent_all]
    hz_start, hz_end = _hz_window(
        m_star[parent_all], axis_all, star_age[parent_all], params,
        m_planet=mass_all, feh=feh[parent_all],
        companion_mass=companion_mass[parent_all], companion_a_binary=a_binary[parent_all],
        companion_ecc=eccentricity[parent_all], planet_eccentricity=e_all,
    )
    candidate = stable & np.isfinite(hz_start) & np.isfinite(hz_end)
    idx = np.where(candidate)[0]
    init = np.array([], dtype=float); water = np.array([], dtype=float); o2 = np.array([], dtype=float)
    climate = np.array([], dtype=bool)
    if len(idx):
        init, water, o2, ok, climate = _planet_volatile_state(
            m_star[parent_all[idx]], mass_all[idx], axis_all[idx], feh[parent_all[idx]], hz_start[idx], rng, params,
            companion_mass[parent_all[idx]], a_binary[parent_all[idx]], eccentricity[parent_all[idx]], e_all[idx],
        )
        idx0 = idx
        idx = idx0[ok]
        init, water, o2, climate = init[ok], water[ok], o2[ok], climate[ok]
    parent = parent_all[idx]
    result = (parent, mass_all[idx], axis_all[idx], has_giant_host[parent], n_planets.astype(int))
    if return_binary_details:
        return (*result, companion_mass[parent], a_binary[parent], eccentricity[parent], init, water, o2, e_all[idx], climate)
    return result


def _generate_planet_summary(
    m_star: np.ndarray,
    star_age: np.ndarray,
    feh: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate one representative current-HZ rocky planet per host for summaries.

    In the default occurrence model, all rocky periods are drawn independently
    of the HZ and only classified afterward.
    """
    n_host = len(m_star)
    if n_host == 0:
        empty_b = np.array([], dtype=bool); empty_f = np.array([], dtype=float); empty_i = np.array([], dtype=int)
        return empty_b, empty_f, empty_f, empty_b, empty_i
    age_ref = _planet_reference_age(m_star, star_age, feh)
    lum_ref = _pms_luminosity(m_star, age_ref, feh)
    (stability, binary_factor, companion_mass, a_binary, eccentricity, _) = _sample_binary_environment(
        m_star, rng, params, return_details=True
    )
    comp_ref = _binary_companion_flux_earth(companion_mass, a_binary, eccentricity, age_ref, feh)
    comp_teff_ref = _binary_companion_teff(companion_mass, age_ref, feh)
    has_hz = np.zeros(n_host, dtype=bool)
    best_mass = np.full(n_host, np.nan)
    best_axis = np.full(n_host, np.nan)

    if params.planet_occurrence_model == "legacy_system":
        n_planets = rng.poisson(params.n_planets_mean * binary_factor).astype(int)
        total = int(n_planets.sum())
        host_id = np.repeat(np.arange(n_host), n_planets)
        if total:
            m_pl = np.exp(rng.uniform(np.log(0.0123), np.log(25.0 * 317.8), total))
            a_pl = 10.0 ** rng.uniform(-2.0, 1.5, total)
        else:
            m_pl = np.array([]); a_pl = np.array([])
    else:
        host_id, m_pl, a_pl, _, n_rocky = _sample_independent_rocky_population(
            m_star, age_ref, feh, binary_factor, companion_mass, a_binary, eccentricity, rng, params
        )
        n_planets = n_rocky.copy()

    if len(host_id):
        e_pl = _sample_planet_eccentricities(len(host_id), rng, params)
        e_now = _planet_eccentricity_at_age(
            e_pl, m_star[host_id], np.minimum(m_pl, 5.0), a_pl, age_ref[host_id], params
        )
        cflux = comp_ref[host_id]
        lum_mean = _pms_luminosity(m_star[host_id], age_ref[host_id], feh[host_id]) / np.sqrt(
            np.maximum(1.0 - e_now ** 2, 1e-8)
        )
        hz_in, hz_out = _habitable_zone(
            lum_mean, m_star[host_id], age_ref[host_id], params, np.minimum(m_pl, 5.0), feh[host_id],
            companion_flux_earth=cflux, companion_teff=comp_teff_ref[host_id],
        )
        current = (
            (m_pl <= 5.0) & (a_pl <= stability[host_id]) & np.isfinite(hz_in)
            & (a_pl >= hz_in) & (a_pl <= hz_out)
        )
        idx = np.where(current)[0]
        if len(idx):
            hz0, _ = _hz_window(
                m_star[host_id[idx]], a_pl[idx], star_age[host_id[idx]], params,
                m_planet=np.minimum(m_pl[idx], 5.0), feh=feh[host_id[idx]],
                companion_mass=companion_mass[host_id[idx]], companion_a_binary=a_binary[host_id[idx]],
                companion_ecc=eccentricity[host_id[idx]], planet_eccentricity=e_pl[idx],
            )
            _, _, _, volatile_ok, climate_ok = _planet_volatile_state(
                m_star[host_id[idx]], np.minimum(m_pl[idx], 5.0), a_pl[idx], feh[host_id[idx]],
                hz0, rng, params, companion_mass[host_id[idx]], a_binary[host_id[idx]],
                eccentricity[host_id[idx]], e_pl[idx],
            )
            use_climate = climate_ok | (str(params.pms_high_o2_mode).lower() == "optimistic")
            idx = idx[volatile_ok & use_climate & np.isfinite(hz0)]
        if len(idx):
            hosts = host_id[idx]
            mid = np.sqrt(hz_in[idx] * hz_out[idx])
            dist = np.abs(np.log(a_pl[idx] / np.maximum(mid, 1e-20)))
            best_dist = np.full(n_host, np.inf)
            np.minimum.at(best_dist, hosts, dist)
            choose = np.isclose(dist, best_dist[hosts], rtol=0.0, atol=1e-14)
            chosen = idx[choose]
            # stable order ensures one deterministic representative when tied.
            order = np.argsort(host_id[chosen], kind="stable")
            unique_hosts, first = np.unique(host_id[chosen][order], return_index=True)
            chosen = chosen[order][first]
            has_hz[unique_hosts] = True
            best_mass[unique_hosts] = m_pl[chosen]
            best_axis[unique_hosts] = a_pl[chosen]

    _, hz_out_host = _habitable_zone(
        lum_ref, m_star, age_ref, params, np.ones(n_host), feh,
        companion_flux_earth=comp_ref, companion_teff=comp_teff_ref,
    )
    p_giant = np.clip(
        params.outer_giant_base * binary_factor * np.maximum(m_star, 0.1) ** 0.8
        * 10.0 ** (params.outer_giant_feh_slope * feh), 0.0, 0.8,
    )
    has_giant = rng.random(n_host) < p_giant
    if params.planet_occurrence_model != "legacy_system":
        rocky_counts = np.bincount(host_id, minlength=n_host) if len(host_id) else np.zeros(n_host, dtype=int)
        background = rng.poisson(np.maximum(params.n_planets_mean * binary_factor - rocky_counts, 0.0))
        n_planets = n_planets + background + has_giant.astype(int)
    elif len(host_id):
        outer_giant = (m_pl > params.m_giant_thresh) & (a_pl > hz_out_host[host_id])
        if np.any(outer_giant):
            np.logical_or.at(has_giant, host_id[outer_giant], True)
    return has_hz, best_mass, best_axis, has_giant, n_planets.astype(int)

def _rare_moon_expected_weight(params: ModelParams) -> float:
    """Expected large-Moon weight for a probabilistic Rare-Earth requirement.

    A scenario-level moon occurrence probability is an expectation factor, not
    a planet property generated by this model. Applying it as an exact weight
    removes needless Bernoulli noise (especially important for an 8% gate) while
    preserving the same ensemble expectation. Explicit ``required`` mode keeps
    the legacy draw because it represents a separate hard-gate experiment.
    """
    if params.rare_moon_mode == "probabilistic":
        return float(np.clip(params.moon_probability, 0.0, 1.0))
    return 1.0


def _apply_rare_earth_filter(
    pass_mask: np.ndarray,
    m_star: np.ndarray,
    m_planet: np.ndarray,
    has_giant: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
) -> np.ndarray:
    # Probabilistic Moon occurrence is handled as an exact expectation weight
    # after this physical filter. Optional mode has no Moon gate. Explicit
    # required mode retains the legacy hard draw for backwards compatibility.
    if params.rare_moon_mode in {"optional", "probabilistic"}:
        moon_gate = np.ones(len(m_star), dtype=bool)
    else:
        moon_gate = rng.random(len(m_star)) < params.moon_probability

    if params.rare_outer_giant_mode in {"optional", "life_penalty"}:
        # life_penalty is handled at the abiogenesis draw so no-giant systems
        # remain viable instead of being declared sterile here.
        giant_gate = np.ones(len(m_star), dtype=bool)
    elif params.rare_outer_giant_mode == "probabilistic":
        # Legacy scenario-level architecture probability retained for comparison.
        giant_gate = rng.random(len(m_star)) < params.rare_outer_giant_probability
    else:
        giant_gate = has_giant

    if params.filter_mode == "hard":
        mass_gate = (
            (m_planet >= params.rare_planet_mass_min)
            & (m_planet <= params.rare_planet_mass_max)
            & (m_star >= params.rare_star_mass_min)
            & (m_star <= params.rare_star_mass_max)
        )
        return pass_mask & mass_gate & moon_gate & giant_gate

    p_planet = _soft_window(
        m_planet,
        params.rare_planet_mass_min,
        params.rare_planet_mass_max,
        params.mass_width_planet,
    )
    p_star = _soft_window(
        m_star,
        params.rare_star_mass_min,
        params.rare_star_mass_max,
        params.mass_width_star,
    )
    p = np.clip(p_planet * p_star, 0.0, 1.0)
    smooth_pass = rng.random(len(m_star)) < p
    return pass_mask & smooth_pass & moon_gate & giant_gate

def _abiogenesis_probability_from_opportunity(
    p_ref: np.ndarray, available_gyr: np.ndarray, params: ModelParams,
) -> np.ndarray:
    """Convert f_life per reference window to a constant-hazard first origin.

    Unlike a new Bernoulli draw per disconnected episode, this formulation
    composes exactly: P(at least one origin) = 1-exp(-hazard * total duration).
    """
    p = np.clip(np.asarray(p_ref,dtype=float),0.,1.)
    t = np.maximum(np.asarray(available_gyr,dtype=float),0.)
    if params.abiogenesis_clock == 'legacy_per_planet':
        return p
    return -np.expm1(np.log1p(-np.minimum(p,1.-1e-15))
                     * t / float(params.abiogenesis_reference_window_gyr))


def _outer_giant_life_probability_multiplier(
    has_giant: np.ndarray,
    params: ModelParams,
) -> np.ndarray:
    """Per-planet abiogenesis multiplier for the optional outer-giant effect.

    In ``life_penalty`` mode a generated outer giant preserves the configured
    ``f_life`` while its absence multiplies that probability by the configured
    no-giant factor. Other modes leave the life probability unchanged because
    they are handled by the Rare Earth architecture filter itself.
    """
    giant = np.asarray(has_giant, dtype=bool)
    if params.rare_outer_giant_mode != "life_penalty":
        return np.ones(len(giant), dtype=float)
    penalty = float(np.clip(params.rare_outer_giant_no_giant_life_multiplier, 0.0, 1.0))
    return np.where(giant, 1.0, penalty).astype(float)


def _apply_westby_filter(
    pass_mask: np.ndarray,
    star_age: np.ndarray,
    feh: np.ndarray,
    mode: Optional[str],
    rng: np.random.Generator,
    params: ModelParams,
) -> np.ndarray:
    if mode is None:
        return pass_mask

    if params.filter_mode == "hard":
        if mode == "weak":
            return pass_mask & (star_age >= params.westby_age_min)
        if mode == "strong":
            return pass_mask & (star_age >= params.westby_age_min) & (feh >= params.westby_feh_min)
        return pass_mask

    p_age = _sigmoid((star_age - params.westby_age_min) / max(params.age_width, 1e-9))
    if mode == "weak":
        p = p_age
    elif mode == "strong":
        p_feh = _sigmoid((feh - params.westby_feh_min) / max(params.feh_width, 1e-9))
        p = p_age * p_feh
    else:
        p = np.ones_like(star_age)

    return pass_mask & (rng.random(len(star_age)) < np.clip(p, 0.0, 1.0))


def _apply_westby_emergence_gate(
    first_ceti_time: np.ndarray,
    biological_start: np.ndarray,
    stellar_formation_time: np.ndarray,
    feh: np.ndarray,
    mode: Optional[str],
    rng: np.random.Generator,
    params: ModelParams,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply Westby constraints at the actual first CETI emergence time.

    The previous implementation filtered on the age a star could eventually
    attain by the simulation horizon. That allowed a civilisation emerging on a
    very young world to pass merely because the star would become old enough
    later. This gate evaluates age and metallicity at the realised emergence.
    """
    times = np.asarray(first_ceti_time, dtype=float).copy()
    finite = np.isfinite(times)
    gate = np.zeros(len(times), dtype=bool)
    if mode is None:
        gate[finite] = True
        return times, gate
    if not np.any(finite):
        return times, gate

    age_at_emergence = (
        np.asarray(biological_start, dtype=float)
        + times
        - np.asarray(stellar_formation_time, dtype=float)
    )
    metallicity = np.asarray(feh, dtype=float)
    if params.filter_mode == "hard":
        gate = finite & (age_at_emergence >= params.westby_age_min)
        if mode == "strong":
            gate &= metallicity >= params.westby_feh_min
    else:
        p_age = _sigmoid(
            (age_at_emergence - params.westby_age_min)
            / max(params.age_width, 1e-9)
        )
        if mode == "strong":
            p_feh = _sigmoid(
                (metallicity - params.westby_feh_min)
                / max(params.feh_width, 1e-9)
            )
            probability = p_age * p_feh
        else:
            probability = p_age
        gate = finite & (rng.random(len(times)) < np.clip(probability, 0.0, 1.0))

    times[~gate] = np.nan
    return times, gate


# ==============================================================================
# Continents, oceans, and plate tectonics (COPT)
# ==============================================================================


def _rocky_radius_earth(m_planet: np.ndarray) -> np.ndarray:
    """Approximate rocky-planet mass-radius relation in Earth radii."""
    m = np.maximum(np.asarray(m_planet, dtype=float), 1e-6)
    return np.clip(m ** 0.27, 0.2, 3.0)


def _copt_water_bounds_oceans(m_planet: np.ndarray, params: ModelParams) -> Tuple[np.ndarray, np.ndarray]:
    """Return lower/upper surface-water bounds in Earth-ocean masses."""
    m = np.asarray(m_planet, dtype=float)
    lo = np.full_like(m, max(params.copt_water_min_oceans, 1e-12), dtype=float)
    hi = np.full_like(m, max(params.copt_water_max_oceans, params.copt_water_min_oceans + 1e-12), dtype=float)
    if params.copt_scale_water_window_by_radius:
        # Stern/Gerya note that water mass-fraction bounds scale roughly as 1/R.
        # In Earth-ocean units that translates approximately to R^2 for similar
        # rocky bulk density, so bigger rocky planets can hold more total water
        # while retaining exposed land.
        radius = _rocky_radius_earth(m)
        scale = radius ** 2
        lo = lo * scale
        hi = hi * scale
    return lo, hi


def _copt_log_window_probability(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, params: ModelParams) -> np.ndarray:
    """Smooth probability that x lies in a positive log-space window."""
    x = np.maximum(np.asarray(x, dtype=float), 1e-30)
    lo = np.maximum(np.asarray(lo, dtype=float), 1e-30)
    hi = np.maximum(np.asarray(hi, dtype=float), lo * (1.0 + 1e-12))
    if params.filter_mode == "hard":
        return ((x >= lo) & (x <= hi)).astype(float)
    width = max(float(params.copt_water_smooth_width_dex), 1e-6)
    lx = np.log10(x)
    return _sigmoid((lx - np.log10(lo)) / width) * _sigmoid((np.log10(hi) - lx) / width)



_KI22_OCEAN_MASS_EARTH = 2.3e-4
_KI22_HZ_RANGES_AU = {
    0.1: (0.03, 0.07),
    0.3: (0.10, 0.20),
    0.5: (0.20, 0.40),
}
_KI22_RAW_FRACTION_CACHE: Dict[Tuple[str, float, float, bool], Tuple[np.ndarray, np.ndarray]] = {}
_KI22_EMPIRICAL_CACHE: Dict[str, Dict[float, np.ndarray]] = {}


def _kimura_ikoma_fallback_fraction_table(params: ModelParams) -> Tuple[np.ndarray, np.ndarray]:
    """No scientific KI22 probability is supplied without the raw M-dwarf data.

    The v5.2.10 fallback manufactured a solar-mass anchor and treated all
    interior water as surface water. Both operations were unjustified.
    """
    raise FileNotFoundError(
        "The Kimura-Ikoma 2022 raw archive is required for the empirical M-dwarf "
        "diagnostic. No invented probability-table fallback is permitted."
    )


def _load_ki22_table_from_bytes(raw: bytes) -> np.ndarray:
    """Load one KI22 whitespace table from bytes."""
    arr = np.loadtxt(io.BytesIO(raw), comments="#")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 11:
        raise ValueError("KI22 table has fewer than 11 columns")
    return arr


def _resolve_ki22_data_path(data_path: str) -> Path:
    """Resolve KI22 data robustly, preferring a path beside this model package."""
    text = str(data_path or "").strip()
    if not text:
        return PACKAGE_DIR / BUNDLED_KI22_FILENAME
    raw = Path(text).expanduser()
    if raw.is_absolute():
        return raw
    packaged = PACKAGE_DIR / raw
    if packaged.exists():
        return packaged
    return raw


def _read_ki22_tables(data_path: str) -> Dict[float, np.ndarray]:
    """Read KI22 enriched x08 tables from a directory or the published zip."""
    root = _resolve_ki22_data_path(data_path)
    if not root.exists():
        return {}

    tables: Dict[float, np.ndarray] = {}
    prefixes = {"01Msun": 0.1, "03Msun": 0.3, "05Msun": 0.5}

    if root.is_dir():
        for prefix, mass in prefixes.items():
            matches = sorted(root.rglob(f"{prefix}_x08.txt"))
            if matches:
                tables[mass] = np.loadtxt(matches[0], comments="#")
        return tables

    if root.is_file() and root.suffix.lower() == ".zip":
        with zipfile.ZipFile(root, "r") as outer:
            names = outer.namelist()
            for prefix, mass in prefixes.items():
                direct = [name for name in names if name.endswith(f"{prefix}_x08.txt") and "__MACOSX" not in name]
                if direct:
                    tables[mass] = _load_ki22_table_from_bytes(outer.read(direct[0]))
                    continue

                nested = [name for name in names if name.endswith(f"{prefix}.zip") and "__MACOSX" not in name]
                if not nested:
                    continue
                nested_bytes = outer.read(nested[0])
                with zipfile.ZipFile(io.BytesIO(nested_bytes), "r") as inner:
                    inner_names = inner.namelist()
                    inner_txt = [name for name in inner_names if name.endswith("_x08.txt") and "__MACOSX" not in name]
                    if inner_txt:
                        tables[mass] = _load_ki22_table_from_bytes(inner.read(inner_txt[0]))
        return tables

    return {}


def _kimura_ikoma_raw_fraction_table(params: ModelParams) -> Tuple[np.ndarray, np.ndarray]:
    """Compute empirical KI22 good-water fractions if raw data are available."""
    data_path = str(params.copt_kimura_ikoma_data_path or "").strip()
    if not data_path:
        return _kimura_ikoma_fallback_fraction_table(params)

    key = (
        str(_resolve_ki22_data_path(data_path).resolve()),
        round(float(params.copt_water_min_oceans), 8),
        round(float(params.copt_water_max_oceans), 8),
        bool(params.copt_scale_water_window_by_radius),
    )
    cached = _KI22_RAW_FRACTION_CACHE.get(key)
    if cached is not None:
        return cached

    try:
        tables = _read_ki22_tables(data_path)
        star_masses: List[float] = []
        fractions: List[float] = []
        for mstar in sorted(_KI22_HZ_RANGES_AU):
            arr = tables.get(mstar)
            if arr is None or len(arr) == 0:
                continue
            hz_lo, hz_hi = _KI22_HZ_RANGES_AU[mstar]
            a = arr[:, 0]
            m_planet = arr[:, 2]
            # Column 8 is TOTAL water, column 9 is water inside the core,
            # column 10 is water in the atmosphere. Only the last can become
            # a surface-accessible reservoir on cooling; this is an upper
            # limit, not a demonstrated liquid ocean.
            water_oceans = np.maximum(arr[:, 9], 0.0) / _KI22_OCEAN_MASS_EARTH
            eligible = (a >= hz_lo) & (a <= hz_hi) & (m_planet >= 0.75) & (m_planet <= 1.5)
            denom = int(np.sum(eligible))
            if denom <= 0:
                continue
            lo, hi = _copt_water_bounds_oceans(m_planet, params)
            good = eligible & (water_oceans >= lo) & (water_oceans <= hi)
            star_masses.append(float(mstar))
            fractions.append(float(np.sum(good) / denom))

        if len(star_masses) >= 2:
            star_grid = np.array(star_masses, dtype=float)
            frac_grid = np.array(fractions, dtype=float)
            out = (star_grid, np.clip(frac_grid, 0.0, 1.0))
            _KI22_RAW_FRACTION_CACHE[key] = out
            return out
    except Exception as exc:
        raise ValueError(f"Could not load KI22 raw M-dwarf water distributions from {data_path!r}") from exc

    raise ValueError(f"KI22 archive {data_path!r} did not contain >=2 usable M-dwarf mass anchors")


def _kimura_ikoma_good_fraction(m_star: np.ndarray, params: ModelParams) -> np.ndarray:
    """Good-water fraction for the KI22 proxy/raw model."""
    star_grid, frac_grid = _kimura_ikoma_raw_fraction_table(params)
    ms = np.asarray(m_star, dtype=float)
    out = np.interp(ms, star_grid, frac_grid)
    out[(ms < star_grid[0]) | (ms > star_grid[-1])] = np.nan
    return out


def _ki22_eligible_rocky_domain(m_star: np.ndarray, m_planet: np.ndarray) -> np.ndarray:
    """KI22 enriched-atmosphere empirical population is restricted to M dwarfs.

    Our reduction is restricted further to the 0.75-1.5 Earth-mass rocky/HZ
    subset used by the source-study diagnostic, not extrapolated to G/K stars.
    """
    ms, mp = np.broadcast_arrays(np.asarray(m_star), np.asarray(m_planet))
    return (ms >= 0.1) & (ms <= 0.5) & (mp >= 0.75) & (mp <= 1.5)


def _ki22_evolved_water_state(
    m_star: np.ndarray, m_planet: np.ndarray, a_planet: np.ndarray,
    rng: np.random.Generator, params: ModelParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirically resample actual KI22 HZ rows: (total, core, volatile) oceans.

    Column 8 is total retained water, 9 is interior/core water, 10 is
    atmosphere water. The latter is potentially condensable H2O, not a
    verified surface ocean. No synthetic log-uniform water distribution is
    reconstructed. Mass and normalized orbital distance are conditioned in
    coarse bins, with stochastic interpolation between the 3 M-dwarf anchors.
    The caller must separately mark O2/composition as UNRESOLVED.
    """
    ms, mp, aa = np.broadcast_arrays(np.asarray(m_star, dtype=float),
                                      np.asarray(m_planet, dtype=float),
                                      np.asarray(a_planet, dtype=float))
    out_t = np.full(ms.shape, np.nan)
    out_c = np.full(ms.shape, np.nan)
    out_v = np.full(ms.shape, np.nan)
    domain = _ki22_eligible_rocky_domain(ms, mp)
    if not np.any(domain):
        return out_t, out_c, out_v
    data_path = str(_resolve_ki22_data_path(params.copt_kimura_ikoma_data_path).resolve())
    if data_path not in _KI22_EMPIRICAL_CACHE:
        raw = _read_ki22_tables(data_path)
        reduced = {}
        for mass, hz in _KI22_HZ_RANGES_AU.items():
            arr = raw.get(mass)
            if arr is None:
                continue
            good = ((arr[:, 0] >= hz[0]) & (arr[:, 0] <= hz[1])
                    & (arr[:, 2] >= 0.75) & (arr[:, 2] <= 1.5))
            if np.any(good):
                reduced[mass] = np.asarray(arr[good][:, [0, 2, 7, 8, 9]], dtype=float)
        if len(reduced) != 3:
            raise ValueError("KI22 requires all three 0.1/0.3/0.5 Msun enriched HZ rocky subsets")
        _KI22_EMPIRICAL_CACHE[data_path] = reduced
    tables = _KI22_EMPIRICAL_CACHE[data_path]
    indices = np.flatnonzero(domain.ravel())
    m = ms.ravel()[indices]
    p = mp.ravel()[indices]
    a = aa.ravel()[indices]
    anchors = np.array(sorted(tables))
    anchor_hi = np.clip(np.searchsorted(anchors, m, side='right'), 1, len(anchors)-1)
    anchor_lo = anchor_hi-1
    alpha = np.clip((m-anchors[anchor_lo]) / (anchors[anchor_hi]-anchors[anchor_lo]), 0., 1.)
    chosen = np.where(rng.random(len(indices)) < alpha, anchor_hi, anchor_lo)
    total = out_t.ravel(); core = out_c.ravel(); volatile = out_v.ravel()
    # Grouped vectorized selection keeps the full-scale sampling cheap.
    for j, mass in enumerate(anchors):
        selected = chosen == j
        if not np.any(selected):
            continue
        tbl = tables[float(mass)]
        h0, h1 = _KI22_HZ_RANGES_AU[float(mass)]
        mass_bin = np.clip(np.floor((p[selected] - 0.75) / 0.15).astype(int), 0, 4)
        # Observed orbital distances are normalized to the selected stellar
        # HZ envelope. Don't treat an orbit around 0.3 Msun as an orbit around
        # 0.5 Msun in absolute AU.
        frac_a = np.clip((a[selected] - h0) / max(h1 - h0, 1e-9), 0., 0.999)
        axis_bin = np.minimum((frac_a * 3).astype(int), 2)
        tbl_m = np.clip(np.floor((tbl[:,1]-0.75)/0.15).astype(int), 0, 4)
        tbl_a = np.minimum(np.clip((tbl[:,0]-h0)/(h1-h0)*3.,0.,2.999).astype(int),2)
        chosen_rows = np.empty(int(selected.sum()), dtype=int)
        for mb in range(5):
            for ab in range(3):
                positions = np.where((mass_bin == mb) & (axis_bin == ab))[0]
                if not len(positions):
                    continue
                pool = np.where((tbl_m == mb) & (tbl_a == ab))[0]
                if not len(pool):
                    pool = np.where(tbl_m == mb)[0]
                if not len(pool):
                    pool = np.arange(len(tbl))
                chosen_rows[positions] = rng.choice(pool, size=len(positions), replace=True)
        destination = indices[selected]
        sampled = tbl[chosen_rows]
        total[destination] = sampled[:,2] / _KI22_OCEAN_MASS_EARTH
        core[destination] = sampled[:,3] / _KI22_OCEAN_MASS_EARTH
        volatile[destination] = sampled[:,4] / _KI22_OCEAN_MASS_EARTH
    return out_t, out_c, out_v


def _sample_copt_water_oceans(
    m_star: np.ndarray, m_planet: np.ndarray, rng: np.random.Generator,
    params: ModelParams,
) -> np.ndarray:
    """Evolved KI22 volatile reservoir for M dwarfs, primordial prior otherwise.

    The user-facing legacy function returns a *potentially condensable* water
    inventory; it is not used as a substitute for the coherent PMS water state.
    """
    ms, mp = np.broadcast_arrays(np.asarray(m_star,dtype=float), np.asarray(m_planet,dtype=float))
    median = max(float(params.copt_water_median_oceans), 1e-30)
    sigma = max(float(params.copt_water_sigma_dex), 1e-6)
    water = 10. ** rng.normal(math.log10(median), sigma, ms.shape)
    if params.copt_water_model == 'kimura_ikoma_approx':
        # The data are used only in the M-dwarf domain; G/K/F stars retain a
        # separate total-inventory prior and explicit PMS escape calculation.
        valid = _ki22_eligible_rocky_domain(ms,mp)
        if np.any(valid):
            pseudo_a = np.interp(ms[valid], [0.1, 0.3, 0.5], [0.05,0.15,0.30])
            _, _, available = _ki22_evolved_water_state(ms[valid],mp[valid],pseudo_a,rng,params)
            water[valid] = available
    return np.maximum(water, 0.)


def _copt_required_time_gyr(params: ModelParams) -> float:
    """Minimum elapsed time needed for the selected useful-tectonics scenario."""
    if params.copt_tectonics_mode == "none":
        return 0.0
    if params.copt_tectonics_mode == "stern_delayed":
        onset_delay = float(params.copt_tectonics_onset_delay_gyr)
        if onset_delay <= 0.0:
            onset_delay = 3.5
    elif params.copt_tectonics_mode == "archean_permissive":
        onset_delay = 0.0
    elif params.copt_tectonics_mode == "manual":
        onset_delay = max(float(params.copt_tectonics_onset_delay_gyr), 0.0)
    else:
        onset_delay = 0.0
    return max(0.0, onset_delay + float(params.copt_tectonics_required_duration_gyr))


def _copt_biological_start_time(
    physical_hab_start: np.ndarray,
    copt_pass: np.ndarray,
    params: ModelParams,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return biological start times and the COPT eligibility mask.

    In pre-life mode, biology cannot begin until the configured tectonic onset
    delay plus required useful-tectonics duration has elapsed. In
    pre-civilisation mode, early life begins at HZ entry and COPT acts later as a
    habitation cap.
    """
    start = np.asarray(physical_hab_start, dtype=float).copy()
    eligible = np.ones(len(start), dtype=bool)
    if params.copt_mode == "conditional" and params.copt_stage == "pre_life":
        eligible = np.asarray(copt_pass, dtype=bool).copy()
        start += _copt_required_time_gyr(params)
    return start, eligible

_RADIOGENIC_FRACTIONS = np.array([0.37, 0.40, 0.20, 0.03], dtype=float)      # 238U, 232Th, 40K, 235U today
_RADIOGENIC_HALF_LIVES = np.array([4.468, 14.05, 1.248, 0.704], dtype=float)


@lru_cache(maxsize=8)
def _radiogenic_chemical_evolution_table(future_sfr_relative: float = 1.0,
                                        recent_sfr_fraction: float = 1.) -> Tuple[np.ndarray, np.ndarray]:
    """Isotope abundance at planet formation relative to the Solar System.

    Production of each long-lived isotope and of its stable reference element
    is taken proportional to the model star-formation history. At Galactic
    time t the radioactive/stable ratio is
    int P(t') exp(-lambda (t-t')) dt' / int P(t') dt', normalised to the
    Sun's formation epoch. Planets that formed early therefore start with
    more 40K and 235U; late-forming planets with less. Galactic infall,
    metallicity-dependent yields and r-process site variations are ignored.
    """
    dt = 0.01
    t = np.arange(dt * 0.5, T_NOW + 25.0, dt)
    lookback = T_NOW - t
    sfr = np.where(t <= T_NOW, _snaith_sfh(np.maximum(lookback, 0.0), recent_sfr_fraction),
                   recent_sfr_fraction * max(future_sfr_relative, 0.0))
    sfr = np.maximum(sfr, 1e-30)
    lam = math.log(2.0) / _RADIOGENIC_HALF_LIVES
    stable = np.cumsum(sfr) * dt
    ratios = np.empty((len(t), len(lam)))
    for i, li in enumerate(lam):
        decayed = np.zeros(len(t))
        acc = 0.0
        decay = math.exp(-li * dt)
        for j in range(len(t)):
            acc = acc * decay + sfr[j] * dt
            decayed[j] = acc
        ratios[:, i] = decayed / np.maximum(stable, 1e-300)
    sun_t = T_NOW - SUN_PRESENT_AGE_GYR
    sun = np.array([np.interp(sun_t, t, ratios[:, i]) for i in range(len(lam))])
    return t, ratios / sun[None, :]


def _radiogenic_formation_factors(formation_time_gyr, params: Optional[ModelParams] = None) -> np.ndarray:
    """Per-isotope formation abundance relative to the Solar System, shape (...,4)."""
    tf = np.asarray(formation_time_gyr, dtype=float)
    if params is not None and not params.radiogenic_galactic_evolution:
        return np.ones(tf.shape + (4,), dtype=float)
    grid, table = _radiogenic_chemical_evolution_table(
        1.0 if params is None else float(params.future_sfr_relative),
        1.0 if params is None else float(params.recent_sfr_fraction))
    safe = np.where(np.isfinite(tf), np.clip(tf, grid[0], grid[-1]), T_NOW - SUN_PRESENT_AGE_GYR)
    return np.stack([np.interp(safe, grid, table[:, i]) for i in range(table.shape[1])], axis=-1)


def _radiogenic_heat_ratio(age_gyr: np.ndarray, formation_factors: Optional[np.ndarray] = None) -> np.ndarray:
    """Long-lived mantle radiogenic heating relative to present Earth.

    ``formation_factors`` (shape (...,4) or None for Solar-System abundances)
    rescales each isotope's initial abundance for the planet's formation epoch.
    """
    age = np.asarray(age_gyr, dtype=float)
    delta = SUN_PRESENT_AGE_GYR - age[..., None]
    per_isotope = _RADIOGENIC_FRACTIONS * 2.0 ** (delta / _RADIOGENIC_HALF_LIVES)
    if formation_factors is not None:
        per_isotope = per_isotope * np.asarray(formation_factors, dtype=float)
    return np.sum(per_isotope, axis=-1)


def _korenaga_reference_state(params: ModelParams) -> Tuple[float, float, float, float]:
    """Return (eta_ref, mu_ref, Nu_ref_effective, qscale_ref) for present Earth.

    The dimensional reference is consistent with Korenaga's worked Earth case:
    the configured absolute Rayleigh number determines eta_ref, the configured
    pseudoplastic reference contrast determines gamma/mu, and the present-day
    shallow dehydration correction is applied with the published melting-depth
    and saturation scaling.
    """
    tref = max(float(params.copt_mantle_reference_temp_k), 1000.0)
    ts = 273.0
    dt = max(tref - ts, 1.0)
    alpha = max(float(params.copt_mantle_thermal_expansivity_k_inv), 1e-8)
    rho = max(float(params.copt_mantle_density_kg_m3), 100.0)
    kappa = max(float(params.copt_mantle_diffusivity_m2_s), 1e-9)
    depth = max(float(params.copt_mantle_depth_earth_m), 1e5)
    ra_ref = max(float(params.copt_mantle_reference_rayleigh), 1e3)
    eta_ref = alpha * rho * 9.80665 * dt * depth ** 3 / (kappa * ra_ref)
    e_act = max(float(params.copt_mantle_activation_energy_kj_mol), 1.0) * 1000.0
    gas_r = 8.314462618
    theta_ref = e_act * dt / (gas_r * tref ** 2)
    contrast_ref = max(float(params.copt_mantle_reference_lithosphere_contrast), 1.000001)
    gamma_ref = (math.log(contrast_ref) / max(0.327 * theta_ref, 1e-12)) ** (1.0 / 0.647)
    mu_ref = gamma_ref * alpha * dt
    rac = max(float(params.copt_mantle_critical_rayleigh), 1.0)
    nu_no_dehyd = 2.0 * (ra_ref / rac) ** (1.0 / 3.0) * contrast_ref ** (-1.0 / 3.0)
    h_ref = depth / max(nu_no_dehyd, 1e-12)
    # Dry-pyrolite initial melting pressure, Korenaga et al. (2002), GPa.
    p0_gpa = max((tref - 1423.0) / 100.0, 0.0)
    h_m = p0_gpa * 1.0e9 / (rho * 9.80665)
    deta = max(float(params.copt_mantle_dehydration_viscosity_contrast), 1.0)
    chi = max(float(params.copt_mantle_dehydration_chi), 1e-6)
    shallow = math.exp(math.log(deta) * min(1.0, h_m / max(chi * h_ref, 1e-30)))
    contrast_effective = contrast_ref * shallow
    nu_effective = 2.0 * (ra_ref / rac) ** (1.0 / 3.0) * contrast_effective ** (-1.0 / 3.0)
    qscale_ref = dt / depth * nu_effective
    return eta_ref, mu_ref, nu_effective, qscale_ref


def _mantle_rheology_state(
    m_planet: np.ndarray,
    temperature_k: np.ndarray,
    water_oceans: np.ndarray,
    params: ModelParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (convective heat-flux ratio, mobile-lid margin, absolute Ra_i).

    Implements Korenaga's dimensional pseudoplastic scaling and the published
    shallow-dehydration correction:
      Δη_L,ref = exp(0.327 gamma^0.647 theta)
      h_m = P0/(rho g),  P0[GPa] = (Tp-1423)/100
      Δη_L = Δη_L,ref * exp(ln Δη * min[1, h_m/(chi h_ref)])
      Nu = 2 (Ra_i/Ra_c)^(1/3) Δη_L^(-1/3)
      Δη_L,crit = 0.25 Ra_i^(1/2).

    Following Korenaga's hydrating-mantle example, very hot early mantle is
    treated as comparatively dry: interior viscosity is enhanced and the
    melting-induced dehydration contrast grows from unity near 1550 C to the
    present value by 1350 C.  Surface water only controls whether this hydration
    pathway is available; normal ocean-bearing planets are not continuously
    tuned by an arbitrary water sigmoid.
    """
    mp, temp, water = np.broadcast_arrays(
        np.asarray(m_planet, dtype=float), np.asarray(temperature_k, dtype=float), np.asarray(water_oceans, dtype=float)
    )
    radius = _rocky_radius_from_mass_earth(mp)
    g = 9.80665 * np.maximum(mp / np.maximum(radius ** 2, 1e-12), 1e-6)
    depth = max(float(params.copt_mantle_depth_earth_m), 1e5) * np.maximum(radius, 0.2)
    tref = max(float(params.copt_mantle_reference_temp_k), 1000.0)
    ts = 273.0
    delta_t = np.maximum(temp - ts, 20.0)
    alpha = max(float(params.copt_mantle_thermal_expansivity_k_inv), 1e-8)
    rho = max(float(params.copt_mantle_density_kg_m3), 100.0)
    kappa = max(float(params.copt_mantle_diffusivity_m2_s), 1e-9)
    e_act = max(float(params.copt_mantle_activation_energy_kj_mol), 1.0) * 1000.0
    gas_r = 8.314462618
    eta_ref, mu_ref, _, qscale_ref = _korenaga_reference_state(params)

    eta_temp = eta_ref * np.exp(np.clip((e_act / gas_r) * (1.0 / np.maximum(temp, 500.0) - 1.0 / tref), -30.0, 30.0))
    hot = max(float(params.copt_mantle_dry_transition_temp_k), tref + 1.0)
    thermal_hydration = np.clip((hot - temp) / max(hot - tref, 1.0), 0.0, 1.0)
    # Enough surface water to hydrate faults is treated as a threshold process;
    # below ~0.05 ocean the available hydration path declines smoothly.
    surface_hydration = np.clip(np.maximum(water, 0.0) / 0.05, 0.0, 1.0)
    hydration = thermal_hydration * surface_hydration
    deta_full = max(float(params.copt_mantle_dehydration_viscosity_contrast), 1.0)
    dry_viscosity_multiplier = np.exp(math.log(deta_full) * (1.0 - hydration))
    eta_i = eta_temp * dry_viscosity_multiplier
    ra_i = alpha * rho * g * delta_t * depth ** 3 / (kappa * np.maximum(eta_i, 1e-30))
    ra_i = np.maximum(ra_i, 1.0)

    # Dry surfaces increase effective friction; ocean-bearing cases retain the
    # Korenaga reference friction rather than an arbitrary continuous water law.
    mu_eff = mu_ref * (1.0 + 3.0 * (1.0 - surface_hydration))
    gamma = mu_eff / np.maximum(alpha * delta_t, 1e-12)
    theta = e_act * delta_t / (gas_r * np.maximum(temp, 500.0) ** 2)
    delta_eta_ref = np.exp(np.clip(0.327 * np.maximum(gamma, 1e-12) ** 0.647 * theta, 0.0, 30.0))

    rac = max(float(params.copt_mantle_critical_rayleigh), 1.0)
    nu_ref = 2.0 * (ra_i / rac) ** (1.0 / 3.0) * delta_eta_ref ** (-1.0 / 3.0)
    h_ref = depth / np.maximum(nu_ref, 1e-30)
    p0_gpa = np.maximum((temp - 1423.0) / 100.0, 0.0)
    h_m = p0_gpa * 1.0e9 / np.maximum(rho * g, 1e-30)
    # In the hot/dry early mantle, melting does not create the full viscosity
    # contrast; it grows as the mantle hydrates, as in Korenaga's case 2.
    deta_melt = np.exp(math.log(deta_full) * hydration)
    chi = max(float(params.copt_mantle_dehydration_chi), 1e-6)
    shallow_fraction = np.minimum(1.0, h_m / np.maximum(chi * h_ref, 1e-30))
    delta_eta_l = delta_eta_ref * np.exp(np.log(np.maximum(deta_melt, 1.0)) * shallow_fraction)

    nu = 2.0 * (ra_i / rac) ** (1.0 / 3.0) * delta_eta_l ** (-1.0 / 3.0)
    q_ratio = (delta_t / depth * nu) / max(qscale_ref, 1e-30)
    critical = 0.25 * np.sqrt(ra_i)
    mobile_margin = np.log(np.maximum(critical / np.maximum(delta_eta_l, 1e-30), 1e-30))
    return np.maximum(q_ratio, 1e-8), mobile_margin, ra_i

def _planetary_mantle_state(
    m_planet: np.ndarray,
    age_gyr: np.ndarray,
    water_oceans: Optional[np.ndarray] = None,
    params: Optional[ModelParams] = None,
    integration_steps_per_gyr: int = 24,
    m_star: Optional[np.ndarray] = None,
    a_planet: Optional[np.ndarray] = None,
    planet_eccentricity: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward-integrate mantle thermal evolution from planetary formation.

    C dT/dt = H_rad(t) + H_tide(t) - Q_conv(T, rheology). The previous
    backward integration from a forced future Earth state has been removed.
    """
    if params is None:
        params = ModelParams()
    mp, age = np.broadcast_arrays(np.asarray(m_planet, dtype=float), np.asarray(age_gyr, dtype=float))
    water = np.ones_like(mp) if water_oceans is None else np.broadcast_to(np.asarray(water_oceans, dtype=float), mp.shape)
    ms = np.ones_like(mp) if m_star is None else np.broadcast_to(np.asarray(m_star, dtype=float), mp.shape)
    aa = np.full_like(mp, np.inf) if a_planet is None else np.broadcast_to(np.asarray(a_planet, dtype=float), mp.shape)
    e0 = np.zeros_like(mp) if planet_eccentricity is None else np.broadcast_to(np.asarray(planet_eccentricity, dtype=float), mp.shape)
    shape = mp.shape
    mf, af, wf, msf, aaf, ef = (mp.ravel(), np.maximum(age.ravel(), 0.0), np.maximum(water.ravel(), 1e-8),
                                  ms.ravel(), aa.ravel(), e0.ravel())

    start_age = 0.005
    initial = max(float(params.copt_mantle_initial_temp_k), 1200.0) + 60.0 * np.log(np.maximum(mf, 0.1))
    temp = np.clip(initial, 1200.0, 2800.0)
    current_age = np.full_like(mf, start_age)
    target = np.maximum(af, start_age)
    total_delta = target - current_age
    steps_per_gyr = max(int(integration_steps_per_gyr), 4)
    base_dt = 1.0 / steps_per_gyr
    n_steps = max(1, int(math.ceil(float(np.max(total_delta)) / base_dt)))

    radius = _rocky_radius_from_mass_earth(mf)
    area_scale = np.maximum(radius ** 2, 0.05)
    heat_capacity = 7.0e27 * np.maximum(mf, 0.05)
    h_present = max(float(params.copt_mantle_present_radiogenic_tw), 0.0)
    q_present = max(float(params.copt_mantle_present_convective_tw), 1e-6)
    core_present = max(float(params.copt_mantle_core_heat_tw), 0.0)

    for _ in range(n_steps):
        # Fixed maximum time step per planet.  This makes each trajectory
        # invariant to the ages of other planets evaluated in the same vector.
        dt = np.clip(target - current_age, 0.0, base_dt)
        active = dt > 0.0
        if not np.any(active):
            break
        mid_age = current_age + 0.5 * dt
        q_conv, _, _ = _mantle_rheology_state(mf, temp, wf, params)
        h_tw = h_present * np.maximum(mf, 0.05) * _radiogenic_heat_ratio(mid_age)
        tidal_tw = _tidal_heating_power_tw(msf, mf, aaf, ef, mid_age, params)
        q_tw = q_present * area_scale * q_conv
        # A modest core contribution is retained explicitly instead of being
        # hidden in the formation-temperature calibration.  The weak mass scaling
        # keeps the Earth normalization while avoiding a zero-core thermal budget.
        core_tw = core_present * np.maximum(mf, 0.05) ** 0.7
        dtemp_dt_gyr = (h_tw + core_tw + tidal_tw - q_tw) * 1.0e12 * GYR_S / np.maximum(heat_capacity, 1e20)
        temp = np.where(active, np.clip(temp + dtemp_dt_gyr * dt, 900.0, 3000.0), temp)
        current_age = np.where(active, current_age + dt, current_age)

    q_conv, margin, _ = _mantle_rheology_state(mf, temp, wf, params)
    # All tidal power is deposited in the mantle above. It must leave through
    # q_conv, not be added a second time to the reported surface heat loss.
    return temp.reshape(shape), q_conv.reshape(shape), margin.reshape(shape)


def _planetary_internal_heat_flux_ratio(
    m_planet: np.ndarray,
    age_gyr: np.ndarray,
    water_oceans: Optional[np.ndarray] = None,
    params: Optional[ModelParams] = None,
    m_star: Optional[np.ndarray] = None,
    a_planet: Optional[np.ndarray] = None,
    planet_eccentricity: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Surface convective heat flux relative to present Earth from mantle evolution."""
    return _planetary_mantle_state(
        m_planet, age_gyr, water_oceans, params, m_star=m_star, a_planet=a_planet,
        planet_eccentricity=planet_eccentricity,
    )[1]

def _copt_mass_probability(mp: np.ndarray, params: ModelParams) -> np.ndarray:
    """Optional mass prior, independent of mass-dependent physical calculations."""
    if not params.copt_apply_mass_filter or params.copt_tectonics_mode == "none":
        return np.ones_like(mp, dtype=float)
    lo, hi = params.copt_tectonics_planet_mass_min, params.copt_tectonics_planet_mass_max
    if params.filter_mode == "hard":
        return ((mp >= lo) & (mp <= hi)).astype(float)
    return _soft_window(mp, lo, hi, params.copt_tectonics_mass_width)


def _copt_tectonics_probability(
    m_star: np.ndarray,
    m_planet: np.ndarray,
    tau_full: np.ndarray,
    params: ModelParams,
    water_oceans: Optional[np.ndarray] = None,
    planet_age_at_habitable_start: Optional[np.ndarray] = None,
    a_planet: Optional[np.ndarray] = None,
    planet_eccentricity: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Probability of retaining physically plausible useful tectonics.

    Non-manual modes combine a broad rocky-mass/rheology window, explicit
    internal-heat evolution over the configured required duration, and a mild
    hydration term. ``manual`` remains available as an explicit scenario mode.
    """
    n = len(m_planet)
    if n == 0 or params.copt_tectonics_mode == "none":
        return np.ones(n, dtype=float)

    mp = np.asarray(m_planet, dtype=float)
    tau = np.asarray(tau_full, dtype=float)
    if params.copt_tectonics_mode == "manual":
        base = np.full(n, float(np.clip(params.copt_tectonics_manual_probability, 0.0, 1.0)))
    else:
        base = np.ones(n, dtype=float)

    mass_term = _copt_mass_probability(mp, params)

    required_time = _copt_required_time_gyr(params)
    if params.filter_mode == "hard":
        duration_term = (tau >= required_time).astype(float)
    else:
        duration_term = _sigmoid((tau - required_time) / max(params.age_width, 1e-9))

    # Test the thermal state at the actual planetary ages spanning the required
    # useful-tectonics interval. HZ entry can occur long after planet formation,
    # so using time-since-HZ-entry as the thermal age would overestimate heat.
    onset = max(required_time - float(params.copt_tectonics_required_duration_gyr), 0.0)
    if planet_age_at_habitable_start is None:
        hab_start_age = np.zeros(n, dtype=float)
    else:
        hab_start_age = np.broadcast_to(
            np.asarray(planet_age_at_habitable_start, dtype=float), mp.shape
        )
    start_age = np.maximum(hab_start_age + onset, 0.0)
    end_age = np.maximum(hab_start_age + required_time, start_age)
    water = np.ones(n, dtype=float) if water_oceans is None else np.maximum(
        np.asarray(water_oceans, dtype=float), 1e-12
    )
    aa = None if a_planet is None else np.broadcast_to(np.asarray(a_planet, dtype=float), mp.shape)
    ee = None if planet_eccentricity is None else np.broadcast_to(np.asarray(planet_eccentricity, dtype=float), mp.shape)
    _, q_start, margin_start = _planetary_mantle_state(
        mp, start_age, water, params, m_star=m_star, a_planet=aa, planet_eccentricity=ee
    )
    _, q_end, margin_end = _planetary_mantle_state(
        mp, end_age, water, params, m_star=m_star, a_planet=aa, planet_eccentricity=ee
    )
    qmin = max(float(params.copt_tectonics_min_heat_flux_earth), 1e-6)
    qmax = max(float(params.copt_tectonics_max_heat_flux_earth), qmin + 1e-6)
    width = max(float(params.copt_tectonics_heat_width), 1e-4)
    if params.filter_mode == "hard":
        thermal_term = (
            (q_start <= qmax) & (q_end >= qmin)
            & (margin_start > 0.0) & (margin_end > 0.0)
        ).astype(float)
    else:
        low_term = _sigmoid((np.log(np.maximum(q_end, 1e-12)) - math.log(qmin)) / width)
        high_term = _sigmoid((math.log(qmax) - np.log(np.maximum(q_start, 1e-12))) / width)
        mobility_term = _sigmoid(margin_start / 0.35) * _sigmoid(margin_end / 0.35)
        thermal_term = low_term * high_term * mobility_term

    # Extremely dry/deep-ocean cases are already penalised by lithospheric
    # rheology above; this only prevents extrapolating the reduced model to
    # physically nonsensical surface-water inventories.
    if params.filter_mode == "hard":
        broad_water_term = ((water >= 0.01) & (water <= 100.0)).astype(float)
    else:
        logw = np.log10(water)
        broad_water_term = _sigmoid((logw - math.log10(0.01)) / 0.30) * _sigmoid(
            (math.log10(100.0) - logw) / 0.35
        )

    return np.clip(base * mass_term * duration_term * thermal_term * broad_water_term, 0.0, 1.0)

def _apply_copt_filter(
    input_mask: np.ndarray,
    m_star: np.ndarray,
    m_planet: np.ndarray,
    tau_full: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
    filter_counts: Dict[str, float],
    planet_age_at_habitable_start: Optional[np.ndarray] = None,
    surface_water_oceans: Optional[np.ndarray] = None,
    retained_o2_bar: Optional[np.ndarray] = None,
    a_planet: Optional[np.ndarray] = None,
    planet_eccentricity: Optional[np.ndarray] = None,
    suffix: str = "",
    counter_weight: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample and apply COPT to candidates already filtered as rocky HZ worlds."""
    n = len(input_mask)
    copt_pass = np.ones(n, dtype=bool)
    water_oceans = np.full(n, np.nan, dtype=float)

    if params.copt_mode != "conditional":
        return copt_pass, water_oceans

    eligible = np.asarray(input_mask, dtype=bool) & np.isfinite(tau_full) & (tau_full >= 0.1) & np.isfinite(m_planet)
    n_input = int(np.sum(eligible))
    w = float(counter_weight)
    _inc_counter(filter_counts, f"copt_input{suffix}", n_input * w)
    if n_input == 0:
        return copt_pass, water_oceans

    idx = np.where(eligible)[0]
    if params.environment_model == "coupled" and params.copt_assessment == "through_emergence":
        # Water, land and thermal history are evaluated in the environment
        # trajectory, not used here as a permanent early-time rejection.
        probability = _copt_mass_probability(m_planet[idx], params)
        if params.copt_tectonics_mode == "manual":
            probability *= params.copt_tectonics_manual_probability
        copt_pass[idx] = rng.random(n_input) < probability
        if surface_water_oceans is not None:
            water_oceans[idx] = np.asarray(surface_water_oceans)[idx]
        _inc_counter(filter_counts, f"copt_architecture_pass{suffix}", np.sum(copt_pass[idx])*w)
        return copt_pass, water_oceans
    if surface_water_oceans is None:
        water = _sample_copt_water_oceans(m_star[idx], m_planet[idx], rng, params)
    else:
        # Active model path: consume the exact post-PMS reservoir carried by the
        # planet. No second water draw is permitted for the same planet.
        water = np.maximum(np.asarray(surface_water_oceans, dtype=float)[idx], 0.0)
    lo, hi = _copt_water_bounds_oceans(m_planet[idx], params)
    p_water = _copt_log_window_probability(water, lo, hi, params)
    water_gate = rng.random(n_input) < p_water

    if planet_age_at_habitable_start is None:
        thermal_start_age = None
    else:
        thermal_start_age = np.asarray(planet_age_at_habitable_start, dtype=float)[idx]
    aa = None if a_planet is None else np.asarray(a_planet, dtype=float)[idx]
    ee = None if planet_eccentricity is None else np.asarray(planet_eccentricity, dtype=float)[idx]
    p_tect = _copt_tectonics_probability(
        m_star[idx], m_planet[idx], tau_full[idx], params,
        water_oceans=water, planet_age_at_habitable_start=thermal_start_age,
        a_planet=aa, planet_eccentricity=ee,
    )
    tect_gate = rng.random(n_input) < p_tect

    local_pass = water_gate & tect_gate
    copt_pass[idx] = local_pass
    water_oceans[idx] = water

    _inc_counter(filter_counts, f"copt_water_pass{suffix}", int(np.sum(water_gate)) * w)
    _inc_counter(filter_counts, f"copt_land_ocean_pass{suffix}", int(np.sum(water_gate)) * w)
    _inc_counter(filter_counts, f"copt_tectonics_pass{suffix}", int(np.sum(tect_gate)) * w)
    _inc_counter(filter_counts, f"copt_pass{suffix}", int(np.sum(local_pass)) * w)
    _inc_counter(filter_counts, f"copt_surface_oceans_sum{suffix}", float(np.sum(water)) * w)
    _inc_counter(filter_counts, f"copt_surface_oceans_samples{suffix}", n_input * w)
    if retained_o2_bar is not None:
        o2 = np.maximum(np.asarray(retained_o2_bar, dtype=float)[idx], 0.0)
        # Empirical Kimura-Ikoma end states do not provide an O2 atmosphere.
        # Keep those unknowns out of the diagnostic sum/count rather than
        # propagating NaN into the end-of-run report.
        _inc_counter(filter_counts, f"copt_retained_o2_bar_sum{suffix}", float(np.nansum(o2)) * w)
        _inc_counter(filter_counts, f"copt_retained_o2_samples{suffix}", int(np.sum(np.isfinite(o2))) * w)
    return copt_pass, water_oceans


def _apply_copt_hab_cap(
    hab: np.ndarray,
    copt_pass: np.ndarray,
    params: ModelParams,
    t_elapsed: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Prevent failed-COPT worlds from being counted as ACCs while keeping earlier life.

    For delayed-tectonics scenarios, this also prevents an ACC from appearing
    before the configured onset-delay plus useful-tectonics duration has elapsed.
    """
    if params.copt_mode != "conditional" or params.copt_stage != "pre_civilisation":
        return hab
    if len(hab) == 0:
        return hab
    out = np.asarray(hab, dtype=float).copy()
    fail = ~np.asarray(copt_pass, dtype=bool)
    if (t_elapsed is not None and params.copt_tectonics_mode != "none"
            and not (params.environment_model == 'coupled'
                     and params.copt_assessment == 'through_emergence')):
        elapsed = np.asarray(t_elapsed, dtype=float)
        required_time = _copt_required_time_gyr(params)
        if required_time > 0.0 and len(elapsed) == len(out):
            fail = fail | (elapsed < required_time)
    cap = min(float(params.copt_failed_hab_cap), max((v for v in [0., .5, 1., 2.] if v < params.civilisation_hab_min), default=0.))
    out[fail & (out > cap)] = cap
    return out


# ==============================================================================
# Life evolution: fast mode, full vectorised extinction mode, and serial reference
# ==============================================================================

def _draw_stage_durations(shape, rng, params):
    """Unconditioned waiting times; none of these are inferred from Earth alone."""
    if params.evolution_clock_model in {"hard_steps", "hybrid", "environmental_windows"}:
        mean = (params.bio_post_window_mean_gyr
                if params.evolution_clock_model == "environmental_windows"
                else params.tau_step_mu)
        return params.min_step_duration + rng.exponential(
            max(mean - params.min_step_duration, 0.0), shape)
    return np.maximum(params.min_step_duration,
                      rng.normal(params.tau_step_mu, params.tau_step_sigma, shape))


def _stage_finish_time(previous, ready, duration, params, clock=None, rows=None):
    """Combine intrinsic and environmental stage timing without double counting.

    In the hybrid clock, the intrinsic evolutionary waiting process and the
    environmental readiness clock run concurrently. A stage therefore completes
    when both have been satisfied: ``max(previous + duration, ready)``. The old
    formulation ``max(previous, ready) + duration`` forced a full intrinsic wait
    *after* the environmental window opened and could count the same observed
    delay twice. Environmental-windows-only mode deliberately retains its short
    post-window biological lag.
    """
    prev = np.asarray(previous, dtype=float)
    gate = np.asarray(ready, dtype=float)
    dur = np.asarray(duration, dtype=float)
    hybrid = params.evolution_clock_model == "hybrid"
    start = prev if hybrid else np.maximum(prev, gate)
    if clock is None:
        finish = start + dur
    else:
        finish = clock.advance(start, dur, np.arange(len(prev)) if rows is None else rows)
    return np.maximum(finish, gate) if hybrid else finish


def _copt_emergence_times(times, biological_start, hab_end, params):
    """One gate shared by full, fast, sampled and weighted accounting paths."""
    times = np.asarray(times, dtype=float).copy()
    if (params.copt_mode == "conditional" and params.copt_stage == "pre_civilisation"
            and not (params.environment_model == 'coupled'
                     and params.copt_assessment == 'through_emergence')):
        # The coupled history already enforces its actual earliest COPT
        # eligibility in _gate_environment_trajectory. Adding a second fixed
        # delay here would double-count geological waiting after abiogenesis.
        times = np.maximum(times, _copt_required_time_gyr(params))
    valid = np.isfinite(times) & (times >= 0.0)
    valid &= np.asarray(biological_start) + times <= np.asarray(hab_end)
    return np.where(valid, times, np.nan)


def _apply_copt_trajectory_timing(part, tau, snapshot, params):
    if (params.copt_mode != 'conditional' or params.copt_stage != 'pre_civilisation'
            or (params.environment_model == 'coupled'
                and params.copt_assessment == 'through_emergence')):
        return part
    required = _copt_required_time_gyr(params)
    original = part.first_ceti_time.copy()
    part.first_ceti_time = _copt_emergence_times(original, np.zeros(len(tau)), tau, params)
    cap = min(params.copt_failed_hab_cap,
              max((v for v in [0., .5, 1., 2.] if v < params.civilisation_hab_min), default=0.))
    late = np.isfinite(original) & (original < required)
    for h, elapsed, epoch in [(part.hab_horizon, part.t_elapsed_horizon, tau),
                               (part.hab_snapshot, part.t_elapsed_snapshot, snapshot)]:
        waiting = late & (np.asarray(epoch) < required)
        h[waiting] = np.minimum(h[waiting], cap)
        elapsed[late & ~waiting] = np.maximum(elapsed[late & ~waiting], required)
    return part


def _lifetime_integrated_survival(age, params):
    """E[min(L, age)], including the lifetime floor (Gyr)."""
    a = np.maximum(np.asarray(age, dtype=float), 0.)
    floor = max(params.t_civ_min, 0.)
    mean, sd = _lifetime_base_distribution(params)
    if sd <= 0.:
        return np.minimum(a, max(mean, floor))
    erf = np.vectorize(math.erf, otypes=[float])
    if params.lifetime_model == "lognormal":
        sigma = math.sqrt(math.log1p((sd / mean) ** 2))
        mu = math.log(mean) - .5 * sigma**2
        safe = np.maximum(a, 1e-300)
        z = (np.log(safe) - mu) / sigma
        cdf = .5 * (1. + erf(z / math.sqrt(2.)))
        partial = mean * .5 * (1. + erf((z - sigma) / math.sqrt(2.)))
        zf = (math.log(max(floor, 1e-300)) - mu) / sigma
        floor_adjust = (floor * .5 * (1. + math.erf(zf / math.sqrt(2.)))
                        - mean * .5 * (1. + math.erf((zf-sigma)/math.sqrt(2.))))
        out = partial + a * (1.-cdf) + floor_adjust
    else:
        z = (a - mean) / sd
        cdf = .5 * (1.+erf(z / math.sqrt(2.)))
        phi = np.exp(-.5*z*z) / math.sqrt(2.*math.pi)
        zf = (floor-mean)/sd
        floor_adjust = ((floor-mean)*.5*(1.+math.erf(zf/math.sqrt(2.)))
                        + sd*math.exp(-.5*zf*zf)/math.sqrt(2.*math.pi))
        out = mean*cdf - sd*phi + a*(1.-cdf) + floor_adjust
    return np.where(a <= floor, a, np.maximum(out, 0.))


def _per_item_weight(weight, n: int) -> np.ndarray:
    """Broadcast a scalar or per-history weight to length n."""
    w = np.asarray(weight, dtype=float)
    if w.ndim == 0:
        return np.full(n, float(w))
    if len(w) != n:
        raise ValueError("per-history weight length does not match the histories")
    return w


def _add_convolution_births(result, birth, hab_end, weight, params):
    width = params.alive_convolution_bin_gyr
    n = int(math.ceil(T_NOW / width))
    if result._birth_convolution_weighted is None:
        result._birth_convolution_weighted = np.zeros(n)
        result._birth_convolution_weight2 = np.zeros(n)
        result._birth_convolution_unweighted = np.zeros(n)
    age = T_NOW - np.asarray(birth, dtype=float)
    w = _per_item_weight(weight, len(age))
    # Histories whose physical environment has already ended contribute zero.
    keep = (age >= 0.) & (age <= T_NOW) & (np.asarray(hab_end) >= T_NOW)
    technological = keep & (np.asarray(birth) >= T_NOW - params.technological_phase_duration_gyr)
    if np.any(technological):
        survival = _alive_now_probability(np.asarray(birth)[technological], params)
        result._technological_survival_sum += float(np.dot(w[technological], survival))
    idx = np.minimum((age[keep]/width).astype(int), n-1)
    counts = np.bincount(idx, minlength=n)
    result._birth_convolution_weighted += np.bincount(idx, weights=w[keep], minlength=n)
    result._birth_convolution_weight2 += np.bincount(idx, weights=w[keep]**2, minlength=n)
    result._birth_convolution_unweighted += counts


def _convolution_estimate(result, params):
    """Integrate piecewise-constant birth density against exact survival.

    Resolution is explicit and fixed: it never broadens to ancient births to
    conceal poor sampling. The Poissonized MC error measures sampling noise,
    not uncertainty about physics or the number of real civilisations.
    """
    if result._birth_convolution_weighted is None:
        return 0., 0., 0.
    hist = result._birth_convolution_weighted
    edges = np.minimum(np.arange(len(hist)+1)*params.alive_convolution_bin_gyr, T_NOW)
    kernel = np.maximum(np.diff(_lifetime_integrated_survival(edges, params)), 0.) / np.diff(edges)
    value = float(np.dot(hist, kernel))
    variance = float(np.dot(result._birth_convolution_weight2, kernel**2))
    effective = value**2 / variance if variance > 0. else 0.
    return value, math.sqrt(variance), effective


def _adaptive_birth_history_estimate(result, params):
    """Estimate expected living CETIs from *eligible* historical birth intensity.

    Direct survival-counting is a rare-event estimator when mean technological
    lifetime is only ~0.00035 Gyr. Its single-cell hits cannot resolve a mean
    near a few civilizations. Instead, estimate the instantaneous eligible
    birth intensity by a one-sided, triangular lookback kernel, then integrate
    against survival: N_alive = rate_at_present * integral_0^T S(age) d(age).

    Bandwidth expands until there are >= the requested number of effectively
    independent sampled births (or the maximum lookback is reached). This
    deliberately assumes the eligible birth rate varies slowly over the chosen
    window. Without that assumption, snapshots with no young births cannot
    identify a present rate; bandwidth sensitivity and Poissonized SE are
    therefore explicit, and no fake exact-realization counts are generated.

    Accumulating counts and squared weights rather than just a binary alive
    flag reduces rare-event variance without changing the simulation's priors.
    The finite-bin kernel is integrated exactly within each histogram interval
    so that its normalization remains stable if bin width is changed.
    """
    counts = result._birth_convolution_weighted
    count2 = result._birth_convolution_weight2
    unweighted = result._birth_convolution_unweighted
    if counts is None or count2 is None or unweighted is None:
        return (float('nan'), float('nan'), 0., float('nan'), 0., 0.,
                'unresolved_missing_eligible_birth_history', None)
    counts = np.maximum(np.asarray(counts, dtype=float), 0.)
    count2 = np.maximum(np.asarray(count2, dtype=float), 0.)
    unweighted = np.maximum(np.asarray(unweighted, dtype=float), 0.)
    if not (len(counts) == len(count2) == len(unweighted)):
        raise ValueError('Eligible birth-history histogram shapes do not match')
    if len(counts) == 0:
        return (float('nan'), float('nan'), 0., float('nan'), 0., 0.,
                'unresolved_empty_eligible_birth_history', None)
    width = float(params.alive_convolution_bin_gyr)
    left = np.arange(len(counts), dtype=float) * width
    right = np.minimum(left + width, T_NOW)
    bin_size = np.maximum(right - left, 1e-30)
    maximum = min(T_NOW, max(width, float(params.alive_rate_max_window_gyr),
                              float(params.alive_rate_window_gyr)))
    initial = min(maximum, max(width, float(params.alive_rate_window_gyr)))
    target = max(1, int(params.alive_rate_min_unweighted_births))
    # A triangular kernel is 1 at the present and tapers to zero at H. Its
    # integrated exposure from 0 to H is H/2; this corrects boundary bias.
    def at_bandwidth(h):
        upper = np.maximum(np.minimum(right, h), left)
        integral = (upper-left) - (upper**2-left**2)/(2.*h)
        kernel = np.clip(integral/bin_size, 0., 1.)
        exposure = h*.5
        weighted = float(np.dot(counts, kernel))
        weighted2 = float(np.dot(count2, kernel**2))
        count = float(np.sum(unweighted[kernel > 0.]))
        effective = weighted**2/weighted2 if weighted2 > 0. else 0.
        birth_rate = weighted/exposure
        birth_se = math.sqrt(weighted2)/exposure
        return birth_rate, birth_se, effective, count

    # Lookback horizons are rounded to a finite set for deterministic results
    # with no random draws or dependence on MCR chunking/parallelization.
    windows = np.linspace(initial, maximum,
                          max(2, int(math.ceil((maximum-initial)/0.10)) + 1))
    window = float(windows[-1])
    birth_rate = birth_se = neff = count = 0.
    for candidate in windows:
        birth_rate, birth_se, neff, count = at_bandwidth(float(candidate))
        window = float(candidate)
        if neff >= target and count >= target:
            break
    if count <= 0.:
        return (float('nan'), float('nan'), 0., float('nan'), window, 0.,
                'unresolved_no_recent_eligible_births', None)
    # Exact integrated survival (post-floor lifetime distribution, finite
    # Galactic history). For ~0.35-Myr CETIs this equals the mean lifetime.
    survival_integral = float(_lifetime_integrated_survival(
        np.asarray([T_NOW]), params)[0])
    value = max(0., birth_rate * survival_integral)
    se = birth_se * survival_integral
    sensitivity = None
    if window < maximum - 1e-9:
        alternate = min(maximum, max(window + 0.5, window*1.5))
        birth_rate_alternate = at_bandwidth(alternate)[0]
        sensitivity = abs(birth_rate_alternate - birth_rate) / max(
            0.5*(abs(birth_rate_alternate)+abs(birth_rate)), 1e-30)
    method = 'adaptive_birth_history'
    if neff < target:
        method += '_low_support'
    if sensitivity is not None and sensitivity > 0.35:
        method += '_bandwidth_sensitive'
    if survival_integral > 0.10*window:
        method += '_lifetime_exceeds_local_resolution'
    return (value, se, neff, birth_rate, window, count, method, sensitivity)



def _exponential_age_moments(z: float) -> Tuple[float, float]:
    """First moment and variance of x in [0,1] under density exp(z*x).

    Series expansions avoid subtractive cancellation at z close to zero.
    """
    if abs(z) < 0.005:
        z2 = z*z
        return (0.5 + z/12. - z*z2/720. + z*z2*z2/30240.,
                1./12. - z2/240. + z2*z2/6048.)
    moment = 1./(-math.expm1(-z)) - 1./z
    variance = 1./(z*z) - 1./(4.*math.sinh(z/2.)**2)
    return moment, max(variance, 1e-12)


def _trend_survival_exposure(slope: float, params: ModelParams, max_age: float = T_NOW) -> float:
    """Integrate the fitted time-varying birth intensity against survival.

    For short-lived populations a constant-rate survival integral is exact
    to high precision; for longer lifetimes use deterministic log-age
    quadrature instead of silently assuming the rate stays constant.
    """
    characteristic = max(params.t_civ_mean, 5.*params.t_civ_std, params.t_civ_min)
    if abs(slope) * min(characteristic, max_age) < 1e-4:
        return float(_lifetime_integrated_survival([max_age], params)[0])
    lo = min(max(min(params.t_civ_min, params.t_civ_mean) * 1e-5, 1e-10), max_age * 1e-5)
    grid = np.r_[0., np.geomspace(lo, max_age, 1500)]
    surv = _alive_now_probability(T_NOW-grid, params)
    return float(np.trapezoid(np.exp(np.clip(slope*grid, -100., 100.))*surv, grid))


def _trend_adjusted_birth_history_estimate(result, params):
    """Estimate the present eligible CETI rate with an explicit age trend.

    The model for birth intensity is b(a)=b(0)*exp(beta*a), where a is
    lookback time. The slope is fitted from the conditional age distribution
    of weighted *first CETI births whose environments are still viable*.
    This is a Rao-Blackwellized **lifetime** estimator: it integrates survival
    probabilities instead of drawing 0/1 survivors. It is not a conditional
    estimator of biological emergence (which the existing simulation draws).
    Changing the birth-rate trend faster than the observation window remains
    unidentifiable from the saved history and is explicitly diagnosed.

    Return (alive, mc_se, ESS, rate, H, events, beta, method, sensitivity).
    """
    original = (result._birth_convolution_weighted,
                result._birth_convolution_weight2,
                result._birth_convolution_unweighted)
    maximum = min(T_NOW, float(params.alive_rate_max_window_gyr))
    initial = min(maximum, float(params.alive_rate_window_gyr))
    unresolved = (float('nan'), float('nan'), 0., float('nan'), maximum,
                  0., float('nan'), 'unresolved_no_eligible_birth_support', None)
    if any(x is None for x in original):
        return unresolved
    counts, counts2, unweighted = [np.asarray(a, dtype=float) for a in original]
    if counts.shape != counts2.shape or counts.shape != unweighted.shape:
        raise ValueError('Trend estimator requires equal-length age histograms')
    if counts.ndim != 1 or not len(counts):
        return unresolved
    if np.any(~np.isfinite(counts)) or np.any(~np.isfinite(counts2)) or np.any(~np.isfinite(unweighted)):
        raise ValueError('Nonfinite eligible birth histogram')
    if np.any(counts < -1e-9) or np.any(counts2 < -1e-9) or np.any(unweighted < -1e-9):
        raise ValueError('Negative eligible birth histogram')
    width = float(params.alive_convolution_bin_gyr)
    left = np.arange(len(counts), dtype=float)*width
    right = np.minimum(left + width, T_NOW)

    def at_window(h):
        extent = np.clip(np.minimum(right, h)-left, 0., width)
        fraction = extent/np.maximum(right-left, 1e-30)
        a = np.minimum(right, h)
        mid = np.where(extent > 0., 0.5*(left+a), 0.)
        w = counts*fraction
        w2 = counts2*fraction  # Poisson variance of a fraction of an interval
        u = unweighted*fraction
        total = float(np.sum(w))
        vtotal = float(np.sum(w2))
        ess = total**2/vtotal if vtotal > 0. else 0.
        support = float(np.sum(u))
        if not total > 0. or not support > 0.:
            return (float('nan'), float('nan'), ess, support, float('nan'), 'unresolved_no_recent_eligible_births')
        if ess < 4.:
            return (float('nan'), float('nan'), ess, support, float('nan'), 'unresolved_extremely_low_support')
        sample_mean = float(np.dot(w, mid))/total/h
        min_m, _ = _exponential_age_moments(-8.)
        max_m, _ = _exponential_age_moments(8.)
        if not min_m < sample_mean < max_m:
            return (float('nan'), float('nan'), ess, support, float('nan'), 'unresolved_trend_not_identifiable')
        lo, hi = -8., 8.
        for _ in range(64):
            z = (lo + hi)*0.5
            if _exponential_age_moments(z)[0] < sample_mean:
                lo = z
            else:
                hi = z
        z = (lo + hi)*0.5
        mean_age, var_age = _exponential_age_moments(z)
        exposure = h * (math.expm1(z)/z if abs(z) > 1e-8 else 1. + z/2. + z*z/6.)
        rate = total / exposure
        # Sandwich-like effective-count variance; includes extrapolation of
        # log(b(0)) jointly with the fitted slope, not only Poisson count noise.
        relative_se = math.sqrt((1. + mean_age*mean_age/var_age)/max(ess,1e-12))
        return rate, rate*relative_se, ess, support, z/h, 'trend_exponential_birth_intensity'

    target = int(params.alive_rate_min_unweighted_births)
    windows = np.linspace(initial, maximum, max(2, int(math.ceil((maximum-initial)/0.1))+1))
    H = float(windows[-1])
    fit = None
    for H_candidate in windows:
        H = float(H_candidate)
        fit = at_window(H)
        if fit[2] >= target and fit[3] >= target:
            break
    rate, rate_se, ess, count, slope, method = fit
    if not math.isfinite(rate):
        return (float('nan'), float('nan'), ess, float('nan'), H, count,
                float('nan'), method, None)
    surv = _trend_survival_exposure(slope, params)
    alive = rate*surv
    se = rate_se*surv
    if ess < target:
        method += '_low_support'
    # Use BOTH shorter and longer windows to find trends hidden by selecting
    # only a broader lookback. Changes in the fitted intercept are measured
    # relative to its own scale, not falsely treated as Monte Carlo precision.
    alternatives = [max(0.5, H*0.5), min(maximum, H*1.5)]
    relative = []
    for other in alternatives:
        if abs(other-H) < width:
            continue
        trial = at_window(other)
        if math.isfinite(trial[0]) and trial[2] >= max(8., min(target/2., ess*0.5)):
            relative.append(abs(trial[0]-rate)/max(0.5*(trial[0]+rate), 1e-30))
    sensitivity = max(relative) if relative else None
    if sensitivity is not None and sensitivity > 0.35:
        method += '_time_window_sensitive'
    if abs(slope)*max(params.t_civ_mean, params.t_civ_min) > 0.1:
        method += '_lifetime_scale_trend'
    return (float(alive), float(se), ess, float(rate), H, count,
            float(slope), method, sensitivity)

def _trend_recent_rate_diagnostic(result, params, rate: float, slope: float):
    """Independent 100-Myr check that protects against hidden abrupt changes.

    A Gyr-scale trend cannot identify the instantaneous rate if the last
    ~100 Myr contain only 0-3 sampled births. This test records that fact
    rather than presenting a smooth extrapolation as a measured current rate.
    When sufficient births exist, it detects steps missed by H-scale fits.
    """
    h = min(0.1, T_NOW)
    history = (result._birth_convolution_weighted,
               result._birth_convolution_weight2)
    if not (math.isfinite(rate) and math.isfinite(slope)) or any(v is None for v in history):
        return 0., None, 'recent_100myr_unresolved'
    width = float(params.alive_convolution_bin_gyr)
    left = np.arange(len(history[0]),dtype=float)*width
    fraction = np.clip((h-left)/width,0.,1.)
    w = float(np.dot(np.asarray(history[0],dtype=float),fraction))
    w2 = float(np.dot(np.asarray(history[1],dtype=float),fraction))
    ess = w*w/w2 if w2 > 0. else 0.
    expected_rate = rate*(math.expm1(slope*h)/(slope*h) if abs(slope*h)>1e-8 else 1.)
    ratio = w/h/max(expected_rate,1e-30)
    if ess < 8.:
        return ess, ratio, 'recent_100myr_unresolved'
    if (abs(ratio-1.) > 0.35 and
            abs(w-expected_rate*h) > 2.*math.sqrt(max(w2,1e-30))):
        return ess, ratio, 'recent_100myr_model_mismatch'
    return ess, ratio, 'recent_100myr_supported'


def _first_continuous_episode(valid, ages, start, end, minimum=0.):
    """First represented contiguous episode. No bridging of unsuitable gaps."""
    n = len(valid)
    entry = np.full(n, np.nan)
    exit_age = np.full(n, np.nan)
    for i in range(n):
        row = valid[i] & (ages >= start[i]) & (ages <= end[i])
        starts = np.flatnonzero(row & ~np.r_[False, row[:-1]])
        stops = np.flatnonzero(row & ~np.r_[row[1:], False])
        for lo, hi in zip(starts, stops):
            right = min(end[i], ages[hi+1] if hi+1 < len(ages) else end[i])
            if right - ages[lo] >= minimum:
                entry[i], exit_age[i] = ages[lo], right
                break
    return entry, exit_age


def _first_accumulated_active_duration(base_valid, active, ages, start, end, minimum=0.):
    """Earliest completion of accumulated active recycling inside one viable era.

    ``base_valid`` must remain continuously true, but ``active`` may switch on
    and off. This lets episodic-lid planets accumulate, for example, 0.5 Gyr of
    genuinely mobile/recycling intervals across multiple episodes without
    pretending that the lid was continuously mobile. The accumulation resets if
    the underlying atmosphere/water/land/thermal COPT state becomes unsuitable.
    """
    base = np.asarray(base_valid, dtype=bool)
    active = np.asarray(active, dtype=bool)
    ages = np.asarray(ages, dtype=float)
    n = len(base)
    completion = np.full(n, np.nan)
    exit_age = np.full(n, np.nan)
    required = max(float(minimum), 0.0)
    for i in range(n):
        row = base[i] & (ages >= start[i]) & (ages <= end[i])
        starts = np.flatnonzero(row & ~np.r_[False, row[:-1]])
        stops = np.flatnonzero(row & ~np.r_[row[1:], False])
        for lo, hi in zip(starts, stops):
            right = min(end[i], ages[hi + 1] if hi + 1 < len(ages) else end[i])
            if required <= 0.0:
                completion[i], exit_age[i] = ages[lo], right
                break
            accumulated = 0.0
            for j in range(lo, hi + 1):
                interval_right = min(right, ages[j + 1] if j + 1 < len(ages) else right)
                width = max(interval_right - ages[j], 0.0)
                if active[i, j] and width > 0.0:
                    need = required - accumulated
                    if width >= need:
                        completion[i] = ages[j] + need
                        exit_age[i] = right
                        break
                    accumulated += width
            if np.isfinite(completion[i]):
                break
    return completion, exit_age


def _episodic_active_duration(left, right, phase, period, duty):
    """Time in the active part of a periodic lid cycle over [left, right]."""
    on = period * duty

    def integral(t):
        cycles, remainder = np.divmod(t + phase, period)
        return cycles * on + np.minimum(remainder, on)

    return np.clip(integral(right) - integral(left), 0., right - left)


def _tectonic_eligibility_profile(ages, base, raw_heat, positive_margin, regime, phase, params):
    """Split an episodic planet's COPT grid at its actual lid transitions.

    The environment and rheological margin are fixed within a solver step.
    Heat transport and mobility switch at the physical phase boundaries, so
    partial steps count correctly even after an origin or sterilization.
    """
    if regime == 1 and params.tectonic_episode_duty < 1.:
        period = params.tectonic_episode_period_gyr
        on = period * params.tectonic_episode_duty
        starts = np.arange(math.ceil((ages[-1] + phase) / period)) * period - phase
        edges = np.concatenate((starts, starts + on))
        grid = np.union1d(ages, edges[(edges > ages[0]) & (edges < ages[-1])])
        # Use interior probes to avoid testing a rounded phase exactly at a
        # switch. The final node has no outgoing interval.
        probes = np.r_[grid[:-1] + .5 * np.diff(grid), grid[-1]]
        parent = np.searchsorted(ages, probes, side="right") - 1
        moving = (probes + phase) % period < on
        ages, base = grid, base[parent]
        raw_heat, positive_margin = raw_heat[parent], positive_margin[parent]
    else:
        moving = regime != 2
    heat = raw_heat * np.where(moving, 1., params.tectonic_stagnant_flux_factor)
    quality = (base & (heat >= params.copt_tectonics_min_heat_flux_earth)
               & (heat <= params.copt_tectonics_max_heat_flux_earth))
    if params.copt_require_mobile_lid:
        active = moving & positive_margin
        if not params.copt_allow_episodic_lid:
            quality &= active
    else:
        active = np.ones_like(quality)
    return quality, active, ages


def _copt_eligibility_windows(base, active, ages, start, end, duration):
    """All windows that can license emergence in this biological episode."""
    row = base[:-1] & (ages[1:] > start) & (ages[:-1] < end)
    starts = np.flatnonzero(row & ~np.r_[False, row[:-1]])
    stops = np.flatnonzero(row & ~np.r_[row[1:], False])
    windows = []
    for lo, hi in zip(starts, stops):
        left, right = max(start, ages[lo]), min(end, ages[hi + 1])
        if duration == 0.:
            windows.append((left, right))
            continue
        indices = np.flatnonzero(active[lo:hi + 1]) + lo
        widths = np.minimum(right, ages[indices + 1]) - np.maximum(left, ages[indices])
        elapsed = np.cumsum(widths)
        reached = np.flatnonzero(elapsed >= duration - 1e-10)
        if reached.size:
            k = reached[0]
            finish = min(right, ages[indices[k] + 1]) - max(0., elapsed[k] - duration)
            windows.append((finish, right))
    return windows


class _EmergenceWindows:
    """Row-aligned COPT intervals in physical time since biological start."""

    def __init__(self, windows, start):
        width = max((len(row) for row in windows if row is not None), default=0)
        self.starts = np.full((len(start), width), np.inf)
        self.ends = np.full_like(self.starts, -np.inf)
        for i, row in enumerate(windows):
            if row is not None and len(row):
                limits = np.asarray(row) - start[i]
                self.starts[i, :len(row)] = limits[:, 0]
                self.ends[i, :len(row)] = limits[:, 1]

    def subset(self, rows):
        out = object.__new__(type(self))
        out.starts, out.ends = self.starts[rows], self.ends[rows]
        return out

    def next_time(self, times, rows=slice(None)):
        proposed = np.maximum(np.asarray(times)[:, None], self.starts[rows])
        return np.min(np.where(proposed <= self.ends[rows], proposed, np.inf), axis=1, initial=np.inf)

    def end_at(self, times):
        times = np.asarray(times)[:, None]
        valid = np.isfinite(times) & (times >= self.starts - 1e-10) & (times <= self.ends + 1e-10)
        return np.max(np.where(valid, self.ends, -np.inf), axis=1, initial=-np.inf)


class _BiologicalClock:
    """Integrate the local evolution rate, with physical ages on a shared grid."""

    def __init__(self, ages, rates, start):
        self.ages = np.asarray(ages)
        self.cumulative = np.pad(np.cumsum(rates[:, :-1] * np.diff(ages), axis=1), ((0, 0), (1, 0)))
        self.start = np.asarray(start)

    def subset(self, rows):
        if len(rows) == len(self.start):
            return self
        out = object.__new__(type(self))
        out.ages, out.cumulative, out.start = self.ages, self.cumulative[rows], self.start[rows]
        return out

    def _work_at(self, physical_age, rows):
        age = np.clip(physical_age, self.ages[0], self.ages[-1])
        hi = np.clip(np.searchsorted(self.ages, age, side="right"), 1, len(self.ages) - 1)
        lo = hi - 1
        fraction = (age - self.ages[lo]) / (self.ages[hi] - self.ages[lo])
        left = self.cumulative[rows, lo]
        return left + fraction * (self.cumulative[rows, hi] - left)

    def work_between(self, start, end, rows):
        origin = self.start[rows]
        return self._work_at(origin + end, rows) - self._work_at(origin + start, rows)

    def work_available(self, elapsed):
        return self.work_between(0., elapsed, np.arange(len(self.start)))

    def advance(self, elapsed, duration, rows):
        """Find the first physical time at which the requested work is done."""
        start = self.start[rows]
        physical_age = start + elapsed
        target = self._work_at(physical_age, rows) + duration
        total = self.cumulative[rows, -1]
        reached = np.isfinite(elapsed) & (target <= total + 1e-12)
        target = np.minimum(target, total)
        lo = np.zeros(len(rows), dtype=int)
        hi = np.full(len(rows), len(self.ages) - 1, dtype=int)
        while np.any(hi - lo > 1):
            mid = (lo + hi) // 2
            lower = self.cumulative[rows, mid] < target
            lo = np.where(lower, mid, lo)
            hi = np.where(lower, hi, mid)
        left = self.cumulative[rows, lo]
        width = self.cumulative[rows, hi] - left
        fraction = np.divide(target - left, width, out=np.zeros_like(target), where=width > 0.)
        finish = self.ages[lo] + fraction * (self.ages[hi] - self.ages[lo]) - start
        return np.where(duration == 0., elapsed, np.where(reached, np.maximum(elapsed, finish), np.inf))


def _sample_tectonic_regimes(n, rng, params):
    codes = {"mobile": 0, "episodic": 1, "stagnant": 2}
    if params.tectonic_regime != "mixture":
        return np.full(n, codes[params.tectonic_regime], dtype=int)
    return rng.choice(3, n, p=[params.tectonic_mobile_fraction,
                               params.tectonic_episodic_fraction,
                               1.-params.tectonic_mobile_fraction-params.tectonic_episodic_fraction])


def _gate_environment_trajectory(part, environment, formation, biological_start,
                                 biological_end, snapshot, copt_pass, params, horizon=None,
                                 emergence_windows=None):
    """Apply one shared time-dependent gate before *any* CETI accounting."""
    civ_end = np.asarray(biological_end).copy()
    if environment is None:
        return part, civ_end
    if params.copt_mode != "conditional" or params.copt_assessment != "through_emergence":
        return part, civ_end
    original = part.first_ceti_time.copy()
    birth = biological_start+original
    if emergence_windows is None:
        birth = np.maximum(birth, formation + environment["earliest_ceti"])
        civ_end = np.minimum(civ_end, formation + environment["copt_end"])
    else:
        civ_end = np.minimum(civ_end, biological_start + emergence_windows.end_at(original))
    good = copt_pass & np.isfinite(birth) & (birth <= civ_end)
    part.first_ceti_time = np.where(good, birth-biological_start, np.nan)
    cap = min(params.copt_failed_hab_cap,
              max((v for v in [0., .5, 1., 2.] if v < params.civilisation_hab_min), default=0.))
    for h,elapsed,epoch in [(part.hab_horizon,part.t_elapsed_horizon,biological_end if horizon is None else horizon),
                             (part.hab_snapshot,part.t_elapsed_snapshot,biological_start+snapshot)]:
        not_yet = ~good | (epoch < birth) | (epoch > civ_end)
        h[not_yet] = np.minimum(h[not_yet],cap)
        arrived = good & ~not_yet
        elapsed[arrived] = np.maximum(elapsed[arrived],part.first_ceti_time[arrived])
    return part, np.where(np.isfinite(civ_end),civ_end,biological_start)


def _co2_linear_sensitivity_k(params: ModelParams) -> float:
    """Near-present warming per e-fold of pCO2 (K): lambda * 5.35 W/m^2."""
    return float(params.climate_co2_temperature_response_k_per_wm2 *
                 params.climate_co2_forcing_wm2_per_ln)


def _reference_background_temperature_k(
    flux_earth: np.ndarray,
    params: ModelParams,
    albedo: Optional[np.ndarray] = None,
    tau_scatter: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Grey background temperature for a 1-bar reference atmosphere."""
    a = params.climate_bond_albedo if albedo is None else np.asarray(albedo, dtype=float)
    s = 1.0 if tau_scatter is None else np.asarray(tau_scatter, dtype=float)
    teq = np.power(np.maximum(SOLAR_CONSTANT_W_M2 * np.asarray(flux_earth, dtype=float)
                              * (1. - a) / (4. * SIGMA_SB), 0.), 0.25)
    tau = params.climate_ir_optical_depth_earth * s
    return teq * np.power(1. + .75 * np.maximum(tau, 0.), 0.25)


def _co2_quadratic_coefficient(
    stellar_teff_k: Optional[np.ndarray],
    params: ModelParams,
    albedo: Optional[np.ndarray] = None,
    tau_scatter: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per-planet bar-level CO2 coefficient k (K per e-fold squared).

    Delta T(x) = s*x + k*max(x,0)^2 with x = ln(pCO2/p0). k is chosen so that
    a planet with this albedo/background opacity, a 1-bar background gas and
    pCO2 = climate_co2_max_bar is held exactly at the freezing target at the
    Kopparapu et al. (2014) maximum-greenhouse flux of its star, plus
    ``climate_reducing_gas_warming_k`` of reducing-gas warming at that CO2
    level. With that set to 0 the climate reaches exactly (neither undercuts
    nor exceeds) the CO2-H2O outer edge; with H2/CH4 it is warmer there, but
    viability stays bounded by the Kopparapu HZ window. This is a calibration
    to 1-D radiative-convective results, not an independent prediction of
    bar-level CO2 spectroscopy.
    """
    if params.climate_co2_response_model != 'kopparapu_calibrated':
        shape = np.shape(stellar_teff_k) if stellar_teff_k is not None else ()
        return np.zeros(shape, dtype=float)
    teff = (np.full(np.shape(albedo) if albedo is not None else (), 5772.)
            if stellar_teff_k is None else np.asarray(stellar_teff_k, dtype=float))
    teff = np.where(np.isfinite(teff), np.clip(teff, 2600., 7200.), 5772.)
    s_outer = _kopparapu_flux(teff, _KOPPARAPU_MAX_GREENHOUSE)
    tb_edge = _reference_background_temperature_k(s_outer, params, albedo, tau_scatter)
    target = params.climate_min_surface_temp_k + max(params.climate_freeze_regulation_margin_k, 0.)
    x_max = math.log(params.climate_co2_max_bar / params.climate_co2_reference_bar)
    if x_max <= 0.:
        return np.zeros_like(tb_edge)
    needed = target - tb_edge - _co2_linear_sensitivity_k(params) * x_max
    # Reducing-gas (H2/CH4 collision-induced) warming on top of pure CO2.
    extra = max(float(params.climate_reducing_gas_warming_k), 0.)
    return (np.maximum(needed, 0.) + extra) / (x_max * x_max)


def _co2_warming_k(log_ratio: np.ndarray, params: ModelParams, quadratic_k=0.) -> np.ndarray:
    """CO2 warming relative to p0 for x = ln(pCO2/p0)."""
    x = np.asarray(log_ratio, dtype=float)
    return _co2_linear_sensitivity_k(params) * x + np.asarray(quadratic_k, dtype=float) * np.square(np.maximum(x, 0.))


def _carbon_cycle_0d_equilibrium(
    background_temperature_k: np.ndarray,
    volcanic_activity: np.ndarray,
    exposed_land_fraction: np.ndarray,
    params: ModelParams,
    quadratic_k=None,
    stellar_teff_k: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form CO2 state from a WHAK-style weathering law.

    Outgassing Fv = Fv0*q balances weathering Fw = Fw0*land_factor
    *(pCO2/p0)**beta*exp[(T-288.15 K)/Te], T = Tb + DeltaT(x). With the
    quadratic bar-level response this is a quadratic in x (stable root form).
    If the liquid-water equilibrium lies below freezing and weathering shuts
    off on a frozen surface, CO2 accumulates until T reaches the freezing
    target (the time-mean of the limit-cycle regime) or pCO2 reaches the
    maximum greenhouse. Returns (pCO2, surface T, freeze_regulated,
    max_greenhouse_saturated). This is a reduced-order thermostat, NOT a full
    carbon cycle.
    """
    t, q, land = np.broadcast_arrays(
        np.asarray(background_temperature_k, dtype=float),
        np.asarray(volcanic_activity, dtype=float),
        np.asarray(exposed_land_fraction, dtype=float),
    )
    if quadratic_k is None:
        quadratic_k = _co2_quadratic_coefficient(
            np.full(t.shape, 5772.) if stellar_teff_k is None else stellar_teff_k, params)
    k = np.broadcast_to(np.asarray(quadratic_k, dtype=float), t.shape)
    land_factor = (params.climate_weathering_land_floor +
                   (1. - params.climate_weathering_land_floor) *
                   np.power(np.maximum(land, 0.) /
                            params.climate_weathering_land_reference,
                            params.climate_weathering_land_power))
    flux_ratio = (params.climate_co2_outgassing_reference * np.maximum(q, 0.) /
                  (params.climate_co2_weathering_reference * np.maximum(land_factor,1e-12)))
    te = params.climate_weathering_temperature_efold_k
    s = _co2_linear_sensitivity_k(params)
    b = params.climate_weathering_co2_exponent + s / te
    c = (t - 288.15) / te - np.log(np.maximum(flux_ratio, 1e-300))
    a = k / te
    x_linear = -c / b
    disc = np.sqrt(np.maximum(b * b - 4. * a * c, 0.))
    x_quad = np.divide(-2. * c, b + disc, out=x_linear.copy(), where=(b + disc) > 0.)
    x = np.where(c >= 0., x_linear, np.where(a > 1e-15, x_quad, x_linear))
    x_min = math.log(params.climate_co2_min_bar / params.climate_co2_reference_bar)
    x_max = math.log(params.climate_co2_max_bar / params.climate_co2_reference_bar)
    regulated = np.zeros(t.shape, dtype=bool)
    if params.climate_weathering_freeze_mode == 'shutoff':
        target = params.climate_min_surface_temp_k + max(params.climate_freeze_regulation_margin_k, 0.)
        warming = t + _co2_warming_k(x, params, k)
        regulated = (warming < target) & (np.maximum(q, 0.) > 0.)
        need = target - t
        root = np.where(
            need <= 0., need / max(s, 1e-12),
            np.divide(2. * need, s + np.sqrt(s * s + 4. * k * np.maximum(need, 0.)),
                      out=np.full(t.shape, np.inf), where=(s + np.sqrt(s * s + 4. * k * np.maximum(need, 0.))) > 0.))
        x = np.where(regulated, np.maximum(x, root), x)
    x = np.clip(np.where(np.isfinite(x), x, x_max), -100., 100.)
    saturated = x >= x_max
    x = np.clip(x, x_min, x_max)
    pressure = params.climate_co2_reference_bar * np.exp(x)
    surface = t + _co2_warming_k(x, params, k)
    return pressure, surface, regulated, saturated


def _snowball_albedo(stellar_teff_k, params: ModelParams) -> np.ndarray:
    """Planetary albedo of an ice-covered surface for the host star's spectrum."""
    teff = np.asarray(stellar_teff_k, dtype=float)
    teff = np.where(np.isfinite(teff), teff, 5772.)
    f = np.clip((teff - 3400.) / (5772. - 3400.), 0., 1.)
    return params.climate_ice_albedo_cool_star + f * (params.climate_ice_albedo - params.climate_ice_albedo_cool_star)


def _limit_cycle_state(
    background_temperature_k: np.ndarray,
    volcanic_activity: np.ndarray,
    exposed_land_fraction: np.ndarray,
    albedo: np.ndarray,
    params: ModelParams,
    quadratic_k,
    regulated: np.ndarray,
    n_quad: int = 24,
    ice_albedo=None,
    with_duration: bool = False,
):
    """Warm-time fraction of a snowball/thaw limit cycle with ice hysteresis.

    Let x = ln(pCO2/p0) and g(x) = ln(W/V), the log ratio of warm-surface
    weathering to outgassing (g = 0 at the liquid-water equilibrium, which is
    below freezing for a regulated world). The cycle runs between the
    refreeze point x_r (warm-albedo surface just at the freezing target) and
    the thaw point x_d (ice-albedo surface at the freezing target), with
    x_d > x_r because ice reflects more light. Frozen: CO2 rises at rate V
    (no weathering), taking dp/V. Warm: it falls at W - V. Hence
        warm fraction = I / (I + p(x_d) - p(x_r)),
        I = int_{x_r}^{x_d} p(x) dx / (exp(g(x)) - 1).
    With no hysteresis this reduces to V/W at the refreeze point. If x_d
    exceeds the maximum greenhouse the planet cannot thaw (locked).
    Returns (warm_fraction, locked, thaw_possible); non-regulated worlds get
    (1, False, True). With ``with_duration`` a fourth array gives each
    snowball phase's length in Gyr, (p_d - p_r)/V with V the absolute CO2
    supply (0 for non-regulated worlds, inf if locked). Reduced-order; Menou
    (2015), Haqq-Misra et al. (2016).
    """
    t, q, land, alb = np.broadcast_arrays(
        np.asarray(background_temperature_k, dtype=float), np.asarray(volcanic_activity, dtype=float),
        np.asarray(exposed_land_fraction, dtype=float), np.asarray(albedo, dtype=float))
    k = np.broadcast_to(np.asarray(quadratic_k, dtype=float), t.shape)
    reg = np.broadcast_to(np.asarray(regulated, dtype=bool), t.shape)
    target = params.climate_min_surface_temp_k + max(params.climate_freeze_regulation_margin_k, 0.)
    s = _co2_linear_sensitivity_k(params)
    x_max = math.log(params.climate_co2_max_bar / params.climate_co2_reference_bar)

    def root(need):
        need = np.asarray(need, dtype=float)
        rad = np.sqrt(s * s + 4. * k * np.maximum(need, 0.))
        return np.where(need <= 0., need / max(s, 1e-12), 2. * need / np.maximum(s + rad, 1e-300))

    ice_ref = float(params.climate_ice_albedo) if ice_albedo is None else np.broadcast_to(np.asarray(ice_albedo, dtype=float), t.shape)
    ice = np.maximum(ice_ref, alb)
    t_ice = t * np.power(np.maximum(1. - ice, 1e-6) / np.maximum(1. - alb, 1e-6), 0.25)
    x_r = root(target - t)
    x_d = np.maximum(root(target - t_ice), x_r)
    thaw_possible = x_d <= x_max * (1. + 1e-12)
    land_factor = (params.climate_weathering_land_floor + (1. - params.climate_weathering_land_floor) *
                   np.power(np.maximum(land, 0.) / params.climate_weathering_land_reference,
                            params.climate_weathering_land_power))
    flux_ratio = (params.climate_co2_outgassing_reference * np.maximum(q, 0.) /
                  (params.climate_co2_weathering_reference * np.maximum(land_factor, 1e-12)))
    te = params.climate_weathering_temperature_efold_k
    b = params.climate_weathering_co2_exponent + s / te
    c = (t - 288.15) / te - np.log(np.maximum(flux_ratio, 1e-300))

    def g(x):
        return b * x + (k / te) * np.square(np.maximum(x, 0.)) + c

    width = x_d - x_r
    frac = np.ones(t.shape)
    narrow = width < 1e-6
    frac = np.where(narrow, np.exp(-np.maximum(g(x_r), 0.)), frac)
    wide = ~narrow
    if np.any(wide):
        integral = np.zeros(t.shape)
        for j in range(n_quad):
            xj = x_r + (j + 0.5) / n_quad * width
            integral += np.exp(xj - x_r) / np.maximum(np.expm1(np.maximum(g(xj), 1e-12)), 1e-12)
        integral *= width / n_quad
        snow = np.expm1(width)
        frac = np.where(wide, integral / np.maximum(integral + snow, 1e-300), frac)
    locked = reg & ~thaw_possible
    frac = np.where(reg, np.where(locked, 0., np.clip(frac, 0., 1.)), 1.)
    if not with_duration:
        return frac, locked, thaw_possible
    supply = (max(float(params.climate_co2_outgassing_bar_gyr), 0.)
              * params.climate_co2_outgassing_reference * np.maximum(q, 0.))
    rise = params.climate_co2_reference_bar * (np.exp(np.minimum(x_d, 50.)) - np.exp(np.minimum(x_r, 50.)))
    snow = np.divide(np.maximum(rise, 0.), supply, out=np.full(t.shape, np.inf), where=supply > 0.)
    snow = np.where(reg, np.where(locked, np.inf, snow), 0.)
    return frac, locked, thaw_possible, snow


def _carbon_cycle_0d_target_pressure(
    background_temperature_k: np.ndarray,
    volcanic_activity: np.ndarray,
    exposed_land_fraction: np.ndarray,
    params: ModelParams,
    quadratic_k=None,
    stellar_teff_k: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Equilibrium pCO2 only (see ``_carbon_cycle_0d_equilibrium``)."""
    return _carbon_cycle_0d_equilibrium(
        background_temperature_k, volcanic_activity, exposed_land_fraction,
        params, quadratic_k=quadratic_k, stellar_teff_k=stellar_teff_k)[0]


def _rocky_metallicity_factor(feh, params: ModelParams) -> np.ndarray:
    """Relative rocky-planet occurrence versus [Fe/H] (1 at solar)."""
    z = np.asarray(feh, dtype=float)
    z = np.where(np.isfinite(z), z, 0.0)
    return np.minimum(10.0 ** (float(params.rocky_occurrence_feh_slope) * z),
                      max(float(params.rocky_occurrence_feh_max_factor), 0.0))


def _tidal_lock_time_gyr(m_star, m_planet, a_au, params: ModelParams) -> np.ndarray:
    """Spin-down time to synchronous rotation (Gladman et al. 1996)."""
    ms = np.maximum(np.asarray(m_star, dtype=float), 1e-3) * M_SUN_KG
    mp = np.maximum(np.asarray(m_planet, dtype=float), 1e-3)
    r = _rocky_radius_from_mass_earth(mp) * R_EARTH_M
    a = np.maximum(np.asarray(a_au, dtype=float), 1e-4) * AU_M
    omega = 2.0 * math.pi / (max(float(params.tidal_initial_spin_period_hr), 0.1) * 3600.0)
    inertia = 0.33 * mp * M_EARTH_KG * r * r
    t_s = (omega * a ** 6 * inertia * params.tidal_quality_factor
           / (3.0 * G_SI * ms * ms * params.tidal_love_k2 * r ** 5))
    return t_s / GYR_S


@lru_cache(maxsize=1)
def _solar_xray_surface_reference() -> float:
    one, age = np.array([1.0]), np.array([SUN_PRESENT_AGE_GYR])
    lum = float(_pms_luminosity(one, age, np.array([0.0]))[0])
    frac = float(_xuv_luminosity_fraction(one, age)[0])
    rad = float(_stellar_radius(one, age, np.array([0.0]))[0])
    return lum * frac / max(rad * rad, 1e-12)


def _stellar_wind_pressure_ratio(m_star, age_gyr, feh, a_au, params: ModelParams) -> np.ndarray:
    """Wind dynamic pressure at the planet relative to present Earth."""
    ms = np.asarray(m_star, dtype=float)
    age = np.asarray(age_gyr, dtype=float)
    z = np.zeros_like(ms) if feh is None else np.asarray(feh, dtype=float)
    lum = _pms_luminosity(ms, age, z)
    frac = _xuv_luminosity_fraction(ms, age)
    rad = np.maximum(_stellar_radius(ms, age, z), 0.05)
    surface = lum * frac / (rad * rad) / max(_solar_xray_surface_reference(), 1e-30)
    mdot = np.minimum(rad * rad * np.power(np.maximum(surface, 0.0), 1.34),
                      max(float(params.stellar_wind_mass_loss_cap), 0.0))
    return mdot / np.maximum(np.asarray(a_au, dtype=float), 1e-4) ** 2


def _cool_star_uv_life_factor(teff, params: ModelParams) -> np.ndarray:
    """Prebiotic-UV penalty on the origin probability for cool hosts."""
    t = np.asarray(teff, dtype=float)
    t = np.where(np.isfinite(t), t, 5772.0)
    ramp = np.clip((t - 3500.0) / (4400.0 - 3500.0), 0.0, 1.0)
    f = float(np.clip(params.abiogenesis_cool_star_uv_factor, 0.0, 1.0))
    return f + (1.0 - f) * ramp


@lru_cache(maxsize=256)
def _par_photon_fraction_cached(teff_rounded: float) -> float:
    """400-700 nm photons per unit bolometric energy for a blackbody."""
    h, c, kb = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    lam = np.linspace(400e-9, 700e-9, 301)
    b = (2 * h * c * c / lam ** 5) / np.expm1(h * c / (lam * kb * teff_rounded))
    photons = np.trapezoid(b * lam / (h * c), lam)
    total = SIGMA_SB * teff_rounded ** 4 / math.pi
    return float(photons / total)


def _par_photon_ratio(teff, flux_earth) -> np.ndarray:
    """PAR photon flux at the planet relative to Earth today."""
    t = np.asarray(teff, dtype=float)
    t = np.clip(np.where(np.isfinite(t), t, 5772.0), 2000.0, 12000.0)
    sun = _par_photon_fraction_cached(5772.0)
    frac = np.array([_par_photon_fraction_cached(float(round(v, -1))) for v in np.ravel(t)]).reshape(t.shape)
    return np.asarray(flux_earth, dtype=float) * frac / sun


@lru_cache(maxsize=1)
def _present_earth_xuv_w_m2() -> float:
    """Model XUV flux at present Earth (W/m^2) from the solar track itself."""
    one = np.array([1.0])
    age = np.array([SUN_PRESENT_AGE_GYR])
    lum = float(_pms_luminosity(one, age, np.array([0.0]))[0])
    return float(lum * _xuv_luminosity_fraction(one, age)[0] * SOLAR_CONSTANT_W_M2)


def _bulk_atmosphere_escape_rate_bar_gyr(xuv_w_m2, m_planet, params: ModelParams, radius=None,
                                        wind_pressure_ratio=None) -> np.ndarray:
    """Loss of the bulk (N2/background) atmosphere in equivalent bar per Gyr.

    ``xuv_threshold``: quiet ion/Jeans loss scaled linearly with XUV and
    calibrated to ``atmosphere_escape_quiet_kg_s`` at present Earth, plus
    energy-limited hydrodynamic loss above a threshold XUV
    x_c * (M/R) (escape-energy scaling), with
    bar/s = eps * (F_XUV - F_c) / (4 * 1e5 Pa * R)  [gravity cancels].
    The planet radius is used as the absorption radius, so the hydrodynamic
    term is a lower bound once blow-off begins. ``illustrative_power_law``
    reproduces the pre-v5.2.14 law (2 bar/Gyr * XUV/0.1 / R^6).
    """
    xuv = np.maximum(np.asarray(xuv_w_m2, dtype=float), 0.0)
    mp = np.asarray(m_planet, dtype=float)
    r = np.maximum(_rocky_radius_from_mass_earth(mp) if radius is None else np.asarray(radius, dtype=float), 0.1)
    if params.atmosphere_escape_model == 'illustrative_power_law':
        return (params.atmosphere_escape_bar_gyr
                * (xuv / params.atmosphere_escape_xuv_reference)
                / r ** params.atmosphere_escape_radius_power)
    x_earth = max(_present_earth_xuv_w_m2(), 1e-30)
    bar_mass_earth_kg = 4.0 * math.pi * R_EARTH_M ** 2 * 1.0e5 / 9.80665
    quiet_earth = max(params.atmosphere_escape_quiet_kg_s, 0.0) * GYR_S / bar_mass_earth_kg
    # Quiet (ion/Jeans) loss is driven by XUV ionisation and by stellar-wind
    # pickup. Both scale with activity and dilute as 1/a^2, so they are
    # blended as one driver, x^(1-g) * P^g (g = stellar_wind_escape_exponent),
    # rather than multiplied, which would count the orbital dilution twice.
    drive = xuv / x_earth
    if wind_pressure_ratio is not None:
        g = float(np.clip(params.stellar_wind_escape_exponent, 0.0, 1.0))
        drive = np.power(np.maximum(drive, 0.0), 1.0 - g) * np.power(
            np.maximum(np.asarray(wind_pressure_ratio, dtype=float), 0.0), g)
    quiet = quiet_earth * drive / r
    threshold = max(params.atmosphere_escape_hydro_threshold_xuv, 0.0) * x_earth * np.maximum(mp, 1e-3) / r
    excess = np.maximum(xuv - threshold, 0.0)
    hydro = max(params.atmosphere_escape_hydro_efficiency, 0.0) * excess * GYR_S / (4.0e5 * r * R_EARTH_M)
    return quiet + hydro


def _bridge_survivable_gaps(valid: np.ndarray, survivable: np.ndarray, ages: np.ndarray,
                            tolerance_gyr: float) -> Tuple[np.ndarray, int]:
    """Fill short non-viable runs between viable steps if every step is survivable.

    Returns the bridged mask and the number of planets with at least one
    bridged gap. Gaps at the start or end of the record are never bridged.
    """
    out = np.array(valid, dtype=bool, copy=True)
    if tolerance_gyr <= 0. or out.shape[1] < 3:
        return out, 0
    ages = np.asarray(ages, dtype=float)
    bridged_planets = 0
    candidates = np.flatnonzero(np.any(out, axis=1) & np.any(~out, axis=1))
    for i in candidates:
        row = out[i].copy()
        # Every non-viable run has exactly one start and one stop (pad with
        # True), so the pairs stay aligned when the record begins or ends
        # non-viable, as nearly every planet's does (before HZ entry).
        starts = np.flatnonzero(~row & np.r_[True, row[:-1]])
        stops = np.flatnonzero(~row & np.r_[row[1:], True])
        changed = False
        for lo, hi in zip(starts, stops):
            if lo == 0 or hi + 1 >= len(row):
                continue
            if ages[hi + 1] - ages[lo] > tolerance_gyr + 1e-9:
                continue
            if np.all(survivable[i, lo:hi + 1]):
                out[i, lo:hi + 1] = True
                changed = True
        bridged_planets += int(changed)
    return out, bridged_planets


def _sample_sterilization_boundaries(
    n: int, maximum_age_gyr: np.ndarray, rng: np.random.Generator,
    params: ModelParams, r_gal=None, z_gal=None, formation_time=None,
    r_birth_gal=None, component=None,
):
    """Draw independent catastrophic resets from the actual candidate hazard.

    The stage-independent EARLY-biosphere candidate rate is used for splits:
    the biology-dependent complex-biosphere frequency cannot be inferred before
    life has evolved. Each reset is a thinning of the Galactic-path-dependent
    hazard with p(sterilization | event). These events are NOT also drawn in
    the downstream extinction simulator (preventing double counting).
    """
    if n == 0 or params.sterilization_probability_per_event <= 0.:
        return [np.empty(0, dtype=float) for _ in range(n)], 0
    maximum_age = np.maximum(np.asarray(maximum_age_gyr, dtype=float), 0.)
    radius = np.full(n,R_SUN) if r_gal is None else np.asarray(r_gal, dtype=float)
    height = np.zeros(n) if z_gal is None else np.asarray(z_gal, dtype=float)
    formation = (np.maximum(T_NOW-maximum_age,0.) if formation_time is None
                 else np.asarray(formation_time,dtype=float))
    rate = _planetary_extinction_rate(params, complex_biosphere=False)
    expected = _reset_mean(radius,maximum_age,params,formation,height,
                           r_birth_gal=r_birth_gal,stellar_formation_time=formation,
                           component=component,planetary_rate_override=rate)
    counts = rng.poisson(expected * params.sterilization_probability_per_event)
    if np.any(counts > params.extinction_max_events):
        raise ValueError('Sterilization events exceed extinction_max_events; raise the cap, do not truncate them')
    sampled = _sample_extinction_times(counts,maximum_age,rng,params,formation,
                r_gal=radius,z_gal=height,r_birth_gal=r_birth_gal,
                stellar_formation_time=formation,component=component,
                planetary_rate_override=rate)
    return [sampled[i,:int(counts[i])] for i in range(n)], int(np.sum(counts))


def _planet_environment_history(ms, mp, aa, feh, hz_start, hz_end, initial_surface,
                                surface, oxygen, eccentricity, rng, params,
                                companion_mass=None, companion_axis=None, companion_ecc=None,
                                life_reference_probability=None,
                                galactic_radius=None, galactic_height=None,
                                stellar_formation_time=None, r_birth_gal=None,
                                component=None):
    """Exploratory reservoir model, not a STEHM or 3-D climate reproduction.

    Atmosphere/mantle/crust/escaped inventory is conserved in equivalent-bar
    units for each fixed-gravity planet. Surface+mantle water is conserved after
    the separately calculated early escape. Abiotic O2 continues to oxidize.
    The oxygenation *window* is a scenario for a living biosphere, not invented
    chemical O2 production. HZ boundaries remain the Kopparapu climate envelope.
    """
    n = len(mp)
    dt = params.environment_step_gyr
    last = float(np.max(hz_end)) if n else 0.
    ages = np.arange(int(math.ceil(last/dt))+1)*dt
    regime = _sample_tectonic_regimes(n, rng, params)
    radius = _rocky_radius_from_mass_earth(mp)
    area = radius**2
    phase = rng.uniform(0., params.tectonic_episode_period_gyr, n)
    episodic = regime == 1
    has_episodic = np.any(episodic)
    period = params.tectonic_episode_period_gyr
    duty = params.tectonic_episode_duty
    stagnant_factor = params.tectonic_stagnant_flux_factor
    capacity = (params.basin_capacity_oceans * area / np.maximum(mp/area, .05)
                * 10.**rng.normal(0., params.basin_capacity_scatter_dex, n))
    water = np.maximum(surface, 0.).copy()
    known_total = np.where(np.isfinite(initial_surface), np.maximum(initial_surface,0.), np.maximum(surface,0.))
    ki_domain = (params.copt_water_model == 'kimura_ikoma_approx') & _ki22_eligible_rocky_domain(ms,mp)
    # Physical draw: initial total = surface-before-escape + mantle; KI22:
    # columns 8/9/10 are retained total/interior/atmosphere water. Do NOT
    # multiply either inventory by 1/(1-f) and fabricate additional H2O.
    mantle_water = np.where(ki_domain, np.maximum(known_total-water,0.),
                            known_total*params.mantle_water_fraction)
    water_total = water+mantle_water
    atm = np.full(n, params.atmosphere_initial_bar)
    # CO2 is a separate trace reservoir: bulk background pressure is NOT used
    # as a substitute for pCO2 in the new radiative/weathering calculation.
    co2 = np.full(n, params.climate_co2_initial_bar, dtype=float)
    mantle_atm = np.full(n, params.atmosphere_mantle_inventory_bar)
    crust = np.zeros(n)
    escaped = np.zeros(n)
    total_atm = atm+mantle_atm
    temp = np.clip(params.copt_mantle_initial_temp_k+60.*np.log(np.maximum(mp,.1)), 1200., 2800.)
    heat_capacity = 7.e27*np.maximum(mp,.05)
    pressure_hist = np.empty((n,len(ages)))
    oxygen_pressure_hist = np.empty_like(pressure_hist)
    background_pressure_hist = np.empty_like(pressure_hist)
    carbon_pressure_hist = np.empty_like(pressure_hist)
    carbon_cycle_domain_ok = np.ones(n,dtype=bool)
    carbon_cycle_ever_unresolved = np.zeros(n,dtype=bool)
    # Freeze-regulated (limit-cycle) and maximum-greenhouse diagnostics.
    freeze_regulated_now = np.zeros(n,dtype=bool)
    # Limit-cycle state: habitable-on-average flag and snowball lock memory.
    cycle_ok_now = np.ones(n,dtype=bool)
    # Biological clock rate per step: the warm-time fraction of a limit cycle
    # (1 when not cycling). Evolution advances only while the surface is warm.
    warm_rate_now = np.ones(n)
    warm_rate_hist = np.ones((n, len(ages)))
    snowball_locked = np.zeros(n,dtype=bool)
    carbon_cycle_ever_locked = np.zeros(n,dtype=bool)
    carbon_cycle_ever_short_warm = np.zeros(n,dtype=bool)
    carbon_cycle_ever_regulated = np.zeros(n,dtype=bool)
    carbon_cycle_ever_saturated = np.zeros(n,dtype=bool)
    bulk_escape_hydro_planets = np.zeros(n,dtype=bool)
    water_hist = np.empty_like(pressure_hist)
    land_hist = np.empty_like(pressure_hist)
    raw_heat_hist = np.empty_like(pressure_hist)
    positive_margin_hist = np.empty_like(pressure_hist, dtype=bool)
    viable = np.empty_like(positive_margin_hist)
    # Same physical history with the high-O2 climate-domain gate relaxed.
    # This lets the uncertainty bracket reuse the exact same geophysical draw
    # instead of re-integrating every planet a second time.
    viable_optimistic = np.empty_like(viable)
    temp_hist = np.empty_like(pressure_hist)
    climate_proxy_viable = np.empty_like(viable)
    albedo = np.clip(params.climate_bond_albedo + rng.normal(0.,params.climate_bond_albedo_sigma,n), 0.02, 0.85)
    tau_scatter = 10. ** rng.normal(0.,params.climate_ir_optical_depth_scatter_dex,n)
    # Bar-level CO2 response calibrated per planet to its star's Kopparapu
    # maximum-greenhouse edge (recomputed as Teff evolves; see loop).
    co2_quadratic = np.zeros(n)
    # Radiogenic budget: Galactic-epoch inheritance times stellar-abundance
    # scatter. Planets without a formation epoch use Solar-System abundances.
    formation_epoch = (np.full(n, T_NOW - SUN_PRESENT_AGE_GYR) if stellar_formation_time is None
                       else np.asarray(stellar_formation_time, dtype=float))
    radiogenic_factors = _radiogenic_formation_factors(formation_epoch, params)
    if params.radiogenic_scatter_dex > 0.:
        radiogenic_factors = radiogenic_factors * (10. ** rng.normal(0., params.radiogenic_scatter_dex, n))[:, None]
    # Tidal locking time from formation (Gyr) for the atmospheric-collapse test.
    lock_time = (_tidal_lock_time_gyr(ms, mp, aa, params) if params.tidal_locking
                 else np.full(n, np.inf))
    tidally_locked_ever = np.zeros(n, dtype=bool)
    collapse_ever = np.zeros(n, dtype=bool)
    # Earth's basin fullness (1 ocean in a 1.41-ocean basin) normalises the
    # sea-level water-cycling feedback; it does not follow sampled capacity.
    fullness_earth = 1. / 1.41
    oxygen_known = np.isfinite(oxygen)
    max_thermal_clip_j = np.zeros(n)
    thermal_unresolved = np.zeros(n, dtype=bool)
    mobile_dt = np.where(regime == 0, dt, 0.)
    for j, age in enumerate(ages):
        # Average transport over the actual active and stagnant portions.
        # The rheological margin remains an additional COPT requirement.
        if has_episodic:
            mobile_dt[episodic] = _episodic_active_duration(
                age, age + dt, phase[episodic], period, duty)
        transport = stagnant_factor + (1. - stagnant_factor) * (mobile_dt / dt)
        q_raw, margin, _ = _mantle_rheology_state(mp,temp,np.maximum(water,1e-12),params)
        q = q_raw*transport
        land = np.clip(1.-water/np.maximum(capacity,1e-12), 0., 1.)
        elapsed = np.maximum(age-hz_start, 0.)
        # Missing KI22 oxygen is UNKNOWN, never silently 0 bar. Surface sinks
        # only remove a known inventory; central estimates exclude unknowns.
        o2 = np.where(oxygen_known, np.maximum(oxygen-params.pms_oxygen_surface_sink_bar_per_gyr*elapsed,0.),np.nan)
        # Total atmospheric pressure includes modeled abiotic O2. Unknown O2
        # does not become zero: only the explicitly optimistic bracket substitutes
        # an atmosphere without the unknown extra oxygen inventory.
        pressure_total = atm + np.where(oxygen_known, o2, 0.)
        if params.climate_model == 'carbon_cycle_0d':
            pressure_total = pressure_total + co2
        climate_domain_ok = oxygen_known.copy()
        if params.pms_kopparapu_max_o2_bar > 0.:
            climate_domain_ok &= o2 <= params.pms_kopparapu_max_o2_bar
        if params.climate_model in {'grey_energy_balance','carbon_cycle_0d'}:
            # A transparent reduced-order grey radiative balance. This is NOT
            # carbonate-silicate chemistry or a GCM; atmosphere inventory is a
            # bulk-pressure proxy, not an inferred CO2 partial pressure.
            pflux = _pms_luminosity(ms,np.full(n,age),feh) / np.maximum(
                aa**2*np.sqrt(1.-np.clip(eccentricity,0.,.999)**2),1e-20)
            if companion_mass is not None:
                pflux += _binary_companion_flux_earth(companion_mass,companion_axis,companion_ecc,
                                                      np.full(n,age),feh)
            teq = np.power(np.maximum(SOLAR_CONSTANT_W_M2*pflux*(1.-albedo)/(4.*SIGMA_SB),0.),0.25)
            broadened_pressure = (np.maximum(atm,0.)
                  + params.climate_o2_pressure_broadening_fraction
                  * np.where(oxygen_known, o2, 0.))
            optical_depth = (params.climate_ir_optical_depth_earth * tau_scatter
                             * np.power(broadened_pressure/max(params.atmosphere_initial_bar,1e-8),
                                        params.climate_ir_pressure_power))
            background_temp = teq * np.power(1.+.75*np.maximum(optical_depth,0.),0.25)
            if params.climate_model == 'carbon_cycle_0d':
                teff_now = _pms_teff(ms,np.full(n,age),feh)
                if params.climate_co2_response_model == 'kopparapu_calibrated':
                    co2_quadratic = _co2_quadratic_coefficient(teff_now, params, albedo, tau_scatter)
                log_co2 = np.log(np.maximum(co2,1e-30) / params.climate_co2_reference_bar)
                surface_temp = background_temp + _co2_warming_k(log_co2, params, co2_quadratic)
                in_hz = (age >= hz_start) & (age <= hz_end)
                if params.climate_co2_response_model == 'kopparapu_calibrated':
                    # The upper bound is the calibrated maximum greenhouse: a
                    # physical saturation decided by the temperature test. Only
                    # draw-down to the floor (hotter than the thermostat can
                    # regulate) remains an unresolved extrapolation.
                    carbon_cycle_domain_ok = co2 >= params.climate_co2_min_bar * (1.+1e-8)
                    carbon_cycle_ever_saturated |= (co2 >= params.climate_co2_max_bar * (1.-1e-8)) & in_hz
                else:
                    carbon_cycle_domain_ok = ((co2 >= params.climate_co2_min_bar * (1.+1e-8))
                                              & (co2 <= params.climate_co2_max_bar * (1.-1e-8)))
                climate_domain_ok &= carbon_cycle_domain_ok
                carbon_cycle_ever_unresolved |= (~carbon_cycle_domain_ok & (age <= hz_end))
                carbon_cycle_ever_regulated |= freeze_regulated_now & in_hz
            else:
                surface_temp = background_temp
            # Clausius-Clapeyron approximation for water's boiling point at
            # the bulk pressure; only applied up to 1 bar, conservatively
            # retaining the water critical/chemical-composition uncertainties.
            t_boil = 1. / np.maximum(1./373.15-np.log(np.clip(pressure_total,0.0062,220.0))/4898.,1e-6)
            t_max = np.minimum(params.climate_max_surface_temp_k,t_boil)
            temp_ok = ((surface_temp >= params.climate_min_surface_temp_k)
                       & (surface_temp <= t_max)
                       & (pressure_total >= max(params.atmosphere_min_bar,0.0062)))
            if params.climate_model == 'carbon_cycle_0d':
                if params.climate_limit_cycle_policy == 'uninhabitable':
                    temp_ok &= ~freeze_regulated_now
                elif params.climate_limit_cycle_policy == 'duty_cycle':
                    temp_ok &= cycle_ok_now
                    warm_rate_hist[:, j] = warm_rate_now
                    in_hz_now = (age >= hz_start) & (age <= hz_end)
                    carbon_cycle_ever_locked |= snowball_locked & in_hz_now
                    carbon_cycle_ever_short_warm |= freeze_regulated_now & ~cycle_ok_now & ~snowball_locked & in_hz_now
        else:
            surface_temp = np.full(n,np.nan)
            temp_ok = np.ones(n,dtype=bool)
        temp_hist[:,j] = surface_temp
        climate_proxy_viable[:,j] = temp_ok
        # Carbon-thermostat extrapolations beyond its bounded parameter domain
        # are NOT part of the high-O2 optimistic bracket. They remain unresolved
        # in both paired atmospheres; only the O2 gate is relaxed there.
        carbon_resolved = (carbon_cycle_domain_ok if params.climate_model == 'carbon_cycle_0d'
                           else np.ones(n,dtype=bool))
        locked_now = age >= lock_time
        collapse = locked_now & (pressure_total < params.tidal_lock_min_pressure_bar)
        in_hz_lock = (age >= hz_start) & (age <= hz_end)
        tidally_locked_ever |= locked_now & in_hz_lock
        collapse_ever |= collapse & in_hz_lock
        physical_viable = (~thermal_unresolved & ~collapse & (pressure_total >= params.atmosphere_min_bar)
                           & (water >= params.pms_min_surface_water_oceans)
                           & (age >= hz_start) & (age <= hz_end) & temp_ok & carbon_resolved)
        viable_optimistic[:,j] = physical_viable
        viable[:,j] = physical_viable & (climate_domain_ok | (params.pms_high_o2_mode == 'optimistic'))
        pressure_hist[:,j], water_hist[:,j], land_hist[:,j] = np.where(oxygen_known,pressure_total,np.nan), water, land
        oxygen_pressure_hist[:,j] = o2
        background_pressure_hist[:,j] = atm
        carbon_pressure_hist[:,j] = co2
        raw_heat_hist[:,j] = q_raw
        positive_margin_hist[:,j] = margin > 0.
        if j == len(ages)-1:
            break
        # Exchange amounts have exponential reservoir limits, so no timestep
        # can extract more matter than exists. Surface water exchange begins
        # only after the supplied conserved PMS state at HZ entry.
        water_dt = np.clip(age+dt-np.maximum(age,hz_start),0.,dt)
        mobile_water_dt = np.minimum(mobile_dt, water_dt)
        entering = episodic & (hz_start > age) & (hz_start < age + dt)
        if np.any(entering):
            mobile_water_dt[entering] = _episodic_active_duration(
                hz_start[entering], age + dt, phase[entering], period, duty)
        water_heat = q_raw * (mobile_water_dt + stagnant_factor * (water_dt - mobile_water_dt))
        # Sea-level feedback (Cowan & Abbot 2014): fuller basins mean higher
        # seafloor pressure, more regassing and less ridge degassing.
        kappa = max(float(params.water_sea_level_feedback_exponent), 0.)
        if kappa > 0.:
            fullness = np.clip((water/np.maximum(capacity,1e-12))/fullness_earth, 1e-3, 1e3)
            regas_scale = fullness**kappa
            degas_scale = fullness**(-kappa)
        else:
            regas_scale = degas_scale = 1.
        degas_water = mantle_water*(-np.expm1(-params.water_degassing_rate_gyr*water_heat*degas_scale))
        regas_water = water*(-np.expm1(-params.water_regassing_rate_gyr*regas_scale*mobile_water_dt))
        water += degas_water-regas_water
        mantle_water += regas_water-degas_water
        if params.climate_model == 'carbon_cycle_0d':
            # Implicit quasi-steady feedback keeps 50-Myr time steps stable
            # despite fast carbonate weathering and ocean buffering.
            target_co2, _, freeze_regulated_now, _ = _carbon_cycle_0d_equilibrium(
                background_temp, np.maximum(q, 0.), land, params, quadratic_k=co2_quadratic)
            if params.climate_limit_cycle_policy == 'duty_cycle':
                warm_fraction, locked_now, thaw_possible, snow_gyr = _limit_cycle_state(
                    background_temp, np.maximum(q, 0.), land, albedo, params,
                    co2_quadratic, freeze_regulated_now,
                    ice_albedo=_snowball_albedo(teff_now, params), with_duration=True)
                # Once ice-covered without a way to thaw, the planet stays
                # frozen until the star is bright enough to melt an icy surface.
                snowball_locked = (snowball_locked & ~thaw_possible) | locked_now
                # A cycling biosphere survives if each snowball phase is no
                # longer than the interruptions it can survive elsewhere.
                survivable_cycle = ((snow_gyr <= max(params.habitability_gap_tolerance_gyr, 0.) + 1e-12)
                                    & (warm_fraction >= params.climate_limit_cycle_min_warm_fraction)
                                    & (warm_fraction > 0.))
                cycle_ok_now = ~snowball_locked & (~freeze_regulated_now | survivable_cycle)
                frozen_rate = float(np.clip(params.climate_snowball_evolution_rate, 0., 1.))
                warm_rate_now = (np.where(freeze_regulated_now & cycle_ok_now,
                                          warm_fraction + (1. - warm_fraction) * frozen_rate, 1.)
                                 if params.climate_limit_cycle_warm_clock else np.ones(n))
            relax = -math.expm1(-dt / params.climate_carbon_relaxation_gyr)
            co2 = co2 + relax * (target_co2 - co2)
        # A rate surrogate in equivalent pressure, with explicit uncertain
        # carbon/volatile inventory. It is not an atmospheric composition solver.
        threshold = params.copt_tectonics_min_heat_flux_earth
        volcanic = (np.maximum(q_raw - threshold, 0.) * mobile_dt
                    + np.maximum(q_raw * stagnant_factor - threshold, 0.) * (dt - mobile_dt))
        degas = mantle_atm*(-np.expm1(-params.atmosphere_outgassing_rate_gyr*volcanic))
        bury = atm*(-np.expm1(-params.atmosphere_weathering_rate_gyr*(.05+.95*land)*dt))
        recycle = crust*(-np.expm1(-params.atmosphere_recycling_rate_gyr*mobile_dt))
        atm += degas-bury
        mantle_atm += recycle-degas
        crust += bury-recycle
        mid = np.full(n,age+.5*dt)
        orbit_norm = np.maximum(aa**2*np.sqrt(1.-np.clip(eccentricity,0.,.999)**2),1e-20)

        def xuv_at(t_arr):
            out = _pms_luminosity(ms,t_arr,feh)/orbit_norm*_xuv_luminosity_fraction(ms,t_arr)*SOLAR_CONSTANT_W_M2
            if companion_mass is not None:
                out = out + (_binary_companion_flux_earth(companion_mass,companion_axis,companion_ecc,t_arr,feh)
                             *_xuv_luminosity_fraction(companion_mass,t_arr)*SOLAR_CONSTANT_W_M2)
            return out

        if params.atmosphere_escape_model == 'xuv_threshold':
            # Exposure starts at disk dispersal (as in the PMS water model) and
            # the rapidly varying young-star XUV is integrated over log-spaced
            # sub-steps, so the threshold crossing does not depend on dt.
            # atmosphere_escape_bar_gyr is an overall escape scale here
            # (2.0 = nominal calibration; 0 disables escape).
            exposure_start = max(age, float(params.pms_disk_dispersal_gyr))
            exposure_end = age + dt
            potential = np.zeros(n)
            if exposure_end > exposure_start:
                n_sub = 8 if age < 1.0 else 1
                edges = (np.geomspace(exposure_start, exposure_end, n_sub + 1) if n_sub > 1
                         else np.array([exposure_start, exposure_end]))
                threshold = (params.atmosphere_escape_hydro_threshold_xuv * _present_earth_xuv_w_m2()
                             * np.maximum(mp, 1e-3) / np.maximum(radius, .1))
                for lo_t, hi_t in zip(edges[:-1], edges[1:]):
                    t_sub = np.full(n, math.sqrt(lo_t*hi_t) if lo_t > 0. else 0.5*(lo_t+hi_t))
                    x_sub = xuv_at(t_sub)
                    # While the planet is inside the runaway-greenhouse limit
                    # its upper atmosphere is steam, and the XUV energy is
                    # already spent on H/O escape by the PMS water model
                    # (_pms_escape_history). Heavy N2 is not removed at the
                    # full energy-limited rate as well: that would spend the
                    # same energy twice.
                    bol_sub = _pms_luminosity(ms, t_sub, feh) / orbit_norm
                    if companion_mass is not None:
                        bol_sub = bol_sub + _binary_companion_flux_earth(
                            companion_mass, companion_axis, companion_ecc, t_sub, feh)
                    runaway_sub = _kopparapu_runaway_flux(_pms_teff(ms, t_sub, feh), mp)
                    steam = np.isfinite(runaway_sub) & (bol_sub > runaway_sub)
                    wind = (_stellar_wind_pressure_ratio(ms, t_sub, feh, aa, params)
                            if params.stellar_wind_escape_exponent > 0. else None)
                    potential += np.where(steam, 0., _bulk_atmosphere_escape_rate_bar_gyr(
                        x_sub, mp, params, radius, wind_pressure_ratio=wind)) * (hi_t - lo_t)
                    bulk_escape_hydro_planets |= ((x_sub > threshold) & ~steam & (t_sub[0] <= hz_end)
                                                  & (params.atmosphere_escape_bar_gyr > 0.))
            potential *= params.atmosphere_escape_bar_gyr / 2.0
        else:
            potential = _bulk_atmosphere_escape_rate_bar_gyr(xuv_at(mid), mp, params, radius) * dt
        loss = np.minimum(atm,potential)
        atm -= loss
        escaped += loss
        # Same interior budget as the stand-alone thermal model. Tides appear
        # once as an input. Clipping is diagnosed, never hidden as extra flux.
        source = (params.copt_mantle_present_radiogenic_tw*np.maximum(mp,.05)*_radiogenic_heat_ratio(mid, radiogenic_factors)
                  + params.copt_mantle_core_heat_tw*np.maximum(mp,.05)**.7
                  + _tidal_heating_power_tw(ms,mp,aa,eccentricity,mid,params))
        raw = temp+(source-params.copt_mantle_present_convective_tw*area*q)*1e12*GYR_S*dt/heat_capacity
        new = np.clip(raw,900.,3000.)
        clip = np.abs(raw-new)
        relevant = age < hz_end
        max_thermal_clip_j += np.where(relevant,clip*heat_capacity,0.)
        # A clamped state has an unresolved energy budget. Do not license later
        # habitability with a temperature that the model could not integrate.
        thermal_unresolved |= relevant & (clip > 1e-8)
        temp = new
    # Environment-tied bridging of brief interruptions (see parameter notes).
    bridged_gap_planets = 0
    viable_before, optimistic_before = viable, viable_optimistic
    if params.habitability_gap_tolerance_gyr > 0.:
        in_window = (ages[None, :] >= np.asarray(hz_start)[:, None]) & (ages[None, :] <= np.asarray(hz_end)[:, None])
        not_boiling = np.where(np.isfinite(temp_hist), temp_hist <= params.climate_max_surface_temp_k, True)
        survivable = (in_window & not_boiling
                      & (water_hist >= params.pms_min_surface_water_oceans)
                      & (np.nan_to_num(pressure_hist, nan=0.) >= 0.0062))
        viable, bridged_gap_planets = _bridge_survivable_gaps(
            viable, survivable, ages, params.habitability_gap_tolerance_gyr)
        viable_optimistic, _ = _bridge_survivable_gaps(
            viable_optimistic, survivable, ages, params.habitability_gap_tolerance_gyr)
    # The biosphere survives a bridged gap but evolves during it only at the
    # refugium rate.
    gap_rate = float(np.clip(params.climate_snowball_evolution_rate, 0., 1.))
    clock_rate_hist = np.where(viable & ~viable_before, gap_rate, warm_rate_hist) if (
        params.habitability_gap_tolerance_gyr > 0.) else warm_rate_hist
    optimistic_clock_rate_hist = np.where(viable_optimistic & ~optimistic_before, gap_rate, warm_rate_hist) if (
        params.habitability_gap_tolerance_gyr > 0.) else warm_rate_hist
    sterilizations = [np.empty(0,dtype=float) for _ in range(n)]
    sterilization_count = 0
    if params.abiogenesis_restart_mode == 'after_sterilization' and params.abiogenesis_clock == 'time_hazard':
        sterilizations, sterilization_count = _sample_sterilization_boundaries(
            n, hz_end, rng, params, galactic_radius, galactic_height,
            stellar_formation_time, r_birth_gal, component)
    origin_reference = (np.full(n, float(params.f_life))
                        if life_reference_probability is None else
                        np.broadcast_to(np.asarray(life_reference_probability, dtype=float), (n,)))
    # Draw the planet-level origin variate BEFORE the episode array, whose
    # width depends on the time step; origin times are then dt-independent.
    origin_uniform = rng.random(n)
    # One shared variate per episode slot permits matched central/optimistic
    # outcomes without treating the whole planet as a single Bernoulli trial.
    episode_uniform = rng.random((n,len(ages) + max((len(t) for t in sterilizations),default=0) + 1)) if (
        params.abiogenesis_clock == 'time_hazard'
        and params.abiogenesis_restart_mode in {'independent_episodes','after_sterilization'}) else None

    def episode_timing(viability, origin_eligible):
        """Track biosphere continuity, origin exposure, and COPT separately."""
        use_copt = params.copt_mode == 'conditional' and params.copt_assessment == 'through_emergence'
        use_tectonics = use_copt and params.copt_tectonics_mode != 'none'
        quality = origin_eligible.copy()
        if use_copt:
            if params.land_model == 'basin_capacity':
                quality &= (land_hist >= params.land_fraction_min) & (land_hist <= params.land_fraction_max)
            else:
                lo, hi = _copt_water_bounds_oceans(mp, params)
                quality &= (water_hist >= lo[:, None]) & (water_hist <= hi[:, None])
        duration = max(float(params.copt_tectonics_required_duration_gyr), 0.) if use_tectonics else 0.
        onset = max(float(_copt_required_time_gyr(params)) - duration, 0.) if use_tectonics else 0.
        entry = np.full(n, np.nan)
        end = np.full(n, np.nan)
        earliest = np.full(n, np.nan)
        copt_end = np.full(n, np.nan)
        copt_windows = np.empty(n, dtype=object)
        opportunity = np.zeros(n)
        episode_count = np.zeros(n, dtype=int)
        episode_records = [[] for _ in range(n)]

        def licences(profile, left, right, born):
            if not use_copt:
                return [(born, right)]
            begin = max(left + onset, born)
            if begin >= right:
                return []
            return _copt_eligibility_windows(*profile, begin, right, duration)

        for i in range(n):
            row = viability[i] & (ages >= hz_start[i]) & (ages <= hz_end[i])
            starts = np.flatnonzero(row & ~np.r_[False, row[:-1]])
            stops = np.flatnonzero(row & ~np.r_[row[1:], False])
            episodes = []
            for lo, hi in zip(starts, stops):
                left = float(ages[lo])
                right = float(min(hz_end[i], ages[hi + 1] if hi + 1 < len(ages) else hz_end[i]))
                if right - left <= 1e-10 or right - left < params.abiogenesis_min_episode_gyr - 1e-10:
                    continue
                resets = sterilizations[i]
                breaks = [left, *resets[(resets > left + 1e-10) & (resets < right - 1e-10)], right]
                for lseg, rseg in zip(breaks[:-1], breaks[1:]):
                    # Intersect open origin intervals with exact reset boundaries.
                    indices = np.flatnonzero(origin_eligible[i, :-1] & (ages[:-1] < rseg) & (ages[1:] > lseg))
                    origin_left = np.maximum(ages[indices], lseg)
                    exposure = np.cumsum(np.minimum(ages[indices + 1], rseg) - origin_left)
                    if exposure.size and exposure[-1] > 1e-10:
                        episodes.append((lseg, rseg, origin_left, exposure))
            if not episodes:
                continue
            profile = (quality[i], quality[i], ages)
            if use_tectonics:
                profile = _tectonic_eligibility_profile(
                    ages, quality[i], raw_heat_hist[i], positive_margin_hist[i],
                    regime[i], phase[i], params)
            widths = np.array([event[3][-1] for event in episodes])
            cumulative = np.cumsum(widths)
            total = float(cumulative[-1])
            episode_count[i] = len(episodes)
            opportunity[i] = total
            p_ref = float(np.clip(origin_reference[i], 0., 1. - 1e-12))
            hazard = -math.log1p(-p_ref) / params.abiogenesis_reference_window_gyr

            def offset(u, width):
                probability = -math.expm1(-hazard * width)
                return -math.log1p(-float(u) * probability) / hazard if hazard > 1e-12 else float(u) * width

            def origin_at(event, exposed_time):
                _, _, left_edges, edges = event
                k = min(int(np.searchsorted(edges, exposed_time, side='right')), len(edges) - 1)
                return float(left_edges[k] + exposed_time - (edges[k - 1] if k else 0.))

            position = offset(origin_uniform[i], total) if params.abiogenesis_clock == 'time_hazard' else 0.
            slot = min(int(np.searchsorted(cumulative, position, side='right')), len(episodes) - 1)
            event = episodes[slot]
            origin = origin_at(event, position - (cumulative[slot - 1] if slot else 0.))
            entry[i], end[i] = origin, event[1]
            windows = licences(profile, event[0], event[1], origin)
            copt_windows[i] = windows
            if windows:
                earliest[i], copt_end[i] = windows[0]
            if episode_uniform is not None:
                for slot, event in enumerate(episodes):
                    left, right = event[:2]
                    born = origin_at(event, offset(episode_uniform[i, slot], widths[slot]))
                    windows = licences(profile, left, right, born)
                    low, high = windows[0] if windows else (np.nan, np.nan)
                    episode_records[i].append((born, right, low, high, widths[slot], windows))

        width = max((len(events) for events in episode_records), default=0)
        keys = ('entry', 'end', 'earliest_ceti', 'copt_end', 'opportunity_duration_gyr', 'copt_windows')
        candidates = {name: np.full((n, width), np.nan) for name in keys[:-1]}
        candidates['copt_windows'] = np.empty((n, width), dtype=object)
        for i, events in enumerate(episode_records):
            for k, event in enumerate(events):
                for name, value in zip(keys, event):
                    candidates[name][i, k] = value
        candidates['counts'] = episode_count if episode_uniform is not None else np.zeros(n, dtype=int)
        return entry, end, earliest, copt_end, opportunity, episode_count, candidates, copt_windows

    (entry, end, earliest_ceti, g1, total_opportunity, viable_episodes,
     episode_candidates, copt_windows) = episode_timing(viable, viable_before)
    (optimistic_entry, optimistic_end, optimistic_earliest_ceti, optimistic_copt_end,
     optimistic_opportunity, optimistic_episodes,
     optimistic_episode_candidates, optimistic_copt_windows) = episode_timing(viable_optimistic, optimistic_before)
    ready = np.zeros((n,params.n_steps))
    if params.evolution_clock_model in {"environmental_windows", "hybrid"}:
        oxygen_delay = (params.bio_oxygenation_delay_gyr
                       * 10.**rng.normal(0.,params.bio_oxygenation_scatter_dex,n))
        if params.photosynthesis_par_delay_exponent > 0.:
            ref_age = np.maximum(np.asarray(hz_start, dtype=float), 0.) + 1.0
            ref_flux = _pms_luminosity(ms, ref_age, feh) / np.maximum(
                aa**2*np.sqrt(1.-np.clip(eccentricity,0.,.999)**2), 1e-20)
            # Relative to Earth at the same age: the 2.4-Gyr delay is calibrated
            # to Earth's own history, so Earth itself must get a factor of 1.
            one = np.ones(n)
            earth_par = _par_photon_ratio(_pms_teff(one, ref_age, np.zeros(n)),
                                          _pms_luminosity(one, ref_age, np.zeros(n)))
            par = _par_photon_ratio(_pms_teff(ms, ref_age, feh), ref_flux) / np.maximum(earth_par, 1e-12)
            oxygen_delay = oxygen_delay * np.clip(
                np.power(np.maximum(par, 1e-6), -params.photosynthesis_par_delay_exponent), 0.25, 20.)
        # Environmental windows for eukaryotic/animal/advanced stages. The
        # exact times are hypotheses and sampled in the outer uncertainty loop.
        fractions = np.linspace(0.,1.,params.n_steps)
        for k,f in enumerate(fractions):
            if k:
                ready[:,k] = oxygen_delay*f+params.bio_oxygenation_rise_gyr*f*f
    # Keep the exported snapshots instantaneous. Duration and reservoir
    # calculations above use the intervals between snapshots.
    heat_hist = raw_heat_hist
    mobile_hist = positive_margin_hist
    mobile_hist[regime == 2] = False
    heat_hist[regime == 2] *= stagnant_factor
    if has_episodic:
        moving = (ages + phase[episodic, None]) % period < period * duty
        mobile_hist[episodic] &= moving
        heat_hist[episodic] *= np.where(moving, 1., stagnant_factor)
    return dict(ages=ages, viable=viable, viable_optimistic=viable_optimistic,
                pressure=pressure_hist, background_pressure=background_pressure_hist,
                co2_pressure=carbon_pressure_hist,
                oxygen_pressure=oxygen_pressure_hist,
                surface_temperature_proxy=temp_hist,
                climate_proxy_viable=climate_proxy_viable,
                water=water_hist, land=land_hist,
                heat=heat_hist, mobile=mobile_hist, regime=regime,
                entry=entry,end=end,earliest_ceti=earliest_ceti,copt_end=g1,
                opportunity_duration_gyr=total_opportunity,episode_count=viable_episodes,
                episode_candidates=episode_candidates,
                optimistic_episode_candidates=optimistic_episode_candidates,
                optimistic_opportunity_duration_gyr=optimistic_opportunity,
                sterilization_split_events=sterilization_count,
                carbon_cycle_unresolved_planets=int(np.sum(carbon_cycle_ever_unresolved)),
                bridged_gap_planets=int(bridged_gap_planets),
                tidally_locked_planets=int(np.sum(tidally_locked_ever)),
                tidal_collapse_planets=int(np.sum(collapse_ever)),
                carbon_cycle_freeze_regulated_planets=int(np.sum(carbon_cycle_ever_regulated)),
                carbon_cycle_snowball_locked_planets=int(np.sum(carbon_cycle_ever_locked)),
                carbon_cycle_short_warm_phase_planets=int(np.sum(carbon_cycle_ever_short_warm)),
                carbon_cycle_max_greenhouse_planets=int(np.sum(carbon_cycle_ever_saturated)),
                bulk_escape_hydrodynamic_planets=int(np.sum(bulk_escape_hydro_planets)),
                optimistic_episode_count=optimistic_episodes,
                optimistic_entry=optimistic_entry, optimistic_end=optimistic_end,
                optimistic_earliest_ceti=optimistic_earliest_ceti,
                optimistic_copt_end=optimistic_copt_end, stage_ready=ready,
                clock_rates=clock_rate_hist, optimistic_clock_rates=optimistic_clock_rate_hist,
                copt_windows=copt_windows, optimistic_copt_windows=optimistic_copt_windows,
                water_budget_error=float(np.max(np.abs(water+mantle_water-water_total),initial=0.)),
                atmosphere_budget_error=float(np.max(np.abs(atm+mantle_atm+crust+escaped-total_atm),initial=0.)),
                thermal_clipping_j=float(np.sum(max_thermal_clip_j)),
                thermal_unresolved=thermal_unresolved)


def _galactic_hazard_epoch_scale(galactic_time_gyr: np.ndarray, params: ModelParams) -> np.ndarray:
    """Relative transient-hazard intensity from the model star-formation history."""
    t = np.asarray(galactic_time_gyr, dtype=float)
    recent = params.recent_sfr_fraction
    lookback = T_NOW - t
    sfr = np.where(
        t <= T_NOW,
        _snaith_sfh(np.maximum(lookback, 0.0), recent),
        recent * max(float(params.future_sfr_relative), 0.0),
    )
    relative_sfr = sfr / max(recent, 1e-12)
    floor = float(np.clip(params.galactic_hazard_floor, 0.0, 1.0))
    weight = float(np.clip(params.galactic_hazard_sfr_weight, 0.0, 1.0))
    # A non-SFR floor represents delayed/background channels (e.g. SNe Ia),
    # while the weighted term follows short-lived massive-star/GRB activity.
    return np.clip(floor + (1.0 - floor) * ((1.0 - weight) + weight * relative_sfr), 0.05, 8.0)


def _stellar_guiding_position_at_time(
    r_now: np.ndarray,
    z_now: np.ndarray,
    galactic_time_gyr: np.ndarray,
    r_birth: Optional[np.ndarray] = None,
    stellar_formation_time: Optional[np.ndarray] = None,
    component: Optional[np.ndarray] = None,
    params: Optional[ModelParams] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Diffusive guiding-centre bridge plus vertical disk oscillation.

    Radial churning is represented by an 8-mode Karhunen-Loeve expansion of a
    Brownian bridge conditioned on the sampled birth and present guiding radii.
    Deterministic hashes generate independent normal coefficients per star, so
    the trajectory is reproducible without storing an orbit history.  This is a
    diffusion model rather than the former two-sine wiggle.  Disk stars also
    oscillate repeatedly through the plane with an age-growing vertical action.
    """
    if params is None:
        params = ModelParams()
    r0, z0, tt = np.broadcast_arrays(
        np.asarray(r_now, dtype=float), np.asarray(z_now, dtype=float), np.asarray(galactic_time_gyr, dtype=float)
    )
    if r_birth is None or stellar_formation_time is None:
        return r0, z0
    rb = np.broadcast_to(np.asarray(r_birth, dtype=float), r0.shape)
    tf = np.broadcast_to(np.asarray(stellar_formation_time, dtype=float), r0.shape)
    age_now = np.maximum(T_NOW - tf, 1e-9)
    elapsed = np.maximum(tt - tf, 0.0)
    frac = np.clip(elapsed / age_now, 0.0, 1.0)

    linear = rb + frac * (r0 - rb) if params.include_radial_migration else r0
    sigma_now = max(float(params.radial_migration_sigma_kpc_sqrt_gyr), 0.0) * np.sqrt(age_now)
    bridge_fraction = (max(float(params.galactic_migration_bridge_fraction), 0.0)
                       if params.include_radial_migration else 0.0)

    def hash_uniform(seed: np.ndarray) -> np.ndarray:
        x = np.sin(seed) * 43758.5453123
        return np.clip(x - np.floor(x), 1e-12, 1.0 - 1e-12)

    # Brownian bridge KL representation: B(f)=sqrt(2) sum Z_n sin(n*pi*f)/(n*pi).
    # Its variance is f(1-f); the factor 2 makes the midpoint RMS equal the
    # configured diffusion amplitude times bridge_fraction.
    bridge = np.zeros_like(frac)
    first_normal = np.zeros_like(frac)
    for k in range(1, 9):
        base = 12.9898 * rb + 78.233 * r0 + 37.719 * tf + 19.19 * k
        u1 = hash_uniform(base)
        u2 = hash_uniform(base + 41.123 + 7.77 * k)
        zk = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
        if k == 1:
            first_normal = zk
        bridge += np.sqrt(2.0) * zk * np.sin(np.pi * k * frac) / (np.pi * k)
    if component is None:
        comp = np.zeros(r0.shape, dtype=int)
    else:
        comp = np.broadcast_to(np.asarray(component, dtype=int), r0.shape)
    disk = (comp == 0) | (comp == 1)
    rr = linear + 2.0 * bridge_fraction * sigma_now * bridge
    # Reflect intermediate disk excursions instead of holding stars at a
    # boundary. Include the two actual endpoint radii in the interval, even
    # for stars born inside the inner migration limit. Bulge and halo stars
    # have no disk churning, either at the endpoints or along the path.
    inner = np.minimum(np.minimum(rb, r0), _MIGRATION_R_MIN)
    width = _MIGRATION_R_MAX - inner
    outside = (rr < inner) | (rr > _MIGRATION_R_MAX)
    if np.any(outside):
        folded = np.remainder(rr - inner, 2.0 * width)
        rr = np.where(outside, inner + np.minimum(folded, 2.0 * width - folded), rr)
    rr = np.where(disk & (tt < T_NOW), rr, r0)

    # The local vertical period lengthens modestly toward the outer disk as the
    # restoring density falls.  The phase is conditioned so z(T_NOW)=z_now.
    base_period = max(float(params.galactic_vertical_period_gyr), 1e-4)
    period = base_period * np.sqrt(np.clip(r0 / R_SUN, 0.35, 3.0))
    omega = 2.0 * np.pi / np.maximum(period, 1e-5)
    amp_floor = np.where(comp == 1, 0.9, 0.10 + 0.035 * np.sqrt(np.maximum(age_now, 0.0)))
    amp_now = np.maximum(np.abs(z0), amp_floor)
    ratio = np.clip(z0 / np.maximum(amp_now, 1e-12), -1.0, 1.0)
    phase_now = np.arcsin(ratio)
    phase_now = np.where(first_normal < 0.0, np.pi - phase_now, phase_now)
    amp_age = amp_now * np.sqrt(np.clip(elapsed / age_now, 0.02, 1.0))
    phase_t = phase_now + omega * (tt - T_NOW)
    zz_disk = amp_age * np.sin(phase_t)
    zz = np.where(disk, zz_disk, z0)
    return rr, zz

def _galactic_hazard_rate_at_time(
    r_now: np.ndarray,
    z_now: np.ndarray,
    galactic_time_gyr: np.ndarray,
    params: ModelParams,
    r_birth: Optional[np.ndarray] = None,
    stellar_formation_time: Optional[np.ndarray] = None,
    component: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Instantaneous extinction-event rate along the sampled stellar trajectory."""
    rr, zz = _stellar_guiding_position_at_time(
        r_now, z_now, galactic_time_gyr,
        r_birth=r_birth,
        stellar_formation_time=stellar_formation_time,
        component=component,
        params=params,
    )
    radial = np.exp(-(rr - R_SUN) / R_SUN)
    h = max(float(params.galactic_hazard_vertical_scale_kpc), 1e-4)
    vertical = np.exp(-np.abs(zz) / h)
    gal_fraction = float(np.clip(params.galactic_extinction_fraction, 0.0, 1.0))
    rate = float(params.extinction_rate_earth) * gal_fraction * radial * vertical
    if params.galactic_hazard_time_dependence:
        rate = rate * _galactic_hazard_epoch_scale(np.asarray(galactic_time_gyr, dtype=float), params)
    return np.clip(rate, 0.0, 50.0)


def _planetary_extinction_rate(params: ModelParams, complex_biosphere: bool = False) -> float:
    """Planet-local part of the extinction rate at the Solar neighbourhood.

    The Galactic contribution keeps the absolute normalization implied by
    ``extinction_rate_earth * galactic_extinction_fraction``.  The complex-life
    rate therefore raises only the planet-local mass-extinction component, so a
    Phanerozoic calibration does not also manufacture extra GRB/SN events.
    """
    # Preserve the long-standing master-disable convention used by validation
    # runs and controlled experiments: extinction_rate_earth=0 disables both
    # early and complex ordinary extinction processes.
    if float(params.extinction_rate_earth) <= 0.0:
        return 0.0
    gal_solar = float(params.extinction_rate_earth) * float(
        np.clip(params.galactic_extinction_fraction, 0.0, 1.0)
    )
    target_total = (
        float(params.extinction_complex_rate_earth)
        if complex_biosphere
        else float(params.extinction_rate_earth)
    )
    return max(target_total - gal_solar, 0.0)


def _reset_mean(
    r_gal: np.ndarray,
    tau_max: np.ndarray,
    params: ModelParams,
    galactic_start_time: Optional[np.ndarray] = None,
    z_gal: Optional[np.ndarray] = None,
    r_birth_gal: Optional[np.ndarray] = None,
    stellar_formation_time: Optional[np.ndarray] = None,
    component: Optional[np.ndarray] = None,
    planetary_rate_override: Optional[float] = None,
) -> np.ndarray:
    """Expected extinction events integrated over Galactic epoch and stellar path."""
    r, tau = np.broadcast_arrays(np.asarray(r_gal, dtype=float), np.asarray(tau_max, dtype=float))
    tau = np.maximum(tau, 0.0)
    z = np.zeros_like(r) if z_gal is None else np.broadcast_to(np.asarray(z_gal, dtype=float), r.shape)
    start_t = None if galactic_start_time is None else np.broadcast_to(np.asarray(galactic_start_time, dtype=float), r.shape)

    path_requested = r_birth_gal is not None and stellar_formation_time is not None
    gal_fraction = float(np.clip(params.galactic_extinction_fraction, 0.0, 1.0))
    planetary_rate = (
        _planetary_extinction_rate(params, complex_biosphere=False)
        if planetary_rate_override is None
        else max(float(planetary_rate_override), 0.0)
    )
    if start_t is None and not path_requested and not params.galactic_hazard_time_dependence:
        radial = np.exp(-(r - R_SUN) / R_SUN)
        h = max(float(params.galactic_hazard_vertical_scale_kpc), 1e-4)
        vertical = np.exp(-np.abs(z) / h)
        galactic_rate = float(params.extinction_rate_earth) * gal_fraction * radial * vertical
        return np.clip(planetary_rate + galactic_rate, 0.0, 50.0) * tau

    if start_t is None:
        # Habitable time is planet elapsed time.  In the absence of an explicit
        # Galactic start epoch, align its end to the present as the least biased
        # path-aware fallback.
        start_t = np.maximum(T_NOW - tau, 0.0)

    rb = None if r_birth_gal is None else np.broadcast_to(np.asarray(r_birth_gal, dtype=float), r.shape)
    tf = None if stellar_formation_time is None else np.broadcast_to(np.asarray(stellar_formation_time, dtype=float), r.shape)
    comp = None if component is None else np.broadcast_to(np.asarray(component, dtype=int), r.shape)
    n_quad = max(int(params.galactic_hazard_trajectory_bins), 8)
    mean_rate = np.zeros_like(tau)
    for j in range(n_quad):
        frac = (j + 0.5) / n_quad
        tt = start_t + frac * tau
        mean_rate += _galactic_hazard_rate_at_time(
            r, z, tt, params,
            r_birth=rb,
            stellar_formation_time=tf,
            component=comp,
        )
    mean_rate /= n_quad
    return (planetary_rate + mean_rate) * tau


def _sample_extinction_times(
    n_ext: np.ndarray,
    tau_max: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
    galactic_start_time: Optional[np.ndarray],
    r_gal: Optional[np.ndarray] = None,
    z_gal: Optional[np.ndarray] = None,
    r_birth_gal: Optional[np.ndarray] = None,
    stellar_formation_time: Optional[np.ndarray] = None,
    component: Optional[np.ndarray] = None,
    planetary_rate_override: Optional[float] = None,
) -> np.ndarray:
    """Sample event times from the non-stationary path-dependent hazard rate."""
    n = len(n_ext)
    max_ext = int(np.max(n_ext)) if n else 0
    if max_ext == 0:
        return np.empty((n, 0), dtype=float)
    event_rank = np.arange(max_ext)[None, :]
    event_mask = event_rank < n_ext[:, None]
    tau = np.asarray(tau_max, dtype=float)
    use_path = r_gal is not None
    if ((not params.galactic_hazard_time_dependence) and not use_path):
        times = rng.random((n, max_ext)) * tau[:, None]
        times = np.where(event_mask, times, np.inf)
        times.sort(axis=1)
        return times

    if galactic_start_time is None:
        start_t = np.maximum(T_NOW - tau, 0.0)
    else:
        start_t = np.asarray(galactic_start_time, dtype=float)
    bins = max(int(params.galactic_hazard_trajectory_bins), 8)
    profile = np.empty((n, bins), dtype=float)
    gal_fraction = float(np.clip(params.galactic_extinction_fraction, 0.0, 1.0))
    planetary_rate = (
        _planetary_extinction_rate(params, complex_biosphere=False)
        if planetary_rate_override is None
        else max(float(planetary_rate_override), 0.0)
    )
    if use_path:
        rr = np.asarray(r_gal, dtype=float)
        zz = np.zeros(n, dtype=float) if z_gal is None else np.asarray(z_gal, dtype=float)
        rb = None if r_birth_gal is None else np.asarray(r_birth_gal, dtype=float)
        tf = None if stellar_formation_time is None else np.asarray(stellar_formation_time, dtype=float)
        comp = None if component is None else np.asarray(component, dtype=int)
        for b in range(bins):
            frac = (b + 0.5) / bins
            tt = start_t + frac * tau
            profile[:, b] = planetary_rate + _galactic_hazard_rate_at_time(
                rr, zz, tt, params,
                r_birth=rb,
                stellar_formation_time=tf,
                component=comp,
            )
    else:
        for b in range(bins):
            frac = (b + 0.5) / bins
            epoch = _galactic_hazard_epoch_scale(start_t + frac * tau, params)
            profile[:, b] = planetary_rate + float(params.extinction_rate_earth) * gal_fraction * epoch
    cdf = np.cumsum(profile, axis=1)
    cdf /= np.maximum(cdf[:, -1:], 1e-30)
    times = np.full((n, max_ext), np.inf, dtype=float)
    for e in range(max_ext):
        active = event_mask[:, e]
        if not np.any(active):
            continue
        u = rng.random(n)
        bidx = np.sum(u[:, None] > cdf, axis=1)
        bidx = np.clip(bidx, 0, bins - 1)
        jitter = rng.random(n)
        frac = (bidx + jitter) / bins
        times[active, e] = frac[active] * tau[active]
    times.sort(axis=1)
    return times

def _hab_from_steps_general(steps_done: np.ndarray, alive: np.ndarray, n_steps: int) -> np.ndarray:
    """Map completed hard steps to the configured habitation categories."""
    done = np.asarray(steps_done, dtype=int)
    alive_arr = np.asarray(alive, dtype=bool)
    if n_steps <= 0:
        return np.zeros_like(done, dtype=float)

    hab = np.zeros_like(done, dtype=float)
    complete = done >= n_steps
    hab[complete] = 4.0
    incomplete = ~complete & (done > 0)
    if n_steps == 1:
        hab[incomplete] = 0.5
    else:
        microbial_max = max(1, int(np.floor(0.25 * n_steps)))
        animal_max = max(microbial_max + 1, int(np.floor(0.75 * n_steps)))
        hab[incomplete & (done <= microbial_max)] = 0.5
        hab[incomplete & (done > microbial_max) & (done <= animal_max)] = 1.0
        hab[incomplete & (done > animal_max)] = 2.0
    return np.where(alive_arr, hab, 0.0)


def _steps_required_for_hab_threshold(n_steps: int, threshold: float) -> int:
    """Earliest completed-step count whose habitation reaches ``threshold``."""
    if threshold <= 0.0:
        return 0
    for completed in range(0, max(int(n_steps), 0) + 1):
        hab = float(
            _hab_from_steps_general(
                np.array([completed], dtype=int),
                np.array([True], dtype=bool),
                int(n_steps),
            )[0]
        )
        if hab >= threshold:
            return completed
    return int(n_steps) + 1


def _log_normal_cdf(z: np.ndarray) -> np.ndarray:
    """log Phi(z) without underflow (asymptotic expansion for z < -30)."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    far = z < -30.0
    erfc = np.frompyfunc(math.erfc, 1, 1)
    if np.any(~far):
        val = 0.5 * np.asarray(erfc(-z[~far] / math.sqrt(2.0)), dtype=float)
        out[~far] = np.log(np.maximum(val, 1e-300))
    if np.any(far):
        zf = z[far]
        out[far] = -0.5 * zf * zf - np.log(-zf) - 0.5 * math.log(2.0 * math.pi)
    return out


def _life_importance_draw(life_probability: np.ndarray, rng: np.random.Generator,
                          params: ModelParams) -> Tuple[np.ndarray, np.ndarray]:
    """Draw life origins with a boosted probability and return (alive, weight).

    One uniform per history, exactly as the unweighted draw, so the random
    stream is unchanged; when p >= the floor the draw and weight are identical
    to the plain Bernoulli (weight 1).
    """
    p = np.clip(np.asarray(life_probability, dtype=float), 0.0, 1.0)
    u = rng.random(len(p))
    if not params.importance_sampling:
        return u <= p, np.ones(len(p))
    floor = float(np.clip(params.importance_life_min_probability, 0.0, 1.0))
    q = np.where(p > 0.0, np.maximum(p, floor), 0.0)
    alive = u <= q
    weight = np.ones(len(p))
    boosted = q > p
    if np.any(boosted):
        w_alive = p / np.maximum(q, 1e-300)
        w_dead = (1.0 - p) / np.maximum(1.0 - q, 1e-300)
        weight = np.where(boosted, np.where(alive, w_alive, w_dead), 1.0)
    return alive, weight


def _stage_importance_proposal(tau_max: np.ndarray, target_steps: int, params: ModelParams,
                               stage_ready_times: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Per-history faster stage-wait scale, or None when no tilt is needed.

    Exponential clocks: excess-wait mean m' = available/(n+1), where the
    available time is the history's window minus the fixed minimum stage
    durations, so a tilted history typically completes inside its window.
    Gaussian (legacy_normal) clock: mean shifted to window/(n+1). A tilt is
    used only where it is faster than the model (m' < m).
    """
    if not params.importance_sampling or target_steps <= 0:
        return None
    frac = float(np.clip(params.importance_stage_tilt_fraction, 0.0, 1.0))
    if frac <= 0.0:
        return None
    tau = np.maximum(np.asarray(tau_max, dtype=float), 0.0)
    n = int(target_steps)
    if params.evolution_clock_model in {"hard_steps", "hybrid"}:
        m = max(params.tau_step_mu - params.min_step_duration, 0.0)
        if m <= 0.0:
            return None
        avail = tau - n * params.min_step_duration
        proposal = np.where(avail > 0.0, np.clip(avail / (n + 1.0), 1e-3 * m, m), m)
    elif params.evolution_clock_model == "legacy_normal":
        if params.tau_step_sigma <= 0.0:
            return None
        m = float(params.tau_step_mu)
        proposal = np.minimum(m, np.maximum(tau / (n + 1.0), params.min_step_duration))
    else:
        return None  # environmental_windows: short post-window lags, not rare
    if not np.any(proposal < m * (1.0 - 1e-9)):
        return None
    return proposal


def _stage_draw_with_proposal(shape, rng: np.random.Generator, params: ModelParams,
                              scale_rows: Optional[np.ndarray]) -> np.ndarray:
    """Stage waits with a per-row mean (model mean where scale_rows is None)."""
    if scale_rows is None:
        return _draw_stage_durations(shape, rng, params)
    rows = np.asarray(scale_rows, dtype=float).reshape(-1, *([1] * (len(shape) - 1)))
    if params.evolution_clock_model in {"hard_steps", "hybrid"}:
        return params.min_step_duration + rng.standard_exponential(shape) * rows
    return np.maximum(params.min_step_duration, rows + params.tau_step_sigma * rng.standard_normal(shape))


def _stage_log_likelihood_ratio(x: np.ndarray, proposal: np.ndarray, params: ModelParams) -> np.ndarray:
    """log p(x)/q(x) for one stage wait under the model (p) and tilt (q)."""
    x = np.asarray(x, dtype=float)
    prop = np.asarray(proposal, dtype=float)
    if params.evolution_clock_model in {"hard_steps", "hybrid"}:
        m = max(params.tau_step_mu - params.min_step_duration, 1e-300)
        e = np.maximum(x - params.min_step_duration, 0.0)
        return np.log(prop / m) - e * (1.0 / m - 1.0 / np.maximum(prop, 1e-300))
    mu, sd, lo = float(params.tau_step_mu), float(params.tau_step_sigma), float(params.min_step_duration)
    clamped = x <= lo * (1.0 + 1e-12)
    out = -((x - mu) ** 2 - (x - prop) ** 2) / (2.0 * sd * sd)
    if np.any(clamped):
        cp = _log_normal_cdf(np.full(int(np.sum(clamped)), (lo - mu) / sd))
        cq = _log_normal_cdf((lo - np.broadcast_to(prop, x.shape)[clamped]) / sd)
        out = np.where(clamped, 0.0, out)
        out[clamped] = cp - cq
    return out


class _StageImportance:
    """Mixture-proposal bookkeeping for one vector of biological histories."""

    def __init__(self, tau_max, alive, target_steps, rng, params, stage_ready_times=None,
                 stretch=None, biological_clock=None):
        self.params = params
        n = len(np.asarray(tau_max))
        self.loglr = np.zeros(n)
        # Warm-time clock: physical wait = biological wait * stretch (>= 1).
        # Draws, the tilt and the likelihood ratio all work in biological time.
        self.stretch = (np.ones(n) if stretch is None
                        else np.maximum(np.asarray(stretch, dtype=float).reshape(n), 1.0))
        available = (biological_clock.work_available(tau_max) if biological_clock is not None
                     else np.asarray(tau_max, dtype=float) / self.stretch)
        self.proposal = _stage_importance_proposal(available, target_steps, params, stage_ready_times)
        self.scale_rows = None
        if self.proposal is None:
            return
        frac = float(np.clip(params.importance_stage_tilt_fraction, 0.0, 1.0))
        model_scale = (max(params.tau_step_mu - params.min_step_duration, 0.0)
                       if params.evolution_clock_model in {"hard_steps", "hybrid"} else float(params.tau_step_mu))
        tilted = (rng.random(n) < frac) & np.asarray(alive, dtype=bool)
        self.scale_rows = np.where(tilted, self.proposal, model_scale)

    @property
    def active(self) -> bool:
        return self.proposal is not None

    def draw(self, shape, rng, rows=None):
        stretch = self.stretch if rows is None else self.stretch[rows]
        if not self.active:
            out = _draw_stage_durations(shape, rng, self.params)
        else:
            scale = self.scale_rows if rows is None else self.scale_rows[rows]
            out = _stage_draw_with_proposal(shape, rng, self.params, scale)
        if np.ndim(out) >= 1 and len(stretch) == np.shape(out)[0]:
            out = out * stretch.reshape(-1, *([1] * (np.ndim(out) - 1)))
        return out

    def observe(self, rows, x):
        """Add the likelihood-ratio factor of stage waits that have started."""
        if not self.active:
            return
        rows = np.asarray(rows)
        if rows.dtype == bool:
            rows = np.flatnonzero(rows)
        if len(rows) == 0:
            return
        biological = np.asarray(x, dtype=float) / self.stretch[rows]
        self.loglr[rows] += _stage_log_likelihood_ratio(biological, self.proposal[rows], self.params)

    def weight(self) -> np.ndarray:
        if not self.active:
            return np.ones(len(self.loglr))
        frac = float(np.clip(self.params.importance_stage_tilt_fraction, 0.0, 1.0))
        # w = p / ((1-b) p + b q) evaluated in log space for stability.
        log_w = self.loglr - np.logaddexp(math.log(max(1.0 - frac, 1e-300)) + self.loglr, math.log(frac))
        return np.exp(log_w)


def _without_importance_sampling(params: ModelParams) -> ModelParams:
    """Copy for code paths that compare unweighted samples (serial checks)."""
    if not params.importance_sampling:
        return params
    p = copy.copy(params)
    p.importance_sampling = False
    return p


def _extinction_complex_onset_steps(params: ModelParams) -> int:
    """Completed stages after which Phanerozoic-style extinctions apply."""
    configured = int(params.extinction_complex_onset_steps)
    if configured < 0:
        return max(int(params.n_steps) - 1, 1)
    return configured


def _collapse_rollback_target(steps_done: np.ndarray, params: ModelParams) -> np.ndarray:
    """Completed-stage count retained after a non-sterilizing collapse."""
    done = np.asarray(steps_done, dtype=int)
    if params.extinction_reset_mode == 'full_reset':
        return np.zeros_like(done)
    lost = max(int(params.extinction_rollback_steps), 0)
    floor = max(int(params.extinction_rollback_floor_steps), 0)
    return np.maximum(done - lost, np.minimum(done, floor))


def _progress_state(
    alive: np.ndarray,
    hab_marker: np.ndarray,
    steps_done: np.ndarray,
    last_step_time: np.ndarray,
    success_time: np.ndarray,
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return habitation and elapsed-time state from an in-progress trajectory."""
    alive_arr = np.asarray(alive, dtype=bool)
    marker = np.asarray(hab_marker, dtype=float)
    success = np.isfinite(success_time)
    sterilised = marker == -1.0
    unfinished = alive_arr & ~success & ~sterilised

    hab = np.zeros(len(alive_arr), dtype=float)
    elapsed = np.zeros(len(alive_arr), dtype=float)
    hab[sterilised] = -1.0
    elapsed[sterilised] = marker[sterilised] * 0.0 + np.asarray(last_step_time, dtype=float)[sterilised]
    hab[success] = 4.0
    elapsed[success] = np.asarray(success_time, dtype=float)[success]
    if np.any(unfinished):
        hab[unfinished] = _hab_from_steps_general(
            np.asarray(steps_done, dtype=int)[unfinished],
            np.ones(int(np.sum(unfinished)), dtype=bool),
            n_steps,
        )
        elapsed[unfinished] = np.asarray(last_step_time, dtype=float)[unfinished]
    return hab, elapsed


def _evolve_life_trajectory_fast(
    tau_max_arr: np.ndarray,
    r_gal_arr: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
    snapshot_tau_arr: Optional[np.ndarray] = None,
    step_limit: Optional[int] = None,
    stage_ready_times: Optional[np.ndarray] = None,
    emergence_floor: Optional[np.ndarray] = None,
    life_probability_arr: Optional[np.ndarray] = None,
    clock_stretch: Optional[np.ndarray] = None,
    biological_clock: Optional[_BiologicalClock] = None,
    emergence_windows: Optional[_EmergenceWindows] = None,
) -> LifeEvolutionResult:
    """Fast hard-step model evaluated from one history at horizon and snapshot."""
    tau_max = np.asarray(tau_max_arr, dtype=float)
    n = len(tau_max)
    snapshot = (
        np.full(n, np.nan, dtype=float)
        if snapshot_tau_arr is None
        else np.asarray(snapshot_tau_arr, dtype=float)
    )
    if len(snapshot) != n:
        raise ValueError("snapshot_tau_arr must match tau_max_arr length")
    snapshot_valid = np.isfinite(snapshot) & (snapshot >= 0.0) & (snapshot <= tau_max)
    if n == 0:
        empty = np.array([], dtype=float)
        return LifeEvolutionResult(empty, empty, empty, empty, empty, np.array([], dtype=bool))

    target_steps = params.n_steps if step_limit is None else int(np.clip(step_limit, 0, params.n_steps))
    life_probability = (
        np.full(n, params.f_life, dtype=float)
        if life_probability_arr is None
        else np.asarray(life_probability_arr, dtype=float)
    )
    if len(life_probability) != n:
        raise ValueError("life_probability_arr must match tau_max_arr length")
    life_probability = np.clip(life_probability, 0.0, 1.0)
    alive, life_weight = _life_importance_draw(life_probability, rng, params)
    possible = (tau_max > 0.0) & (target_steps > 0)
    alive &= possible
    life_weight = np.where(possible, life_weight, 1.0)
    if target_steps <= 0:
        zeros = np.zeros(n, dtype=float)
        return LifeEvolutionResult(zeros, zeros, zeros.copy(), zeros.copy(), np.full(n, np.nan), snapshot_valid)

    stage_is = _StageImportance(tau_max, alive, target_steps, rng, params, stage_ready_times,
                                stretch=clock_stretch, biological_clock=biological_clock)
    steps = stage_is.draw((n, target_steps), rng)
    ready = np.zeros((n, target_steps)) if stage_ready_times is None else np.asarray(stage_ready_times)[:, :target_steps]
    cumulative = np.zeros_like(steps)
    threshold = _steps_required_for_hab_threshold(params.n_steps, params.civilisation_hab_min)
    for k in range(target_steps):
        previous = cumulative[:, k - 1] if k else np.zeros(n)
        finish = _stage_finish_time(previous, ready[:, k], steps[:, k], params, biological_clock)
        if k + 1 == threshold:
            if emergence_floor is not None:
                finish = np.maximum(finish, emergence_floor)
            if emergence_windows is not None:
                finish = emergence_windows.next_time(finish)
        cumulative[:, k] = finish
    horizon_done = np.sum(cumulative <= tau_max[:, None], axis=1)
    if stage_is.active:
        # Stages that started inside the window (completed ones plus the one in
        # progress) carry likelihood-ratio factors; later draws are unobserved.
        for k in range(target_steps):
            started = alive & (horizon_done >= k)
            stage_is.observe(started, steps[started, k])
    horizon_idx = np.clip(horizon_done - 1, 0, target_steps - 1)
    horizon_elapsed = np.where(
        horizon_done > 0,
        cumulative[np.arange(n), horizon_idx],
        0.0,
    )
    hab_horizon = _hab_from_steps_general(horizon_done, alive, params.n_steps)
    horizon_elapsed = np.where(alive, horizon_elapsed, 0.0)

    hab_snapshot = np.zeros(n, dtype=float)
    elapsed_snapshot = np.zeros(n, dtype=float)
    if np.any(snapshot_valid):
        snap_done = np.sum(cumulative <= snapshot[:, None], axis=1)
        snap_idx = np.clip(snap_done - 1, 0, target_steps - 1)
        snap_elapsed = np.where(
            snap_done > 0,
            cumulative[np.arange(n), snap_idx],
            0.0,
        )
        hab_snapshot[snapshot_valid] = _hab_from_steps_general(
            snap_done[snapshot_valid], alive[snapshot_valid], params.n_steps
        )
        elapsed_snapshot[snapshot_valid] = np.where(
            alive[snapshot_valid], snap_elapsed[snapshot_valid], 0.0
        )

    required = threshold
    first_ceti = np.full(n, np.nan, dtype=float)
    if required == 0:
        crossing = np.zeros(n) if emergence_windows is None else emergence_windows.next_time(np.zeros(n))
        crossed = alive & (crossing <= tau_max)
        first_ceti[crossed] = crossing[crossed]
    elif required <= target_steps:
        crossing = cumulative[:, required - 1]
        crossed = alive & (crossing <= tau_max)
        first_ceti[crossed] = crossing[crossed]

    return LifeEvolutionResult(
        hab_horizon.astype(float),
        horizon_elapsed.astype(float),
        hab_snapshot.astype(float),
        elapsed_snapshot.astype(float),
        first_ceti,
        snapshot_valid,
        life_weight * stage_is.weight(),
    )


def _evolve_life_batch_fast(
    tau_max_arr: np.ndarray,
    r_gal_arr: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
    step_limit: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    params = _without_importance_sampling(params)
    result = _evolve_life_trajectory_fast(
        tau_max_arr, r_gal_arr, rng, params, snapshot_tau_arr=None, step_limit=step_limit
    )
    return result.hab_horizon, result.t_elapsed_horizon


def _draw_extinction_severities(
    shape,
    rng: np.random.Generator,
    params: ModelParams,
    complex_biosphere: bool = True,
) -> np.ndarray:
    """Draw bounded, non-sterilising ecological severities.

    Big-Five species-loss fractions are used only once an animal/complex
    biosphere exists. Earlier biospheres use a separate, milder functional-loss
    prior because applying Phanerozoic species percentages to microbial worlds
    is not physically meaningful.
    """
    if complex_biosphere and params.use_earth_extinctions:
        mean = rng.choice(EARTH_EXTINCTION_SEVERITIES_DEFAULT, size=shape)
    elif complex_biosphere:
        mean = np.full(shape, 0.5, dtype=float)
    else:
        mean = np.full(shape, float(np.clip(params.extinction_early_severity_mean, 0.0, 1.0)), dtype=float)
    concentration = max(float(params.extinction_beta_concentration), 2.0)
    noise_scale = max(float(params.extinction_noise), 1e-6) / 0.05
    concentration = max(2.0, concentration / max(noise_scale ** 2, 1e-6))
    alpha = np.maximum(mean * concentration, 1e-6)
    beta = np.maximum((1.0 - mean) * concentration, 1e-6)
    return np.clip(rng.beta(alpha, beta), 0.0, 1.0 - 1e-12)


def _recover_biodiversity(biodiv: np.ndarray, dt: np.ndarray, params: ModelParams) -> np.ndarray:
    """Logistic recovery toward carrying capacity 1.0."""
    needs_recovery = (biodiv > 0.0) & (biodiv < 1.0) & (dt > 0.0)
    if not np.any(needs_recovery):
        return biodiv
    out = biodiv.copy()
    b0 = np.clip(out[needs_recovery], 1e-12, 1.0)
    out[needs_recovery] = 1.0 / (
        1.0 + (1.0 / b0 - 1.0) * np.exp(-params.recovery_rate * dt[needs_recovery])
    )
    return out



def _extinction_progress_delay_gyr(biodiv_after: np.ndarray, params: ModelParams) -> np.ndarray:
    """Pause evolutionary hard-step progress until ecological recovery.

    The delay is not an independent fitted penalty: it is the exact time for the
    existing logistic biodiversity model to recover from ``biodiv_after`` to the
    configured recovery target. Thus extinction severity and the already
    configured recovery rate determine the evolutionary setback continuously.
    """
    b = np.clip(np.asarray(biodiv_after, dtype=float), 1e-12, 1.0 - 1e-12)
    target = float(np.clip(params.extinction_progress_recovery_target, 1e-6, 1.0 - 1e-6))
    rate = max(float(params.recovery_rate), 1e-12)
    delay = np.zeros_like(b)
    need = b < target
    if np.any(need):
        bn = b[need]
        ratio = target * (1.0 - bn) / np.maximum(bn * (1.0 - target), 1e-30)
        delay[need] = np.maximum(np.log(np.maximum(ratio, 1.0)) / rate, 0.0)
    return delay


class _EvolutionRecovery:
    """Track remaining biological work while extinction recovery uses physical time.

    Omitted clocks advance at unit rate. The same pause and readiness rules
    apply whether or not a different planet needs a variable-rate clock.
    """

    def __init__(self, clock, params, n_rows=None):
        self.clock = clock
        self.hybrid = params.evolution_clock_model == "hybrid"
        self.resume_at = np.zeros(len(clock.start) if clock is not None else n_rows)
        self.remaining = np.zeros_like(self.resume_at)
        self.readiness = np.zeros_like(self.resume_at)

    def begin(self, previous, ready, duration, rows):
        self.resume_at[rows] = previous if self.hybrid else np.maximum(previous, ready)
        self.remaining[rows] = duration
        self.readiness[rows] = ready
        return self._finish(rows)

    def setback(self, event, delay, factor, rows):
        resume = self.resume_at[rows]
        worked = (np.maximum(event - resume, 0.) if self.clock is None else
                  self.clock.work_between(resume, np.maximum(event, resume), rows))
        self.remaining[rows] = np.maximum(0., self.remaining[rows] - worked) * factor
        self.resume_at[rows] = np.maximum(resume, event + delay)
        return self._finish(rows)

    def _finish(self, rows):
        start, work = self.resume_at[rows], self.remaining[rows]
        finish = start + work if self.clock is None else self.clock.advance(start, work, rows)
        return np.maximum(finish, self.readiness[rows]) if self.hybrid else finish


def _complete_steps_until(
    t_limit: np.ndarray,
    tau_max: np.ndarray,
    active: np.ndarray,
    steps_done: np.ndarray,
    next_step_finish: np.ndarray,
    steps: np.ndarray,
    last_step_time: np.ndarray,
    success_time: np.ndarray,
    first_ceti_time: np.ndarray,
    params: ModelParams,
    step_limit: Optional[int] = None,
    stage_ready_times: Optional[np.ndarray] = None,
    emergence_floor: Optional[np.ndarray] = None,
    stage_is: Optional["_StageImportance"] = None,
    recovery: Optional[_EvolutionRecovery] = None,
    emergence_windows: Optional[_EmergenceWindows] = None,
) -> np.ndarray:
    """Advance hard steps and retain the first configured CETI crossing."""
    target_steps = params.n_steps if step_limit is None else int(np.clip(step_limit, 0, params.n_steps))
    target_steps = min(target_steps, steps.shape[1])
    if target_steps <= 0:
        return active
    threshold_steps = _steps_required_for_hab_threshold(
        params.n_steps, params.civilisation_hab_min
    )

    for _ in range(target_steps):
        scheduled = next_step_finish
        if emergence_windows is not None and threshold_steps > 0:
            rows = np.flatnonzero(active & (steps_done + 1 == threshold_steps))
            if rows.size:
                scheduled = next_step_finish.copy()
                scheduled[rows] = emergence_windows.next_time(next_step_finish[rows], rows)
        can = (
            active
            & (steps_done < target_steps)
            & (scheduled <= t_limit)
            & (scheduled <= tau_max)
        )
        if not np.any(can):
            break

        finish_time = scheduled[can]
        steps_done[can] += 1
        last_step_time[can] = finish_time

        if threshold_steps == 0:
            missing = can & ~np.isfinite(first_ceti_time)
            first_ceti_time[missing] = 0.0
        elif threshold_steps <= target_steps:
            crossed = can & (steps_done >= threshold_steps) & ~np.isfinite(first_ceti_time)
            first_ceti_time[crossed] = scheduled[crossed]

        completed_full_chain = can & (steps_done >= params.n_steps)
        if np.any(completed_full_chain):
            success_time[completed_full_chain] = scheduled[completed_full_chain]
            active[completed_full_chain] = False

        reached_truncated_limit = can & (steps_done >= target_steps) & (target_steps < params.n_steps)
        if np.any(reached_truncated_limit):
            next_step_finish[reached_truncated_limit] = np.inf

        still = can & active & (steps_done < target_steps)
        if np.any(still):
            idx = steps_done[still]
            rows = np.where(still)[0]
            start = last_step_time[still]
            gate = np.zeros(len(rows), dtype=float)
            if stage_ready_times is not None:
                gate = np.asarray(stage_ready_times)[rows, idx]
            waits = steps[rows, idx]
            next_step_finish[still] = (_stage_finish_time(start, gate, waits, params)
                                       if recovery is None else recovery.begin(start, gate, waits, rows))
            if stage_is is not None:
                stage_is.observe(rows, steps[rows, idx])
            if emergence_floor is not None:
                gated = still & (steps_done+1 == threshold_steps)
                next_step_finish[gated] = np.maximum(next_step_finish[gated], emergence_floor[gated])

    return active


def _evolve_life_trajectory_extinction(
    tau_max_arr: np.ndarray,
    r_gal_arr: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
    snapshot_tau_arr: Optional[np.ndarray] = None,
    step_limit: Optional[int] = None,
    stage_ready_times: Optional[np.ndarray] = None,
    diagnostics: Optional[Dict[str, float]] = None,
    galactic_start_time_arr: Optional[np.ndarray] = None,
    z_gal_arr: Optional[np.ndarray] = None,
    r_birth_gal_arr: Optional[np.ndarray] = None,
    stellar_formation_time_arr: Optional[np.ndarray] = None,
    component_arr: Optional[np.ndarray] = None,
    emergence_floor: Optional[np.ndarray] = None,
    life_probability_arr: Optional[np.ndarray] = None,
    clock_stretch: Optional[np.ndarray] = None,
    biological_clock: Optional[_BiologicalClock] = None,
    emergence_windows: Optional[_EmergenceWindows] = None,
) -> LifeEvolutionResult:
    """One extinction/reset history sampled once and observed at two epochs."""
    tau_max = np.asarray(tau_max_arr, dtype=float)
    r_gal = np.asarray(r_gal_arr, dtype=float)
    n = len(tau_max)
    snapshot = (
        np.full(n, np.nan, dtype=float)
        if snapshot_tau_arr is None
        else np.asarray(snapshot_tau_arr, dtype=float)
    )
    if len(snapshot) != n:
        raise ValueError("snapshot_tau_arr must match tau_max_arr length")
    snapshot_valid = np.isfinite(snapshot) & (snapshot >= 0.0) & (snapshot <= tau_max)
    if n == 0:
        empty = np.array([], dtype=float)
        return LifeEvolutionResult(empty, empty, empty, empty, empty, np.array([], dtype=bool))

    target_steps = params.n_steps if step_limit is None else int(np.clip(step_limit, 0, params.n_steps))
    life_probability = (
        np.full(n, params.f_life, dtype=float)
        if life_probability_arr is None
        else np.asarray(life_probability_arr, dtype=float)
    )
    if len(life_probability) != n:
        raise ValueError("life_probability_arr must match tau_max_arr length")
    life_probability = np.clip(life_probability, 0.0, 1.0)
    alive, life_weight = _life_importance_draw(life_probability, rng, params)
    possible = (tau_max > 0.0) & (target_steps > 0)
    alive &= possible
    life_weight = np.where(possible, life_weight, 1.0)
    active = alive.copy()
    hab_marker = np.zeros(n, dtype=float)
    steps_done = np.zeros(n, dtype=int)
    last_step_time = np.zeros(n, dtype=float)
    success_time = np.full(n, np.nan)
    first_ceti_time = np.full(n, np.nan)
    threshold_steps = _steps_required_for_hab_threshold(params.n_steps, params.civilisation_hab_min)
    if threshold_steps == 0:
        crossing = np.zeros(n) if emergence_windows is None else emergence_windows.next_time(np.zeros(n))
        crossed = alive & (crossing <= tau_max)
        first_ceti_time[crossed] = crossing[crossed]
    biodiv = np.ones(n, dtype=float)
    t_prev = np.zeros(n, dtype=float)

    stage_is = _StageImportance(tau_max, alive, target_steps, rng, params, stage_ready_times,
                                stretch=clock_stretch, biological_clock=biological_clock)
    recovery = _EvolutionRecovery(biological_clock, params, n_rows=n)
    if target_steps > 0:
        steps = stage_is.draw((n, target_steps), rng)
        stage_is.observe(alive, steps[alive, 0])
        ready = np.zeros((n, target_steps)) if stage_ready_times is None else np.asarray(stage_ready_times)[:, :target_steps]
        next_step_finish = recovery.begin(np.zeros(n), ready[:, 0], steps[:, 0], np.arange(n))
        if emergence_floor is not None and threshold_steps == 1:
            next_step_finish = np.maximum(next_step_finish, emergence_floor)
    else:
        steps = np.empty((n, 0), dtype=float)
        next_step_finish = np.full(n, np.inf, dtype=float)

    snapshot_hab = np.zeros(n, dtype=float)
    snapshot_elapsed = np.zeros(n, dtype=float)
    snapshot_captured = ~snapshot_valid

    def capture(mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        h, te = _progress_state(
            alive[mask], hab_marker[mask], steps_done[mask], last_step_time[mask],
            success_time[mask], params.n_steps
        )
        snapshot_hab[mask] = h
        snapshot_elapsed[mask] = te
        snapshot_captured[mask] = True

    start_gal = None if galactic_start_time_arr is None else np.asarray(galactic_start_time_arr, dtype=float)
    z_ext = None if z_gal_arr is None else np.asarray(z_gal_arr, dtype=float)
    rb_ext = None if r_birth_gal_arr is None else np.asarray(r_birth_gal_arr, dtype=float)
    tf_ext = None if stellar_formation_time_arr is None else np.asarray(stellar_formation_time_arr, dtype=float)
    comp_ext = None if component_arr is None else np.asarray(component_arr, dtype=int)
    for name, arr in (("galactic_start_time_arr", start_gal), ("z_gal_arr", z_ext),
                      ("r_birth_gal_arr", rb_ext), ("stellar_formation_time_arr", tf_ext),
                      ("component_arr", comp_ext)):
        if arr is not None and len(arr) != n:
            raise ValueError(f"{name} must match tau_max_arr length")
    early_planetary_rate = _planetary_extinction_rate(params, complex_biosphere=False)
    complex_planetary_rate = _planetary_extinction_rate(params, complex_biosphere=True)
    candidate_planetary_rate = max(early_planetary_rate, complex_planetary_rate)
    mu_ext = _reset_mean(
        r_gal, tau_max, params, start_gal, z_ext,
        r_birth_gal=rb_ext, stellar_formation_time=tf_ext, component=comp_ext,
        planetary_rate_override=candidate_planetary_rate,
    )
    n_ext_raw = rng.poisson(mu_ext)
    capped = n_ext_raw > params.extinction_max_events
    if diagnostics is not None:
        _inc_counter(diagnostics, "extinction_candidates", n)
        _inc_counter(diagnostics, "extinction_event_cap_bound_worlds", int(np.sum(capped)))
        _inc_counter(
            diagnostics,
            "extinction_events_truncated",
            int(np.sum(np.maximum(n_ext_raw - params.extinction_max_events, 0))),
        )
    n_ext = np.minimum(n_ext_raw, params.extinction_max_events)
    max_ext = int(n_ext.max()) if n > 0 else 0

    if max_ext > 0:
        event_rank = np.arange(max_ext)[None, :]
        event_mask = event_rank < n_ext[:, None]
        ext_times = _sample_extinction_times(
            n_ext, tau_max, rng, params, start_gal,
            r_gal=r_gal, z_gal=z_ext, r_birth_gal=rb_ext,
            stellar_formation_time=tf_ext, component=comp_ext,
            planetary_rate_override=candidate_planetary_rate,
        )
        complex_severities = _draw_extinction_severities(
            (n, max_ext), rng, params, complex_biosphere=True
        )
        early_severities = _draw_extinction_severities(
            (n, max_ext), rng, params, complex_biosphere=False
        )
        sterilising = event_mask & (
            rng.random((n, max_ext)) < float(params.sterilization_probability_per_event)
        )
        animal_step = _extinction_complex_onset_steps(params)

        for e in range(max_ext):
            t_event = ext_times[:, e]

            due_snapshot = (~snapshot_captured) & (snapshot <= t_event)
            if np.any(due_snapshot):
                limit = np.where(due_snapshot, snapshot, -np.inf)
                active = _complete_steps_until(
                    limit, tau_max, active, steps_done, next_step_finish, steps,
                    last_step_time, success_time, first_ceti_time, params,
                    step_limit=target_steps, stage_ready_times=stage_ready_times, emergence_floor=emergence_floor,
                    stage_is=stage_is if stage_is.active else None,
                    recovery=recovery, emergence_windows=emergence_windows,
                )
                capture(due_snapshot)

            exists = np.isfinite(t_event) & (t_event <= tau_max) & active
            if not np.any(exists):
                continue
            active = _complete_steps_until(
                t_event, tau_max, active, steps_done, next_step_finish, steps,
                last_step_time, success_time, first_ceti_time, params,
                step_limit=target_steps, stage_ready_times=stage_ready_times, emergence_floor=emergence_floor,
                    stage_is=stage_is if stage_is.active else None,
                    recovery=recovery, emergence_windows=emergence_windows,
            )
            exists = np.isfinite(t_event) & (t_event <= tau_max) & active
            if not np.any(exists):
                continue

            # Candidate events were generated at the complex-biosphere
            # planetary rate. Thin them dynamically before animal life exists,
            # while retaining the same Galactic hazard contribution at all
            # stages. This produces ~1/Gyr generic early disturbances but the
            # empirical Big-Five frequency scale once animal ecosystems exist.
            is_complex = steps_done >= animal_step
            gal_rate = np.zeros(n, dtype=float)
            if np.any(exists):
                if start_gal is None:
                    gal_time = np.maximum(T_NOW - tau_max, 0.0) + np.where(np.isfinite(t_event), t_event, 0.0)
                else:
                    gal_time = start_gal + np.where(np.isfinite(t_event), t_event, 0.0)
                gal_rate = _galactic_hazard_rate_at_time(
                    r_gal,
                    np.zeros(n, dtype=float) if z_ext is None else z_ext,
                    gal_time,
                    params,
                    r_birth=rb_ext,
                    stellar_formation_time=tf_ext,
                    component=comp_ext,
                )
            desired_planetary = np.where(is_complex, complex_planetary_rate, early_planetary_rate)
            candidate_rate = candidate_planetary_rate + gal_rate
            desired_rate = desired_planetary + gal_rate
            accept_probability = np.divide(
                desired_rate,
                np.maximum(candidate_rate, 1e-30),
                out=np.ones_like(desired_rate),
                where=candidate_rate > 0.0,
            )
            accepted = rng.random(n) < np.clip(accept_probability, 0.0, 1.0)
            exists &= accepted
            if diagnostics is not None:
                _inc_counter(diagnostics, "extinction_candidate_events", int(np.sum(np.isfinite(t_event) & (t_event <= tau_max) & active)))
                _inc_counter(diagnostics, "extinction_accepted_events", int(np.sum(exists)))
                _inc_counter(diagnostics, "extinction_early_stage_events", int(np.sum(exists & ~is_complex)))
                _inc_counter(diagnostics, "extinction_complex_stage_events", int(np.sum(exists & is_complex)))
            if not np.any(exists):
                continue

            # Only accepted events advance t_prev. Updating a rejected row
            # here would count its recovery interval again at the next event.
            dt = np.maximum(0.0, t_event[exists] - t_prev[exists])
            biodiv[exists] = _recover_biodiversity(biodiv[exists], dt, params)
            t_prev[exists] = t_event[exists]
            ordinary = exists & ~sterilising[:, e]
            severity = np.where(is_complex, complex_severities[:, e], early_severities[:, e])
            biodiv[ordinary] *= (1.0 - severity[ordinary])
            # Non-total mass extinctions now delay the active hard step by the
            # ecological recovery time instead of leaving the evolutionary clock
            # untouched. Full biological resets are handled separately below.
            setback = ordinary & active & (biodiv >= params.biodiv_reset_threshold)
            if np.any(setback):
                delay = _extinction_progress_delay_gyr(biodiv[setback], params)
                speedup = float(np.clip(params.extinction_radiation_speedup, 0.0, 1.0))
                factor = 1.0 - speedup * np.clip(severity[setback], 0.0, 1.0)
                rows = np.flatnonzero(setback)
                next_step_finish[rows] = recovery.setback(t_event[rows], delay, factor, rows)
                # Recovery reschedules biological work only. Retain the
                # independent geological lower bound on the crossing.
                if emergence_floor is not None:
                    gated = rows[steps_done[rows] + 1 == threshold_steps]
                    next_step_finish[gated] = np.maximum(next_step_finish[gated], emergence_floor[gated])
                if diagnostics is not None:
                    _inc_counter(diagnostics, "extinction_progress_delay_gyr", float(np.sum(delay)))
                    _inc_counter(diagnostics, "extinction_progress_setback_events", int(np.sum(setback)))
            sterilised = exists & sterilising[:, e]
            if np.any(sterilised):
                hab_marker[sterilised] = -1.0
                last_step_time[sterilised] = t_event[sterilised]
                biodiv[sterilised] = 0.0
                active[sterilised] = False
                if diagnostics is not None:
                    _inc_counter(diagnostics, "explicit_sterilisation_events", int(np.sum(sterilised)))

            reset = ordinary & active & (biodiv < params.biodiv_reset_threshold)
            if np.any(reset):
                # Collapse below the threshold. ``full_reset`` erases every
                # stage (pre-v5.2.14); ``rollback`` restarts the in-progress
                # stage and loses only the most recent, plausibly lost stage(s).
                retained = _collapse_rollback_target(steps_done[reset], params)
                if diagnostics is not None:
                    _inc_counter(diagnostics, "extinction_collapse_events", int(np.sum(reset)))
                    _inc_counter(diagnostics, "extinction_collapse_stages_lost",
                                 int(np.sum(steps_done[reset] - retained)))
                steps_done[reset] = retained
                last_step_time[reset] = t_event[reset]
                n_reset = int(np.sum(reset))
                if target_steps > 0:
                    rows = np.flatnonzero(reset)
                    redraw = stage_is.draw((n_reset, target_steps), rng, rows=rows)
                    # Stages still to be (re)done get fresh waiting times.
                    keep = np.arange(target_steps)[None, :] < retained[:, None]
                    steps[rows, :] = np.where(keep, steps[rows, :], redraw)
                    idx = np.minimum(retained, target_steps - 1)
                    next_step_finish[rows] = recovery.begin(
                        t_event[rows], ready[rows, idx], steps[rows, idx], rows)
                    restart = retained < target_steps
                    if np.any(restart):
                        stage_is.observe(rows[restart], steps[rows[restart], idx[restart]])
                    beyond = retained >= target_steps
                    if np.any(beyond):
                        next_step_finish[rows[beyond]] = np.inf
                    if emergence_floor is not None and 0 < threshold_steps:
                        gated = rows[(retained + 1) == threshold_steps]
                        if len(gated):
                            next_step_finish[gated] = np.maximum(next_step_finish[gated], emergence_floor[gated])

    pending_snapshot = ~snapshot_captured
    if np.any(pending_snapshot):
        limit = np.where(pending_snapshot, snapshot, -np.inf)
        active = _complete_steps_until(
            limit, tau_max, active, steps_done, next_step_finish, steps,
            last_step_time, success_time, first_ceti_time, params,
            step_limit=target_steps, stage_ready_times=stage_ready_times, emergence_floor=emergence_floor,
                    stage_is=stage_is if stage_is.active else None,
                    recovery=recovery, emergence_windows=emergence_windows,
        )
        capture(pending_snapshot)

    active = _complete_steps_until(
        tau_max, tau_max, active, steps_done, next_step_finish, steps,
        last_step_time, success_time, first_ceti_time, params,
        step_limit=target_steps, stage_ready_times=stage_ready_times, emergence_floor=emergence_floor,
                    stage_is=stage_is if stage_is.active else None,
                    recovery=recovery, emergence_windows=emergence_windows,
    )
    hab_horizon, elapsed_horizon = _progress_state(
        alive, hab_marker, steps_done, last_step_time, success_time, params.n_steps
    )
    return LifeEvolutionResult(
        hab_horizon.astype(float),
        elapsed_horizon.astype(float),
        snapshot_hab.astype(float),
        snapshot_elapsed.astype(float),
        first_ceti_time.astype(float),
        snapshot_valid,
        life_weight * stage_is.weight(),
    )


def _evolve_life_batch_extinction(
    tau_max_arr: np.ndarray,
    r_gal_arr: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
    step_limit: Optional[int] = None,
    diagnostics: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    params = _without_importance_sampling(params)
    result = _evolve_life_trajectory_extinction(
        tau_max_arr, r_gal_arr, rng, params, snapshot_tau_arr=None,
        step_limit=step_limit, diagnostics=diagnostics
    )
    return result.hab_horizon, result.t_elapsed_horizon


def _target_steps_for_hab_cap(params: ModelParams) -> int:
    """Earliest hard-step count that can reach the configured failed-COPT cap."""
    cap = min(float(params.copt_failed_hab_cap), max((v for v in [0., .5, 1., 2.] if v < params.civilisation_hab_min), default=0.))
    if cap <= 0.0:
        return 0
    for steps_done in range(0, params.n_steps + 1):
        hab = float(_hab_from_steps_general(
            np.array([steps_done], dtype=int),
            np.array([True], dtype=bool),
            params.n_steps,
        )[0])
        if hab >= cap:
            return int(steps_done)
    return int(params.n_steps)


def _evolve_life_trajectory_model(
    life_model: str,
    tau_max_arr: np.ndarray,
    r_gal_arr: np.ndarray,
    copt_pass: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
    snapshot_tau_arr: Optional[np.ndarray] = None,
    diagnostics: Optional[Dict[str, float]] = None,
    galactic_start_time_arr: Optional[np.ndarray] = None,
    z_gal_arr: Optional[np.ndarray] = None,
    r_birth_gal_arr: Optional[np.ndarray] = None,
    stellar_formation_time_arr: Optional[np.ndarray] = None,
    component_arr: Optional[np.ndarray] = None,
    stage_ready_times: Optional[np.ndarray] = None,
    emergence_floor: Optional[np.ndarray] = None,
    life_probability_arr: Optional[np.ndarray] = None,
    presegmented_sterilization: bool = False,
    clock_stretch: Optional[np.ndarray] = None,
    biological_clock: Optional[_BiologicalClock] = None,
    emergence_windows: Optional[_EmergenceWindows] = None,
) -> LifeEvolutionResult:
    """Dispatch one shared trajectory, including COPT-aware truncation."""
    tau = np.asarray(tau_max_arr, dtype=float)
    r = np.asarray(r_gal_arr, dtype=float)
    n = len(tau)
    snapshot = (
        np.full(n, np.nan, dtype=float)
        if snapshot_tau_arr is None
        else np.asarray(snapshot_tau_arr, dtype=float)
    )
    if len(snapshot) != n:
        raise ValueError("snapshot_tau_arr must match tau_max_arr length")
    gal_start = None if galactic_start_time_arr is None else np.asarray(galactic_start_time_arr, dtype=float)
    z_arr = None if z_gal_arr is None else np.asarray(z_gal_arr, dtype=float)
    rb_arr = None if r_birth_gal_arr is None else np.asarray(r_birth_gal_arr, dtype=float)
    tf_arr = None if stellar_formation_time_arr is None else np.asarray(stellar_formation_time_arr, dtype=float)
    comp_arr = None if component_arr is None else np.asarray(component_arr, dtype=int)
    life_probability = (
        np.full(n, params.f_life, dtype=float)
        if life_probability_arr is None
        else np.asarray(life_probability_arr, dtype=float)
    )
    for name, arr in (("galactic_start_time_arr", gal_start), ("z_gal_arr", z_arr),
                      ("r_birth_gal_arr", rb_arr), ("stellar_formation_time_arr", tf_arr),
                      ("component_arr", comp_arr), ("life_probability_arr", life_probability)):
        if arr is not None and len(arr) != n:
            raise ValueError(f"{name} must match tau_max_arr length")

    emergence_floor = np.zeros(n) if emergence_floor is None else np.asarray(emergence_floor).copy()
    if (params.copt_mode == 'conditional' and params.copt_stage == 'pre_civilisation'
            and not (params.environment_model == 'coupled'
                     and params.copt_assessment == 'through_emergence')):
        emergence_floor = np.maximum(emergence_floor, _copt_required_time_gyr(params))

    biology_params = params
    if (presegmented_sterilization and params.environment_model == 'coupled' and
            params.abiogenesis_restart_mode == 'after_sterilization' and
            params.abiogenesis_clock == 'time_hazard'):
        biology_params = copy.copy(params)
        # The pre-sampled catastrophic events already consume a fraction of
        # the same candidate extinction hazard. Subtract that fraction from
        # the ordinary event process; otherwise each sterilization would
        # ADD to (rather than thin) the total event frequency.
        killed_rate = (params.extinction_rate_earth *
                       params.sterilization_probability_per_event)
        if params.extinction_rate_earth > 0.:
            biology_params.extinction_rate_earth = max(
                params.extinction_rate_earth-killed_rate,1e-12)
            biology_params.extinction_complex_rate_earth = max(
                params.extinction_complex_rate_earth-killed_rate,0.)
        biology_params.sterilization_probability_per_event = 0.0

    def run(indices: np.ndarray, step_limit: Optional[int]) -> LifeEvolutionResult:
        if life_model == "fast_no_extinction_effect":
            part = _evolve_life_trajectory_fast(
                tau[indices], r[indices], rng, params,
                snapshot_tau_arr=snapshot[indices], step_limit=step_limit,
                stage_ready_times=None if stage_ready_times is None else stage_ready_times[indices],
                emergence_floor=emergence_floor[indices],
                life_probability_arr=life_probability[indices],
                clock_stretch=None if clock_stretch is None else clock_stretch[indices],
                biological_clock=None if biological_clock is None else biological_clock.subset(indices),
                emergence_windows=None if emergence_windows is None else emergence_windows.subset(indices),
            )
            return _apply_copt_trajectory_timing(part, tau[indices], snapshot[indices], params)
        if life_model == "full_extinction_model":
            part = _evolve_life_trajectory_extinction(
                tau[indices], r[indices], rng, biology_params,
                snapshot_tau_arr=snapshot[indices], step_limit=step_limit,
                stage_ready_times=None if stage_ready_times is None else stage_ready_times[indices],
                emergence_floor=emergence_floor[indices],
                diagnostics=diagnostics,
                galactic_start_time_arr=None if gal_start is None else gal_start[indices],
                z_gal_arr=None if z_arr is None else z_arr[indices],
                r_birth_gal_arr=None if rb_arr is None else rb_arr[indices],
                stellar_formation_time_arr=None if tf_arr is None else tf_arr[indices],
                component_arr=None if comp_arr is None else comp_arr[indices],
                life_probability_arr=life_probability[indices],
                clock_stretch=None if clock_stretch is None else clock_stretch[indices],
                biological_clock=None if biological_clock is None else biological_clock.subset(indices),
                emergence_windows=None if emergence_windows is None else emergence_windows.subset(indices),
            )
            return _apply_copt_trajectory_timing(part, tau[indices], snapshot[indices], params)
        raise ValueError(f"Unknown life_model: {life_model}")

    all_idx = np.arange(n)
    use_copt_split = (
        params.copt_mode == "conditional"
        and params.copt_stage == "pre_civilisation"
        and len(copt_pass) == n
        and params.civilisation_hab_min > 0.
    )
    if not use_copt_split or np.all(np.asarray(copt_pass, dtype=bool)):
        return run(all_idx, None)

    out = LifeEvolutionResult(
        np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
        np.full(n, np.nan), np.isfinite(snapshot) & (snapshot >= 0.0) & (snapshot <= tau),
        np.ones(n),
    )
    copt_ok = np.asarray(copt_pass, dtype=bool)
    groups = [
        (np.where(copt_ok)[0], None),
        (np.where(~copt_ok)[0], _target_steps_for_hab_cap(params)),
    ]
    for idx, limit in groups:
        if len(idx) == 0:
            continue
        part = run(idx, limit)
        out.hab_horizon[idx] = part.hab_horizon
        out.t_elapsed_horizon[idx] = part.t_elapsed_horizon
        out.hab_snapshot[idx] = part.hab_snapshot
        out.t_elapsed_snapshot[idx] = part.t_elapsed_snapshot
        out.first_ceti_time[idx] = part.first_ceti_time
        out.snapshot_valid[idx] = part.snapshot_valid
        if part.importance_weight is not None:
            out.importance_weight[idx] = part.importance_weight
    return out


def _evolve_life_batch_model(
    life_model: str,
    tau_max_arr: np.ndarray,
    r_gal_arr: np.ndarray,
    copt_pass: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
    diagnostics: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    params = _without_importance_sampling(params)
    result = _evolve_life_trajectory_model(
        life_model, tau_max_arr, r_gal_arr, copt_pass, rng, params,
        snapshot_tau_arr=None, diagnostics=diagnostics
    )
    return result.hab_horizon, result.t_elapsed_horizon


def _draw_step_duration(rng: np.random.Generator, params: ModelParams) -> float:
    return float(_draw_stage_durations((), rng, params))

def _evolve_life(
    tau_max: float,
    r_gal: float,
    rng: np.random.Generator,
    params: ModelParams,
) -> Tuple[float, float]:
    """
    Serial single-planet reference model.

    This version restarts future step timing after biodiversity-reset events.
    """
    if tau_max <= 0:
        return 0.0, 0.0
    if rng.random() > params.f_life:
        return 0.0, 0.0

    early_planetary_rate = _planetary_extinction_rate(params, complex_biosphere=False)
    complex_planetary_rate = _planetary_extinction_rate(params, complex_biosphere=True)
    candidate_planetary_rate = max(early_planetary_rate, complex_planetary_rate)
    mu_r = float(_reset_mean(
        np.array([r_gal]), np.array([tau_max]), params,
        planetary_rate_override=candidate_planetary_rate,
    )[0])
    n_ext = int(min(rng.poisson(mu_r), params.extinction_max_events))
    # Same non-stationary, path-dependent hazard profile as the vectorized
    # solver (previously uniform in time, ignoring Galactic epoch).
    ext_times = (_sample_extinction_times(
        np.array([n_ext]), np.array([tau_max]), rng, params, None,
        r_gal=np.array([r_gal]), planetary_rate_override=candidate_planetary_rate)[0, :n_ext]
        if n_ext > 0 else np.array([]))
    complex_severities = _draw_extinction_severities(n_ext, rng, params, True) if n_ext > 0 else np.array([])
    early_severities = _draw_extinction_severities(n_ext, rng, params, False) if n_ext > 0 else np.array([])
    sterilising = (rng.random(n_ext) < params.sterilization_probability_per_event) if n_ext > 0 else np.array([], dtype=bool)
    animal_step = _extinction_complex_onset_steps(params)

    biodiv = 1.0
    steps_done = 0
    t_prev = 0.0
    last_step_time = 0.0
    ext_i = 0
    resume_at = 0.0
    next_step_finish = _draw_step_duration(rng, params)

    while True:
        next_ext = ext_times[ext_i] if ext_i < n_ext else np.inf
        t_event = min(next_ext, next_step_finish)
        if t_event > tau_max:
            break

        dt = t_event - t_prev
        if dt > 0.0 and 0.0 < biodiv < 1.0:
            biodiv = 1.0 / (1.0 + (1.0 / biodiv - 1.0) * math.exp(-params.recovery_rate * dt))
        t_prev = t_event

        if next_ext <= next_step_finish:
            is_complex = steps_done >= animal_step
            gal_time = max(T_NOW - tau_max + t_event, 0.0)
            gal_rate = float(_galactic_hazard_rate_at_time(
                np.array([r_gal]), np.array([0.0]), np.array([gal_time]), params
            )[0])
            desired_planetary = complex_planetary_rate if is_complex else early_planetary_rate
            accept = (desired_planetary + gal_rate) / max(candidate_planetary_rate + gal_rate, 1e-30)
            if rng.random() > float(np.clip(accept, 0.0, 1.0)):
                ext_i += 1
                continue
            if bool(sterilising[ext_i]):
                return -1.0, float(t_event)
            severity = complex_severities[ext_i] if is_complex else early_severities[ext_i]
            biodiv *= (1.0 - float(severity))
            ext_i += 1
            if biodiv >= params.biodiv_reset_threshold:
                delay = float(_extinction_progress_delay_gyr(np.array([biodiv]), params)[0])
                # No biological work accrues during an existing pause.
                # A second event replaces any overlapping recovery time.
                remaining = max(next_step_finish - max(resume_at, t_event), 0.0)
                resume_at = max(resume_at, t_event + delay)
                speedup = float(np.clip(params.extinction_radiation_speedup, 0.0, 1.0))
                next_step_finish = resume_at + remaining * (1.0 - speedup * float(severity))
            if biodiv < params.biodiv_reset_threshold:
                steps_done = int(_collapse_rollback_target(np.array([steps_done]), params)[0])
                last_step_time = float(t_event)
                resume_at = last_step_time
                next_step_finish = float(t_event) + _draw_step_duration(rng, params)
        else:
            if biodiv < params.biodiv_reset_threshold:
                # Still collapsed when the stage would finish: progress on the
                # in-progress stage restarts, but no further stages are lost
                # (full_reset already erased them at the collapse itself).
                if params.extinction_reset_mode == 'full_reset':
                    steps_done = 0
                last_step_time = float(t_event)
                next_step_finish = float(t_event) + _draw_step_duration(rng, params)
                continue
            steps_done += 1
            last_step_time = float(t_event)
            if steps_done >= params.n_steps:
                return 4.0, float(t_event)
            next_step_finish = float(t_event) + _draw_step_duration(rng, params)

    if steps_done == 0:
        return 0.0, 0.0
    hab = _hab_from_steps_general(np.array([steps_done]), np.array([True]), params.n_steps)[0]
    return float(hab), float(last_step_time)


# Earth's own record, used only for the consistency diagnostic below.
EARTH_HABITABLE_ONSET_GA = 4.4        # liquid oceans (Hadean zircons)
EARTH_ORIGIN_DELAY_GYR = 0.4          # life by ~4.0 Ga, i.e. within 0.5 Gyr
EARTH_REMAINING_HABITABLE_GYR = 1.0   # biosphere end ~1 Gyr ahead (order of magnitude)


def _diagnostic_stage_ready_times(n: int, rng: np.random.Generator, params: ModelParams) -> Optional[np.ndarray]:
    """Environmental-readiness gates for the hybrid/environmental clocks."""
    if params.evolution_clock_model not in {"environmental_windows", "hybrid"}:
        return None
    oxygen_delay = params.bio_oxygenation_delay_gyr * 10. ** rng.normal(0., params.bio_oxygenation_scatter_dex, n)
    ready = np.zeros((n, params.n_steps))
    for k, f in enumerate(np.linspace(0., 1., params.n_steps)):
        if k:
            ready[:, k] = oxygen_delay * f + params.bio_oxygenation_rise_gyr * f * f
    return ready


def earth_history_diagnostic(params: ModelParams, n: Optional[int] = None, seed: int = 20241201) -> Dict[str, object]:
    """How likely is Earth's own history under this parameter set?

    Earth: oceans from ~4.4 Ga, life within ~0.5 Gyr, intelligence ~4.0 Gyr
    after the origin, with roughly 1 Gyr of habitability left. Probabilities
    use the configured abiogenesis clock and the full extinction biology
    (Solar-neighbourhood hazard, no COPT gate). Observer selection weakens
    any inference from one history (Spiegel & Turner 2012): a low value
    means the preset finds Earth atypical, not that the preset is falsified.
    ``earth_timing_quantile`` is the fraction of successful worlds that
    produce intelligence earlier than Earth did. In the hard-step (Carter)
    regime success is rare but Earth's late timing is typical (quantile
    ~ (4.0/5.0)^n); in easy regimes nearly every world succeeds earlier, so a
    quantile near 1 means the preset finds Earth atypically slow.
    """
    n = int(params.earth_history_diagnostic_samples if n is None else n)
    window = EARTH_HABITABLE_ONSET_GA + EARTH_REMAINING_HABITABLE_GYR
    f_life = float(np.clip(params.f_life, 0.0, 1.0 - 1e-12))
    out: Dict[str, object] = dict(
        f_life=float(params.f_life), abiogenesis_clock=params.abiogenesis_clock,
        evolution_clock_model=params.evolution_clock_model, tau_step_mu=float(params.tau_step_mu),
        extinction_reset_mode=params.extinction_reset_mode,
        assumed_habitable_window_gyr=window, assumed_origin_delay_gyr=EARTH_ORIGIN_DELAY_GYR,
    )
    if params.abiogenesis_clock == 'time_hazard':
        hazard = -math.log1p(-f_life) / params.abiogenesis_reference_window_gyr
        p_early = -math.expm1(-hazard * 0.5)
        p_window = -math.expm1(-hazard * window)
        out["p_origin_within_0p5_gyr"] = p_early
        out["p_origin_within_0p5_gyr_given_origin_in_window"] = p_early / p_window if p_window > 0 else float('nan')
    else:
        out["p_origin_within_0p5_gyr"] = f_life
        out["p_origin_within_0p5_gyr_given_origin_in_window"] = 1.0
    if n <= 0:
        return out
    rng = np.random.default_rng(seed)
    tau = window - EARTH_ORIGIN_DELAY_GYR
    elapsed_by_now = EARTH_HABITABLE_ONSET_GA - EARTH_ORIGIN_DELAY_GYR
    start = np.full(n, T_NOW - (EARTH_HABITABLE_ONSET_GA - EARTH_ORIGIN_DELAY_GYR))
    results = {}
    for label, extinctions in (("with_extinctions", True), ("no_extinctions", False)):
        bp = copy.copy(params)
        if not extinctions:
            bp.extinction_rate_earth = 0.0
        ready = _diagnostic_stage_ready_times(n, rng, bp)
        res = _evolve_life_trajectory_extinction(
            np.full(n, tau), np.full(n, R_SUN), rng, bp,
            stage_ready_times=ready, galactic_start_time_arr=start,
            z_gal_arr=np.zeros(n), life_probability_arr=np.ones(n))
        t = res.first_ceti_time
        w = np.ones(n) if res.importance_weight is None else np.asarray(res.importance_weight, dtype=float)
        success = np.isfinite(t) & (t <= tau)
        by_now = np.isfinite(t) & (t <= elapsed_by_now)
        # Importance-weighted (unbiased) estimates; rare hard-step successes
        # are resolved instead of reading as zero.
        p_by_now = float(np.sum(w[by_now]) / n)
        p_window_ceti = float(np.sum(w[success]) / n)
        if np.any(success):
            ws, ts = w[success], t[success]
            order = np.argsort(ts)
            cdf = np.cumsum(ws[order]) / np.sum(ws)
            median_t = float(ts[order][min(int(np.searchsorted(cdf, 0.5)), len(ts) - 1)])
            quantile = float(np.sum(ws[ts <= elapsed_by_now]) / np.sum(ws))
            ess = float(np.sum(ws) ** 2 / np.sum(ws * ws))
        else:
            median_t = quantile = float('nan')
            ess = 0.0
        results[label] = dict(
            p_intelligence_by_earth_age_given_earth_origin=p_by_now,
            p_intelligence_within_window_given_earth_origin=p_window_ceti,
            earth_timing_quantile=quantile,
            median_time_to_intelligence_given_success_gyr=median_t,
            successful_histories_effective_sample_size=ess,
        )
    out.update(results["with_extinctions"])
    out["no_extinction_comparison"] = results["no_extinctions"]
    out["p_earth_like_history"] = float(out["p_origin_within_0p5_gyr"]) * float(
        results["with_extinctions"]["p_intelligence_by_earth_age_given_earth_origin"])
    out["p_earth_like_history_method"] = "product_proxy_fixed_origin_at_0.4_gyr"
    out["samples"] = n
    return out


def _format_earth_history_line(diag: Dict[str, object]) -> str:
    def f(x):
        return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{float(x):.3g}"
    return ("  Earth-history check: P(origin<=0.5 Gyr)=" + f(diag.get("p_origin_within_0p5_gyr"))
            + f" | P(intelligence by Earth's age | Earth-like origin)="
            + f(diag.get("p_intelligence_by_earth_age_given_earth_origin"))
            + f" | Earth timing quantile=" + f(diag.get("earth_timing_quantile"))
            + f" | fixed-origin product proxy=" + f(diag.get("p_earth_like_history")))


# ==============================================================================
# Accounting, sampling, checkpointing, and summaries
# ==============================================================================


def _draw_lifetimes(n: int, rng: np.random.Generator, params: ModelParams) -> np.ndarray:
    if n <= 0:
        return np.array([])

    mean, std = _lifetime_base_distribution(params)

    if params.lifetime_model == "normal_clamped":
        return np.maximum(params.t_civ_min, rng.normal(mean, std, n))

    if std <= 0:
        return np.full(n, mean)

    sigma2 = math.log(1.0 + (std / mean) ** 2)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - 0.5 * sigma2
    return np.maximum(params.t_civ_min, rng.lognormal(mu, sigma, n))


def _post_floor_lifetime_moments(
    base_mean: float,
    base_std: float,
    floor: float,
    model: str,
) -> Tuple[float, float]:
    """Return mean/std of ``max(floor, X)`` for the configured base law."""
    mean = max(float(base_mean), 1e-30)
    std = max(float(base_std), 0.0)
    floor = max(float(floor), 0.0)
    if std <= 0.0:
        value = max(mean, floor)
        return value, 0.0

    if model == "normal_clamped":
        a = (floor - mean) / std
        phi = math.exp(-0.5 * a * a) / math.sqrt(2.0 * math.pi)
        Phi = 0.5 * (1.0 + math.erf(a / math.sqrt(2.0)))
        Q = 1.0 - Phi
        e1 = floor * Phi + mean * Q + std * phi
        e2 = (
            floor * floor * Phi
            + (mean * mean + std * std) * Q
            + std * (mean + floor) * phi
        )
        return e1, math.sqrt(max(e2 - e1 * e1, 0.0))

    sigma2 = math.log(1.0 + (std / mean) ** 2)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - 0.5 * sigma2
    log_floor = math.log(max(floor, 1e-30))
    z = (log_floor - mu) / sigma
    F = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    q1 = 0.5 * math.erfc((log_floor - mu - sigma2) / (sigma * math.sqrt(2.0)))
    q2 = 0.5 * math.erfc((log_floor - mu - 2.0 * sigma2) / (sigma * math.sqrt(2.0)))
    e1 = floor * F + mean * q1
    raw_second = math.exp(2.0 * mu + 2.0 * sigma2)
    e2 = floor * floor * F + raw_second * q2
    return e1, math.sqrt(max(e2 - e1 * e1, 0.0))


def _solve_lifetime_base_mean(
    target_mean: float,
    base_std: float,
    floor: float,
    model: str,
) -> float:
    """Bisection for the pre-floor mean that yields ``target_mean``."""
    target = max(float(target_mean), float(floor), 1e-30)
    if base_std <= 0.0:
        return target
    lo = 1e-30
    hi = max(target, floor, base_std, 1e-12)
    for _ in range(80):
        eff, _ = _post_floor_lifetime_moments(hi, base_std, floor, model)
        if eff >= target:
            break
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        eff, _ = _post_floor_lifetime_moments(mid, base_std, floor, model)
        if eff < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _lifetime_base_distribution(params: ModelParams) -> Tuple[float, float]:
    """Calibrate the hidden base law to the requested post-floor mean/std.

    ``t_civ_mean`` and ``t_civ_std`` are user-facing properties of the actual
    CETI lifetime distribution.  A hard minimum otherwise raises both moments,
    so this routine solves for the pre-floor parameters that recover the
    requested post-floor moments.  This keeps the historical 350-kyr mean,
    600-kyr spread and 200-kyr minimum simultaneously meaningful.
    """
    target_mean = max(float(params.t_civ_mean), float(params.t_civ_min), 1e-30)
    target_std = max(float(params.t_civ_std), 0.0)
    floor = max(float(params.t_civ_min), 0.0)
    if target_std <= 0.0:
        return target_mean, 0.0

    def solved_for_std(base_std: float) -> Tuple[float, float, float]:
        base_mean = _solve_lifetime_base_mean(
            target_mean, base_std, floor, params.lifetime_model
        )
        eff_mean, eff_std = _post_floor_lifetime_moments(
            base_mean, base_std, floor, params.lifetime_model
        )
        return base_mean, eff_mean, eff_std

    lo_std = 0.0
    hi_std = max(target_std, target_mean, floor, 1e-12)
    for _ in range(80):
        _, _, eff_std = solved_for_std(hi_std)
        if eff_std >= target_std:
            break
        hi_std *= 2.0
    for _ in range(80):
        mid_std = 0.5 * (lo_std + hi_std)
        _, _, eff_std = solved_for_std(mid_std)
        if eff_std < target_std:
            lo_std = mid_std
        else:
            hi_std = mid_std
    base_std = 0.5 * (lo_std + hi_std)
    base_mean, _, _ = solved_for_std(base_std)
    return base_mean, base_std


def _lifetime_base_mean(params: ModelParams) -> float:
    """Arithmetic mean of the calibrated pre-floor lifetime law."""
    return _lifetime_base_distribution(params)[0]


def _effective_lifetime_mean(params: ModelParams) -> float:
    """Exact mean of the configured lifetime distribution after the hard floor."""
    mean, std = _lifetime_base_distribution(params)
    return _post_floor_lifetime_moments(
        mean, std, params.t_civ_min, params.lifetime_model
    )[0]


def _normal_survival(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Survival function for a normal distribution, vectorised without scipy."""
    x = np.asarray(x, dtype=float)
    if std <= 0:
        return (x <= mean).astype(float)
    z = (x - mean) / (std * math.sqrt(2.0))
    erfc_vec = np.vectorize(math.erfc)
    return np.clip(0.5 * erfc_vec(z), 0.0, 1.0)


def _lognormal_survival(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Survival function for a lognormal distribution parameterised by arithmetic mean/std."""
    x = np.asarray(x, dtype=float)
    mean = max(mean, 1e-30)
    std = max(std, 0.0)
    if std <= 0:
        return (x <= mean).astype(float)
    sigma2 = math.log(1.0 + (std / mean) ** 2)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - 0.5 * sigma2
    safe_x = np.maximum(x, 1e-30)
    z = (np.log(safe_x) - mu) / (sigma * math.sqrt(2.0))
    erfc_vec = np.vectorize(math.erfc)
    return np.clip(0.5 * erfc_vec(z), 0.0, 1.0)


def _alive_now_probability(t_birth: np.ndarray, params: ModelParams) -> np.ndarray:
    """Expected probability that a civilisation born at t_birth is alive at T_NOW."""
    t_birth = np.asarray(t_birth, dtype=float)
    age = T_NOW - t_birth
    p = np.zeros_like(age, dtype=float)
    born = age >= 0.0
    if not np.any(born):
        return p

    req = age[born]
    guaranteed = req <= params.t_civ_min
    p_born = np.zeros_like(req, dtype=float)
    p_born[guaranteed] = 1.0

    need_sf = ~guaranteed
    if np.any(need_sf):
        x = req[need_sf]
        base_mean, base_std = _lifetime_base_distribution(params)
        if params.lifetime_model == "normal_clamped":
            p_born[need_sf] = _normal_survival(x, base_mean, base_std)
        else:
            p_born[need_sf] = _lognormal_survival(x, base_mean, base_std)
    p[born] = np.clip(p_born, 0.0, 1.0)
    return p


def _add_alive_distance_expectation(
    result: MCRResult,
    p_alive: np.ndarray,
    r_gal: np.ndarray,
    phi_present: np.ndarray,
    z_gal: np.ndarray,
    weight: float,
) -> None:
    """Accumulate expected extant-CETI intensity versus distance from the Sun."""
    p = np.asarray(p_alive, dtype=float)
    if len(p) == 0 or not np.any(p > 0.0):
        return
    r = np.asarray(r_gal, dtype=float)
    phi = np.asarray(phi_present, dtype=float)
    z = np.asarray(z_gal, dtype=float)
    if not (len(r) == len(phi) == len(z) == len(p)):
        raise ValueError("alive-distance inputs must have matching lengths")
    if result._alive_distance_hist_weighted is None:
        result._alive_distance_hist_weighted = np.zeros(len(ALIVE_DISTANCE_BIN_EDGES_KPC) - 1, dtype=float)
    distance = np.sqrt(
        np.maximum(r * r + R_SUN * R_SUN - 2.0 * r * R_SUN * np.cos(phi) + z * z, 0.0)
    )
    hist, _ = np.histogram(
        distance,
        bins=ALIVE_DISTANCE_BIN_EDGES_KPC,
        weights=np.clip(p, 0.0, 1.0) * _per_item_weight(weight, len(p)),
    )
    result._alive_distance_hist_weighted += hist


def _nearest_alive_from_intensity(
    n_alive: float,
    hist: Optional[np.ndarray],
) -> Tuple[Optional[float], float, str]:
    """Conditional median nearest distance for a Poisson spatial intensity."""
    n_alive = float(n_alive)
    if not math.isfinite(n_alive):
        return None, float('nan'), 'unresolved_nonfinite_alive_estimate'
    n_alive = max(n_alive, 0.0)
    p_any = float(-math.expm1(-n_alive)) if n_alive > 0.0 else 0.0
    if n_alive <= 0.0 or hist is None:
        return None, p_any, "unresolved_no_extant_intensity"
    raw_total = float(np.sum(hist))
    if raw_total <= 0.0:
        return None, p_any, "unresolved_no_spatial_support"

    intensity = np.asarray(hist, dtype=float) * (n_alive / raw_total)
    edges = (ALIVE_COARSE_DISTANCE_BIN_EDGES_KPC
             if len(intensity) == len(ALIVE_COARSE_DISTANCE_BIN_EDGES_KPC)-1
             else ALIVE_DISTANCE_BIN_EDGES_KPC)
    if len(edges) != len(intensity) + 1:
        raise ValueError('Spatial intensity does not match supported distance bins')
    cumulative = np.cumsum(intensity)
    # Conditional median: P(R_nearest <= r | N>=1) = 0.5 for a Poisson field.
    target = -math.log(0.5 * (1.0 + math.exp(-n_alive)))
    idx = int(np.searchsorted(cumulative, target, side="left"))
    idx = min(max(idx, 0), len(intensity) - 1)
    previous = float(cumulative[idx - 1]) if idx > 0 else 0.0
    bin_weight = max(float(intensity[idx]), 1e-30)
    fraction = float(np.clip((target - previous) / bin_weight, 0.0, 1.0))
    lo = float(edges[idx])
    hi = float(edges[idx + 1])
    if lo > 0.0 and hi > lo:
        distance_kpc = math.exp(math.log(lo) + fraction * (math.log(hi) - math.log(lo)))
    else:
        distance_kpc = lo + fraction * (hi - lo)
    return (
        float(distance_kpc * KPC_TO_LY),
        p_any,
        "conditional_median_poisson_spatial_intensity",
    )



def _add_eligible_age_distance(
    result: MCRResult, t_birth: np.ndarray, hab_end: np.ndarray,
    r_gal: np.ndarray, phi_present: np.ndarray, z_gal: np.ndarray,
    weight: float,
) -> None:
    """All-sample bivariate eligible-birth tally, including high-O2 subsets.

    The array is additive, unlike a capped civilization reservoir. Future
    high-O2 replacement can therefore subtract and add spatial *intensity*
    without dropping support or treating one sparse survivor as a galaxy.
    """
    ages = T_NOW - np.asarray(t_birth, dtype=float)
    w_all = _per_item_weight(weight, len(ages))
    eligible = ((ages >= 0.) & (ages <= T_NOW) &
                (np.asarray(hab_end, dtype=float) >= T_NOW))
    if not np.any(eligible):
        return
    r = np.asarray(r_gal, dtype=float)[eligible]
    phi = np.asarray(phi_present, dtype=float)[eligible]
    z = np.asarray(z_gal, dtype=float)[eligible]
    distance = np.sqrt(np.maximum(r*r + R_SUN*R_SUN - 2.*r*R_SUN*np.cos(phi) + z*z, 0.))
    hist, _, _ = np.histogram2d(
        ages[eligible], distance,
        bins=(ALIVE_AGE_DISTANCE_BIN_EDGES_GYR,
              ALIVE_COARSE_DISTANCE_BIN_EDGES_KPC),
        weights=w_all[eligible],
    )
    if result._alive_eligible_age_distance_hist is None:
        result._alive_eligible_age_distance_hist = np.zeros_like(hist)
    result._alive_eligible_age_distance_hist += hist


def _eligible_spatial_reweight(ages: np.ndarray, h: float, slope: float) -> np.ndarray:
    """Positive recent-history reweighting under the estimated global trend."""
    kernel = np.maximum(1. - np.asarray(ages)/h, 0.)
    if math.isfinite(slope):
        kernel *= np.exp(np.clip(-slope*np.asarray(ages), -35., 35.))
    return kernel


def _eligible_reservoir_distance_hist(result: MCRResult, h: float, slope: float):
    if not result.civs:
        return None
    rows = [c for c in result.civs
            if 0. <= T_NOW-float(c['t_birth']) < h
            and float(c.get('t_hab_end', T_NOW)) >= T_NOW]
    if not rows:
        return None
    ages = T_NOW - np.array([float(c['t_birth']) for c in rows])
    weights = np.array([float(c.get('statistical_weight', 1.)) for c in rows])
    weights *= _eligible_spatial_reweight(ages, h, slope)
    # Uniform reservoir samples are corrected for any capped stored fraction.
    if result.civs_seen > len(result.civs) > 0:
        weights *= result.civs_seen/len(result.civs)
    r = np.array([float(c['r']) for c in rows])
    z = np.array([float(c['z']) for c in rows])
    phi_now = np.array([float(c['phi']) +
                        float(c.get('omega_rad_gyr', V_CIRC_KPC_GYR/max(float(c['r']),.2))) *
                        (T_NOW-float(c.get('phi_reference_time', c['t_birth'])))
                        for c in rows])
    distance = np.sqrt(np.maximum(r*r + R_SUN*R_SUN - 2.*r*R_SUN*np.cos(phi_now) + z*z, 0.))
    hist, _ = np.histogram(distance, bins=ALIVE_COARSE_DISTANCE_BIN_EDGES_KPC, weights=weights)
    return hist

def _alive_spatial_histogram(result: MCRResult, params: Optional[ModelParams] = None):
    """Age-conditioned spatial intensity with exact paired-subset recombination.

    Use the additive age-distance histogram whenever a new simulation supplies
    it. Old checkpoints lack that histogram; their legacy reservoirs can be
    reweighted as an *approximation*, explicitly distinguished in the label.
    Never substitute an unrelated sparse survival histogram in modern modes.
    """
    modern = params is not None and params.alive_now_estimator in {
        'adaptive_birth_history', 'trend_adjusted_birth_history'}
    if not modern:
        return result._alive_distance_hist_weighted, 'survival_weighted_births'
    if params.alive_now_estimator == 'trend_adjusted_birth_history':
        h = float(getattr(result, 'alive_trend_window_gyr', 0.))
        slope = float(getattr(result, 'alive_trend_slope_per_gyr', float('nan')))
    else:
        h = float(getattr(result, 'alive_adaptive_window_gyr', 0.))
        slope = 0.
    if not h > 0 or not math.isfinite(h):
        return None, 'unresolved_no_eligible_spatial_window'
    all_hist = getattr(result, '_alive_eligible_age_distance_hist', None)
    if all_hist is not None:
        matrix = np.asarray(all_hist, dtype=float)
        expected_shape = (len(ALIVE_AGE_DISTANCE_BIN_EDGES_GYR)-1,
                          len(ALIVE_COARSE_DISTANCE_BIN_EDGES_KPC)-1)
        if matrix.shape != expected_shape:
            raise ValueError('Eligible age-distance histogram shape mismatch')
        ages = 0.5*(ALIVE_AGE_DISTANCE_BIN_EDGES_GYR[:-1]+
                    ALIVE_AGE_DISTANCE_BIN_EDGES_GYR[1:])
        weight = _eligible_spatial_reweight(ages, h, slope)
        hist = np.dot(weight, matrix)
        return hist, 'complete_eligible_age_distance_intensity'

    mixed = getattr(result, '_legacy_spatial_mix', None)
    if mixed is not None:
        parts = [_eligible_reservoir_distance_hist(subset, h, slope) for subset in mixed]
        if all(v is None for v in parts):
            return None, 'unresolved_legacy_high_o2_no_eligible_spatial_support'
        hist = np.zeros(len(ALIVE_COARSE_DISTANCE_BIN_EDGES_KPC)-1)
        for sign, v in zip((1.,-1.,1.),parts):
            if v is not None:
                hist += sign*v
        # On legacy snapshots the reservoirs may be independently capped;
        # clipping negative bins is an approximation, not an exact identity.
        hist = np.maximum(hist,0.)
        if float(np.sum(hist)) <= 0.:
            return None, 'unresolved_legacy_high_o2_subtraction'
        return hist, 'approximate_legacy_high_o2_reservoir_mixture'

    hist = _eligible_reservoir_distance_hist(result,h,slope)
    if hist is None or not np.any(hist > 0.):
        return None, 'unresolved_no_eligible_spatial_reservoir'
    method = ('eligible_birth_reservoir'
              if result.civs_seen <= len(result.civs)
              else 'subsampled_eligible_birth_reservoir')
    return hist, method


def _finalize_nearest_alive_civ(result: MCRResult, params: Optional[ModelParams] = None) -> None:
    """Conditional nearest distance, using time-consistent spatial weighting."""
    histogram, spatial_method = _alive_spatial_histogram(result, params)
    distance, p_any, method = _nearest_alive_from_intensity(result.n_alive_now, histogram)
    result.nearest_alive_civ_ly = distance
    result.probability_any_alive_civ = p_any
    result.nearest_alive_civ_method = f'{method}/{spatial_method}'


F_LIFE_SENSITIVITY_VALUES = (0.10, 0.25, 0.50, 0.75, 1.00)


def _f_life_sensitivity_summary(result: MCRResult, params: ModelParams) -> Dict[str, Dict[str, Optional[float]]]:
    """Scenario sensitivity, without pretending abiogenesis is linear in f_life.

    Under ``legacy_per_planet`` life is a single Bernoulli probability, and
    approximate expectation rescaling is mathematically appropriate holding
    every other draw fixed. Under the time-hazard origin model, raising
    ``f_life`` changes BOTH the probability of a first origin AND its timing;
    that changes the time left for hard evolutionary stages. Reweighting only
    by f_life would be a scientifically incorrect prediction, so return
    explicit unavailable values and require a fresh paired scenario run.
    """
    out: Dict[str, Dict[str, Optional[float]]] = {}
    if params.abiogenesis_clock != 'legacy_per_planet':
        for value in F_LIFE_SENSITIVITY_VALUES:
            out[f"{value:.2f}"] = {
                "f_life": float(value), "method": "requires_paired_rerun_for_time_hazard",
                "n_intelligent": None, "n_ever": None, "n_alive_now": None,
                "probability_any_alive_civ": None, "nearest_alive_civ_ly": None,
            }
        return out
    base = max(float(params.f_life), 1e-30)
    spatial_hist, _ = _alive_spatial_histogram(result, params)
    for value in F_LIFE_SENSITIVITY_VALUES:
        ratio = float(value) / base
        n_alive = (max(float(result.n_alive_now)*ratio,0.)
                   if math.isfinite(float(result.n_alive_now)) else float('nan'))
        distance, p_any, _ = _nearest_alive_from_intensity(n_alive, spatial_hist)
        out[f"{value:.2f}"] = {
            "f_life": float(value), "method": "linear_legacy_bernoulli_approximation",
            "n_intelligent": max(float(result.n_intelligent) * ratio, 0.0),
            "n_ever": max(float(result.n_ever) * ratio, 0.0),
            "n_alive_now": n_alive,
            "probability_any_alive_civ": p_any,
            "nearest_alive_civ_ly": distance,
        }
    return out


def _ensure_birth_age_hist(result: MCRResult, params: ModelParams) -> None:
    """Initialise recent-birth histograms for weighted alive-now estimation."""
    if result._birth_age_hist_weighted is not None and result._birth_age_hist_unweighted is not None:
        return

    bin_width = max(float(params.alive_rate_bin_width_gyr), 1e-6)
    max_window = min(T_NOW, max(float(params.alive_rate_max_window_gyr), float(params.alive_rate_window_gyr), bin_width))
    n_bins = max(1, int(math.ceil(max_window / bin_width)))
    result._birth_age_hist_weighted = np.zeros(n_bins, dtype=float)
    result._birth_age_hist_unweighted = np.zeros(n_bins, dtype=float)


def _add_weighted_birth_ages(result: MCRResult, t_birth: np.ndarray, weight: float, params: ModelParams) -> None:
    """Accumulate already-born civilisation birth ages in a recent-lookback histogram."""
    if len(t_birth) == 0:
        return

    _ensure_birth_age_hist(result, params)
    hist_w = result._birth_age_hist_weighted
    hist_u = result._birth_age_hist_unweighted
    if hist_w is None or hist_u is None:
        return

    bin_width = max(float(params.alive_rate_bin_width_gyr), 1e-6)
    max_window = len(hist_w) * bin_width
    age = T_NOW - np.asarray(t_birth, dtype=float)
    keep = (age >= 0.0) & (age < max_window)
    if not np.any(keep):
        return

    w = _per_item_weight(weight, len(age))
    idx = np.floor(age[keep] / bin_width).astype(int)
    idx = np.clip(idx, 0, len(hist_w) - 1)
    counts = np.bincount(idx, minlength=len(hist_w)).astype(float)
    hist_u += counts
    hist_w += np.bincount(idx, weights=w[keep], minlength=len(hist_w))


def _weighted_alive_recent_rate_estimate(
    result: MCRResult,
    params: ModelParams,
    galactic_average_alive: float,
) -> Tuple[float, float, float, float, float, str]:
    """
    Variance-reduced alive-now estimate for sampled and weighted modes.

    It estimates the current civilisation birth rate from a recent lookback window,
    widening that window until enough unweighted sampled births are present. This
    addresses two issues at once:
      - direct rare-event alive-now draws scale poorly;
      - full-history birth-rate checks assume a constant civilisation birth rate.
    """
    _ensure_birth_age_hist(result, params)
    hist_w = result._birth_age_hist_weighted
    hist_u = result._birth_age_hist_unweighted
    if hist_w is None or hist_u is None or len(hist_w) == 0:
        return float(galactic_average_alive), 0.0, 0.0, 0.0, 0.0, "galactic_average_rate_fallback"

    bin_width = max(float(params.alive_rate_bin_width_gyr), 1e-6)
    max_bins = len(hist_w)
    base_bins = max(1, int(math.ceil(max(float(params.alive_rate_window_gyr), bin_width) / bin_width)))
    bins = min(base_bins, max_bins)
    min_births = max(1, int(params.alive_rate_min_unweighted_births))

    while bins < max_bins and float(np.sum(hist_u[:bins])) < min_births:
        bins = min(max_bins, max(bins + 1, int(math.ceil(bins * 1.5))))

    window = float(bins) * bin_width
    recent_weighted = float(np.sum(hist_w[:bins]))
    recent_unweighted = float(np.sum(hist_u[:bins]))

    if window <= 0.0 or recent_unweighted <= 0.0:
        return float(galactic_average_alive), window, recent_weighted, recent_unweighted, 0.0, "galactic_average_rate_fallback"

    if recent_unweighted < min_births and bool(params.alive_rate_fallback_to_galactic):
        birth_rate = float(result.n_intelligent) / max(T_NOW, 1e-12)
        return float(galactic_average_alive), window, recent_weighted, recent_unweighted, birth_rate, "galactic_average_rate_fallback_low_sample"

    birth_rate = recent_weighted / window
    alive = birth_rate * _effective_lifetime_mean(params)
    return float(alive), window, recent_weighted, recent_unweighted, float(birth_rate), "recent_rate"


def _hab_key(v: float) -> str:
    if v == -1:
        return "-1"
    if v == 0:
        return "0"
    if v == 0.5:
        return "0.5"
    if v == 1:
        return "1"
    if v == 2:
        return "2"
    if v == 4:
        return "4"
    return str(v)


def _aggregate_episode_importance(parent: np.ndarray, importance: Optional[np.ndarray], n_parents: int) -> np.ndarray:
    """Planet-level importance weight: product over its independent episodes."""
    out = np.ones(n_parents)
    if importance is not None and len(parent):
        np.multiply.at(out, np.asarray(parent, dtype=int), np.asarray(importance, dtype=float))
    return out


def _aggregate_episode_habitat_states(parent: np.ndarray, final_state: np.ndarray,
                                      present_state: np.ndarray, snapshot_valid: np.ndarray,
                                      reaches_final_epoch: np.ndarray, n_parents: int):
    """Return ONE state per planet at each epoch, never a maximum over history.

    A biosphere terminated 2 Gyr ago must not be reported as alive today just
    because it reached high complexity during an earlier independent segment.
    """
    parent = np.asarray(parent,dtype=int)
    final = np.zeros(n_parents,dtype=float)
    present = np.zeros(n_parents,dtype=float)
    has_present = np.zeros(n_parents,dtype=bool)
    if len(parent):
        np.maximum.at(final,parent,np.where(reaches_final_epoch,final_state,0.))
        np.maximum.at(present,parent,np.where(snapshot_valid,present_state,0.))
        np.logical_or.at(has_present,parent,snapshot_valid)
    return final,present,has_present


def _add_hab_counts(target: Dict[str, float], hab: np.ndarray, weight=1.0) -> None:
    if len(hab) == 0:
        return
    w = _per_item_weight(weight, len(hab))
    vals, inverse = np.unique(hab, return_inverse=True)
    sums = np.bincount(inverse.reshape(-1), weights=w, minlength=len(vals))
    for v, c in zip(vals, sums):
        k = _hab_key(float(v))
        target[k] = float(target.get(k, 0.0)) + float(c)


def _inc_counter(d: Dict[str, float], key: str, value: float) -> None:
    d[key] = float(d.get(key, 0.0)) + float(value)


def _reservoir_extend(sample: List[float], values: np.ndarray, max_size: int, rng: np.random.Generator, seen_start: int = 0) -> int:
    """Reservoir-sample scalar values into sample. Returns total seen after values."""
    seen = int(seen_start)
    if max_size <= 0:
        return seen + len(values)

    for value in values:
        seen += 1
        if len(sample) < max_size:
            sample.append(float(value))
        else:
            j = int(rng.integers(0, seen))
            if j < max_size:
                sample[j] = float(value)
    return seen


def _reservoir_add_civs(result: MCRResult, civ_batch: List[dict], params: ModelParams, rng: np.random.Generator) -> None:
    max_size = params.max_civs_for_icp
    if max_size <= 0:
        result.civs_seen += len(civ_batch)
        return

    for civ in civ_batch:
        result.civs_seen += 1
        if len(result.civs) < max_size:
            result.civs.append(civ)
        else:
            j = int(rng.integers(0, result.civs_seen))
            if j < max_size:
                result.civs[j] = civ


def _galactic_phi_at_time(r_gal: np.ndarray, phi_at_present: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Circular-orbit azimuth at time t from a T_NOW reference azimuth."""
    r = np.maximum(np.asarray(r_gal, dtype=float), 0.2)
    phi0 = np.asarray(phi_at_present, dtype=float)
    tt = np.asarray(t, dtype=float)
    omega = V_CIRC_KPC_GYR / r
    return (phi0 + omega * (tt - T_NOW)) % (2.0 * np.pi)


def _account_civilisations(
    result: MCRResult,
    first_ceti_time: np.ndarray,
    biological_start: np.ndarray,
    r_gal: np.ndarray,
    phi: np.ndarray,
    z_gal: np.ndarray,
    t_hab_end: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
    gap_state: Dict[str, float],
) -> None:
    crossing = _copt_emergence_times(first_ceti_time, biological_start, t_hab_end, params)
    intel = np.isfinite(crossing)
    if not np.any(intel):
        return
    n_intel = int(np.sum(intel))
    t_life = _draw_lifetimes(n_intel, rng, params)
    result._t_life_sum += float(t_life.sum())
    result._t_life_count += float(n_intel)
    t_birth = np.asarray(biological_start, dtype=float)[intel] + crossing[intel]
    hab_end = np.asarray(t_hab_end, dtype=float)[intel]
    t_death = np.minimum(t_birth + t_life, hab_end)
    _add_convolution_births(result, t_birth, hab_end, 1.0, params)
    _add_eligible_age_distance(result, t_birth, hab_end, np.asarray(r_gal)[intel],
                               np.asarray(phi)[intel], np.asarray(z_gal)[intel], 1.0)
    already_born = t_birth <= T_NOW
    alive_now = already_born & (T_NOW <= t_death)
    p_alive = _alive_now_probability(t_birth, params) * (hab_end >= T_NOW)
    _add_alive_distance_expectation(
        result, p_alive, np.asarray(r_gal, dtype=float)[intel],
        np.asarray(phi, dtype=float)[intel], np.asarray(z_gal, dtype=float)[intel], 1.0,
    )

    result.n_ever += float(n_intel)
    result.n_intelligent += float(np.sum(already_born))
    result.n_alive_now += float(np.sum(alive_now))
    result.n_alive_now_direct += float(np.sum(alive_now))
    result.n_alive_now_survival += float(np.sum(p_alive))
    _add_weighted_birth_ages(result, t_birth[already_born], 1.0, params)

    born_r = np.asarray(r_gal, dtype=float)[intel][already_born]
    _reservoir_extend(result.r_intelligent, born_r, params.max_radial_samples, rng)
    past_deaths = t_death[t_death < T_NOW]
    if len(past_deaths) > 0:
        gap_state["last_past_death"] = max(gap_state["last_past_death"], float(np.max(past_deaths)))
    future_births = t_birth[t_birth > T_NOW]
    if len(future_births) > 0:
        gap_state["first_future_birth"] = min(gap_state["first_future_birth"], float(np.min(future_births)))

    intel_r = np.asarray(r_gal, dtype=float)[intel]
    intel_phi_ref = np.asarray(phi, dtype=float)[intel]
    intel_z = np.asarray(z_gal, dtype=float)[intel]
    phi_birth = _galactic_phi_at_time(intel_r, intel_phi_ref, t_birth)
    civ_batch = []
    for j in range(n_intel):
        civ_batch.append({
            "r": float(intel_r[j]),
            "phi": float(phi_birth[j]),
            "phi_reference_time": float(t_birth[j]),
            "omega_rad_gyr": float(V_CIRC_KPC_GYR / max(float(intel_r[j]), 0.2)),
            "z": float(intel_z[j]),
            "t_birth": float(t_birth[j]),
            "t_death": float(t_death[j]),
            "t_hab_end": float(hab_end[j]),
            "future": not bool(already_born[j]),
            "statistical_weight": 1.0,
        })
    _reservoir_add_civs(result, civ_batch, params, rng)


def _account_civilisations_weighted(
    result: MCRResult,
    first_ceti_time: np.ndarray,
    biological_start: np.ndarray,
    r_gal: np.ndarray,
    phi: np.ndarray,
    z_gal: np.ndarray,
    t_hab_end: np.ndarray,
    weight: float,
    rng: np.random.Generator,
    params: ModelParams,
    gap_state: Dict[str, float],
    importance: Optional[np.ndarray] = None,
) -> None:
    """Weighted accounting from first CETI threshold crossing, not terminal state.

    ``importance`` holds per-history likelihood-ratio weights from the
    rare-event sampler; all expected counts and histograms use
    weight*importance. Capped reservoirs (radii, civilization catalogue) are
    filled from an importance-thinned stream so they stay representative.
    """
    crossing = _copt_emergence_times(first_ceti_time, biological_start, t_hab_end, params)
    intel = np.isfinite(crossing)
    if not np.any(intel):
        return
    n_intel = int(np.sum(intel))
    imp = (np.ones(n_intel) if importance is None
           else np.asarray(importance, dtype=float)[intel])
    w = float(weight) * imp
    t_birth = np.asarray(biological_start, dtype=float)[intel] + crossing[intel]
    hab_end = np.asarray(t_hab_end, dtype=float)[intel]
    _add_convolution_births(result, t_birth, hab_end, w, params)
    _add_eligible_age_distance(result, t_birth, hab_end, np.asarray(r_gal)[intel],
                               np.asarray(phi)[intel], np.asarray(z_gal)[intel], w)
    already_born = t_birth <= T_NOW
    p_alive = _alive_now_probability(t_birth, params) * (hab_end >= T_NOW)
    _add_alive_distance_expectation(
        result, p_alive, np.asarray(r_gal, dtype=float)[intel],
        np.asarray(phi, dtype=float)[intel], np.asarray(z_gal, dtype=float)[intel], w,
    )
    _add_weighted_birth_ages(result, t_birth[already_born], w[already_born], params)

    t_life_sample = _draw_lifetimes(n_intel, rng, params)
    t_death = np.minimum(t_birth + t_life_sample, hab_end)
    direct_alive = already_born & (T_NOW <= t_death)
    result.n_ever += float(np.sum(w))
    result.n_intelligent += float(np.sum(w[already_born]))
    result.n_alive_now += float(np.sum(p_alive * w))
    result.n_alive_now_direct += float(np.sum(w[direct_alive]))
    result.n_alive_now_survival += float(np.sum(p_alive * w))
    result._t_life_sum += float(np.sum(w)) * _effective_lifetime_mean(params)
    result._t_life_count += float(np.sum(w))

    # Thinning keeps the capped reservoirs an unbiased sample of the model
    # population (importance weights of successful histories are <= ~1).
    keep_sample = (np.ones(n_intel, dtype=bool) if importance is None
                   else rng.random(n_intel) < np.clip(imp, 0.0, 1.0))
    born_r = np.asarray(r_gal, dtype=float)[intel][already_born & keep_sample]
    _reservoir_extend(result.r_intelligent, born_r, params.max_radial_samples, rng)
    past_deaths = t_death[t_death < T_NOW]
    if len(past_deaths) > 0:
        gap_state["last_past_death"] = max(gap_state["last_past_death"], float(np.max(past_deaths)))
    future_births = t_birth[t_birth > T_NOW]
    if len(future_births) > 0:
        gap_state["first_future_birth"] = min(gap_state["first_future_birth"], float(np.min(future_births)))

    intel_r = np.asarray(r_gal, dtype=float)[intel]
    intel_phi_ref = np.asarray(phi, dtype=float)[intel]
    intel_z = np.asarray(z_gal, dtype=float)[intel]
    phi_birth = _galactic_phi_at_time(intel_r, intel_phi_ref, t_birth)
    civ_batch = []
    for j in range(n_intel):
        if not keep_sample[j]:
            continue
        civ_batch.append({
            "r": float(intel_r[j]),
            "phi": float(phi_birth[j]),
            "phi_reference_time": float(t_birth[j]),
            "omega_rad_gyr": float(V_CIRC_KPC_GYR / max(float(intel_r[j]), 0.2)),
            "z": float(intel_z[j]),
            "t_birth": float(t_birth[j]),
            "t_death": float(t_death[j]),
            "t_hab_end": float(hab_end[j]),
            "future": not bool(already_born[j]),
            "statistical_weight": float(weight),
        })
    _reservoir_add_civs(result, civ_batch, params, rng)


def _add_fast_convolution(comparison, birth, hab_end, weight, params):
    temporary = MCRResult()
    for name in ["weighted", "weight2", "unweighted"]:
        raw = comparison.get("_convolution_"+name)
        if raw is not None:
            setattr(temporary, "_birth_convolution_"+name, np.asarray(raw, dtype=float))
    _add_convolution_births(temporary, birth, hab_end, weight, params)
    for name in ["weighted", "weight2", "unweighted"]:
        comparison["_convolution_"+name] = getattr(temporary, "_birth_convolution_"+name).tolist()


def _ensure_fast_comparison(comparison: Dict[str, object], params: ModelParams) -> None:
    if comparison:
        return
    bin_width = max(float(params.alive_rate_bin_width_gyr), 1e-6)
    max_window = min(T_NOW, max(float(params.alive_rate_max_window_gyr), float(params.alive_rate_window_gyr), bin_width))
    n_bins = max(1, int(math.ceil(max_window / bin_width)))
    comparison.update({
        "n_intelligent": 0.0,
        "n_alive_now": 0.0,
        "n_ever": 0.0,
        "n_alive_now_direct_draw": 0.0,
        "n_alive_now_survival_expectation": 0.0,
        "hab_counts": {"-1": 0.0, "0": 0.0, "0.5": 0.0, "1": 0.0, "2": 0.0, "4": 0.0},
        "_birth_hist_weighted": [0.0] * n_bins,
        "_birth_hist_unweighted": [0.0] * n_bins,
    })


def _add_fast_birth_hist(comparison: Dict[str, object], t_birth: np.ndarray, weight: float, params: ModelParams) -> None:
    born_age = T_NOW - np.asarray(t_birth, dtype=float)
    hist_w = np.asarray(comparison["_birth_hist_weighted"], dtype=float)
    hist_u = np.asarray(comparison["_birth_hist_unweighted"], dtype=float)
    width = max(float(params.alive_rate_bin_width_gyr), 1e-6)
    keep = (born_age >= 0.0) & (born_age < len(hist_w) * width)
    w = _per_item_weight(weight, len(born_age))
    if np.any(keep):
        idx = np.clip(np.floor(born_age[keep] / width).astype(int), 0, len(hist_w) - 1)
        counts = np.bincount(idx, minlength=len(hist_w)).astype(float)
        hist_u += counts
        hist_w += np.bincount(idx, weights=w[keep], minlength=len(hist_w))
    comparison["_birth_hist_weighted"] = hist_w.tolist()
    comparison["_birth_hist_unweighted"] = hist_u.tolist()


def _account_fast_comparison(
    comparison: Dict[str, object],
    hab: np.ndarray,
    first_ceti_time: np.ndarray,
    biological_start: np.ndarray,
    t_hab_end: np.ndarray,
    rng: np.random.Generator,
    params: ModelParams,
) -> None:
    _ensure_fast_comparison(comparison, params)
    _add_hab_counts(comparison["hab_counts"], hab)
    crossing = _copt_emergence_times(first_ceti_time, biological_start, t_hab_end, params)
    intel = np.isfinite(crossing)
    if not np.any(intel):
        return
    n_intel = int(np.sum(intel))
    t_birth = np.asarray(biological_start, dtype=float)[intel] + crossing[intel]
    hab_end = np.asarray(t_hab_end, dtype=float)[intel]
    already_born = t_birth <= T_NOW
    lifetimes = _draw_lifetimes(n_intel, rng, params)
    direct = already_born & (T_NOW <= np.minimum(t_birth + lifetimes, hab_end))
    comparison["n_ever"] += float(n_intel)
    comparison["n_intelligent"] += float(np.sum(already_born))
    comparison["n_alive_now_direct_draw"] += float(np.sum(direct))
    comparison["n_alive_now_survival_expectation"] += float(
        np.sum(_alive_now_probability(t_birth, params) * (hab_end >= T_NOW))
    )
    _add_fast_convolution(comparison, t_birth, hab_end, 1.0, params)
    _add_fast_birth_hist(comparison, t_birth[already_born], 1.0, params)


def _account_fast_comparison_weighted(
    comparison: Dict[str, object],
    hab: np.ndarray,
    first_ceti_time: np.ndarray,
    biological_start: np.ndarray,
    t_hab_end: np.ndarray,
    weight,
    params: ModelParams,
) -> None:
    _ensure_fast_comparison(comparison, params)
    w_all = _per_item_weight(weight, len(np.asarray(first_ceti_time)))
    _add_hab_counts(comparison["hab_counts"], hab, w_all)
    crossing = _copt_emergence_times(first_ceti_time, biological_start, t_hab_end, params)
    intel = np.isfinite(crossing)
    if not np.any(intel):
        return
    t_birth = np.asarray(biological_start, dtype=float)[intel] + crossing[intel]
    hab_end = np.asarray(t_hab_end, dtype=float)[intel]
    w = w_all[intel]
    already_born = t_birth <= T_NOW
    comparison["n_ever"] += float(np.sum(w))
    comparison["n_intelligent"] += float(np.sum(w[already_born]))
    comparison["n_alive_now_survival_expectation"] += float(
        np.sum(_alive_now_probability(t_birth, params) * (hab_end >= T_NOW) * w))
    _add_fast_convolution(comparison, t_birth, hab_end, w, params)
    _add_fast_birth_hist(comparison, t_birth[already_born], w[already_born], params)


def _finalize_fast_comparison(
    comparison: Dict[str, object],
    params: ModelParams,
    force_recent_method: Optional[str] = None,
) -> None:
    """Finalize the fast comparison with the same alive-now estimator policy.

    The fast comparison is an alternate accounting path for the *same* Monte Carlo
    realization.  Its recent-birth histogram can have a different raw sample count,
    so allowing it to independently switch between recent-rate and Galactic-average
    fallback estimators makes the comparison mix two estimators.  When the main
    result has already selected a recent-rate policy, force the comparison to use
    that same policy while retaining its own birth-rate data.
    """
    if not comparison:
        return
    t_eff = _effective_lifetime_mean(params)
    n_intel = float(comparison.get("n_intelligent", 0.0))
    rate_alive = n_intel * t_eff / T_NOW
    temp = MCRResult(n_intelligent=n_intel)
    temp._birth_age_hist_weighted = np.asarray(comparison.get("_birth_hist_weighted", []), dtype=float)
    temp._birth_age_hist_unweighted = np.asarray(comparison.get("_birth_hist_unweighted", []), dtype=float)
    recent_alive, window, weighted, unweighted, birth_rate, method = _weighted_alive_recent_rate_estimate(temp, params, rate_alive)

    if force_recent_method is not None and params.alive_now_estimator == "recent_rate":
        if force_recent_method.startswith("galactic_average_rate_fallback"):
            method = force_recent_method
            birth_rate = n_intel / max(T_NOW, 1e-12)
            recent_alive = rate_alive
        elif force_recent_method == "recent_rate":
            method = "recent_rate"
            if window > 0.0 and weighted > 0.0:
                birth_rate = weighted / window
                recent_alive = birth_rate * t_eff
            else:
                birth_rate = n_intel / max(T_NOW, 1e-12)
                recent_alive = rate_alive

    comparison["n_alive_now_rate_estimate"] = rate_alive
    comparison["n_alive_now_recent_rate_estimate"] = recent_alive
    comparison["n_alive_now_recent_method"] = method
    comparison["alive_recent_window_gyr"] = window
    comparison["alive_recent_births_unweighted"] = unweighted
    comparison["alive_recent_birth_rate"] = birth_rate
    for name in ["weighted", "weight2", "unweighted"]:
        raw = comparison.get("_convolution_"+name)
        if raw is not None:
            setattr(temp, "_birth_convolution_"+name, np.asarray(raw, dtype=float))
    value, se, effective = _convolution_estimate(temp, params)
    (adaptive, adaptive_se, adaptive_ess, adaptive_rate, adaptive_window,
     adaptive_births, adaptive_method, adaptive_sensitivity) = _adaptive_birth_history_estimate(temp, params)
    comparison["n_alive_now_adaptive"] = adaptive
    comparison["alive_adaptive_mc_se"] = adaptive_se
    comparison["alive_adaptive_effective_cells"] = adaptive_ess
    comparison["alive_adaptive_birth_rate"] = adaptive_rate
    comparison["alive_adaptive_window_gyr"] = adaptive_window
    comparison["alive_adaptive_eligible_births"] = adaptive_births
    comparison["alive_adaptive_method"] = adaptive_method
    comparison["alive_adaptive_bandwidth_sensitivity"] = adaptive_sensitivity
    (trend, trend_se, trend_ess, trend_rate, trend_window, trend_births,
     trend_slope, trend_method, trend_sensitivity) = _trend_adjusted_birth_history_estimate(temp,params)
    comparison["n_alive_now_trend"] = trend
    comparison["alive_trend_mc_se"] = trend_se
    comparison["alive_trend_effective_cells"] = trend_ess
    comparison["alive_trend_birth_rate"] = trend_rate
    comparison["alive_trend_window_gyr"] = trend_window
    comparison["alive_trend_eligible_births"] = trend_births
    comparison["alive_trend_slope_per_gyr"] = trend_slope
    # Fast comparison is a separate sampled population: carry its own
    # short-timescale diagnostic instead of borrowing the main run's warning.
    (trend_recent_support, trend_recent_ratio, trend_recent_condition) = (
        _trend_recent_rate_diagnostic(temp, params, trend_rate, trend_slope))
    comparison["alive_trend_recent_support"] = trend_recent_support
    comparison["alive_trend_recent_window_gyr"] = min(0.1, T_NOW)
    comparison["alive_trend_recent_rate_ratio"] = trend_recent_ratio
    if not trend_method.startswith("unresolved"):
        trend_method += "_" + trend_recent_condition
    comparison["alive_trend_method"] = trend_method
    comparison["alive_trend_bandwidth_sensitivity"] = trend_sensitivity
    comparison["n_alive_now_convolution"] = value
    comparison["alive_convolution_mc_se"] = se
    comparison["alive_convolution_effective_cells"] = effective
    if params.alive_now_estimator == "trend_adjusted_birth_history":
        comparison["n_alive_now"] = trend
        comparison["n_alive_now_recent_method"] = trend_method
    elif params.alive_now_estimator == "adaptive_birth_history":
        comparison["n_alive_now"] = adaptive
        comparison["n_alive_now_recent_method"] = adaptive_method
    elif params.alive_now_estimator == "birth_history_convolution":
        comparison["n_alive_now"] = value
        comparison["n_alive_now_recent_method"] = "birth_history_convolution"
    elif params.alive_now_estimator == "survival_sample":
        comparison["n_alive_now"] = float(comparison.get("n_alive_now_survival_expectation", 0.0))
    elif params.alive_now_estimator == "galactic_average_rate":
        comparison["n_alive_now"] = rate_alive
    else:
        comparison["n_alive_now"] = recent_alive


def _sample_validation_planets(
    tau_store: List[float],
    r_store: List[float],
    tau: np.ndarray,
    r_gal: np.ndarray,
    max_size: int,
    rng: np.random.Generator,
    state: Dict[str, int],
) -> None:
    if max_size <= 0:
        return

    for t, r in zip(tau, r_gal):
        state["seen"] = state.get("seen", 0) + 1
        if len(tau_store) < max_size:
            tau_store.append(float(t))
            r_store.append(float(r))
        else:
            j = int(rng.integers(0, state["seen"]))
            if j < max_size:
                tau_store[j] = float(t)
                r_store[j] = float(r)


def _serial_validation_summary(
    tau: np.ndarray,
    r_gal: np.ndarray,
    params: ModelParams,
    seed: int,
) -> Dict[str, object]:
    if len(tau) == 0:
        return {}

    rng_serial = np.random.default_rng(seed + 9_101_003)
    rng_vec = np.random.default_rng(seed + 7_707_003)
    rng_fast = np.random.default_rng(seed + 5_303_003)

    serial_h = []
    serial_t = []
    for t, r in zip(tau, r_gal):
        h, te = _evolve_life(float(t), float(r), rng_serial, params)
        serial_h.append(h)
        serial_t.append(te)
    serial_h = np.array(serial_h, dtype=float)
    serial_t = np.array(serial_t, dtype=float)

    vec_h, vec_t = _evolve_life_batch_extinction(tau, r_gal, rng_vec, params)
    fast_h, fast_t = _evolve_life_batch_fast(tau, r_gal, rng_fast, params)

    def pack(label: str, h: np.ndarray, te: np.ndarray) -> Dict[str, object]:
        d = {"label": label, "n": int(len(h))}
        d["rate_hab_ge_civ"] = float(np.mean(h >= params.civilisation_hab_min)) if len(h) else float("nan")
        d["rate_hab_eq_4"] = float(np.mean(h == 4.0)) if len(h) else float("nan")
        d["rate_annihilated"] = float(np.mean(h == -1.0)) if len(h) else float("nan")
        civ_t = te[h >= params.civilisation_hab_min]
        d["mean_t_elapsed_civ_gyr"] = float(np.mean(civ_t)) if len(civ_t) else None
        counts = {"-1": 0.0, "0": 0.0, "0.5": 0.0, "1": 0.0, "2": 0.0, "4": 0.0}
        _add_hab_counts(counts, h)
        d["hab_counts"] = counts
        return d

    return {
        "serial_reference": pack("serial_reference", serial_h, serial_t),
        "vectorized_full_extinction": pack("vectorized_full_extinction", vec_h, vec_t),
        "fast_no_extinction_effect": pack("fast_no_extinction_effect", fast_h, fast_t),
    }


class GracefulStopRequested(RuntimeError):
    """Raised only after the current safe checkpoint boundary has been persisted."""


def _json_sanitize(value):
    """Replace nonfinite JSON numbers with null without losing unresolved flags."""
    if isinstance(value, dict):
        return {str(k): _json_sanitize(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(v) for v in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _float_or_nan(value):
    return float('nan') if value is None else float(value)


class CheckpointWriter:
    """Durable completed-MCR summaries plus full in-progress MCR snapshots.

    Completed MCRs still append a compact JSONL row for inspection and backwards
    compatible summary resume.  In addition, each active MCR owns one atomic
    binary snapshot containing the *full resumable population-synthesis state*:
    RNG states, birth/convolution histograms, diagnostic reservoirs, validation
    state, high-O2 paired branch state, filter counters, and the next stellar
    chunk index.  The binary file is replaced atomically after every completed
    stellar chunk, so a very large MCR can resume inside the realisation instead
    of restarting from chunk zero.
    """

    def __init__(self, enabled: bool, checkpoint_dir: str, prefix: str, fsync: bool = False):
        self.enabled = enabled
        self.checkpoint_dir = Path(checkpoint_dir)
        self.prefix = prefix
        self.fsync = bool(fsync)
        # A process may only replace a progress file it created itself or
        # successfully loaded for resume. This is a hard backend guard against
        # a fresh run clobbering an older partial MCR that happens to share the
        # same scenario/seed filename.
        self._owned_progress_paths: set[str] = set()
        if self.enabled:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def safe_label(label: str) -> str:
        return label.replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "")

    @staticmethod
    def params_signature(params: ModelParams) -> str:
        return json.dumps(asdict(params), sort_keys=True, separators=(",", ":"))

    def path_for_label(self, label: str) -> Path:
        safe_label = self.safe_label(label)
        return self.checkpoint_dir / f"{self.prefix}_{safe_label}.jsonl"

    def progress_path(self, label: str, seed: int) -> Path:
        safe_label = self.safe_label(label)
        return self.checkpoint_dir / f"{self.prefix}_{safe_label}_seed{int(seed)}.progress.pkl"

    def _fsync_parent_dir(self, path: Path) -> None:
        if not self.fsync or os.name == "nt":
            return
        try:
            fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass

    def write_progress(
        self,
        label: str,
        mcr_index: int,
        seed: int,
        n_stars: int,
        scale: float,
        params: ModelParams,
        next_chunk: int,
        n_chunks: int,
        state: dict,
        run_context: Optional[dict] = None,
        finalized: bool = False,
    ) -> None:
        """Atomically replace one full in-progress MCR snapshot."""
        if not self.enabled:
            return
        path = self.progress_path(label, seed)
        path_key = str(path.resolve())
        if path.exists() and path_key not in self._owned_progress_paths:
            raise FileExistsError(
                f"Refusing to overwrite pre-existing progress checkpoint: {path}. "
                "Start a new run in a new checkpoint directory, or use Resume so the existing checkpoint is loaded first."
            )
        payload = {
            "checkpoint_version": 6,
            "kind": "population_progress",
            "model_version": MODEL_VERSION,
            "source_sha256": MODEL_SOURCE_SHA256,
            "label": label,
            "mcr_index": int(mcr_index),
            "seed": int(seed),
            "n_stars": int(n_stars),
            "scale": float(scale),
            "params_signature": self.params_signature(params),
            "run_context": run_context or {},
            "next_chunk": int(next_chunk),
            "n_chunks": int(n_chunks),
            "finalized": bool(finalized),
            "state": state,
        }
        tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
        try:
            with tmp.open("wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
                if self.fsync:
                    os.fsync(f.fileno())
            os.replace(tmp, path)
            self._owned_progress_paths.add(path_key)
            self._fsync_parent_dir(path)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    def load_progress(
        self,
        label: str,
        seed: int,
        n_stars: int,
        scale: float,
        params: ModelParams,
        run_context: Optional[dict] = None,
    ) -> Optional[dict]:
        """Load one exact-match full MCR snapshot, or return ``None`` safely."""
        if not self.enabled:
            return None
        path = self.progress_path(label, seed)
        if not path.exists():
            return None
        try:
            with path.open("rb") as f:
                payload = pickle.load(f)
        except Exception as exc:
            warnings.warn(f"Ignoring unreadable progress checkpoint {path}: {exc}")
            return None
        if not isinstance(payload, dict) or payload.get("kind") != "population_progress":
            return None
        payload_version = str(payload.get("model_version", ""))
        payload_source = str(payload.get("source_sha256", ""))
        if payload_version == MODEL_VERSION:
            if payload_source != MODEL_SOURCE_SHA256:
                return None
        elif _PROGRESS_COMPATIBLE_SOURCE_SHA256.get(payload_version) != payload_source:
            return None
        if payload.get("label") != label:
            return None
        if int(payload.get("seed", -1)) != int(seed):
            return None
        if int(payload.get("n_stars", -1)) != int(n_stars):
            return None
        if abs(float(payload.get("scale", float("nan"))) - float(scale)) > 1e-12:
            return None
        if payload.get("run_context", {}) != (run_context or {}):
            return None
        if payload.get("params_signature") != self.params_signature(params):
            return None
        if not isinstance(payload.get("state"), dict):
            return None
        # Successful validation explicitly grants this process ownership of the
        # file for subsequent atomic checkpoint updates during Resume.
        self._owned_progress_paths.add(str(path.resolve()))
        return payload

    def clear_progress(self, label: str, seed: int) -> None:
        if not self.enabled:
            return
        try:
            self.progress_path(label, seed).unlink(missing_ok=True)
        except OSError:
            pass

    def write_mcr(
        self,
        label: str,
        mcr_index: int,
        seed: int,
        n_stars: int,
        scale: float,
        result: MCRResult,
        params: ModelParams,
        run_context: Optional[dict] = None,
    ) -> None:
        if not self.enabled:
            return

        path = self.path_for_label(label)
        payload = {
            "checkpoint_version": 5,
            "model_version": MODEL_VERSION,
            "source_sha256": MODEL_SOURCE_SHA256,
            "run_context": run_context or {},
            "n_alive_now_convolution": result.n_alive_now_convolution,
            "alive_convolution_mc_se": result.alive_convolution_mc_se,
            "alive_convolution_effective_cells": result.alive_convolution_effective_cells,
            "convolution_recent_birth_rate": result.convolution_recent_birth_rate,
            "n_alive_now_adaptive": result.n_alive_now_adaptive,
            "alive_adaptive_mc_se": result.alive_adaptive_mc_se,
            "alive_adaptive_effective_cells": result.alive_adaptive_effective_cells,
            "alive_adaptive_birth_rate": result.alive_adaptive_birth_rate,
            "alive_adaptive_window_gyr": result.alive_adaptive_window_gyr,
            "alive_adaptive_eligible_births": result.alive_adaptive_eligible_births,
            "alive_adaptive_method": result.alive_adaptive_method,
            "alive_adaptive_bandwidth_sensitivity": result.alive_adaptive_bandwidth_sensitivity,
            "n_alive_now_trend": result.n_alive_now_trend,
            "_technological_survival_sum": result._technological_survival_sum,
            "n_technological_now_scenario": result.n_technological_now_scenario,
            "n_technological_now_upper_bound": result.n_technological_now_upper_bound,
            "alive_trend_mc_se": result.alive_trend_mc_se,
            "alive_trend_effective_cells": result.alive_trend_effective_cells,
            "alive_trend_birth_rate": result.alive_trend_birth_rate,
            "alive_trend_window_gyr": result.alive_trend_window_gyr,
            "alive_trend_eligible_births": result.alive_trend_eligible_births,
            "alive_trend_slope_per_gyr": result.alive_trend_slope_per_gyr,
            "alive_trend_bandwidth_sensitivity": result.alive_trend_bandwidth_sensitivity,
            "alive_trend_method": result.alive_trend_method,
            "alive_trend_recent_support": result.alive_trend_recent_support,
            "alive_trend_recent_window_gyr": result.alive_trend_recent_window_gyr,
            "alive_trend_recent_rate_ratio": result.alive_trend_recent_rate_ratio,
            "nearest_alive_civ_ly": result.nearest_alive_civ_ly,
            "probability_any_alive_civ": result.probability_any_alive_civ,
            "nearest_alive_civ_method": result.nearest_alive_civ_method,
            "f_life_sensitivity": result.f_life_sensitivity,
            "high_o2_upper_n_intelligent": result.high_o2_upper_n_intelligent,
            "high_o2_upper_n_alive_now": result.high_o2_upper_n_alive_now,
            "high_o2_upper_n_ever": result.high_o2_upper_n_ever,
            "high_o2_upper_nearest_alive_civ_ly": result.high_o2_upper_nearest_alive_civ_ly,
            "high_o2_upper_probability_any_alive_civ": result.high_o2_upper_probability_any_alive_civ,
            "high_o2_bracket_method": result.high_o2_bracket_method,
            "complete": True,
            "label": label,
            "mcr_index": int(mcr_index),
            "seed": int(seed),
            "n_stars": int(n_stars),
            "scale": float(scale),
            "params_signature": self.params_signature(params),
            "n_intelligent_unscaled": float(result.n_intelligent),
            "n_alive_now_unscaled": float(result.n_alive_now),
            "n_ever_unscaled": float(result.n_ever),
            "n_intelligent_scaled": float(result.n_intelligent * scale),
            "n_alive_now_scaled": float(result.n_alive_now * scale),
            "n_ever_scaled": float(result.n_ever * scale),
            "effective_t_civ_mean_gyr": (
                result._t_life_sum / result._t_life_count if result._t_life_count > 0 else params.t_civ_mean
            ),
            "time_since_last_death_gyr": result.time_since_last_death,
            "time_until_next_birth_gyr": result.time_until_next_birth,
            "hab_counts_unscaled": result.hab_counts,
            "hab_counts_present_unscaled": result.hab_counts_present,
            "hab_counts_horizon_unscaled": result.hab_counts_horizon,
            "present_day_star_equivalent": float(result.present_day_star_equivalent),
            "birth_history_star_equivalent": float(result.birth_history_star_equivalent),
            "filter_counts": result.filter_counts,
            "comparison_fast": result.comparison_fast,
            "validation": result.validation,
            "stored_radial_samples": len(result.r_intelligent),
            "stored_civ_samples": len(result.civs),
            "civs_seen_for_reservoir": int(result.civs_seen),
            "alive_now_estimator": params.alive_now_estimator,
            "n_alive_now_direct_draw": float(getattr(result, "n_alive_now_direct", result.n_alive_now)),
            "n_alive_now_survival_sample": float(getattr(result, "n_alive_now_survival", result.n_alive_now)),
            "n_alive_now_rate_estimate": float(getattr(result, "n_alive_now_rate", result.n_alive_now)),
            "n_alive_now_recent_rate_estimate": float(getattr(result, "n_alive_now_recent_rate", result.n_alive_now)),
            "n_alive_now_recent_birth_rate": float(getattr(result, "n_alive_now_recent_birth_rate", 0.0)),
            "n_alive_now_recent_method": getattr(result, "n_alive_now_recent_method", None),
            "catalogue_weight_factor": float(getattr(result, "catalogue_weight_factor", 1.0)),
            "alive_recent_window_gyr": getattr(result, "_alive_recent_window_gyr", None),
            "alive_recent_births_weighted": float(getattr(result, "_alive_recent_births_weighted", 0.0)),
            "alive_recent_births_unweighted": float(getattr(result, "_alive_recent_births_unweighted", 0.0)),
            "params": asdict(params),
        }

        line = json.dumps(_json_sanitize(payload), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            if self.fsync:
                os.fsync(f.fileno())

    def load_completed_mcrs(
        self,
        label: str,
        seeds: List[int],
        n_stars: int,
        scale: float,
        params: ModelParams,
        run_context: Optional[dict] = None,
    ) -> Dict[int, dict]:
        """Load resumable completed MCR payloads for this exact run configuration.

        Reads JSONL line-by-line and keeps only the latest valid record per seed.
        Corrupt or partial trailing lines are ignored, which makes interrupted
        writes recoverable.
        """
        if not self.enabled:
            return {}

        path = self.path_for_label(label)
        if not path.exists():
            return {}

        seed_set = {int(seed) for seed in seeds}
        params_sig = self.params_signature(params)
        completed: Dict[int, dict] = {}

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue

                try:
                    seed = int(payload.get("seed"))
                except (TypeError, ValueError):
                    continue

                if seed not in seed_set:
                    continue
                payload_version = str(payload.get("model_version", ""))
                payload_source = str(payload.get("source_sha256", ""))
                source_ok = (payload_version == MODEL_VERSION and payload_source == MODEL_SOURCE_SHA256)
                if not source_ok or payload.get("run_context", {}) != (run_context or {}):
                    continue
                if payload.get("label") != label:
                    continue
                if not bool(payload.get("complete", True)):
                    continue
                if int(payload.get("n_stars", -1)) != int(n_stars):
                    continue
                if abs(float(payload.get("scale", float("nan"))) - float(scale)) > 1e-12:
                    continue

                payload_sig = payload.get("params_signature")
                if payload_sig is None and "params" in payload:
                    payload_sig = json.dumps(payload["params"], sort_keys=True, separators=(",", ":"))
                if payload_sig != params_sig:
                    continue

                completed[seed] = payload

        return completed


def _result_from_checkpoint_payload(payload: dict, params: ModelParams) -> MCRResult:
    """Rebuild a small MCRResult from a checkpoint payload.

    Raw radial samples, raw civilisation catalogues, birth histograms, and ICP
    pairs are deliberately not restored. The reconstructed result is sufficient
    for scalar summaries and extragalactic scaling.
    """
    result = MCRResult()
    result.filter_counts["galactic_extinction_fraction"] = float(params.galactic_extinction_fraction)
    result.n_intelligent = float(payload.get("n_intelligent_unscaled", 0.0))
    result.n_alive_now = _float_or_nan(payload.get("n_alive_now_unscaled", 0.0))
    result.n_ever = float(payload.get("n_ever_unscaled", 0.0))
    result.hab_counts = {str(k): float(v) for k, v in payload.get("hab_counts_unscaled", {}).items()}
    result.hab_counts_present = {
        str(k): float(v)
        for k, v in payload.get("hab_counts_present_unscaled", result.hab_counts).items()
    }
    result.hab_counts_horizon = {
        str(k): float(v)
        for k, v in payload.get("hab_counts_horizon_unscaled", result.hab_counts).items()
    }
    result.present_day_star_equivalent = float(payload.get("present_day_star_equivalent", 0.0))
    result.birth_history_star_equivalent = float(payload.get("birth_history_star_equivalent", 0.0))
    result.filter_counts = {str(k): float(v) for k, v in payload.get("filter_counts", {}).items()}
    result.comparison_fast = payload.get("comparison_fast", {}) or {}
    result.validation = payload.get("validation", {}) or {}
    result.time_since_last_death = payload.get("time_since_last_death_gyr")
    result.time_until_next_birth = payload.get("time_until_next_birth_gyr")
    nearest = payload.get("nearest_alive_civ_ly")
    result.nearest_alive_civ_ly = None if nearest is None else float(nearest)
    result.probability_any_alive_civ = _float_or_nan(payload.get("probability_any_alive_civ", 0.0))
    result.nearest_alive_civ_method = payload.get("nearest_alive_civ_method")
    result.f_life_sensitivity = payload.get("f_life_sensitivity", {}) or {}
    for name in (
        "high_o2_upper_n_intelligent", "high_o2_upper_n_alive_now", "high_o2_upper_n_ever",
        "high_o2_upper_nearest_alive_civ_ly", "high_o2_upper_probability_any_alive_civ",
    ):
        value = payload.get(name)
        setattr(result, name, None if value is None else float(value))
    result.high_o2_bracket_method = payload.get("high_o2_bracket_method")

    eff_t = float(payload.get("effective_t_civ_mean_gyr", params.t_civ_mean))
    result._t_life_sum = eff_t
    result._t_life_count = 1.0

    result.n_alive_now_direct = float(payload.get("n_alive_now_direct_draw", result.n_alive_now))
    result.n_alive_now_survival = float(payload.get("n_alive_now_survival_sample", result.n_alive_now))
    result._technological_survival_sum = float(payload.get("_technological_survival_sum", 0.))
    result.n_technological_now_scenario = payload.get("n_technological_now_scenario")
    result.n_technological_now_upper_bound = payload.get("n_technological_now_upper_bound")
    result.n_alive_now_rate = float(payload.get("n_alive_now_rate_estimate", result.n_alive_now))
    result.n_alive_now_recent_rate = float(payload.get("n_alive_now_recent_rate_estimate", result.n_alive_now))
    result.n_alive_now_recent_birth_rate = float(payload.get("n_alive_now_recent_birth_rate", 0.0))
    result.n_alive_now_recent_method = payload.get("n_alive_now_recent_method")
    result.catalogue_weight_factor = float(payload.get("catalogue_weight_factor", 1.0))
    result._alive_recent_window_gyr = payload.get("alive_recent_window_gyr")
    result._alive_recent_births_weighted = float(payload.get("alive_recent_births_weighted", 0.0))
    result._alive_recent_births_unweighted = float(payload.get("alive_recent_births_unweighted", 0.0))
    result._from_checkpoint = True
    for name in ["n_alive_now_convolution", "alive_convolution_mc_se", "alive_convolution_effective_cells", "convolution_recent_birth_rate",
                 "n_alive_now_adaptive", "alive_adaptive_mc_se", "alive_adaptive_effective_cells",
                 "alive_adaptive_birth_rate", "alive_adaptive_window_gyr", "alive_adaptive_eligible_births",
                 "n_alive_now_trend", "alive_trend_mc_se", "alive_trend_effective_cells",
                 "alive_trend_birth_rate", "alive_trend_window_gyr", "alive_trend_eligible_births",
                 "alive_trend_slope_per_gyr", "alive_trend_recent_support",
                 "alive_trend_recent_window_gyr"]:
        setattr(result, name, _float_or_nan(payload.get(name, 0.)))
    result.alive_adaptive_method = payload.get("alive_adaptive_method", "not_available_in_legacy_checkpoint")
    result.alive_adaptive_bandwidth_sensitivity = payload.get("alive_adaptive_bandwidth_sensitivity")
    result.alive_trend_bandwidth_sensitivity = payload.get("alive_trend_bandwidth_sensitivity")
    result.alive_trend_method = payload.get("alive_trend_method", "not_available_in_legacy_checkpoint")
    result.alive_trend_recent_rate_ratio = payload.get("alive_trend_recent_rate_ratio")
    return result


def _result_from_full_progress_payload(payload: dict) -> Optional[MCRResult]:
    """Restore the complete finalized MCR object stored in a v5.2.6 progress snapshot."""
    if not payload or not bool(payload.get("finalized", False)):
        return None
    state = payload.get("state", {})
    result_state = state.get("result") if isinstance(state, dict) else None
    if not isinstance(result_state, dict):
        return None
    result = MCRResult()
    result.__dict__.update(result_state)
    result._from_checkpoint = True
    return result


# ==============================================================================
# ICP statistics
# ==============================================================================


def _icp_stats(civs: List[dict]) -> Dict[str, np.ndarray]:
    if len(civs) < 2:
        return {}
    t_birth = np.array([c["t_birth"] for c in civs])
    t_death = np.array([c["t_death"] for c in civs])
    r = np.array([c["r"] for c in civs], dtype=float)
    z = np.array([c["z"] for c in civs], dtype=float)
    phi_ref = np.array([c["phi"] for c in civs], dtype=float)
    phi_ref_time = np.array([c.get("phi_reference_time", c["t_birth"]) for c in civs], dtype=float)
    omega = np.array([
        c.get("omega_rad_gyr", V_CIRC_KPC_GYR / max(float(c["r"]), 0.2))
        for c in civs
    ], dtype=float)
    weights = np.array([c.get("statistical_weight", 1.0) for c in civs], dtype=float)

    dx_l, dt_l, ds2_l, fc_l, pair_w_l = [], [], [], [], []
    for i in range(len(civs)):
        for j in range(i + 1, len(civs)):
            t_s = max(t_birth[i], t_birth[j])
            t_e = min(t_death[i], t_death[j])
            dt = max(0.0, t_e - t_s)
            t_mid = 0.5 * (t_s + t_e) if dt > 0.0 else t_s
            phi_i = (phi_ref[i] + omega[i] * (t_mid - phi_ref_time[i])) % (2.0 * np.pi)
            phi_j = (phi_ref[j] + omega[j] * (t_mid - phi_ref_time[j])) % (2.0 * np.pi)
            pos_i = np.array([r[i] * math.cos(phi_i), r[i] * math.sin(phi_i), z[i]])
            pos_j = np.array([r[j] * math.cos(phi_j), r[j] * math.sin(phi_j), z[j]])
            dp = pos_i - pos_j
            dx = float(np.sqrt(np.dot(dp, dp)))
            ds2 = (C_KPC * dt) ** 2 - dx ** 2
            fc = (2.0 * C_KPC * dt / dx) if dx > 0 else 0.0
            dx_l.append(dx)
            dt_l.append(dt)
            ds2_l.append(ds2)
            fc_l.append(fc)
            pair_w_l.append(weights[i] * weights[j])

    return {
        "dx": np.array(dx_l),
        "dt": np.array(dt_l),
        "ds2": np.array(ds2_l),
        "f_contact": np.array(fc_l),
        "pair_weight": np.array(pair_w_l),
    }


def _sample_civs_for_icp(civs: List[dict], rng: np.random.Generator, n_icp_sample: int = 500) -> List[dict]:
    """Sample actual catalogue entries for ICP analysis without cloning or time perturbation."""
    if len(civs) < 2 or n_icp_sample <= 1:
        return []
    n = min(len(civs), max(2, int(n_icp_sample)))
    weights = np.array([max(float(c.get("statistical_weight", 1.0)), 0.0) for c in civs], dtype=float)
    p = None if float(weights.sum()) <= 0.0 else weights / weights.sum()
    idx = rng.choice(len(civs), size=n, replace=False, p=p)
    return [dict(civs[int(i)]) for i in idx]

def _reservoir_array_extend(existing: np.ndarray, values: np.ndarray, max_size: int, rng: np.random.Generator) -> np.ndarray:
    if max_size <= 0 or len(values) == 0:
        return existing
    if len(existing) == 0:
        if len(values) <= max_size:
            return values.copy()
        return rng.choice(values, size=max_size, replace=False)

    combined = np.concatenate([existing, values])
    if len(combined) <= max_size:
        return combined
    idx = rng.choice(len(combined), size=max_size, replace=False)
    return combined[idx]


def _fmt_interval(arr: np.ndarray, decimals: int = 0) -> str:
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return "N/A"
    p05, p50, p95 = np.percentile(arr, [5, 50, 95])
    if decimals == 0:
        return f"median {p50:,.0f}  [5-95% {p05:,.0f}, {p95:,.0f}]"
    return f"median {p50:,.{decimals}f}  [5-95% {p05:,.{decimals}f}, {p95:,.{decimals}f}]"


def _fmt_gap(arr: np.ndarray) -> str:
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return "N/A"
    p05, p50, p95 = np.percentile(arr, [5, 50, 95])
    median_years = p50 * 1.0e9
    if median_years < 1.0e3:
        scale, unit, decimals = 1.0e9, "yr", 1
    elif median_years < 1.0e6:
        scale, unit, decimals = 1.0e6, "kyr", 2
    else:
        scale, unit, decimals = 1.0e3, "Myr", 2
    return (
        f"median {p50 * scale:.{decimals}f} {unit}  "
        f"[5-95% {p05 * scale:.{decimals}f}, {p95 * scale:.{decimals}f} {unit}]"
    )


_FILTER_CONFIGURATION_KEYS = {
    "star_weight",
    "population_cell_weight",
    "geological_complexity_factor",
    "copt_pre_life_delay_gyr",
    "rare_moon_expected_weight",
    "galactic_extinction_fraction",
}


def _run_diagnostics(res: MCRResult, params: ModelParams, scale: float, seed: int) -> dict:
    """Keep weights, support and warnings aligned with each simulation in JSON."""
    counts = res.filter_counts
    data = {
        "seed": seed,
        "estimator": params.alive_now_estimator,
        "method": (params.alive_now_estimator if params.alive_now_estimator in
                   {"galactic_average_rate", "survival_sample"} else res.n_alive_now_recent_method),
        "trend_method": res.alive_trend_method,
        "trend_effective_cells": res.alive_trend_effective_cells,
        "trend_window_gyr": res.alive_trend_window_gyr,
        "trend_slope_per_gyr": res.alive_trend_slope_per_gyr,
        "trend_bandwidth_sensitivity": res.alive_trend_bandwidth_sensitivity,
        "trend_mc_se": res.alive_trend_mc_se * scale,
        "trend_recent_support": res.alive_trend_recent_support,
        "trend_recent_window_gyr": res.alive_trend_recent_window_gyr,
        "trend_recent_rate_ratio": res.alive_trend_recent_rate_ratio,
        "warnings": sorted(k for k, v in counts.items() if k.endswith("_flag") and v),
    }
    if "remnant_mass_msun" in counts:
        budget = {k: counts[k] * scale for k in _MASS_BUDGET_KEYS}
        budget["stellar_mass_msun"] = budget["living_mass_msun"] + budget["remnant_mass_msun"]
        data["stellar_budget"] = budget
    if params.alive_now_estimator in {"adaptive_birth_history", "trend_adjusted_birth_history"}:
        # A sampling diagnostic, not a local ESS estimate. The conditional
        # nearest-neighbour median probes this fraction of spatial intensity.
        n = res.n_alive_now * scale
        if math.isfinite(n) and n > 0.:
            quantile = -math.log1p(0.5 * math.expm1(-n)) / n
            ess = (res.alive_trend_effective_cells if params.alive_now_estimator == "trend_adjusted_birth_history"
                   else res.alive_adaptive_effective_cells)
            data["nearest_target_fraction"] = quantile
            data["nearest_expected_effective_samples"] = quantile * ess
            if quantile * ess < 1.:
                data["warnings"].append("nearest_distance_sparse_tail_flag")
    return data


_MASS_BUDGET_KEYS = ("living_mass_msun", "remnant_mass_msun", "sfr_last_gyr_msun_per_year")


def _print_spatial_support(diagnostics):
    sparse = sum("nearest_distance_sparse_tail_flag" in d["warnings"] for d in diagnostics)
    if sparse:
        print(f"  Spatial warning        : nearest distance probes fewer than one expected effective "
              f"sample in {sparse}/{len(diagnostics)} runs. Treat the distance as unresolved.")


def _prepare_filter_counts_for_report(
    source: Dict[str, float], scale: float
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Split one MCR's filter values by scale semantics.

    Equivalent-population values receive the same Milky-Way scale as headline
    counts. Raw synthetic-cell diagnostics remain unscaled and are reported in a
    separate section. Configuration values are neither summed nor scaled.
    """
    equivalent: Dict[str, float] = {}
    diagnostics: Dict[str, float] = {}
    configuration: Dict[str, float] = {}
    for key, raw in source.items():
        value = float(raw)
        if key in _FILTER_CONFIGURATION_KEYS:
            configuration[key] = value
        elif "equivalent" in key or key.startswith("geological_complexity_") or key in _MASS_BUDGET_KEYS:
            equivalent[key] = value * float(scale)
        else:
            diagnostics[key] = value
    return equivalent, diagnostics, configuration


def _summarise_metric_runs(runs: List[Dict[str, float]]) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    keys = sorted({key for run in runs for key in run})
    medians: Dict[str, float] = {}
    intervals: Dict[str, Dict[str, float]] = {}
    for key in keys:
        arr = np.array([float(run.get(key, 0.0)) for run in runs], dtype=float)
        p05, p50, p95 = np.percentile(arr, [5, 50, 95])
        medians[key] = float(p50)
        intervals[key] = {"p05": float(p05), "median": float(p50), "p95": float(p95)}
    return medians, intervals


def _print_metric_intervals(title: str, intervals: Dict[str, Dict[str, float]]) -> None:
    if not intervals:
        return
    print(f"  {title:<23}:")
    for key in sorted(intervals):
        item = intervals[key]
        print(
            f"    {key:34s}: median {_format_count_value(item['median'])}  "
            f"[5-95% {_format_count_value(item['p05'])}, {_format_count_value(item['p95'])}]"
        )


def _print_high_o2_candidate_bracket(intervals: Dict[str, Dict[str, float]]) -> None:
    """Print the unresolved-climate candidate bracket when available."""
    rk = "pms_climate_resolved_candidate_equivalent"
    uk = "pms_high_o2_unresolved_candidate_equivalent"
    ck = "pms_climate_candidate_upper_bracket_equivalent"
    if not all(k in intervals for k in (rk, uk, ck)):
        return
    r, u, c = intervals[rk], intervals[uk], intervals[ck]
    print(
        "  High-O2 candidate bracket: "
        f"resolved median {_format_count_value(r['median'])} | "
        f"unresolved +{_format_count_value(u['median'])} | "
        f"ceiling {_format_count_value(c['median'])}  "
        "[candidate-level climate-domain bracket, not a CETI confidence interval]"
    )


def _merge_counts(target: Dict[str, float], source: Dict[str, float], scale: float = 1.0) -> None:
    for k, v in source.items():
        if k in ("star_weight", "population_cell_weight", "geological_complexity_factor"):
            # These are per-MCR configuration values, not attrition counts.
            target[k] = float(v)
        else:
            target[k] = float(target.get(k, 0.0)) + float(v) * float(scale)


def _format_count_value(val: float) -> str:
    val = float(val)
    if not np.isfinite(val):
        return "N/A"
    if abs(val - round(val)) < 1e-9:
        return f"{val:,.0f}"
    return f"{val:,.3g}"


def _fmt_interval_scaled(arr: np.ndarray, decimals: int = 0) -> str:
    """Interval formatter that switches to scientific notation for huge totals."""
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return "N/A"

    p05, p50, p95 = np.percentile(arr, [5, 50, 95])
    max_abs = max(abs(p05), abs(p50), abs(p95))
    min_nonzero = min([abs(v) for v in (p05, p50, p95) if abs(v) > 0.0], default=0.0)
    if max_abs >= 1.0e12 or (0.0 < max_abs < 1.0e-2) or (0.0 < min_nonzero < 1.0e-2):
        return f"median {p50:.3e}  [5-95% {p05:.3e}, {p95:.3e}]"
    if decimals == 0:
        return f"median {p50:,.0f}  [5-95% {p05:,.0f}, {p95:,.0f}]"
    return f"median {p50:,.{decimals}f}  [5-95% {p05:,.{decimals}f}, {p95:,.{decimals}f}]"


def _collect_f_life_sensitivity(
    store: Dict[str, Dict[str, List[float]]],
    sensitivity: Dict[str, Dict[str, Optional[float]]],
    scale: float,
) -> None:
    """Collect per-MCR explicit f_life sensitivity summaries for reporting."""
    for key, row in sensitivity.items():
        bucket = store.setdefault(key, {
            "f_life": [], "n_intelligent": [], "n_ever": [], "n_alive_now": [],
            "probability_any_alive_civ": [], "nearest_alive_civ_ly": [],
        })
        bucket["f_life"].append(float(row.get("f_life", float(key))))
        for name in ("n_intelligent", "n_ever", "n_alive_now"):
            value = row.get(name)
            if value is not None and np.isfinite(value):
                bucket[name].append(float(value) * float(scale))
        p_any = row.get("probability_any_alive_civ")
        if p_any is not None and np.isfinite(p_any):
            bucket["probability_any_alive_civ"].append(float(p_any))
        nearest = row.get("nearest_alive_civ_ly")
        if nearest is not None and np.isfinite(nearest):
            bucket["nearest_alive_civ_ly"].append(float(nearest))


def _print_f_life_sensitivity(store: Dict[str, Dict[str, List[float]]]) -> None:
    if not store:
        return
    print("  f_life sensitivity     : explicit scenario axis, not a confidence interval")
    for key in sorted(store, key=lambda x: float(x)):
        row = store[key]
        n_int = np.asarray(row["n_intelligent"], dtype=float)
        n_alive = np.asarray(row["n_alive_now"], dtype=float)
        p_any = 100.0 * np.asarray(row["probability_any_alive_civ"], dtype=float)
        nearest = np.asarray(row["nearest_alive_civ_ly"], dtype=float)
        nearest_text = _fmt_interval(nearest, decimals=0) + " ly" if nearest.size else "unresolved"
        print(
            f"    f={float(key):.2f}: N_intel={_fmt_interval(n_int)}; "
            f"N_alive={_fmt_interval_scaled(n_alive, decimals=3)}; "
            f"P(any)={_fmt_interval(p_any, decimals=2)}%; nearest={nearest_text}"
        )


def _print_high_o2_ceti_bracket(
    central_intel: np.ndarray,
    central_alive: np.ndarray,
    central_ever: np.ndarray,
    optimistic_intel: np.ndarray,
    optimistic_alive: np.ndarray,
    optimistic_ever: np.ndarray,
    optimistic_nearest: np.ndarray,
    optimistic_p_any: np.ndarray,
) -> None:
    if optimistic_intel.size == 0:
        return
    print("  High-O2 climate branch : central unresolved treatment -> optimistic climate treatment")
    print(
        f"    N_intelligent        : {_fmt_interval(central_intel)} -> {_fmt_interval(optimistic_intel)}"
    )
    print(
        f"    N_alive_now          : {_fmt_interval_scaled(central_alive, decimals=3)} -> "
        f"{_fmt_interval_scaled(optimistic_alive, decimals=3)}"
    )
    print(
        f"    N_ever               : {_fmt_interval(central_ever)} -> {_fmt_interval(optimistic_ever)}"
    )
    if optimistic_p_any.size:
        print(
            f"    P(any extant CETI)   : {_fmt_interval(100.0 * optimistic_p_any, decimals=2)}% "
            f"[optimistic high-O2]"
        )
    if optimistic_nearest.size:
        print(
            f"    Closest extant CETI  : {_fmt_interval(optimistic_nearest, decimals=0)} ly "
            f"[optimistic high-O2, conditional on >=1]"
        )


def _print_extragalactic_scaling(
    n_intel_mw: np.ndarray,
    n_alive_mw: np.ndarray,
    n_ever_mw: np.ndarray,
    local_supercluster_mw_equiv: float,
    observable_universe_mw_equiv: float,
) -> None:
    """Print simple end-of-run scaling from Milky-Way results to larger volumes."""
    local_scale = float(local_supercluster_mw_equiv)
    obs_scale = float(observable_universe_mw_equiv)
    if local_scale <= 0.0 and obs_scale <= 0.0:
        return

    print("  Extragalactic scaling  : simple MW-equivalent multiplication; not a new environment model")

    if local_scale > 0.0:
        print(f"    Local Supercluster scale : x{local_scale:,.3g} MW-equivalent systems")
        print(f"      N_intelligent_LSC      : {_fmt_interval_scaled(n_intel_mw * local_scale)}")
        print(f"      N_ever_LSC             : {_fmt_interval_scaled(n_ever_mw * local_scale)}")
        print(f"      N_alive_now_LSC        : {_fmt_interval_scaled(n_alive_mw * local_scale, decimals=1)}")

    if obs_scale > 0.0:
        print(f"    Observable Universe scale: x{obs_scale:,.3g} MW-equivalent systems")
        print(f"      N_intelligent_obs      : {_fmt_interval_scaled(n_intel_mw * obs_scale)}")
        print(f"      N_ever_obs             : {_fmt_interval_scaled(n_ever_mw * obs_scale)}")
        print(f"      N_alive_now_obs        : {_fmt_interval_scaled(n_alive_mw * obs_scale, decimals=1)}")


def _apply_geological_complexity_multiplier(result: MCRResult, params: ModelParams) -> None:
    """Apply a uniform expected post-hoc geology factor consistently to outputs."""
    factor = float(np.clip(params.geological_complexity_factor, 0.0, 1.0))
    if params.geological_complexity_name == "none" and factor >= 1.0:
        return

    result.filter_counts["geological_complexity_factor"] = factor
    result.filter_counts["geological_complexity_input_intelligent"] = float(result.n_intelligent)
    result.filter_counts["geological_complexity_input_alive_now"] = float(result.n_alive_now)
    result.filter_counts["geological_complexity_input_ever"] = float(result.n_ever)
    result.catalogue_weight_factor *= factor
    result._technological_survival_sum *= factor
    for name in ("n_technological_now_scenario", "n_technological_now_upper_bound"):
        value = getattr(result, name)
        if value is not None:
            setattr(result, name, value * factor)

    result.n_intelligent *= factor
    result.n_alive_now *= factor
    result.n_ever *= factor
    if result._alive_distance_hist_weighted is not None:
        result._alive_distance_hist_weighted = np.asarray(
            result._alive_distance_hist_weighted, dtype=float
        ) * factor
    if result._alive_eligible_age_distance_hist is not None:
        result._alive_eligible_age_distance_hist = np.asarray(
            result._alive_eligible_age_distance_hist, dtype=float
        ) * factor
    for attr in (
        "n_alive_now_direct", "n_alive_now_survival", "n_alive_now_rate",
        "n_alive_now_recent_rate", "n_alive_now_recent_birth_rate",
        "n_alive_now_convolution", "alive_convolution_mc_se", "convolution_recent_birth_rate",
        "n_alive_now_adaptive", "alive_adaptive_mc_se", "alive_adaptive_birth_rate",
        "n_alive_now_trend", "alive_trend_mc_se", "alive_trend_birth_rate",
    ):
        setattr(result, attr, float(getattr(result, attr, 0.0)) * factor)
    result._alive_recent_births_weighted *= factor
    # The eligible birth count and effective sample size are unweighted
    # diagnostics, so neither should be changed by a post-hoc expectation factor.
    result._t_life_sum *= factor
    result._t_life_count *= factor
    for civ in result.civs:
        civ["statistical_weight"] = float(civ.get("statistical_weight", 1.0)) * factor

    # A failed post-hoc civilisation-level geology screen must move below the
    # configured CETI threshold. Hard-coding habitation 2 was inconsistent when
    # civilisation_hab_min itself was 2.
    levels = [0.0, 0.5, 1.0, 2.0]
    non_civ_level = max((v for v in levels if v < params.civilisation_hab_min), default=0.0)
    non_civ_key = _hab_key(non_civ_level)

    def scale_histogram(hist: Dict[str, float]) -> None:
        failed_total = 0.0
        for key in list(hist):
            try:
                level = float(key)
            except (TypeError, ValueError):
                continue
            if level >= params.civilisation_hab_min:
                old_value = float(hist.get(key, 0.0))
                passed_value = old_value * factor
                hist[key] = passed_value
                failed_total += old_value - passed_value
        hist[non_civ_key] = float(hist.get(non_civ_key, 0.0)) + failed_total

    scale_histogram(result.hab_counts)
    scale_histogram(result.hab_counts_present)
    scale_histogram(result.hab_counts_horizon)

    if result.comparison_fast:
        for key in (
            "n_intelligent", "n_alive_now", "n_ever", "n_alive_now_direct_draw",
            "n_alive_now_survival_expectation", "n_alive_now_rate_estimate",
            "n_alive_now_recent_rate_estimate", "alive_recent_birth_rate",
            "n_alive_now_convolution", "alive_convolution_mc_se", "convolution_recent_birth_rate",
            "n_alive_now_adaptive", "alive_adaptive_mc_se", "alive_adaptive_birth_rate",
            "n_alive_now_trend", "alive_trend_mc_se", "alive_trend_birth_rate",
        ):
            if key in result.comparison_fast:
                result.comparison_fast[key] = float(result.comparison_fast[key]) * factor
        fast_hab = result.comparison_fast.get("hab_counts", {})
        scale_histogram(fast_hab)

    # Nearest-neighbour and P(any) are nonlinear in the final alive intensity;
    # recompute them after the post-hoc expected factor rather than leaving the
    # pre-factor spatial diagnostic in place.
    _finalize_nearest_alive_civ(result, params)

    result.filter_counts["geological_complexity_expected_intelligent_pass"] = float(result.n_intelligent)
    result.filter_counts["geological_complexity_expected_alive_now_pass"] = float(result.n_alive_now)
    result.filter_counts["geological_complexity_expected_ever_pass"] = float(result.n_ever)


# ==============================================================================
# Main MCR and experiment runner
# ==============================================================================


def validate_params(params: ModelParams) -> None:
    """Fail early on invalid or internally contradictory model settings."""
    if not (0.0 < params.civilisation_hab_min <= 4.0):
        raise ValueError("civilisation_hab_min must be in (0, 4]")
    for name,value in asdict(params).items():
        if isinstance(value,(int,float)) and not isinstance(value,bool) and not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    defaults = ModelParams()
    for name,value in asdict(params).items():
        if isinstance(getattr(defaults,name),int) and not isinstance(getattr(defaults,name),bool):
            if isinstance(value,bool) or int(value) != value:
                raise ValueError(f"{name} must be an integer")
    for name,choices in MODEL_ENUMS.items():
        if getattr(params,name) not in choices:
            raise ValueError(f"{name} must be one of {choices}")
    positive = ["alive_convolution_bin_gyr","environment_step_gyr","environment_chunk",
                "basin_capacity_oceans","atmosphere_escape_xuv_reference","tectonic_episode_period_gyr",
                "occurrence_binary_calibration_draws","bio_post_window_mean_gyr"]
    for name in positive:
        if getattr(params,name) <= 0.:
            raise ValueError(f"{name} must be positive")
    if params.alive_convolution_bin_gyr > T_NOW or params.alive_convolution_bin_gyr < 1.e-6:
        raise ValueError("alive_convolution_bin_gyr must be between 1e-6 and T_NOW")
    if not (0. < params.alive_rate_window_gyr <= params.alive_rate_max_window_gyr):
        raise ValueError("adaptive alive-now lookback requires 0 < alive_rate_window_gyr <= alive_rate_max_window_gyr")
    if params.alive_rate_min_unweighted_births < 1:
        raise ValueError("alive_rate_min_unweighted_births must be at least 1")
    if not 0. < params.environment_step_gyr <= .25:
        raise ValueError("environment_step_gyr must lie in (0, 0.25]")
    for name in ["atmosphere_initial_bar","atmosphere_mantle_inventory_bar","atmosphere_min_bar",
                 "atmosphere_outgassing_rate_gyr","atmosphere_escape_bar_gyr","atmosphere_escape_radius_power",
                 "atmosphere_weathering_rate_gyr","atmosphere_recycling_rate_gyr",
                 "water_regassing_rate_gyr","water_degassing_rate_gyr","basin_capacity_scatter_dex",
                 "bio_oxygenation_delay_gyr","bio_oxygenation_rise_gyr","bio_oxygenation_scatter_dex",
                 "tau_step_mu","tau_step_sigma","copt_tectonics_required_duration_gyr",
                 "copt_tectonics_onset_delay_gyr"]:
        if getattr(params,name) < 0.:
            raise ValueError(f"{name} must be non-negative")
    if not (0. < params.abiogenesis_reference_window_gyr <= T_NOW):
        raise ValueError('abiogenesis_reference_window_gyr must be within (0, Galactic age]')
    if not (0. <= params.climate_bond_albedo < 1. and 0. <= params.climate_bond_albedo_sigma <= .5):
        raise ValueError('Bond albedo mean/scatter is outside supported bounds')
    if (params.climate_ir_optical_depth_earth <= 0. or params.climate_ir_optical_depth_scatter_dex < 0.
            or params.climate_ir_pressure_power < 0.
            or not 0. <= params.climate_o2_pressure_broadening_fraction <= 1.):
        raise ValueError('Grey-atmosphere opacity parameters must be non-negative')
    if not (params.climate_co2_min_bar > 0. and params.climate_co2_reference_bar > 0.
            and params.climate_co2_initial_bar > 0.
            and params.climate_co2_min_bar < params.climate_co2_max_bar
            and params.climate_co2_min_bar <= params.climate_co2_initial_bar <= params.climate_co2_max_bar
            and params.climate_carbon_relaxation_gyr > 0.
            and params.climate_co2_weathering_reference > 0.
            and params.climate_weathering_land_reference > 0.
            and params.climate_weathering_temperature_efold_k > 0.
            and params.climate_weathering_co2_exponent > 0.
            and params.climate_co2_forcing_wm2_per_ln >= 0.
            and params.climate_co2_temperature_response_k_per_wm2 >= 0.
            and params.climate_co2_outgassing_reference >= 0.
            and 0. <= params.climate_weathering_land_floor <= 1.
            and params.climate_weathering_land_power >= 0.):
        raise ValueError('Carbon-cycle parameters are outside supported limits')
    if (params.abiogenesis_restart_mode == 'after_sterilization'
            and params.environment_model != 'coupled'
            and params.sterilization_probability_per_event > 0.):
        raise ValueError('Sterilization restarts require environment_model=coupled')
    if not (0. < params.climate_min_surface_temp_k < params.climate_max_surface_temp_k <= 647.1):
        raise ValueError('Liquid-water temperature proxy bounds must be ordered <= critical point')
    if not (0. <= params.technological_adoption_probability <= 1.
            and params.technological_phase_duration_gyr > 0.):
        raise ValueError('Technological scenario probability/duration is invalid')
    if not 0. <= params.mantle_water_fraction < 1.:
        raise ValueError("mantle_water_fraction must be in [0,1)")
    if not 0. <= params.land_fraction_min < params.land_fraction_max <= 1.:
        raise ValueError("Land fraction bounds must be ordered inside [0,1]")
    if min(params.tectonic_mobile_fraction,params.tectonic_episodic_fraction) < 0. or params.tectonic_mobile_fraction+params.tectonic_episodic_fraction > 1.:
        raise ValueError("Tectonic mixture fractions must be non-negative and sum to at most one")
    if not 0. < params.tectonic_stagnant_flux_factor <= 1. or not 0. < params.tectonic_episode_duty <= 1.:
        raise ValueError("Tectonic transport and duty factors must be in (0,1]")
    if params.environment_model == "legacy" and params.evolution_clock_model in {"environmental_windows", "hybrid"}:
        raise ValueError("Environmental biological clocks require environment_model=coupled")
    if params.t_civ_mean <= 0 or params.t_civ_std < 0 or params.t_civ_min < 0:
        raise ValueError("Civilisation lifetime parameters must be non-negative and mean must be positive")
    if params.t_civ_mean < params.t_civ_min:
        raise ValueError("t_civ_mean is the post-floor mean and must be >= t_civ_min")
    if params.lifetime_model not in {"lognormal", "normal_clamped"}:
        raise ValueError("lifetime_model must be lognormal or normal_clamped")
    if not 0.0 <= params.f_life <= 1.0:
        raise ValueError("f_life must lie in [0, 1]")
    if not 0.0 <= params.rare_outer_giant_no_giant_life_multiplier <= 1.0:
        raise ValueError("rare_outer_giant_no_giant_life_multiplier must lie in [0, 1]")
    if params.rare_outer_giant_mode not in {"probabilistic", "optional", "required", "life_penalty"}:
        raise ValueError("Unknown rare_outer_giant_mode")
    if params.n_steps <= 0 or params.min_step_duration <= 0:
        raise ValueError("n_steps and min_step_duration must be positive")
    if params.extinction_rate_earth < 0 or params.extinction_complex_rate_earth < 0 or params.extinction_max_events < 0:
        raise ValueError("Extinction rate/cap cannot be negative")
    if not 0.0 <= params.extinction_early_severity_mean <= 1.0:
        raise ValueError("extinction_early_severity_mean must lie in [0, 1]")
    if not 0.0 <= params.galactic_extinction_fraction <= 1.0:
        raise ValueError("galactic_extinction_fraction must lie in [0, 1]")
    if params.recovery_rate <= 0.0 or not 0.0 < params.extinction_progress_recovery_target < 1.0:
        raise ValueError("Extinction recovery parameters are invalid")
    if not 0.0 <= params.galactic_hazard_sfr_weight <= 1.0 or not 0.0 <= params.galactic_hazard_floor <= 1.0:
        raise ValueError("Galactic hazard weighting parameters are invalid")
    if params.galactic_hazard_vertical_scale_kpc <= 0.0:
        raise ValueError("galactic_hazard_vertical_scale_kpc must be positive")
    if not 0.0 <= params.sterilization_probability_per_event <= 1.0:
        raise ValueError("sterilization_probability_per_event must lie in [0, 1]")
    if params.star_chunk <= 0 or params.life_chunk <= 0:
        raise ValueError("star_chunk and life_chunk must be positive")
    if params.planet_occurrence_model not in {"hz_occurrence", "legacy_system"}:
        raise ValueError("planet_occurrence_model must be hz_occurrence or legacy_system")
    if params.stellar_population_model not in {"component_conditioned", "legacy_independent"}:
        raise ValueError("stellar_population_model must be component_conditioned or legacy_independent")
    if params.stellar_accounting_scope not in {"full_history", "present_day_cohort"}:
        raise ValueError("stellar_accounting_scope must be full_history or present_day_cohort")
    if params.radial_migration_sigma_kpc_sqrt_gyr < 0.0:
        raise ValueError("radial_migration_sigma_kpc_sqrt_gyr cannot be negative")
    if not 0. < params.recent_sfr_fraction <= 1.:
        raise ValueError("recent_sfr_fraction must be in (0, 1]")
    if params.stellar_accounting_scope != "full_history" and params.recent_sfr_fraction != 1.:
        raise ValueError("A declining recent SFR requires full_history stellar accounting")
    if params.future_sfr_relative < 0.0:
        raise ValueError("future_sfr_relative cannot be negative")
    if params.birth_history_batch_factor <= 1.0:
        raise ValueError("birth_history_batch_factor must be greater than 1")
    if params.hz_model not in {"kopparapu", "legacy_distance"}:
        raise ValueError("hz_model must be kopparapu or legacy_distance")
    if params.hz_inner <= 0 or params.hz_outer <= params.hz_inner:
        raise ValueError("Legacy HZ bounds require 0 < hz_inner < hz_outer")
    if params.future_simulation_horizon_gyr < 0:
        raise ValueError("future_simulation_horizon_gyr cannot be negative")
    if params.pms_xuv_heating_efficiency < 0.0 or params.pms_initial_water_median_oceans <= 0.0:
        raise ValueError("PMS escape/water parameters are invalid")
    if params.pms_initial_water_sigma_dex <= 0.0 or params.pms_disk_dispersal_gyr <= 0.0:
        raise ValueError("PMS water-distribution/timing parameters are invalid")
    if params.pms_kopparapu_max_o2_bar < 0.0 or params.pms_escape_max_age_gyr <= 0.0:
        raise ValueError("PMS O2-domain/escape-horizon parameters are invalid")
    if params.planet_eccentricity_sigma < 0.0 or not 0.0 <= params.planet_eccentricity_max < 1.0:
        raise ValueError("Planet eccentricity parameters are invalid")
    if params.tidal_love_k2 <= 0.0 or params.tidal_quality_factor <= 0.0:
        raise ValueError("Tidal parameters must be positive")
    if params.galactic_vertical_period_gyr <= 0.0 or params.galactic_migration_bridge_fraction < 0.0:
        raise ValueError("Galactic trajectory parameters are invalid")
    if (params.copt_mantle_reference_rayleigh <= 0.0 or
            params.copt_mantle_reference_lithosphere_contrast <= 1.0 or
            params.copt_mantle_critical_rayleigh <= 0.0 or
            params.copt_mantle_initial_temp_k <= 0.0):
        raise ValueError("Korenaga mantle parameters are invalid")
    if params.rocky_radius_min <= 0 or params.rocky_radius_max <= params.rocky_radius_min:
        raise ValueError("rocky radius bounds are invalid")
    if not np.isfinite(params.rocky_radius_power) or not np.isfinite(params.hz_flux_power):
        raise ValueError("Planet occurrence power-law exponents must be finite")
    if params.copt_water_min_oceans <= 0 or params.copt_water_max_oceans <= params.copt_water_min_oceans:
        raise ValueError("COPT water bounds require 0 < minimum < maximum")
    if not 0.0 <= params.copt_tectonics_manual_probability <= 1.0:
        raise ValueError("copt_tectonics_manual_probability must lie in [0, 1]")
    if not 0.0 < params.copt_tectonics_min_heat_flux_earth < params.copt_tectonics_max_heat_flux_earth:
        raise ValueError("COPT tectonic heat-flux bounds are invalid")
    if not 0.0 <= params.geological_complexity_factor <= 1.0:
        raise ValueError("geological_complexity_factor must lie in [0, 1]")
    if params.alive_now_estimator not in MODEL_ENUMS["alive_now_estimator"]:
        raise ValueError("Unknown alive_now_estimator")
    if (params.atmosphere_escape_quiet_kg_s < 0. or params.atmosphere_escape_hydro_threshold_xuv < 0.
            or not 0. <= params.atmosphere_escape_hydro_efficiency <= 1.):
        raise ValueError("Bulk-escape parameters are invalid")
    if params.climate_freeze_regulation_margin_k < 0.:
        raise ValueError("climate_freeze_regulation_margin_k cannot be negative")
    if not (0. <= params.climate_ice_albedo < 1. and 0. <= params.climate_ice_albedo_cool_star < 1.
            and 0. <= params.climate_limit_cycle_min_warm_fraction <= 1.):
        raise ValueError("Ice albedo must be in [0,1) and the minimum warm fraction in [0,1]")
    if (params.climate_reducing_gas_warming_k < 0. or params.climate_co2_outgassing_bar_gyr < 0.
            or not 0. <= params.climate_snowball_evolution_rate <= 1.):
        raise ValueError("Reducing-gas warming and CO2 supply cannot be negative; the under-ice "
                         "evolution rate must be in [0,1]")
    if params.extinction_rollback_steps < 0 or params.extinction_rollback_floor_steps < 0:
        raise ValueError("Extinction rollback step counts cannot be negative")
    if params.extinction_complex_onset_steps < -1 or params.extinction_complex_onset_steps > params.n_steps:
        raise ValueError("extinction_complex_onset_steps must be -1 (auto) or in [0, n_steps]")
    if not 0. <= params.extinction_radiation_speedup <= 1.:
        raise ValueError("extinction_radiation_speedup must lie in [0, 1]")
    if not 0. < params.biodiv_reset_threshold < 1.:
        raise ValueError("biodiv_reset_threshold must lie in (0, 1)")
    if (params.stellar_wind_escape_exponent < 0. or params.stellar_wind_mass_loss_cap < 0.
            or params.tidal_initial_spin_period_hr <= 0. or params.tidal_lock_min_pressure_bar < 0.
            or not 0. <= params.abiogenesis_cool_star_uv_factor <= 1.
            or params.photosynthesis_par_delay_exponent < 0. or params.rocky_occurrence_feh_max_factor < 0.):
        raise ValueError("M-dwarf hazard or metallicity-occurrence parameters are invalid")
    if params.water_sea_level_feedback_exponent < 0. or params.radiogenic_scatter_dex < 0.:
        raise ValueError("Water-cycling feedback and radiogenic scatter must be non-negative")
    if params.habitability_gap_tolerance_gyr < 0. or params.abiogenesis_min_episode_gyr < 0.:
        raise ValueError("Gap tolerance and minimum origin window cannot be negative")
    if params.earth_history_diagnostic_samples < 0:
        raise ValueError("earth_history_diagnostic_samples cannot be negative")
    fractions = np.array([
        params.thin_disk_fraction, params.thick_disk_fraction,
        params.bulge_fraction, params.halo_fraction,
    ])
    if np.any(fractions < 0) or float(np.sum(fractions)) <= 0:
        raise ValueError("Galactic component fractions must be non-negative and sum to a positive value")


def _technological_phase_estimate(result: MCRResult, params: ModelParams) -> float:
    """Expected count at full adoption, with survival limited to the phase."""
    phase = min(params.technological_phase_duration_gyr, T_NOW)
    estimator = params.alive_now_estimator
    if estimator == "survival_sample":
        return result._technological_survival_sum
    if estimator == "birth_history_convolution":
        hist = result._birth_convolution_weighted
        if hist is None:
            return 0.
        edges = np.minimum(np.arange(len(hist) + 1) * params.alive_convolution_bin_gyr, T_NOW)
        exposure = np.diff(_lifetime_integrated_survival(np.minimum(edges, phase), params))
        return float(np.dot(hist, np.maximum(exposure, 0.) / np.diff(edges)))
    if estimator == "trend_adjusted_birth_history":
        rate = result.alive_trend_birth_rate
        if not np.isfinite(rate):
            return float('nan')
        return float(rate * _trend_survival_exposure(result.alive_trend_slope_per_gyr, params, phase))
    if estimator == "adaptive_birth_history":
        rate = result.alive_adaptive_birth_rate
    elif estimator == "galactic_average_rate":
        rate = result.n_intelligent / T_NOW
    else:
        rate = result.n_alive_now_recent_birth_rate
    return float(rate * _lifetime_integrated_survival([phase], params)[0])


def _finalize_result_estimators(result: MCRResult, params: ModelParams) -> None:
    t_eff = _effective_lifetime_mean(params)
    result.n_alive_now_rate = float(result.n_intelligent) * t_eff / T_NOW
    recent_alive, recent_window, recent_weighted, recent_unweighted, recent_birth_rate, recent_method = (
        _weighted_alive_recent_rate_estimate(result, params, result.n_alive_now_rate)
    )
    result.n_alive_now_recent_rate = float(recent_alive)
    result.n_alive_now_recent_birth_rate = float(recent_birth_rate)
    result.n_alive_now_recent_method = recent_method
    result._alive_recent_window_gyr = float(recent_window)
    result._alive_recent_births_weighted = float(recent_weighted)
    result._alive_recent_births_unweighted = float(recent_unweighted)
    result.n_alive_now_convolution, result.alive_convolution_mc_se, result.alive_convolution_effective_cells = _convolution_estimate(result, params)
    result.convolution_recent_birth_rate = (float(result._birth_convolution_weighted[0])/params.alive_convolution_bin_gyr
        if result._birth_convolution_weighted is not None else 0.)
    (result.n_alive_now_adaptive, result.alive_adaptive_mc_se,
     result.alive_adaptive_effective_cells, result.alive_adaptive_birth_rate,
     result.alive_adaptive_window_gyr, result.alive_adaptive_eligible_births,
     result.alive_adaptive_method, result.alive_adaptive_bandwidth_sensitivity) = (
         _adaptive_birth_history_estimate(result, params))
    (result.n_alive_now_trend, result.alive_trend_mc_se,
     result.alive_trend_effective_cells, result.alive_trend_birth_rate,
     result.alive_trend_window_gyr, result.alive_trend_eligible_births,
     result.alive_trend_slope_per_gyr, result.alive_trend_method,
     result.alive_trend_bandwidth_sensitivity) = _trend_adjusted_birth_history_estimate(result,params)
    (result.alive_trend_recent_support, result.alive_trend_recent_rate_ratio,
     recent_condition) = _trend_recent_rate_diagnostic(
        result, params, result.alive_trend_birth_rate, result.alive_trend_slope_per_gyr)
    if not result.alive_trend_method.startswith('unresolved'):
        result.alive_trend_method += '_' + recent_condition
    if recent_condition == 'recent_100myr_unresolved':
        result.filter_counts['trend_alive_short_timescale_unresolved_flag'] = 1.
    elif recent_condition == 'recent_100myr_model_mismatch':
        result.filter_counts['trend_alive_short_timescale_mismatch_flag'] = 1.
    if result.alive_trend_method.startswith('unresolved'):
        result.filter_counts['trend_alive_unresolved_flag'] = 1.
    if result.alive_trend_effective_cells < int(params.alive_rate_min_unweighted_births):
        result.filter_counts['trend_alive_low_sampling_flag'] = 1.
    if (result.alive_trend_bandwidth_sensitivity is not None and
            result.alive_trend_bandwidth_sensitivity > .35):
        result.filter_counts['trend_alive_window_sensitive_flag'] = 1.
    if result.alive_adaptive_effective_cells < max(1, int(params.alive_rate_min_unweighted_births)):
        result.filter_counts["adaptive_alive_low_sampling_flag"] = 1.
    if result.alive_adaptive_method.startswith('unresolved'):
        result.filter_counts["adaptive_alive_unresolved_flag"] = 1.
    if (result.alive_adaptive_bandwidth_sensitivity is not None
            and result.alive_adaptive_bandwidth_sensitivity > 0.35):
        result.filter_counts["adaptive_alive_bandwidth_sensitive_flag"] = 1.
    if params.alive_now_estimator == "trend_adjusted_birth_history":
        result.n_alive_now = result.n_alive_now_trend
        result.n_alive_now_recent_method = result.alive_trend_method
    elif params.alive_now_estimator == "adaptive_birth_history":
        result.n_alive_now = result.n_alive_now_adaptive
        result.n_alive_now_recent_method = result.alive_adaptive_method
    elif params.alive_now_estimator == "birth_history_convolution":
        result.n_alive_now = result.n_alive_now_convolution
        result.n_alive_now_recent_method = "birth_history_convolution"
        if result.alive_convolution_effective_cells < 10.:
            result.filter_counts["convolution_low_sampling_flag"] = 1.
    elif params.alive_now_estimator == "survival_sample":
        result.n_alive_now = float(result.n_alive_now_survival)
    elif params.alive_now_estimator == "galactic_average_rate":
        result.n_alive_now = float(result.n_alive_now_rate)
    else:
        result.n_alive_now = float(result.n_alive_now_recent_rate)
    tech_upper = _technological_phase_estimate(result, params)
    result.n_technological_now_upper_bound = tech_upper if np.isfinite(tech_upper) else None
    result.n_technological_now_scenario = (
        tech_upper * params.technological_adoption_probability if np.isfinite(tech_upper) else None)
    _finalize_fast_comparison(result.comparison_fast, params, force_recent_method=result.n_alive_now_recent_method)
    _finalize_nearest_alive_civ(result, params)


def _replace_result_subset(
    base: MCRResult,
    removed: MCRResult,
    added: MCRResult,
    params: ModelParams,
) -> MCRResult:
    """Replace one statistically weighted subset and recompute alive estimators.

    Used by the high-O2 bracket: the ordinary result contains the conservative
    trajectory of initially high-O2 planets; ``removed`` isolates that subset,
    and ``added`` contains the paired optimistic-climate treatment.
    """
    out = MCRResult()
    for name in (
        "n_intelligent", "n_ever", "n_alive_now_direct", "n_alive_now_survival",
        "_t_life_sum", "_t_life_count", "_technological_survival_sum",
    ):
        value = float(getattr(base, name, 0.0)) - float(getattr(removed, name, 0.0)) + float(getattr(added, name, 0.0))
        setattr(out, name, max(value, 0.0))

    def replace_array(name: str) -> None:
        arrays = [getattr(obj, name, None) for obj in (base, removed, added)]
        template = next((np.asarray(a, dtype=float) for a in arrays if a is not None), None)
        if template is None:
            setattr(out, name, None)
            return
        total = np.zeros_like(template, dtype=float)
        signs = (1.0, -1.0, 1.0)
        for arr, sign in zip(arrays, signs):
            if arr is None:
                continue
            aa = np.asarray(arr, dtype=float)
            if aa.shape != total.shape:
                raise ValueError(f"High-O2 subset histogram shape mismatch for {name}")
            total += sign * aa
        setattr(out, name, np.maximum(total, 0.0))

    for name in (
        "_birth_age_hist_weighted", "_birth_age_hist_unweighted",
        "_birth_convolution_weighted", "_birth_convolution_weight2",
        "_birth_convolution_unweighted", "_alive_distance_hist_weighted",
        "_alive_eligible_age_distance_hist",
    ):
        replace_array(name)
    # v5.2.8/9 full checkpoints lack the exact additive spatial-by-age array.
    # Keep their three reservoirs separate as a clearly approximate fallback.
    if out._alive_eligible_age_distance_hist is None:
        out._legacy_spatial_mix = (base, removed, added)

    _finalize_result_estimators(out, params)
    return out


def _run_population_simulation(
    n_current_stars: int,
    base_weight: float,
    hypothesis: str,
    westby_mode: Optional[str],
    life_model: str,
    seed: Optional[int],
    params: ModelParams,
    progress_label: str = "",
    checkpoint_writer: Optional[CheckpointWriter] = None,
    checkpoint_label: str = "",
    checkpoint_mcr_index: int = 0,
    checkpoint_scale: float = 1.0,
    checkpoint_run_context: Optional[dict] = None,
    resume_progress: bool = False,
    stop_request_file: str = "",
) -> MCRResult:
    """Run one population synthesis normalised to present-day living stars."""
    validate_params(params)
    if n_current_stars <= 0 or base_weight <= 0.0:
        raise ValueError("n_current_stars and base_weight must be positive")

    rng = np.random.default_rng(seed)
    rng_fast = np.random.default_rng((seed or 0) + 3_000_001)
    rng_westby = np.random.default_rng((seed or 0) + 4_000_001)
    result = MCRResult()
    high_o2_bracket_enabled = (
        params.environment_model == "coupled"
        and str(params.pms_high_o2_mode).lower() == "unresolved"
    )
    high_o2_central_subset = MCRResult() if high_o2_bracket_enabled else None
    high_o2_optimistic_subset = MCRResult() if high_o2_bracket_enabled else None
    high_o2_params = copy.copy(params)
    if high_o2_bracket_enabled:
        high_o2_params.pms_high_o2_mode = "optimistic"
    rng_high_o2_central_account = np.random.default_rng((seed or 0) + 5_000_001)
    rng_high_o2_optimistic_account = np.random.default_rng((seed or 0) + 6_000_001)
    high_o2_central_gap = {"last_past_death": -np.inf, "first_future_birth": np.inf}
    high_o2_optimistic_gap = {"last_past_death": -np.inf, "first_future_birth": np.inf}
    validation_tau: List[float] = []
    validation_r: List[float] = []
    validation_state = {"seen": 0}
    gap_state = {"last_past_death": -np.inf, "first_future_birth": np.inf}
    t_analysis_end = T_NOW + float(params.future_simulation_horizon_gyr)

    def _result_to_state(value: Optional[MCRResult]) -> Optional[dict]:
        return None if value is None else dict(value.__dict__)

    def _result_from_state(value: Optional[dict]) -> Optional[MCRResult]:
        if value is None:
            return None
        restored = MCRResult()
        restored.__dict__.update(value)
        return restored

    progress_started = time.perf_counter()
    last_progress = [progress_started]

    def report_progress(fraction: float, detail: str, force: bool = False) -> None:
        """Emit bounded, unbuffered progress for long coupled calculations."""
        now = time.perf_counter()
        if not force and now - last_progress[0] < 10.0:
            return
        fraction = float(np.clip(fraction, 0.0, 1.0))
        elapsed = now - progress_started
        if fraction > 0.002:
            eta = elapsed * (1.0 - fraction) / fraction
            timing = f"elapsed {elapsed / 60.0:.1f} min | ETA {eta / 60.0:.1f} min"
        else:
            timing = f"elapsed {elapsed / 60.0:.1f} min | ETA pending"
        prefix = f"[{progress_label}] " if progress_label else ""
        print(f"    {prefix}Progress {100.0 * fraction:5.1f}% | {timing} | {detail}", flush=True)
        last_progress[0] = now

    n_chunks = max(1, (n_current_stars + params.star_chunk - 1) // params.star_chunk)
    start_chunk = 0

    def _progress_state() -> dict:
        return {
            "result": _result_to_state(result),
            "high_o2_central_subset": _result_to_state(high_o2_central_subset),
            "high_o2_optimistic_subset": _result_to_state(high_o2_optimistic_subset),
            "rng_state": copy.deepcopy(rng.bit_generator.state),
            "rng_fast_state": copy.deepcopy(rng_fast.bit_generator.state),
            "rng_westby_state": copy.deepcopy(rng_westby.bit_generator.state),
            "rng_high_o2_central_account_state": copy.deepcopy(rng_high_o2_central_account.bit_generator.state),
            "rng_high_o2_optimistic_account_state": copy.deepcopy(rng_high_o2_optimistic_account.bit_generator.state),
            "high_o2_central_gap": dict(high_o2_central_gap),
            "high_o2_optimistic_gap": dict(high_o2_optimistic_gap),
            "validation_tau": list(validation_tau),
            "validation_r": list(validation_r),
            "validation_state": dict(validation_state),
            "gap_state": dict(gap_state),
        }

    def _save_progress(next_chunk: int, finalized: bool = False) -> bool:
        if checkpoint_writer is None or not checkpoint_writer.enabled or seed is None or not checkpoint_label:
            return False
        checkpoint_writer.write_progress(
            checkpoint_label,
            checkpoint_mcr_index,
            int(seed),
            n_current_stars,
            checkpoint_scale,
            params,
            next_chunk,
            n_chunks,
            _progress_state(),
            run_context=checkpoint_run_context,
            finalized=finalized,
        )
        return True

    def _stop_requested() -> bool:
        return bool(stop_request_file) and Path(stop_request_file).exists()

    if resume_progress and checkpoint_writer is not None and seed is not None and checkpoint_label:
        saved = checkpoint_writer.load_progress(
            checkpoint_label,
            int(seed),
            n_current_stars,
            checkpoint_scale,
            params,
            run_context=checkpoint_run_context,
        )
        if saved is not None:
            saved_state = saved["state"]
            restored_result = _result_from_state(saved_state.get("result"))
            if restored_result is not None:
                result = restored_result
            high_o2_central_subset = _result_from_state(saved_state.get("high_o2_central_subset"))
            high_o2_optimistic_subset = _result_from_state(saved_state.get("high_o2_optimistic_subset"))
            rng.bit_generator.state = saved_state["rng_state"]
            rng_fast.bit_generator.state = saved_state["rng_fast_state"]
            rng_westby.bit_generator.state = saved_state["rng_westby_state"]
            rng_high_o2_central_account.bit_generator.state = saved_state["rng_high_o2_central_account_state"]
            rng_high_o2_optimistic_account.bit_generator.state = saved_state["rng_high_o2_optimistic_account_state"]
            high_o2_central_gap = dict(saved_state.get("high_o2_central_gap", high_o2_central_gap))
            high_o2_optimistic_gap = dict(saved_state.get("high_o2_optimistic_gap", high_o2_optimistic_gap))
            validation_tau = list(saved_state.get("validation_tau", []))
            validation_r = list(saved_state.get("validation_r", []))
            validation_state = dict(saved_state.get("validation_state", {"seen": 0}))
            gap_state = dict(saved_state.get("gap_state", gap_state))
            start_chunk = int(np.clip(int(saved.get("next_chunk", 0)), 0, n_chunks))
            print(
                f"    [{progress_label}] Resumed full MCR state at stellar chunk "
                f"{start_chunk}/{n_chunks} from {checkpoint_writer.progress_path(checkpoint_label, int(seed))}",
                flush=True,
            )
            if bool(saved.get("finalized", False)):
                return result

    if start_chunk == 0:
        _save_progress(0, finalized=False)

    def _finish_chunk(chunk_i: int) -> None:
        next_chunk = chunk_i + 1
        saved_ok = _save_progress(next_chunk, finalized=False)
        suffix = "; checkpoint saved" if saved_ok else ""
        report_progress(
            next_chunk / n_chunks,
            f"stellar chunk {next_chunk}/{n_chunks} complete{suffix}",
            force=True,
        )
        if _stop_requested():
            print(
                f"    [{progress_label}] SAFE STOP: full MCR state saved through stellar chunk "
                f"{next_chunk}/{n_chunks}; resume will continue at chunk {next_chunk + 1}.",
                flush=True,
            )
            raise GracefulStopRequested(
                f"{progress_label or 'MCR'} safely checkpointed through chunk {next_chunk}/{n_chunks}"
            )

    if _stop_requested():
        _save_progress(start_chunk, finalized=False)
        raise GracefulStopRequested(
            f"{progress_label or 'MCR'} safely checkpointed at chunk {start_chunk}/{n_chunks}"
        )

    for chunk_i in range(start_chunk, n_chunks):
        n_chunk = min(params.star_chunk, n_current_stars - chunk_i * params.star_chunk)
        report_progress(chunk_i / n_chunks, f"stellar chunk {chunk_i + 1}/{n_chunks}", force=True)
        (
            m_star, r_gal, phi_ref, z_gal, age_now, t_form, feh, component,
            r_birth_gal, population_weight,
        ) = _sample_model_stars(n_chunk, rng, params)
        cell_weight = float(population_weight) * float(base_weight)
        current_alive = (
            (t_form <= T_NOW)
            & (age_now >= 0.0)
            & (age_now < _stellar_main_sequence_end_age(m_star, feh))
        )
        historical_dead = (t_form <= T_NOW) & ~current_alive
        future_formed = t_form > T_NOW
        if params.stellar_accounting_scope == "full_history":
            for name, value in _stellar_mass_budget(m_star, age_now, current_alive).items():
                _inc_counter(result.filter_counts, name, value * cell_weight)
        result.present_day_star_equivalent += float(np.sum(current_alive)) * cell_weight
        result.birth_history_star_equivalent += float(len(m_star)) * cell_weight
        _inc_counter(result.filter_counts, "stellar_birth_cells_sampled", len(m_star))
        _inc_counter(result.filter_counts, "present_day_survivor_cells", int(np.sum(current_alive)))
        _inc_counter(
            result.filter_counts,
            "historical_dead_star_equivalent",
            float(np.sum(historical_dead)) * cell_weight,
        )
        _inc_counter(
            result.filter_counts,
            "future_formed_star_equivalent",
            float(np.sum(future_formed)) * cell_weight,
        )
        _inc_counter(result.filter_counts, "present_day_star_equivalent", float(np.sum(current_alive)) * cell_weight)
        _inc_counter(result.filter_counts, "birth_history_star_equivalent", float(len(m_star)) * cell_weight)
        result.filter_counts["population_cell_weight"] = cell_weight
        for comp_id, name in enumerate(("thin_disk", "thick_disk", "bulge", "halo")):
            _inc_counter(
                result.filter_counts,
                f"component_{name}_star_equivalent",
                float(np.sum(component == comp_id)) * cell_weight,
            )
            _inc_counter(
                result.filter_counts,
                f"component_{name}_present_day_star_equivalent",
                float(np.sum((component == comp_id) & current_alive)) * cell_weight,
            )

        if params.planet_occurrence_model == "legacy_system":
            host_idx = np.where(rng.random(len(m_star)) < _planet_host_prob(feh, params))[0]
        else:
            host_idx = np.arange(len(m_star))
        _inc_counter(result.filter_counts, "planet_occurrence_target_star_equivalent", len(host_idx) * cell_weight)
        if len(host_idx) == 0:
            _finish_chunk(chunk_i)
            continue

        (parent_local, m_planet, a_planet, has_giant, n_planets,
         companion_mass_planet, companion_a_planet, companion_ecc_planet,
         initial_water_planet, surface_water_planet, retained_o2_planet,
         planet_ecc_planet, climate_domain_resolved_planet) = _generate_hz_planet_catalogue(
            m_star[host_idx], age_now[host_idx], feh[host_idx], rng, params,
            return_binary_details=True,
        )
        _inc_counter(result.filter_counts, "planets_generated_equivalent", float(np.sum(n_planets)) * cell_weight)
        _inc_counter(result.filter_counts, "rocky_hz_intersection_planets_equivalent", len(parent_local) * cell_weight)
        # Backward-compatible counter name; planets are no longer born in the HZ.
        _inc_counter(result.filter_counts, "hz_rocky_planets_equivalent", len(parent_local) * cell_weight)
        _inc_counter(
            result.filter_counts,
            "multi_hz_extra_planets_equivalent",
            float(np.sum(np.maximum(np.bincount(parent_local, minlength=len(host_idx)) - 1, 0))) * cell_weight,
        )
        if len(parent_local) == 0:
            _finish_chunk(chunk_i)
            continue

        parent = host_idx[parent_local]
        ms_p = m_star[parent]
        rg_p = r_gal[parent]
        ph_p = phi_ref[parent]
        zg_p = z_gal[parent]
        age_p = age_now[parent]
        tf_p = t_form[parent]
        fe_p = feh[parent]
        rb_p = r_birth_gal[parent]
        comp_p = component[parent]
        pass_mask = np.ones(len(parent), dtype=bool)
        _inc_counter(result.filter_counts, "planet_initial_water_oceans_sum", float(np.nansum(initial_water_planet)) * cell_weight)
        _inc_counter(result.filter_counts, "planet_initial_water_known_samples", int(np.sum(np.isfinite(initial_water_planet))) * cell_weight)
        _inc_counter(result.filter_counts, "planet_post_escape_water_oceans_sum", float(np.nansum(surface_water_planet)) * cell_weight)
        _inc_counter(result.filter_counts, "planet_retained_o2_bar_sum", float(np.nansum(retained_o2_planet)) * cell_weight)
        _inc_counter(result.filter_counts, "planet_retained_o2_known_samples", int(np.sum(np.isfinite(retained_o2_planet))) * cell_weight)
        _inc_counter(result.filter_counts, "planet_volatile_state_samples", len(parent) * cell_weight)
        unresolved_climate = ~np.asarray(climate_domain_resolved_planet, dtype=bool)
        _inc_counter(result.filter_counts, "high_o2_climate_unresolved_planet_equivalent", int(np.sum(unresolved_climate)) * cell_weight)
        _inc_counter(result.filter_counts, "unknown_atmospheric_composition_planet_equivalent",
                     int(np.sum(~np.isfinite(retained_o2_planet))) * cell_weight)
        _inc_counter(result.filter_counts, "ki22_empirical_m_dwarf_planet_equivalent",
                     int(np.sum(_ki22_eligible_rocky_domain(ms_p,m_planet)
                                & (params.copt_water_model == 'kimura_ikoma_approx')
                                & (params.copt_mode == 'conditional'))) * cell_weight)
        high_o2_mode = str(params.pms_high_o2_mode).lower()
        if high_o2_mode not in {"unresolved", "optimistic", "reject"}:
            raise ValueError(f"Unknown pms_high_o2_mode={params.pms_high_o2_mode!r}")
        # In the central estimate, unresolved atmospheres are outside the climate
        # model rather than declared physically uninhabitable.  Optimistic mode
        # provides the explicit upper-bound treatment using the Earth-like HZ.
        if params.environment_model == "legacy" and high_o2_mode in {"unresolved", "reject"}:
            pass_mask &= ~unresolved_climate
        _inc_counter(
            result.filter_counts, "climate_domain_resolved_planet_equivalent",
            int(np.sum(pass_mask & ~unresolved_climate)) * cell_weight,
        )

        candidate_weight = cell_weight
        if _is_rare_earth_hypothesis(hypothesis):
            before = int(np.sum(pass_mask))
            pass_mask = _apply_rare_earth_filter(pass_mask, ms_p, m_planet, has_giant, rng, params)
            moon_weight = _rare_moon_expected_weight(params)
            candidate_weight = cell_weight * moon_weight
            _inc_counter(result.filter_counts, "rare_earth_input_planet_equivalent", before * cell_weight)
            _inc_counter(result.filter_counts, "rare_earth_pass_pre_moon_planet_equivalent", int(np.sum(pass_mask)) * cell_weight)
            _inc_counter(result.filter_counts, "rare_earth_pass_planet_equivalent", int(np.sum(pass_mask)) * candidate_weight)
            result.filter_counts["rare_moon_expected_weight"] = moon_weight

        # Match the catalogue's elapsed ages. The occurrence reference age
        # can be much younger than a dead host and would truncate its past
        # when the HZ search adds the requested future horizon.
        hz_start_age, hz_end_age = _hz_window(
            ms_p, a_planet, age_p, params, m_planet=m_planet, feh=fe_p,
            companion_mass=companion_mass_planet, companion_a_binary=companion_a_planet,
            companion_ecc=companion_ecc_planet, planet_eccentricity=planet_ecc_planet,
        )
        physical_hab_start = tf_p + hz_start_age
        physical_hab_end = tf_p + hz_end_age
        horizon_end = np.minimum(physical_hab_end, t_analysis_end)
        tau_horizon = horizon_end - physical_hab_start
        pass_mask &= (
            np.isfinite(tau_horizon)
            & (tau_horizon >= 0.1)
            & (physical_hab_start <= t_analysis_end)
        )
        _inc_counter(
            result.filter_counts,
            "continuous_hz_planet_equivalent",
            int(np.sum(pass_mask)) * candidate_weight,
        )
        if not np.any(pass_mask):
            _finish_chunk(chunk_i)
            continue

        # The same volatile reservoir sampled before PMS escape is carried into
        # COPT.  No second water draw is permitted on the active model path.
        copt_pass, _ = _apply_copt_filter(
            pass_mask,
            ms_p,
            m_planet,
            tau_horizon,
            rng,
            params,
            result.filter_counts,
            planet_age_at_habitable_start=hz_start_age,
            surface_water_oceans=surface_water_planet,
            retained_o2_bar=retained_o2_planet,
            a_planet=a_planet,
            planet_eccentricity=planet_ecc_planet,
            suffix="_planet_equivalent",
            counter_weight=candidate_weight,
        )
        bio_start, copt_eligible = _copt_biological_start_time(
            physical_hab_start, copt_pass, params
        )
        if params.copt_mode == "conditional" and params.copt_stage == "pre_life":
            pass_mask &= copt_eligible
            delay = _copt_required_time_gyr(params)
            tau_horizon = horizon_end - bio_start
            pass_mask &= tau_horizon >= 0.1
            _inc_counter(
                result.filter_counts,
                "copt_pre_life_pass_planet_equivalent",
                int(np.sum(pass_mask)) * candidate_weight,
            )
            _inc_counter(result.filter_counts, "copt_pre_life_delay_gyr", delay)

        _inc_counter(
            result.filter_counts,
            "life_model_candidate_planet_equivalent",
            int(np.sum(pass_mask)) * candidate_weight,
        )
        if high_o2_mode == "unresolved":
            resolved_candidates = pass_mask & ~unresolved_climate
            unresolved_candidates = pass_mask & unresolved_climate
            _inc_counter(
                result.filter_counts, "pms_climate_resolved_candidate_equivalent",
                int(np.sum(resolved_candidates)) * candidate_weight,
            )
            _inc_counter(
                result.filter_counts, "pms_high_o2_unresolved_candidate_equivalent",
                int(np.sum(unresolved_candidates)) * candidate_weight,
            )
            _inc_counter(
                result.filter_counts, "pms_climate_candidate_upper_bracket_equivalent",
                int(np.sum(pass_mask)) * candidate_weight,
            )
        if not np.any(pass_mask):
            _finish_chunk(chunk_i)
            continue

        pass_idx = np.where(pass_mask)[0]
        _sample_validation_planets(
            validation_tau,
            validation_r,
            tau_horizon[pass_idx],
            rg_p[pass_idx],
            params.serial_validation_subset,
            rng,
            validation_state,
        )

        batch_size = min(params.life_chunk, params.environment_chunk) if params.environment_model == "coupled" else params.life_chunk
        for batch_start in range(0, len(pass_idx), batch_size):
            ids = pass_idx[batch_start:batch_start + batch_size]
            high_o2_subset_mask = (
                np.asarray(unresolved_climate[ids], dtype=bool)
                if high_o2_bracket_enabled
                else np.zeros(len(ids), dtype=bool)
            )
            paired_high_o2 = bool(np.any(high_o2_subset_mask))
            local_start = bio_start[ids].copy()
            local_end = horizon_end[ids].copy()
            local_physical_end = physical_hab_end[ids].copy()
            environment = None
            optimistic_environment = None
            ready = None
            planet_parent_row = None
            planet_original_n = len(ids)
            if params.environment_model == "coupled":
                environment = _planet_environment_history(
                    ms_p[ids],m_planet[ids],a_planet[ids],fe_p[ids],hz_start_age[ids],
                    horizon_end[ids]-tf_p[ids],initial_water_planet[ids],
                    surface_water_planet[ids],retained_o2_planet[ids],planet_ecc_planet[ids],
                    rng,params,companion_mass_planet[ids],companion_a_planet[ids],companion_ecc_planet[ids],
                    life_reference_probability=(params.f_life
                        * _outer_giant_life_probability_multiplier(has_giant[ids],params)
                        * _cool_star_uv_life_factor(_pms_teff(ms_p[ids], np.full(len(ids), 2.0), fe_p[ids]), params)),
                    galactic_radius=rg_p[ids],galactic_height=zg_p[ids],
                    stellar_formation_time=tf_p[ids],r_birth_gal=rb_p[ids],
                    component=comp_p[ids])
                if paired_high_o2:
                    # The environment solver now carries the climate-relaxed
                    # high-O2 branch through the *same* physical integration.
                    # Only the climate-domain gate differs, so there is no
                    # second expensive geophysical run and no RNG mismatch.
                    optimistic_environment = dict(environment)
                    optimistic_environment["entry"] = environment["optimistic_entry"]
                    optimistic_environment["end"] = environment["optimistic_end"]
                    optimistic_environment["earliest_ceti"] = environment["optimistic_earliest_ceti"]
                    optimistic_environment["copt_end"] = environment["optimistic_copt_end"]
                    optimistic_environment["opportunity_duration_gyr"] = environment["optimistic_opportunity_duration_gyr"]
                    optimistic_environment["episode_count"] = environment["optimistic_episode_count"]
                    optimistic_environment["clock_rates"] = environment["optimistic_clock_rates"]
                    optimistic_environment["copt_windows"] = environment["optimistic_copt_windows"]
                    _inc_counter(
                        result.filter_counts,
                        "pms_high_o2_bracket_planet_equivalent",
                        float(np.sum(high_o2_subset_mask)) * candidate_weight,
                    )
                local_start = tf_p[ids]+environment["entry"]
                local_end = tf_p[ids]+environment["end"]
                if params.copt_mode == "conditional" and params.copt_stage == "pre_life":
                    local_start = np.maximum(local_start,tf_p[ids]+environment["earliest_ceti"])
                # An episode reaching the simulated boundary is right-censored,
                # not a physical death at that boundary. For current counts only
                # its represented condition at T_NOW is needed.
                local_physical_end = local_end.copy()
                at_boundary = np.isfinite(local_end) & np.isclose(local_end,horizon_end[ids],atol=1e-10)
                local_physical_end[at_boundary] = physical_hab_end[ids][at_boundary]
                for key in ["water_budget_error","atmosphere_budget_error"]:
                    result.filter_counts[key] = max(result.filter_counts.get(key,0.),environment[key])
                _inc_counter(result.filter_counts,"thermal_clipping_j",environment["thermal_clipping_j"])
                _inc_counter(result.filter_counts,"environment_thermal_unresolved_planets_equivalent",float(environment["thermal_unresolved"].sum())*candidate_weight)
                for code,name in enumerate(["mobile","episodic","stagnant"]):
                    _inc_counter(result.filter_counts,"environment_"+name+"_planets_equivalent",float(np.sum(environment["regime"]==code))*candidate_weight)
                _inc_counter(result.filter_counts,'environment_sterilization_reset_events_equivalent',
                             float(environment.get('sterilization_split_events',0))*candidate_weight)
                _inc_counter(result.filter_counts,'environment_carbon_cycle_out_of_domain_planets_equivalent',
                             float(environment.get('carbon_cycle_unresolved_planets',0))*candidate_weight)
                _inc_counter(result.filter_counts,'environment_carbon_cycle_freeze_regulated_planets_equivalent',
                             float(environment.get('carbon_cycle_freeze_regulated_planets',0))*candidate_weight)
                _inc_counter(result.filter_counts,'environment_carbon_cycle_max_greenhouse_planets_equivalent',
                             float(environment.get('carbon_cycle_max_greenhouse_planets',0))*candidate_weight)
                _inc_counter(result.filter_counts,'environment_bridged_short_gap_planets_equivalent',
                             float(environment.get('bridged_gap_planets',0))*candidate_weight)
                _inc_counter(result.filter_counts,'environment_tidally_locked_planets_equivalent',
                             float(environment.get('tidally_locked_planets',0))*candidate_weight)
                _inc_counter(result.filter_counts,'environment_tidal_atmospheric_collapse_planets_equivalent',
                             float(environment.get('tidal_collapse_planets',0))*candidate_weight)
                _inc_counter(result.filter_counts,'environment_carbon_cycle_snowball_locked_planets_equivalent',
                             float(environment.get('carbon_cycle_snowball_locked_planets',0))*candidate_weight)
                _inc_counter(result.filter_counts,'environment_carbon_cycle_short_warm_phase_planets_equivalent',
                             float(environment.get('carbon_cycle_short_warm_phase_planets',0))*candidate_weight)
                _inc_counter(result.filter_counts,'environment_bulk_escape_hydrodynamic_planets_equivalent',
                             float(environment.get('bulk_escape_hydrodynamic_planets',0))*candidate_weight)
                _inc_counter(result.filter_counts,'environment_multiple_episodes_planets_equivalent',
                             float(np.sum(environment['episode_count'] > 1))*candidate_weight)
                _inc_counter(result.filter_counts,'environment_total_viable_time_gyr_equivalent',
                             float(np.sum(environment['opportunity_duration_gyr']))*candidate_weight)
                ready = environment["stage_ready"]
                if (params.abiogenesis_clock == 'time_hazard'
                        and params.abiogenesis_restart_mode in {'independent_episodes','after_sterilization'}):
                    # Vectorise the entire downstream life, extinction,
                    # civilization and spatial accounting over independent
                    # biological episodes. This is NOT a multiplier applied to
                    # an already generated civilization or a second life draw
                    # on the same origin. Each episode receives its own
                    # Bernoulli probability and conditional first-origin time.
                    central_events = environment['episode_candidates']
                    optimistic_events = (environment['optimistic_episode_candidates']
                                         if paired_high_o2 else None)
                    counts = central_events['counts'].copy()
                    if optimistic_events is not None:
                        counts = np.maximum(counts, optimistic_events['counts'])
                    parent_row = np.repeat(np.arange(len(ids)), counts)
                    planet_parent_row = parent_row
                    event_slot = np.concatenate([np.arange(k) for k in counts]) if len(parent_row) else np.array([],dtype=int)
                    previous_n = len(ids)
                    def repeat_environment(old, events):
                        out = {}
                        for key, value in old.items():
                            if key in {'episode_candidates','optimistic_episode_candidates'}:
                                continue
                            if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == previous_n and key != 'ages':
                                out[key] = value[parent_row]
                            else:
                                out[key] = value
                        for key in ('entry','end','earliest_ceti','copt_end','opportunity_duration_gyr',
                                    'copt_windows'):
                            data = events[key]
                            fill = None if data.dtype == object else np.nan
                            v = np.full(len(parent_row), fill, dtype=data.dtype)
                            active = event_slot < data.shape[1]
                            if np.any(active):
                                v[active] = data[parent_row[active],event_slot[active]]
                            out[key] = v
                        return out
                    environment = repeat_environment(environment, central_events)
                    if optimistic_environment is not None:
                        optimistic_environment = repeat_environment(optimistic_environment, optimistic_events)
                    _inc_counter(result.filter_counts,'environment_independent_origin_episode_equivalent',
                                 float(len(parent_row))*candidate_weight)
                    _inc_counter(result.filter_counts,'environment_additional_origin_episode_equivalent',
                                 float(np.sum(np.maximum(counts-1,0)))*candidate_weight)
                    ids = ids[parent_row]
                    high_o2_subset_mask = high_o2_subset_mask[parent_row]
                    if len(ids) == 0:
                        continue
                    local_start = tf_p[ids]+environment["entry"]
                    local_end = tf_p[ids]+environment["end"]
                    if params.copt_mode == 'conditional' and params.copt_stage == 'pre_life':
                        local_start = np.maximum(local_start,tf_p[ids]+environment['earliest_ceti'])
                    local_physical_end = local_end.copy()
                    at_boundary = np.isfinite(local_end) & np.isclose(local_end,horizon_end[ids],atol=1e-10)
                    local_physical_end[at_boundary] = physical_hab_end[ids][at_boundary]
                    ready = environment['stage_ready']
            valid_environment = np.isfinite(local_start) & np.isfinite(local_end) & (local_end > local_start)
            local_start = np.where(valid_environment,local_start,horizon_end[ids])
            local_end = np.where(valid_environment,local_end,local_start)
            local_physical_end = np.where(valid_environment,local_physical_end,local_start)
            tau_sub = np.maximum(local_end-local_start,0.)
            rg_sub = rg_p[ids]
            copt_sub = copt_pass[ids] if params.copt_mode == "conditional" else np.ones(len(ids), dtype=bool)
            present_local = valid_environment & (local_start <= T_NOW) & (T_NOW <= local_physical_end)
            snapshot_tau = np.where(present_local,T_NOW-local_start,np.nan)
            optimistic_local_start = None
            optimistic_local_end = None
            optimistic_local_physical_end = None
            optimistic_tau_sub = None
            optimistic_snapshot_tau = None
            optimistic_ready = None
            if optimistic_environment is not None:
                optimistic_local_start = tf_p[ids] + optimistic_environment["entry"]
                optimistic_local_end = tf_p[ids] + optimistic_environment["end"]
                if params.copt_mode == "conditional" and params.copt_stage == "pre_life":
                    optimistic_local_start = np.maximum(
                        optimistic_local_start,
                        tf_p[ids] + optimistic_environment["earliest_ceti"],
                    )
                optimistic_local_physical_end = optimistic_local_end.copy()
                optimistic_at_boundary = (
                    np.isfinite(optimistic_local_end)
                    & np.isclose(optimistic_local_end, horizon_end[ids], atol=1e-10)
                )
                optimistic_local_physical_end[optimistic_at_boundary] = physical_hab_end[ids][optimistic_at_boundary]
                optimistic_valid_environment = (
                    np.isfinite(optimistic_local_start)
                    & np.isfinite(optimistic_local_end)
                    & (optimistic_local_end > optimistic_local_start)
                )
                optimistic_local_start = np.where(
                    optimistic_valid_environment, optimistic_local_start, horizon_end[ids]
                )
                optimistic_local_end = np.where(
                    optimistic_valid_environment, optimistic_local_end, optimistic_local_start
                )
                optimistic_local_physical_end = np.where(
                    optimistic_valid_environment, optimistic_local_physical_end, optimistic_local_start
                )
                optimistic_tau_sub = np.maximum(
                    optimistic_local_end - optimistic_local_start, 0.0
                )
                optimistic_present_local = (
                    optimistic_valid_environment
                    & (optimistic_local_start <= T_NOW)
                    & (T_NOW <= optimistic_local_physical_end)
                )
                optimistic_snapshot_tau = np.where(
                    optimistic_present_local,
                    T_NOW - optimistic_local_start,
                    np.nan,
                )
                optimistic_ready = optimistic_environment["stage_ready"]

            life_probability_reference = np.clip(
                params.f_life * _outer_giant_life_probability_multiplier(has_giant[ids], params)
                * _cool_star_uv_life_factor(_pms_teff(ms_p[ids], np.full(len(ids), 2.0), fe_p[ids]), params),0.,1.)
            life_probability_sub = (
                _abiogenesis_probability_from_opportunity(life_probability_reference,
                    environment['opportunity_duration_gyr'],params)
                if environment is not None else life_probability_reference)
            optimistic_life_probability_sub = (
                _abiogenesis_probability_from_opportunity(life_probability_reference,
                    optimistic_environment['opportunity_duration_gyr'],params)
                if optimistic_environment is not None else life_probability_sub)
            # The environmental stage milestones are already expressed as time
            # elapsed *since* the sampled abiogenesis event. Subtracting the
            # planet's prebiotic age here (a legacy conversion) would erase
            # multi-Gyr oxygenation delays and spuriously speed evolution.
            # No additional time-origin shift is permitted.
            if params.rare_outer_giant_mode in {"life_penalty", "optional"}:
                _inc_counter(
                    result.filter_counts, "outer_giant_present_life_candidates_equivalent",
                    float(np.sum(has_giant[ids])) * candidate_weight,
                )
                _inc_counter(
                    result.filter_counts, "outer_giant_absent_life_candidates_equivalent",
                    float(np.sum(~has_giant[ids])) * candidate_weight,
                )

            def history_constraints(history, galactic_start):
                if history is None:
                    return None, None
                start_age = galactic_start - tf_p[ids]
                rates = history["clock_rates"]
                clock = (_BiologicalClock(history["ages"], rates, start_age)
                         if len(history["ages"]) > 1 and np.any(rates < 1.) else None)
                windows = (_EmergenceWindows(history["copt_windows"], start_age)
                           if params.copt_mode == "conditional"
                           and params.copt_assessment == "through_emergence" else None)
                return clock, windows

            clock, windows = history_constraints(environment, local_start)
            optimistic_clock, optimistic_windows = history_constraints(optimistic_environment, optimistic_local_start)
            if clock is not None:
                slowed = clock.work_available(tau_sub) < tau_sub - 1e-9
                _inc_counter(result.filter_counts, 'environment_warm_clock_slowed_histories_equivalent',
                             float(np.sum(slowed)) * candidate_weight)
            life_rng_state = copy.deepcopy(rng.bit_generator.state) if paired_high_o2 else None
            trajectory = _evolve_life_trajectory_model(
                life_model,
                tau_sub,
                rg_sub,
                copt_sub,
                rng,
                params,
                snapshot_tau_arr=snapshot_tau,
                diagnostics=result.filter_counts,
                galactic_start_time_arr=local_start,
                z_gal_arr=zg_p[ids],
                r_birth_gal_arr=rb_p[ids],
                stellar_formation_time_arr=tf_p[ids],
                component_arr=comp_p[ids],
                stage_ready_times=ready,
                life_probability_arr=life_probability_sub,
                biological_clock=clock, emergence_windows=windows,
                presegmented_sterilization=(environment is not None and
                    params.abiogenesis_restart_mode == 'after_sterilization' and
                    params.abiogenesis_clock == 'time_hazard'),
            )
            trajectory, civ_end = _gate_environment_trajectory(
                trajectory,environment,tf_p[ids],local_start,local_physical_end,
                snapshot_tau,copt_sub,params,horizon=local_end,emergence_windows=windows)
            optimistic_trajectory = None
            optimistic_civ_end = None
            if paired_high_o2 and optimistic_environment is not None:
                optimistic_life_rng = np.random.default_rng()
                optimistic_life_rng.bit_generator.state = life_rng_state
                optimistic_trajectory = _evolve_life_trajectory_model(
                    life_model,
                    optimistic_tau_sub,
                    rg_sub,
                    copt_sub,
                    optimistic_life_rng,
                    high_o2_params,
                    snapshot_tau_arr=optimistic_snapshot_tau,
                    diagnostics=None,
                    galactic_start_time_arr=optimistic_local_start,
                    z_gal_arr=zg_p[ids],
                    r_birth_gal_arr=rb_p[ids],
                    stellar_formation_time_arr=tf_p[ids],
                    component_arr=comp_p[ids],
                    stage_ready_times=optimistic_ready,
                    life_probability_arr=optimistic_life_probability_sub,
                    biological_clock=optimistic_clock, emergence_windows=optimistic_windows,
                    presegmented_sterilization=(optimistic_environment is not None and
                        params.abiogenesis_restart_mode == 'after_sterilization' and
                        params.abiogenesis_clock == 'time_hazard'),
                )
                optimistic_trajectory, optimistic_civ_end = _gate_environment_trajectory(
                    optimistic_trajectory,
                    optimistic_environment,
                    tf_p[ids],
                    optimistic_local_start,
                    optimistic_local_physical_end,
                    optimistic_snapshot_tau,
                    copt_sub,
                    high_o2_params,
                    horizon=optimistic_local_end,
                    emergence_windows=optimistic_windows,
                )
            hab_horizon = _apply_copt_hab_cap(
                trajectory.hab_horizon, copt_sub, params, trajectory.t_elapsed_horizon
            )
            hab_present = _apply_copt_hab_cap(
                trajectory.hab_snapshot, copt_sub, params, trajectory.t_elapsed_snapshot
            )
            if planet_parent_row is not None:
                # Habitat counts represent PLANETS, whereas CETI counts
                # represent distinct biological histories. The same planet
                # must not be added once for each sterilization/recovery cycle.
                reaches_horizon = np.isclose(local_end,horizon_end[ids],rtol=0.,atol=1e-10)
                (planet_horizon,planet_present,planet_has_snapshot) = _aggregate_episode_habitat_states(
                    planet_parent_row,hab_horizon,hab_present,
                    trajectory.snapshot_valid,reaches_horizon,planet_original_n)
                planet_weight = candidate_weight * _aggregate_episode_importance(
                    planet_parent_row, trajectory.importance_weight, planet_original_n)
                _add_hab_counts(result.hab_counts_horizon,planet_horizon,planet_weight)
                if np.any(planet_has_snapshot):
                    _add_hab_counts(result.hab_counts_present,
                                    planet_present[planet_has_snapshot],planet_weight[planet_has_snapshot])
            else:
                history_weight = candidate_weight * (np.ones(len(hab_horizon))
                    if trajectory.importance_weight is None else trajectory.importance_weight)
                _add_hab_counts(result.hab_counts_horizon,hab_horizon,history_weight)
                if np.any(trajectory.snapshot_valid):
                    _add_hab_counts(result.hab_counts_present,
                                    hab_present[trajectory.snapshot_valid],history_weight[trajectory.snapshot_valid])

            westby_rng_state = copy.deepcopy(rng_westby.bit_generator.state) if paired_high_o2 else None
            first_ceti_time, westby_gate = _apply_westby_emergence_gate(
                trajectory.first_ceti_time,
                local_start,
                tf_p[ids],
                fe_p[ids],
                westby_mode,
                rng_westby,
                params,
            )
            optimistic_first_ceti_time = None
            if paired_high_o2 and optimistic_trajectory is not None:
                optimistic_westby_rng = np.random.default_rng()
                optimistic_westby_rng.bit_generator.state = westby_rng_state
                optimistic_first_ceti_time, _ = _apply_westby_emergence_gate(
                    optimistic_trajectory.first_ceti_time,
                    optimistic_local_start,
                    tf_p[ids],
                    fe_p[ids],
                    westby_mode,
                    optimistic_westby_rng,
                    high_o2_params,
                )
            if westby_mode in ("weak", "strong"):
                iw = (np.ones(len(first_ceti_time)) if trajectory.importance_weight is None
                      else trajectory.importance_weight)
                before = float(np.sum(iw[np.isfinite(trajectory.first_ceti_time)]))
                after = float(np.sum(iw[np.isfinite(first_ceti_time)]))
                _inc_counter(
                    result.filter_counts,
                    f"westby_{westby_mode}_emergence_input_equivalent",
                    before * candidate_weight,
                )
                _inc_counter(
                    result.filter_counts,
                    f"westby_{westby_mode}_emergence_pass_equivalent",
                    after * candidate_weight,
                )

            if life_model == "full_extinction_model" and params.compare_fast_when_full:
                fast_trajectory = _evolve_life_trajectory_model(
                    "fast_no_extinction_effect",
                    tau_sub,
                    rg_sub,
                    copt_sub,
                    rng_fast,
                    params,
                    snapshot_tau_arr=snapshot_tau, stage_ready_times=ready,
                    life_probability_arr=life_probability_sub,
                    biological_clock=clock, emergence_windows=windows,
                )
                fast_trajectory, fast_civ_end = _gate_environment_trajectory(
                    fast_trajectory,environment,tf_p[ids],local_start,local_physical_end,
                    snapshot_tau,copt_sub,params,horizon=local_end,emergence_windows=windows)
                fast_h = _apply_copt_hab_cap(
                    fast_trajectory.hab_horizon, copt_sub, params,
                    fast_trajectory.t_elapsed_horizon
                )
                fast_first_ceti, _ = _apply_westby_emergence_gate(
                    fast_trajectory.first_ceti_time,
                    local_start,
                    tf_p[ids],
                    fe_p[ids],
                    westby_mode,
                    rng_fast,
                    params,
                )
                _account_fast_comparison_weighted(
                    result.comparison_fast,
                    fast_h,
                    fast_first_ceti,
                    local_start,
                    fast_civ_end,
                    candidate_weight * (np.ones(len(fast_h)) if fast_trajectory.importance_weight is None
                                        else fast_trajectory.importance_weight),
                    params,
                )

            _account_civilisations_weighted(
                result,
                first_ceti_time,
                local_start,
                rg_p[ids],
                ph_p[ids],
                zg_p[ids],
                civ_end,
                candidate_weight,
                rng,
                params,
                gap_state,
                importance=trajectory.importance_weight,
            )
            if paired_high_o2 and optimistic_first_ceti_time is not None:
                central_subset_first = np.where(high_o2_subset_mask, first_ceti_time, np.nan)
                optimistic_subset_first = np.where(
                    high_o2_subset_mask, optimistic_first_ceti_time, np.nan
                )
                _account_civilisations_weighted(
                    high_o2_central_subset,
                    central_subset_first,
                    local_start,
                    rg_p[ids],
                    ph_p[ids],
                    zg_p[ids],
                    civ_end,
                    candidate_weight,
                    rng_high_o2_central_account,
                    params,
                    high_o2_central_gap,
                    importance=trajectory.importance_weight,
                )
                _account_civilisations_weighted(
                    high_o2_optimistic_subset,
                    optimistic_subset_first,
                    optimistic_local_start,
                    rg_p[ids],
                    ph_p[ids],
                    zg_p[ids],
                    optimistic_civ_end,
                    candidate_weight,
                    rng_high_o2_optimistic_account,
                    high_o2_params,
                    high_o2_optimistic_gap,
                    importance=optimistic_trajectory.importance_weight,
                )
            batch_fraction = (batch_start + len(ids)) / max(len(pass_idx), 1)
            overall_fraction = (chunk_i + batch_fraction) / n_chunks
            report_progress(
                overall_fraction,
                f"stellar chunk {chunk_i + 1}/{n_chunks}; environmental/life planets "
                f"{min(batch_start + len(ids), len(pass_idx)):,}/{len(pass_idx):,}",
            )

        _finish_chunk(chunk_i)

    result.hab_counts = dict(result.hab_counts_present)
    _finalize_result_estimators(result, params)
    high_o2_upper_result = None
    if high_o2_bracket_enabled and high_o2_central_subset is not None and high_o2_optimistic_subset is not None:
        _finalize_result_estimators(high_o2_central_subset, params)
        _finalize_result_estimators(high_o2_optimistic_subset, high_o2_params)
        high_o2_upper_result = _replace_result_subset(
            result,
            high_o2_central_subset,
            high_o2_optimistic_subset,
            params,
        )
    if life_model == "full_extinction_model" and params.serial_validation_subset > 0 and params.evolution_clock_model == "legacy_normal":
        result.validation = _serial_validation_summary(
            np.array(validation_tau, dtype=float),
            np.array(validation_r, dtype=float),
            params,
            seed or 0,
        )
    _apply_geological_complexity_multiplier(result, params)
    if high_o2_upper_result is not None:
        _apply_geological_complexity_multiplier(high_o2_upper_result, params)
        result.high_o2_upper_n_intelligent = float(high_o2_upper_result.n_intelligent)
        result.high_o2_upper_n_alive_now = float(high_o2_upper_result.n_alive_now)
        result.high_o2_upper_n_ever = float(high_o2_upper_result.n_ever)
        result.high_o2_upper_nearest_alive_civ_ly = high_o2_upper_result.nearest_alive_civ_ly
        result.high_o2_upper_probability_any_alive_civ = float(high_o2_upper_result.probability_any_alive_civ)
        result.high_o2_bracket_method = "paired_initial_high_o2_optimistic_climate"
    result.f_life_sensitivity = _f_life_sensitivity_summary(result, params)
    _save_progress(n_chunks, finalized=True)
    return result


def run_single_mcr(
    n_stars: int = 500_000,
    hypothesis: str = "baseline",
    westby_mode: Optional[str] = None,
    life_model: str = "full_extinction_model",
    seed: Optional[int] = None,
    params: Optional[ModelParams] = None,
    progress_label: str = "",
    checkpoint_writer: Optional[CheckpointWriter] = None,
    checkpoint_label: str = "",
    checkpoint_mcr_index: int = 0,
    checkpoint_scale: float = 1.0,
    checkpoint_run_context: Optional[dict] = None,
    resume_progress: bool = False,
    stop_request_file: str = "",
) -> MCRResult:
    """Sampled MCR normalised to ``n_stars`` present-day living stars."""
    if params is None:
        params = ModelParams()
    return _run_population_simulation(
        n_current_stars=n_stars,
        base_weight=1.0,
        hypothesis=hypothesis,
        westby_mode=westby_mode,
        life_model=life_model,
        seed=seed,
        params=params,
        progress_label=progress_label,
        checkpoint_writer=checkpoint_writer,
        checkpoint_label=checkpoint_label,
        checkpoint_mcr_index=checkpoint_mcr_index,
        checkpoint_scale=checkpoint_scale,
        checkpoint_run_context=checkpoint_run_context,
        resume_progress=resume_progress,
        stop_request_file=stop_request_file,
    )


def run_single_weighted_galaxy(
    n_cells: int = 2_000_000,
    n_stars_mw: float = N_STARS_MW_DEFAULT,
    hypothesis: str = "baseline",
    westby_mode: Optional[str] = None,
    life_model: str = "full_extinction_model",
    seed: Optional[int] = None,
    params: Optional[ModelParams] = None,
    progress_label: str = "",
    checkpoint_writer: Optional[CheckpointWriter] = None,
    checkpoint_label: str = "",
    checkpoint_mcr_index: int = 0,
    checkpoint_scale: float = 1.0,
    checkpoint_run_context: Optional[dict] = None,
    resume_progress: bool = False,
    stop_request_file: str = "",
) -> MCRResult:
    """Weighted Milky Way synthesis normalised to ``n_stars_mw`` current stars."""
    if params is None:
        params = ModelParams()
    if n_cells <= 0 or n_stars_mw <= 0.0:
        raise ValueError("n_cells and n_stars_mw must be positive")
    return _run_population_simulation(
        n_current_stars=n_cells,
        base_weight=float(n_stars_mw) / float(n_cells),
        hypothesis=hypothesis,
        westby_mode=westby_mode,
        life_model=life_model,
        seed=seed,
        params=params,
        progress_label=progress_label,
        checkpoint_writer=checkpoint_writer,
        checkpoint_label=checkpoint_label,
        checkpoint_mcr_index=checkpoint_mcr_index,
        checkpoint_scale=checkpoint_scale,
        checkpoint_run_context=checkpoint_run_context,
        resume_progress=resume_progress,
        stop_request_file=stop_request_file,
    )


def _effective_workers(requested: int, pending_jobs: int) -> int:
    """Resolve 0=automatic while bounding memory-heavy MCR processes."""
    if requested < 0:
        raise ValueError("workers must be zero (automatic) or a positive integer")
    if pending_jobs <= 1:
        return 1
    available = max(os.cpu_count() or 1, 1)
    chosen = min(4, available) if requested == 0 else requested
    return max(1, min(int(chosen), pending_jobs, available))


def _sampled_mcr_worker(job):
    (k, n_stars, hypothesis, westby_mode, life_model, seed, params,
     checkpoint_cfg, checkpoint_label, checkpoint_scale, checkpoint_run_context,
     resume_progress, stop_request_file) = job
    started = time.perf_counter()
    writer = CheckpointWriter(**checkpoint_cfg)
    try:
        result = run_single_mcr(
            n_stars=n_stars, hypothesis=hypothesis, westby_mode=westby_mode,
            life_model=life_model, seed=seed, params=params,
            progress_label=f"MCR {k + 1:02d}", checkpoint_writer=writer,
            checkpoint_label=checkpoint_label, checkpoint_mcr_index=k + 1,
            checkpoint_scale=checkpoint_scale, checkpoint_run_context=checkpoint_run_context,
            resume_progress=resume_progress, stop_request_file=stop_request_file,
        )
        return k, result, time.perf_counter() - started, "completed"
    except GracefulStopRequested as exc:
        return k, None, time.perf_counter() - started, f"stopped:{exc}"


def _weighted_mcr_worker(job):
    (k, n_cells, n_stars_mw, hypothesis, westby_mode, life_model, seed, params,
     checkpoint_cfg, checkpoint_label, checkpoint_scale, checkpoint_run_context,
     resume_progress, stop_request_file) = job
    started = time.perf_counter()
    writer = CheckpointWriter(**checkpoint_cfg)
    try:
        result = run_single_weighted_galaxy(
            n_cells=n_cells, n_stars_mw=n_stars_mw, hypothesis=hypothesis,
            westby_mode=westby_mode, life_model=life_model, seed=seed, params=params,
            progress_label=f"MCR {k + 1:02d}", checkpoint_writer=writer,
            checkpoint_label=checkpoint_label, checkpoint_mcr_index=k + 1,
            checkpoint_scale=checkpoint_scale, checkpoint_run_context=checkpoint_run_context,
            resume_progress=resume_progress, stop_request_file=stop_request_file,
        )
        return k, result, time.perf_counter() - started, "completed"
    except GracefulStopRequested as exc:
        return k, None, time.perf_counter() - started, f"stopped:{exc}"

def run_experiment(
    n_mcr: int = 10,
    n_stars: int = 500_000,
    hypothesis: str = "baseline",
    westby_mode: Optional[str] = None,
    life_model: str = "full_extinction_model",
    scale: float = 1.0,
    params: Optional[ModelParams] = None,
    checkpoint_writer: Optional[CheckpointWriter] = None,
    seed_offset: int = 0,
    local_supercluster_mw_equiv: float = LOCAL_SUPERCLUSTER_MW_EQUIV_DEFAULT,
    observable_universe_mw_equiv: float = OBSERVABLE_UNIVERSE_STARS_DEFAULT / N_STARS_MW_DEFAULT,
    print_extragalactic_scaling: bool = True,
    resume: bool = False,
    workers: int = 1,
    stop_request_file: str = "",
) -> dict:
    if params is None:
        params = ModelParams()
    if checkpoint_writer is None:
        checkpoint_writer = CheckpointWriter(False, "checkpoints", "galactic_census")

    label = f"{hypothesis}"
    if westby_mode:
        label += f"+westby({westby_mode})"
    label += f"/{life_model}"

    print(f"\n{'-' * 78}")
    print(f"  Experiment : {label}")
    print(f"  MCRs       : {n_mcr}   |   N_stars/MCR : {n_stars:,}")
    print(f"  Workers    : {_effective_workers(workers, n_mcr)}  [independent MCR processes]")
    print(f"  Scale x{scale:,.0f}  -> Milky Way estimate")
    print(f"  Lifetime   : {params.lifetime_model}   |   Filters : {params.filter_mode}")
    print(f"  CETI gate  : hab >= {params.civilisation_hab_min:g}")
    print('  SCIENTIFIC STATUS: scenario simulation, not an empirically identified Galactic population.')
    print(f'  Physical model: water={params.copt_water_model} (KI22 restricted to 0.1-0.5 Msun); climate={params.climate_model}; birth_component_prior={params.birth_component_prior}')
    print(f'  Origins: {params.abiogenesis_clock}; f_life={params.f_life:g} per {params.abiogenesis_reference_window_gyr:g} Gyr when using time_hazard')
    print(f'  Intelligent-species mean lifetime={params.t_civ_mean*1e9:,.0f} years; technology phase={params.technological_phase_duration_gyr*1e9:,.0f} years (conditional, adoption={params.technological_adoption_probability:g})')
    print(f"  Environment: {params.environment_model}; biology={params.evolution_clock_model}; geology={params.tectonic_regime}")
    if params.environment_model == "coupled":
        print("  Model scope: coupled atmosphere/water/land histories are exploratory scenario priors, not an empirically calibrated habitability probability.")
    if params.copt_mode != "none":
        print(f"  COPT       : {_copt_summary(params)}")
    if _is_rare_earth_hypothesis(hypothesis):
        print(f"  Rare Earth : {_rare_earth_preset_summary(params)}")
    print(f"{'-' * 78}")

    t_exp_start = time.perf_counter()

    n_intel_list, n_alive_list, n_ever_list, n_tech_list = [], [], [], []
    birth_hist_runs = []  # Plotting-only snapshots; do not affect model draws.
    fast_intel_list, fast_alive_list, fast_ever_list = [], [], []
    direct_alive_list = []
    survival_alive_list = []
    rate_alive_list = []
    recent_alive_list = []
    recent_window_list = []
    recent_unweighted_births_list = []
    recent_method_list = []
    convolution_list, convolution_se_list, convolution_cells_list = [], [], []
    adaptive_alive_list, adaptive_se_list, adaptive_cells_list = [], [], []
    trend_alive_list, trend_se_list, trend_slope_list, trend_ess_list, trend_recent_support = [], [], [], [], []
    run_diagnostics = []
    adaptive_window_list, adaptive_births_list, adaptive_method_list = [], [], []
    t_life_eff_list = []
    gap_last_list, gap_next_list = [], []
    nearest_alive_civ_list, probability_any_alive_civ_list = [], []
    high_o2_intel_list, high_o2_alive_list, high_o2_ever_list = [], [], []
    high_o2_nearest_list, high_o2_p_any_list = [], []
    f_life_sensitivity_runs: Dict[str, Dict[str, List[float]]] = {}
    all_hab = {k: [] for k in ["-1", "0", "0.5", "1", "2", "4"]}
    all_hab_horizon = {k: [] for k in ["-1", "0", "0.5", "1", "2", "4"]}
    filter_equivalent_runs: List[Dict[str, float]] = []
    filter_diagnostic_runs: List[Dict[str, float]] = []
    filter_configuration_runs: List[Dict[str, float]] = []
    all_r = np.array([], dtype=float)
    all_icp_dx = np.array([], dtype=float)
    all_icp_ds2 = np.array([], dtype=float)
    all_icp_fc = np.array([], dtype=float)
    last_validation = {}

    reservoir_rng = np.random.default_rng(seed_offset + 10_000_001)
    expected_seeds = [seed_offset + k for k in range(n_mcr)]
    completed_payloads = (
        checkpoint_writer.load_completed_mcrs(label, expected_seeds, n_stars, scale, params)
        if resume else {}
    )
    resumed_mcrs = 0
    resumed_scalar_mcrs = 0
    completed_full_results: Dict[int, MCRResult] = {}
    if resume:
        for seed in completed_payloads:
            full_payload = checkpoint_writer.load_progress(label, seed, n_stars, scale, params, run_context={})
            full_result = _result_from_full_progress_payload(full_payload) if full_payload is not None else None
            if full_result is not None:
                completed_full_results[seed] = full_result
    if resume and completed_payloads:
        print(f"  Resume     : found {len(completed_payloads)} completed MCR(s) for this exact configuration")

    pending = [k for k, seed in enumerate(expected_seeds) if seed not in completed_payloads]
    worker_count = _effective_workers(workers, len(pending))
    parallel_results = {}
    checkpointed_parallel = set()
    checkpoint_cfg = dict(
        enabled=checkpoint_writer.enabled,
        checkpoint_dir=str(checkpoint_writer.checkpoint_dir),
        prefix=checkpoint_writer.prefix,
        fsync=checkpoint_writer.fsync,
    )
    if worker_count > 1:
        print(f"  Parallel   : launching {len(pending)} pending MCR(s) on {worker_count} workers", flush=True)
        jobs = [
            (k, n_stars, hypothesis, westby_mode, life_model, seed_offset + k, params,
             checkpoint_cfg, label, scale, {}, resume, stop_request_file)
            for k in pending
        ]
        context = multiprocessing.get_context("spawn")
        stopped_workers = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=worker_count, mp_context=context) as pool:
            futures = {pool.submit(_sampled_mcr_worker, job): job[0] for job in jobs}
            for future in concurrent.futures.as_completed(futures):
                k, res, t_mcr, status = future.result()
                if status != "completed" or res is None:
                    stopped_workers.append((k, status))
                    print(f"  Worker safely stopped MCR {k + 1:02d}/{n_mcr} after checkpoint [{t_mcr:.1f}s]", flush=True)
                    continue
                parallel_results[k] = (res, t_mcr)
                seed = seed_offset + k
                checkpoint_writer.write_mcr(label, k + 1, seed, n_stars, scale, res, params)
                checkpointed_parallel.add(k)
                print(f"  Worker completed MCR {k + 1:02d}/{n_mcr} [{t_mcr:.1f}s]", flush=True)
        if stopped_workers:
            raise GracefulStopRequested(
                f"Safely stopped {len(stopped_workers)} sampled MCR worker(s); full progress checkpoints are on disk"
            )

    for k in range(n_mcr):
        seed = seed_offset + k
        from_checkpoint = resume and seed in completed_payloads
        if from_checkpoint:
            if seed in completed_full_results:
                res = completed_full_results[seed]
            else:
                res = _result_from_checkpoint_payload(completed_payloads[seed], params)
                resumed_scalar_mcrs += 1
            t_mcr = 0.0
            resumed_mcrs += 1
        elif k in parallel_results:
            res, t_mcr = parallel_results[k]
        else:
            print(f"  Starting MCR {k + 1:02d}/{n_mcr}; final MCR totals print after synthesis completes.", flush=True)
            t_mcr_start = time.perf_counter()
            res = run_single_mcr(
                n_stars=n_stars,
                hypothesis=hypothesis,
                westby_mode=westby_mode,
                life_model=life_model,
                seed=seed,
                params=params,
                progress_label=f"MCR {k + 1:02d}",
                checkpoint_writer=checkpoint_writer,
                checkpoint_label=label,
                checkpoint_mcr_index=k + 1,
                checkpoint_scale=scale,
                checkpoint_run_context={},
                resume_progress=resume,
                stop_request_file=stop_request_file,
            )
            t_mcr = time.perf_counter() - t_mcr_start

        ni = float(res.n_intelligent * scale)
        na = float(res.n_alive_now * scale)
        neve = float(res.n_ever * scale)
        convolution_scale = scale
        run_diagnostics.append(_run_diagnostics(res, params, scale, seed))
        convolution_list.append(res.n_alive_now_convolution * convolution_scale)
        convolution_se_list.append(res.alive_convolution_mc_se * convolution_scale)
        convolution_cells_list.append(res.alive_convolution_effective_cells)
        adaptive_alive_list.append(res.n_alive_now_adaptive * convolution_scale)
        adaptive_se_list.append(res.alive_adaptive_mc_se * convolution_scale)
        adaptive_cells_list.append(res.alive_adaptive_effective_cells)
        trend_alive_list.append(res.n_alive_now_trend * convolution_scale)
        trend_se_list.append(res.alive_trend_mc_se * convolution_scale)
        trend_slope_list.append(res.alive_trend_slope_per_gyr)
        trend_ess_list.append(res.alive_trend_effective_cells)
        trend_recent_support.append(res.alive_trend_recent_support)
        adaptive_window_list.append(res.alive_adaptive_window_gyr)
        adaptive_births_list.append(res.alive_adaptive_eligible_births)
        adaptive_method_list.append(res.alive_adaptive_method)
        n_intel_list.append(ni)
        n_alive_list.append(na)
        n_tech_list.append(_float_or_nan(res.n_technological_now_scenario) * convolution_scale)
        n_ever_list.append(neve)
        direct_alive_list.append(float(getattr(res, "n_alive_now_direct", res.n_alive_now)) * scale)
        survival_alive_list.append(float(getattr(res, "n_alive_now_survival", res.n_alive_now)) * scale)
        rate_alive_list.append(float(getattr(res, "n_alive_now_rate", res.n_alive_now)) * scale)
        recent_alive_list.append(float(getattr(res, "n_alive_now_recent_rate", res.n_alive_now)) * scale)
        recent_window_list.append(float(getattr(res, "_alive_recent_window_gyr", np.nan)))
        recent_unweighted_births_list.append(float(getattr(res, "_alive_recent_births_unweighted", np.nan)))
        recent_method_list.append(str(getattr(res, "n_alive_now_recent_method", "unknown")))

        if res.comparison_fast:
            fast_intel_list.append(float(res.comparison_fast.get("n_intelligent", 0.0) * scale))
            fast_alive_list.append(float(res.comparison_fast.get("n_alive_now", 0.0) * scale))
            fast_ever_list.append(float(res.comparison_fast.get("n_ever", 0.0) * scale))

        t_life_eff_list.append(_effective_lifetime_mean(params))
        mw_birth_rate = (
            res.alive_trend_birth_rate if params.alive_now_estimator == "trend_adjusted_birth_history"
            else res.alive_adaptive_birth_rate if params.alive_now_estimator == "adaptive_birth_history"
            else res.convolution_recent_birth_rate
        ) * scale
        if mw_birth_rate > 0.0:
            expected_gap = 1.0 / mw_birth_rate
            gap_last_list.append(expected_gap)
            gap_next_list.append(expected_gap)
        if res.nearest_alive_civ_ly is not None and np.isfinite(res.nearest_alive_civ_ly):
            nearest_alive_civ_list.append(float(res.nearest_alive_civ_ly))
        probability_any_alive_civ_list.append(float(res.probability_any_alive_civ))
        if res.high_o2_upper_n_intelligent is not None:
            high_o2_intel_list.append(float(res.high_o2_upper_n_intelligent) * scale)
            high_o2_alive_list.append((float(res.high_o2_upper_n_alive_now) if res.high_o2_upper_n_alive_now is not None else float("nan")) * scale)
            high_o2_ever_list.append(float(res.high_o2_upper_n_ever or 0.0) * scale)
            if res.high_o2_upper_nearest_alive_civ_ly is not None and np.isfinite(res.high_o2_upper_nearest_alive_civ_ly):
                high_o2_nearest_list.append(float(res.high_o2_upper_nearest_alive_civ_ly))
            if res.high_o2_upper_probability_any_alive_civ is not None:
                high_o2_p_any_list.append(float(res.high_o2_upper_probability_any_alive_civ))
        _collect_f_life_sensitivity(f_life_sensitivity_runs, res.f_life_sensitivity, scale)

        for hk in all_hab:
            all_hab[hk].append(float(res.hab_counts.get(hk, 0.0)) * scale)
            all_hab_horizon[hk].append(float(res.hab_counts_horizon.get(hk, 0.0)) * scale)
        equivalent_counts, diagnostic_counts, configuration_values = _prepare_filter_counts_for_report(
            res.filter_counts, scale
        )
        filter_equivalent_runs.append(equivalent_counts)
        filter_diagnostic_runs.append(diagnostic_counts)
        filter_configuration_runs.append(configuration_values)

        if res._birth_age_hist_weighted is not None:
            birth_hist_runs.append(np.asarray(res._birth_age_hist_weighted, dtype=float).copy() * (scale if "scale" in locals() else 1.0))
        all_r = _reservoir_array_extend(all_r, np.array(res.r_intelligent, dtype=float), params.max_radial_samples, reservoir_rng)

        sampled_civs = _sample_civs_for_icp(res.civs, rng=np.random.default_rng(seed + 8_000_003), n_icp_sample=params.icp_sample)
        icp = _icp_stats(sampled_civs)
        if icp:
            all_icp_dx = _reservoir_array_extend(all_icp_dx, icp["dx"], params.max_icp_pairs_store, reservoir_rng)
            all_icp_ds2 = _reservoir_array_extend(all_icp_ds2, icp["ds2"], params.max_icp_pairs_store, reservoir_rng)
            all_icp_fc = _reservoir_array_extend(all_icp_fc, icp["f_contact"], params.max_icp_pairs_store, reservoir_rng)

        if res.validation:
            last_validation = res.validation

        if not from_checkpoint and k not in checkpointed_parallel:
            checkpoint_writer.write_mcr(label, k + 1, seed, n_stars, scale, res, params)

        fast_msg = ""
        if res.comparison_fast:
            fast_msg = (
                f"   | fast N_intel={float(res.comparison_fast.get('n_intelligent', 0.0) * scale):7,.0f}"
                f" N_alive={float(res.comparison_fast.get('n_alive_now', 0.0) * scale):5,.1f}"
            )
        resume_msg = "   [resumed]" if from_checkpoint else f"   [{t_mcr:.1f}s]"
        print(
            f"  MCR {k + 1:02d}  full N_intel = {ni:7,.0f}   N_alive = {na:5,.1f}   "
            f"N_ever = {neve:7,.0f}{fast_msg}{resume_msg}"
        )

    n_arr = np.array(n_intel_list, dtype=float)
    na_arr = np.array(n_alive_list, dtype=float)
    tech_arr = np.array(n_tech_list, dtype=float)
    neve_arr = np.array(n_ever_list, dtype=float)
    gl_arr = np.array(gap_last_list, dtype=float) if gap_last_list else np.array([np.nan])
    gn_arr = np.array(gap_next_list, dtype=float) if gap_next_list else np.array([np.nan])
    t_eff = float(np.mean(t_life_eff_list)) if t_life_eff_list else _effective_lifetime_mean(params)

    direct_alive_arr = np.array(direct_alive_list, dtype=float)
    survival_alive_arr = np.array(survival_alive_list, dtype=float)
    rate_alive_arr = np.array(rate_alive_list, dtype=float)
    recent_alive_arr = np.array(recent_alive_list, dtype=float)
    recent_window_arr = np.array(recent_window_list, dtype=float)
    recent_birth_cells_arr = np.array(recent_unweighted_births_list, dtype=float)

    # This is a sanity check only; scale should already represent the MW estimate.
    n_alive_analytical = float(np.mean(rate_alive_arr)) if len(rate_alive_arr) else 0.0

    t_exp_total = time.perf_counter() - t_exp_start
    stars_per_sec = (n_stars * n_mcr) / max(t_exp_total, 1e-9)

    filter_counts, filter_count_intervals = _summarise_metric_runs(filter_equivalent_runs)
    sampling_diagnostics, sampling_diagnostic_intervals = _summarise_metric_runs(filter_diagnostic_runs)
    filter_configuration, filter_configuration_intervals = _summarise_metric_runs(filter_configuration_runs)
    spatial_diagnostics_available = resumed_scalar_mcrs == 0
    if not spatial_diagnostics_available:
        all_r = np.array([], dtype=float)
        all_icp_dx = np.array([], dtype=float)
        all_icp_ds2 = np.array([], dtype=float)
        all_icp_fc = np.array([], dtype=float)

    print(f"\n  SUMMARY  [{label}]")
    if resumed_mcrs > 0:
        resume_kind = "full-state checkpoints" if resumed_scalar_mcrs == 0 else "mixed full-state / legacy scalar checkpoints"
        print(f"  Resumed MCRs           : {resumed_mcrs} / {n_mcr}  [{resume_kind}]")
        if resumed_scalar_mcrs > 0:
            print("  Spatial/ICP diagnostics: disabled for legacy scalar-only resumed MCRs")
        else:
            print("  Spatial/ICP diagnostics: restored from full v5.2.6 MCR checkpoints")
    print(f"  Total time             : {t_exp_total:.1f}s  ({stars_per_sec / 1e6:.2f}M stars/sec)")
    print(f"  N_intelligent_MW       : {_fmt_interval(n_arr)}  [sample-scaled]")
    print(f"  N_ever_MW              : {_fmt_interval(neve_arr)}  [through configured future horizon]")
    print(f"  N_alive_now_MW         : {_fmt_interval_scaled(na_arr, decimals=3)}  [intelligent SPECIES, conditional {params.alive_now_estimator} estimator]")
    print(f"  N_technological_now    : {_fmt_interval_scaled(tech_arr, decimals=3)}"
          f"  [conditional technology scenario, adoption={params.technological_adoption_probability:g}]")
    print(f"  N_alive_recent_rate    : {_fmt_interval_scaled(recent_alive_arr, decimals=3)}  [legacy broad-window diagnostic]")
    print(f"  N_alive_survival_exp   : {_fmt_interval_scaled(survival_alive_arr, decimals=3)}  [birth-time survival expectation]")
    print(f"  N_alive_direct_draw    : {_fmt_interval_scaled(direct_alive_arr, decimals=3)}  [old direct draw; noisy]")
    print(f"  N_alive_rate_check     : {_fmt_interval_scaled(rate_alive_arr, decimals=3)}  [full-history birth-rate diagnostic]")
    print(f"  Alive recent window    : {_fmt_interval(recent_window_arr, decimals=2)} Gyr")
    print(f"  Recent birth cells     : {_fmt_interval(recent_birth_cells_arr, decimals=1)}  [unweighted sampled births]")
    print(f"  Trend corrected N      : {_fmt_interval_scaled(np.array(trend_alive_list), decimals=3)} [exponential age-intensity fit]")
    print(f"  Trend sampling SE      : {_fmt_interval_scaled(np.array(trend_se_list), decimals=3)} [conditional on trend model]")
    print(f"  Trend eligible ESS     : {_fmt_interval(np.array(trend_ess_list), decimals=1)} [effective birth samples]")
    print(f"  Trend slope (1/Gyr)    : {_fmt_interval(np.array(trend_slope_list), decimals=3)}")
    print(f"  Recent 0.1-Gyr ESS     : {_fmt_interval(np.array(trend_recent_support), decimals=1)} [<8 cannot test abrupt current-rate change]")
    print(f"  Adaptive legacy N      : {_fmt_interval_scaled(np.array(adaptive_alive_list), decimals=3)} [old stationary smoother for comparison]")
    print(f"  Adaptive MC SE         : {_fmt_interval_scaled(np.array(adaptive_se_list), decimals=3)} [approximate within-run sampling noise]")
    print(f"  Adaptive effective cells: {_fmt_interval(np.array(adaptive_cells_list), decimals=1)} [eligible birth-history support]")
    print(f"  Adaptive lookback      : {_fmt_interval(np.array(adaptive_window_list), decimals=2)} Gyr")
    print(f"  Adaptive eligible births: {_fmt_interval(np.array(adaptive_births_list), decimals=1)} [unweighted synthetic events]")
    print(f"  Convolution MC SE      : {_fmt_interval_scaled(np.array(convolution_se_list), decimals=3)} [legacy fixed-bin diagnostic]")
    print(f"  Effective birth cells  : {_fmt_interval(np.array(convolution_cells_list), decimals=1)} [convolution support]")
    if params.alive_now_estimator == "trend_adjusted_birth_history":
        unresolved_runs = int(np.sum(~np.isfinite(na_arr)))
        if unresolved_runs:
            print(f"  Unresolved alive runs  : {unresolved_runs}/{n_mcr} [not counted as zero]")
        if any('time_window_sensitive' in method for method in recent_method_list):
            print("  Trend warning          : present birth rate is sensitive to the fitted epoch window; this is model uncertainty.")
        if any('low_support' in method for method in recent_method_list):
            print("  Resolution warning     : estimated trend has insufficient eligible birth samples in >=1 MCR.")
        if any('recent_100myr_unresolved' in method for method in recent_method_list):
            print("  Short-timescale limit  : <8 effective CETI births within 100 Myr for >=1 MCR; abrupt recent changes are not resolved.")
        if any('recent_100myr_model_mismatch' in method for method in recent_method_list):
            print("  Recent-rate warning    : 100-Myr eligible birth rate contradicts Gyr-scale fitted trend in >=1 MCR.")
        print("  Trend interpretation   : fitted exponential age-trend extrapolation; not a nonparametric present-day observation.")
    elif params.alive_now_estimator == "adaptive_birth_history":
        if any(v < max(1, params.alive_rate_min_unweighted_births) for v in adaptive_cells_list):
            print("  Resolution warning     : adaptive estimate has insufficient eligible birth support in >=1 MCR; the present rate is poorly constrained.")
        if any('bandwidth_sensitive' in method for method in adaptive_method_list):
            print("  Temporal trend warning : adaptive present rate changes >35% with a broader window; check age-history dependence.")
    elif any(v < 20 for v in convolution_cells_list) and params.alive_now_estimator == "birth_history_convolution":
        print("  Resolution warning     : legacy convolution has <20 effective cells; near-zero is unresolved, not evidence of an empty Galaxy.")
    print("  Uncertainty scope      : repeated-run spread is Monte Carlo variation at fixed parameters; it is not a scientific confidence interval.")
    method_counts = {m: recent_method_list.count(m) for m in sorted(set(recent_method_list))}
    print(f"  Alive estimator methods: {method_counts}")
    _print_spatial_support(run_diagnostics)
    if nearest_alive_civ_list:
        print(f"  Closest extant CETI    : {_fmt_interval(np.array(nearest_alive_civ_list, dtype=float), decimals=0)} ly  [median nearest from Solar position, conditional on >=1]")
    else:
        print("  Closest extant CETI    : unresolved  [no extant spatial intensity in sampled realization]")
    if probability_any_alive_civ_list:
        print(f"  P(any extant CETI)     : {_fmt_interval(100.0 * np.array(probability_any_alive_civ_list, dtype=float), decimals=2)} %  [Poisson count approximation]")
    print(f"  Effective T_civ mean   : {t_eff * 1000:.3f} Myr  [after lifetime floor]")
    print(f"  Expected death gap     : {_fmt_gap(gl_arr)}  [stationary Poisson approximation from estimated present birth rate]")
    print(f"  Expected birth gap     : {_fmt_gap(gn_arr)}  [stationary Poisson approximation from estimated present birth rate]")
    print(f"  Stage 4 reached        : {_fmt_interval(np.array(all_hab['4'], dtype=float))} [eligible snapshots, independent of survival]")
    print(
        f"  Horizon hab=4 worlds   : {_fmt_interval(np.array(all_hab_horizon['4'], dtype=float))}  "
        f"[at T_NOW+{params.future_simulation_horizon_gyr:g} Gyr or earlier HZ exit]"
    )
    _print_high_o2_ceti_bracket(
        n_arr, na_arr, neve_arr,
        np.asarray(high_o2_intel_list, dtype=float),
        np.asarray(high_o2_alive_list, dtype=float),
        np.asarray(high_o2_ever_list, dtype=float),
        np.asarray(high_o2_nearest_list, dtype=float),
        np.asarray(high_o2_p_any_list, dtype=float),
    )
    _print_f_life_sensitivity(f_life_sensitivity_runs)

    if print_extragalactic_scaling:
        _print_extragalactic_scaling(
            n_arr,
            na_arr,
            neve_arr,
            local_supercluster_mw_equiv,
            observable_universe_mw_equiv,
        )

    if fast_intel_list:
        fi = np.array(fast_intel_list, dtype=float)
        fa = np.array(fast_alive_list, dtype=float)
        fe = np.array(fast_ever_list, dtype=float)
        print(f"  Fast comparison N_intel: {_fmt_interval(fi)}  [fast_no_extinction_effect]")
        print(f"  Fast comparison N_alive: {_fmt_interval(fa, decimals=1)}  [fast_no_extinction_effect]")
        print(f"  Fast comparison N_ever : {_fmt_interval(fe)}  [fast_no_extinction_effect]")

    if all_icp_dx.size > 0:
        ds2 = all_icp_ds2
        dx = all_icp_dx
        pct = 100.0 * np.sum(ds2 >= 0) / len(ds2)
        kpc_to_ly = 3261.56
        print(f"  ICP co-temporal contact: {pct:.1f}%  ({np.sum(ds2 >= 0):,} / {len(ds2):,} sampled pairs)")
        print(
            f"  ICP sampled mean dist  : {dx.mean() * kpc_to_ly:,.0f} ly  "
            f"(median {np.median(dx) * kpc_to_ly:,.0f} ly | min {dx.min() * kpc_to_ly:,.0f} ly)"
        )

    if last_validation:
        s = last_validation.get("serial_reference", {})
        v = last_validation.get("vectorized_full_extinction", {})
        f = last_validation.get("fast_no_extinction_effect", {})
        print("  Serial validation      :")
        print(
            f"    serial   hab>=civ={s.get('rate_hab_ge_civ', float('nan')):.5f}, "
            f"hab=4={s.get('rate_hab_eq_4', float('nan')):.5f}, ann={s.get('rate_annihilated', float('nan')):.5f}"
        )
        print(
            f"    vector   hab>=civ={v.get('rate_hab_ge_civ', float('nan')):.5f}, "
            f"hab=4={v.get('rate_hab_eq_4', float('nan')):.5f}, ann={v.get('rate_annihilated', float('nan')):.5f}"
        )
        print(
            f"    fast     hab>=civ={f.get('rate_hab_ge_civ', float('nan')):.5f}, "
            f"hab=4={f.get('rate_hab_eq_4', float('nan')):.5f}, ann={f.get('rate_annihilated', float('nan')):.5f}"
        )

    _print_metric_intervals("Filter attrition", filter_count_intervals)
    _print_high_o2_candidate_bracket(filter_count_intervals)
    _print_metric_intervals("Sampling diagnostics", sampling_diagnostic_intervals)
    _print_metric_intervals("Filter configuration", filter_configuration_intervals)

    return {
        "label": label,
        "params": asdict(params),
        "n_alive_convolution": np.array(convolution_list),
        "n_alive_trend": np.array(trend_alive_list),
        "trend_mc_se": np.array(trend_se_list),
        "trend_slope_per_gyr": np.array(trend_slope_list),
        "trend_effective_cells": np.array(trend_ess_list),
        "trend_recent_support": np.array(trend_recent_support),
        "run_diagnostics": run_diagnostics,
        "n_alive_adaptive": np.array(adaptive_alive_list),
        "adaptive_mc_se": np.array(adaptive_se_list),
        "adaptive_effective_cells": np.array(adaptive_cells_list),
        "adaptive_window_gyr": np.array(adaptive_window_list),
        "adaptive_eligible_births": np.array(adaptive_births_list),
        "adaptive_method": adaptive_method_list,
        "convolution_mc_se": np.array(convolution_se_list),
        "convolution_effective_cells": np.array(convolution_cells_list),
        "n_intel": n_arr,
        "n_ever": neve_arr,
        "n_alive": na_arr,
        "birth_hist_runs": birth_hist_runs if len(birth_hist_runs) == len(n_arr) else [],
        "birth_hist_bin_gyr": float(params.alive_rate_bin_width_gyr),
        "n_technological_scenario": tech_arr,
        "scientific_scope": "unvalidated_hypothesis_scenario_not_population_measurement",
        "physics_version": MODEL_VERSION,
        "n_alive_direct_draw": direct_alive_arr,
        "n_alive_survival_expected": survival_alive_arr,
        "n_alive_recent_rate": recent_alive_arr,
        "n_alive_rate_check": rate_alive_arr,
        "n_alive_analytical": n_alive_analytical,
        "extragalactic_scaling": {
            "local_supercluster_mw_equiv": float(local_supercluster_mw_equiv),
            "observable_universe_mw_equiv": float(observable_universe_mw_equiv),
            "n_intel_local_supercluster": n_arr * float(local_supercluster_mw_equiv),
            "n_alive_local_supercluster": na_arr * float(local_supercluster_mw_equiv),
            "n_ever_local_supercluster": neve_arr * float(local_supercluster_mw_equiv),
            "n_intel_observable_universe": n_arr * float(observable_universe_mw_equiv),
            "n_alive_observable_universe": na_arr * float(observable_universe_mw_equiv),
            "n_ever_observable_universe": neve_arr * float(observable_universe_mw_equiv),
        },
        "fast_n_intel": np.array(fast_intel_list, dtype=float),
        "fast_n_alive": np.array(fast_alive_list, dtype=float),
        "gap_last_death": gl_arr,
        "gap_next_birth": gn_arr,
        "nearest_alive_civ_ly": np.array(nearest_alive_civ_list, dtype=float),
        "probability_any_alive_civ": np.array(probability_any_alive_civ_list, dtype=float),
        "high_o2_optimistic_n_intel": np.array(high_o2_intel_list, dtype=float),
        "high_o2_optimistic_n_alive": np.array(high_o2_alive_list, dtype=float),
        "high_o2_optimistic_n_ever": np.array(high_o2_ever_list, dtype=float),
        "high_o2_optimistic_nearest_alive_civ_ly": np.array(high_o2_nearest_list, dtype=float),
        "high_o2_optimistic_probability_any_alive_civ": np.array(high_o2_p_any_list, dtype=float),
        "f_life_sensitivity": f_life_sensitivity_runs,
        "hab": all_hab,
        "hab_present": all_hab,
        "hab_horizon": all_hab_horizon,
        "filter_counts": filter_counts,
        "filter_count_intervals": filter_count_intervals,
        "sampling_diagnostics": sampling_diagnostics,
        "sampling_diagnostic_intervals": sampling_diagnostic_intervals,
        "filter_configuration": filter_configuration,
        "filter_configuration_intervals": filter_configuration_intervals,
        "spatial_diagnostics_available": spatial_diagnostics_available,
        "r_intel": all_r,
        "icp_dx": all_icp_dx,
        "icp_ds2": all_icp_ds2,
        "icp_fc": all_icp_fc,
        "validation": last_validation,
    }


def run_weighted_galaxy_experiment(
    n_mcr: int = 5,
    n_cells: int = 2_000_000,
    n_stars_mw: float = N_STARS_MW_DEFAULT,
    hypothesis: str = "baseline",
    westby_mode: Optional[str] = None,
    life_model: str = "full_extinction_model",
    params: Optional[ModelParams] = None,
    checkpoint_writer: Optional[CheckpointWriter] = None,
    seed_offset: int = 0,
    local_supercluster_mw_equiv: float = LOCAL_SUPERCLUSTER_MW_EQUIV_DEFAULT,
    observable_universe_mw_equiv: float = OBSERVABLE_UNIVERSE_STARS_DEFAULT / N_STARS_MW_DEFAULT,
    print_extragalactic_scaling: bool = True,
    resume: bool = False,
    workers: int = 1,
    stop_request_file: str = "",
) -> dict:
    if params is None:
        params = ModelParams()
    if checkpoint_writer is None:
        checkpoint_writer = CheckpointWriter(False, "checkpoints", "galactic_census")

    label = f"{hypothesis}"
    if westby_mode:
        label += f"+westby({westby_mode})"
    label += f"/{life_model}/weighted_galaxy"

    print(f"\n{'-' * 78}")
    print(f"  Experiment : {label}")
    print(f"  MCRs       : {n_mcr}   |   synthetic cells/MCR : {n_cells:,}")
    print(f"  Workers    : {_effective_workers(workers, n_mcr)}  [independent MCR processes]")
    print(f"  Represents : {n_stars_mw:,.0f} Milky Way stars   |   weight/cell : {n_stars_mw / max(n_cells, 1):,.0f}")
    print(f"  Lifetime   : {params.lifetime_model}   |   Filters : {params.filter_mode}")
    print(f"  CETI gate  : hab >= {params.civilisation_hab_min:g}")
    print('  SCIENTIFIC STATUS: scenario simulation, not an empirically identified Galactic population.')
    print(f'  Physical model: water={params.copt_water_model} (KI22 restricted to 0.1-0.5 Msun); climate={params.climate_model}; birth_component_prior={params.birth_component_prior}')
    print(f'  Origins: {params.abiogenesis_clock}; f_life={params.f_life:g} per {params.abiogenesis_reference_window_gyr:g} Gyr when using time_hazard')
    print(f'  Intelligent-species mean lifetime={params.t_civ_mean*1e9:,.0f} years; technology phase={params.technological_phase_duration_gyr*1e9:,.0f} years (conditional, adoption={params.technological_adoption_probability:g})')
    print(f"  Environment: {params.environment_model}; biology={params.evolution_clock_model}; geology={params.tectonic_regime}")
    if params.environment_model == "coupled":
        print("  Model scope: coupled atmosphere/water/land histories are exploratory scenario priors, not an empirically calibrated habitability probability.")
    if params.copt_mode != "none":
        print(f"  COPT       : {_copt_summary(params)}")
    if _is_rare_earth_hypothesis(hypothesis):
        print(f"  Rare Earth : {_rare_earth_preset_summary(params)}")
    print(f"  Alive-now  : {params.alive_now_estimator} estimator; raw survival sum and rate check are diagnostics")
    print(f"{'-' * 78}")

    t_exp_start = time.perf_counter()

    n_intel_list, n_alive_list, n_ever_list, n_tech_list = [], [], [], []
    birth_hist_runs = []  # Plotting-only snapshots; do not affect model draws.
    fast_intel_list, fast_alive_list, fast_ever_list = [], [], []
    rate_alive_list = []
    survival_alive_list = []
    recent_alive_list = []
    recent_window_list = []
    recent_unweighted_births_list = []
    recent_method_list = []
    convolution_list, convolution_se_list, convolution_cells_list = [], [], []
    adaptive_alive_list, adaptive_se_list, adaptive_cells_list = [], [], []
    trend_alive_list, trend_se_list, trend_slope_list, trend_ess_list, trend_recent_support = [], [], [], [], []
    run_diagnostics = []
    adaptive_window_list, adaptive_births_list, adaptive_method_list = [], [], []
    t_life_eff_list = []
    gap_last_list, gap_next_list = [], []
    nearest_alive_civ_list, probability_any_alive_civ_list = [], []
    high_o2_intel_list, high_o2_alive_list, high_o2_ever_list = [], [], []
    high_o2_nearest_list, high_o2_p_any_list = [], []
    f_life_sensitivity_runs: Dict[str, Dict[str, List[float]]] = {}
    all_hab = {k: [] for k in ["-1", "0", "0.5", "1", "2", "4"]}
    all_hab_horizon = {k: [] for k in ["-1", "0", "0.5", "1", "2", "4"]}
    filter_equivalent_runs: List[Dict[str, float]] = []
    filter_diagnostic_runs: List[Dict[str, float]] = []
    filter_configuration_runs: List[Dict[str, float]] = []
    all_r = np.array([], dtype=float)
    all_icp_dx = np.array([], dtype=float)
    all_icp_ds2 = np.array([], dtype=float)
    all_icp_fc = np.array([], dtype=float)
    last_validation = {}
    reservoir_rng = np.random.default_rng(seed_offset + 10_000_001)
    expected_seeds = [seed_offset + k for k in range(n_mcr)]
    completed_payloads = (
        checkpoint_writer.load_completed_mcrs(label, expected_seeds, n_cells, 1.0, params, run_context={"n_stars_mw": float(n_stars_mw)})
        if resume else {}
    )
    resumed_mcrs = 0
    resumed_scalar_mcrs = 0
    completed_full_results: Dict[int, MCRResult] = {}
    if resume:
        for seed in completed_payloads:
            full_payload = checkpoint_writer.load_progress(
                label, seed, n_cells, 1.0, params,
                run_context={"n_stars_mw": float(n_stars_mw)},
            )
            full_result = _result_from_full_progress_payload(full_payload) if full_payload is not None else None
            if full_result is not None:
                completed_full_results[seed] = full_result
    if resume and completed_payloads:
        print(f"  Resume     : found {len(completed_payloads)} completed MCR(s) for this exact configuration")

    pending = [k for k, seed in enumerate(expected_seeds) if seed not in completed_payloads]
    worker_count = _effective_workers(workers, len(pending))
    parallel_results = {}
    checkpointed_parallel = set()
    checkpoint_cfg = dict(
        enabled=checkpoint_writer.enabled,
        checkpoint_dir=str(checkpoint_writer.checkpoint_dir),
        prefix=checkpoint_writer.prefix,
        fsync=checkpoint_writer.fsync,
    )
    checkpoint_run_context = {"n_stars_mw": float(n_stars_mw)}
    if worker_count > 1:
        print(f"  Parallel   : launching {len(pending)} pending MCR(s) on {worker_count} workers", flush=True)
        jobs = [
            (k, n_cells, n_stars_mw, hypothesis, westby_mode, life_model, seed_offset + k, params,
             checkpoint_cfg, label, 1.0, checkpoint_run_context, resume, stop_request_file)
            for k in pending
        ]
        context = multiprocessing.get_context("spawn")
        stopped_workers = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=worker_count, mp_context=context) as pool:
            futures = {pool.submit(_weighted_mcr_worker, job): job[0] for job in jobs}
            for future in concurrent.futures.as_completed(futures):
                k, res, t_mcr, status = future.result()
                if status != "completed" or res is None:
                    stopped_workers.append((k, status))
                    print(f"  Worker safely stopped MCR {k + 1:02d}/{n_mcr} after checkpoint [{t_mcr:.1f}s]", flush=True)
                    continue
                parallel_results[k] = (res, t_mcr)
                seed = seed_offset + k
                checkpoint_writer.write_mcr(
                    label, k + 1, seed, n_cells, 1.0, res, params,
                    run_context=checkpoint_run_context,
                )
                checkpointed_parallel.add(k)
                print(f"  Worker completed MCR {k + 1:02d}/{n_mcr} [{t_mcr:.1f}s]", flush=True)
        if stopped_workers:
            raise GracefulStopRequested(
                f"Safely stopped {len(stopped_workers)} weighted MCR worker(s); full progress checkpoints are on disk"
            )

    for k in range(n_mcr):
        seed = seed_offset + k
        from_checkpoint = resume and seed in completed_payloads
        if from_checkpoint:
            if seed in completed_full_results:
                res = completed_full_results[seed]
            else:
                res = _result_from_checkpoint_payload(completed_payloads[seed], params)
                resumed_scalar_mcrs += 1
            t_mcr = 0.0
            resumed_mcrs += 1
        elif k in parallel_results:
            res, t_mcr = parallel_results[k]
        else:
            print(f"  Starting MCR {k + 1:02d}/{n_mcr}; final MCR totals print after synthesis completes.", flush=True)
            t_mcr_start = time.perf_counter()
            res = run_single_weighted_galaxy(
                n_cells=n_cells,
                n_stars_mw=n_stars_mw,
                hypothesis=hypothesis,
                westby_mode=westby_mode,
                life_model=life_model,
                seed=seed,
                params=params,
                progress_label=f"MCR {k + 1:02d}",
                checkpoint_writer=checkpoint_writer,
                checkpoint_label=label,
                checkpoint_mcr_index=k + 1,
                checkpoint_scale=1.0,
                checkpoint_run_context=checkpoint_run_context,
                resume_progress=resume,
                stop_request_file=stop_request_file,
            )
            t_mcr = time.perf_counter() - t_mcr_start

        ni = float(res.n_intelligent)
        na = float(res.n_alive_now)
        neve = float(res.n_ever)
        convolution_scale = 1.0
        run_diagnostics.append(_run_diagnostics(res, params, 1., seed))
        convolution_list.append(res.n_alive_now_convolution * convolution_scale)
        convolution_se_list.append(res.alive_convolution_mc_se * convolution_scale)
        convolution_cells_list.append(res.alive_convolution_effective_cells)
        adaptive_alive_list.append(res.n_alive_now_adaptive * convolution_scale)
        adaptive_se_list.append(res.alive_adaptive_mc_se * convolution_scale)
        adaptive_cells_list.append(res.alive_adaptive_effective_cells)
        trend_alive_list.append(res.n_alive_now_trend * convolution_scale)
        trend_se_list.append(res.alive_trend_mc_se * convolution_scale)
        trend_slope_list.append(res.alive_trend_slope_per_gyr)
        trend_ess_list.append(res.alive_trend_effective_cells)
        trend_recent_support.append(res.alive_trend_recent_support)
        adaptive_window_list.append(res.alive_adaptive_window_gyr)
        adaptive_births_list.append(res.alive_adaptive_eligible_births)
        adaptive_method_list.append(res.alive_adaptive_method)
        n_intel_list.append(ni)
        n_alive_list.append(na)
        n_tech_list.append(_float_or_nan(res.n_technological_now_scenario) * convolution_scale)
        n_ever_list.append(neve)
        rate_alive_list.append(float(getattr(res, "n_alive_now_rate", na)))
        survival_alive_list.append(float(getattr(res, "n_alive_now_survival", na)))
        recent_alive_list.append(float(getattr(res, "n_alive_now_recent_rate", na)))
        recent_window_list.append(float(getattr(res, "_alive_recent_window_gyr", np.nan)))
        recent_unweighted_births_list.append(float(getattr(res, "_alive_recent_births_unweighted", np.nan)))
        recent_method_list.append(str(getattr(res, "n_alive_now_recent_method", "unknown")))

        if res.comparison_fast:
            fast_intel_list.append(float(res.comparison_fast.get("n_intelligent", 0.0)))
            fast_alive_list.append(float(res.comparison_fast.get("n_alive_now", 0.0)))
            fast_ever_list.append(float(res.comparison_fast.get("n_ever", 0.0)))

        t_life_eff_list.append(_effective_lifetime_mean(params))
        mw_birth_rate = (
            res.alive_trend_birth_rate if params.alive_now_estimator == "trend_adjusted_birth_history"
            else res.alive_adaptive_birth_rate if params.alive_now_estimator == "adaptive_birth_history"
            else res.convolution_recent_birth_rate
        )
        if mw_birth_rate > 0.0:
            expected_gap = 1.0 / mw_birth_rate
            gap_last_list.append(expected_gap)
            gap_next_list.append(expected_gap)
        if res.nearest_alive_civ_ly is not None and np.isfinite(res.nearest_alive_civ_ly):
            nearest_alive_civ_list.append(float(res.nearest_alive_civ_ly))
        probability_any_alive_civ_list.append(float(res.probability_any_alive_civ))
        if res.high_o2_upper_n_intelligent is not None:
            high_o2_intel_list.append(float(res.high_o2_upper_n_intelligent))
            high_o2_alive_list.append(float(res.high_o2_upper_n_alive_now) if res.high_o2_upper_n_alive_now is not None else float("nan"))
            high_o2_ever_list.append(float(res.high_o2_upper_n_ever or 0.0))
            if res.high_o2_upper_nearest_alive_civ_ly is not None and np.isfinite(res.high_o2_upper_nearest_alive_civ_ly):
                high_o2_nearest_list.append(float(res.high_o2_upper_nearest_alive_civ_ly))
            if res.high_o2_upper_probability_any_alive_civ is not None:
                high_o2_p_any_list.append(float(res.high_o2_upper_probability_any_alive_civ))
        _collect_f_life_sensitivity(f_life_sensitivity_runs, res.f_life_sensitivity, 1.0)
        for hk in all_hab:
            all_hab[hk].append(float(res.hab_counts.get(hk, 0.0)))
            all_hab_horizon[hk].append(float(res.hab_counts_horizon.get(hk, 0.0)))
        equivalent_counts, diagnostic_counts, configuration_values = _prepare_filter_counts_for_report(
            res.filter_counts, 1.0
        )
        filter_equivalent_runs.append(equivalent_counts)
        filter_diagnostic_runs.append(diagnostic_counts)
        filter_configuration_runs.append(configuration_values)
        if res._birth_age_hist_weighted is not None:
            birth_hist_runs.append(np.asarray(res._birth_age_hist_weighted, dtype=float).copy() * (scale if "scale" in locals() else 1.0))
        all_r = _reservoir_array_extend(all_r, np.array(res.r_intelligent, dtype=float), params.max_radial_samples, reservoir_rng)

        sampled_civs = _sample_civs_for_icp(res.civs, rng=np.random.default_rng(seed + 8_000_003), n_icp_sample=params.icp_sample)
        icp = _icp_stats(sampled_civs)
        if icp:
            all_icp_dx = _reservoir_array_extend(all_icp_dx, icp["dx"], params.max_icp_pairs_store, reservoir_rng)
            all_icp_ds2 = _reservoir_array_extend(all_icp_ds2, icp["ds2"], params.max_icp_pairs_store, reservoir_rng)
            all_icp_fc = _reservoir_array_extend(all_icp_fc, icp["f_contact"], params.max_icp_pairs_store, reservoir_rng)
        if res.validation:
            last_validation = res.validation

        if not from_checkpoint and k not in checkpointed_parallel:
            checkpoint_writer.write_mcr(label, k + 1, seed, n_cells, 1.0, res, params, run_context={"n_stars_mw": float(n_stars_mw)})

        fast_msg = ""
        if res.comparison_fast:
            fast_msg = (
                f"   | fast N_intel={float(res.comparison_fast.get('n_intelligent', 0.0)):,.0f}"
                f" N_alive={float(res.comparison_fast.get('n_alive_now', 0.0)):,.1f}"
            )
        resume_msg = "   [resumed]" if from_checkpoint else f"   [{t_mcr:.1f}s]"
        print(
            f"  MCR {k + 1:02d}  full N_intel = {ni:,.0f}   "
            f"N_alive = {na:,.1f}   N_ever = {neve:,.0f}{fast_msg}{resume_msg}"
        )

    n_arr = np.array(n_intel_list, dtype=float)
    na_arr = np.array(n_alive_list, dtype=float)
    tech_arr = np.array(n_tech_list, dtype=float)
    neve_arr = np.array(n_ever_list, dtype=float)
    gl_arr = np.array(gap_last_list, dtype=float) if gap_last_list else np.array([np.nan])
    gn_arr = np.array(gap_next_list, dtype=float) if gap_next_list else np.array([np.nan])
    t_eff = float(np.mean(t_life_eff_list)) if t_life_eff_list else _effective_lifetime_mean(params)
    t_exp_total = time.perf_counter() - t_exp_start
    cells_per_sec = (n_cells * n_mcr) / max(t_exp_total, 1e-9)

    filter_counts, filter_count_intervals = _summarise_metric_runs(filter_equivalent_runs)
    sampling_diagnostics, sampling_diagnostic_intervals = _summarise_metric_runs(filter_diagnostic_runs)
    filter_configuration, filter_configuration_intervals = _summarise_metric_runs(filter_configuration_runs)
    spatial_diagnostics_available = resumed_scalar_mcrs == 0
    if not spatial_diagnostics_available:
        all_r = np.array([], dtype=float)
        all_icp_dx = np.array([], dtype=float)
        all_icp_ds2 = np.array([], dtype=float)
        all_icp_fc = np.array([], dtype=float)

    print(f"\n  SUMMARY  [{label}]")
    if resumed_mcrs > 0:
        resume_kind = "full-state checkpoints" if resumed_scalar_mcrs == 0 else "mixed full-state / legacy scalar checkpoints"
        print(f"  Resumed MCRs           : {resumed_mcrs} / {n_mcr}  [{resume_kind}]")
        if resumed_scalar_mcrs > 0:
            print("  Spatial/ICP diagnostics: disabled for legacy scalar-only resumed MCRs")
        else:
            print("  Spatial/ICP diagnostics: restored from full v5.2.6 MCR checkpoints")
    print(f"  Total time             : {t_exp_total:.1f}s  ({cells_per_sec / 1e6:.2f}M synthetic cells/sec)")
    print(f"  N_intelligent_MW       : {_fmt_interval(n_arr)}  [weighted full-galaxy]")
    print(f"  N_ever_MW              : {_fmt_interval(neve_arr)}  [weighted full-galaxy]")
    print(f"  N_alive_now_expected   : {_fmt_interval_scaled(na_arr, decimals=3)}  [intelligent SPECIES, conditional {params.alive_now_estimator} estimator]")
    print(f"  N_technological_now    : {_fmt_interval_scaled(tech_arr, decimals=3)}"
          f"  [conditional technology scenario, adoption={params.technological_adoption_probability:g}]")
    print(f"  N_alive_recent_rate    : {_fmt_interval_scaled(np.array(recent_alive_list, dtype=float), decimals=3)}  [recent-window diagnostic]")
    print(f"  N_alive_rate_check     : {_fmt_interval_scaled(np.array(rate_alive_list, dtype=float), decimals=3)}  [full-history birth-rate diagnostic]")
    print(f"  N_alive_survival_raw   : {_fmt_interval_scaled(np.array(survival_alive_list, dtype=float), decimals=3)}  [raw sparse weighted survival sum]")
    print(f"  Alive recent window    : {_fmt_interval(np.array(recent_window_list, dtype=float), decimals=2)} Gyr")
    print(f"  Recent birth cells     : {_fmt_interval(np.array(recent_unweighted_births_list, dtype=float), decimals=1)}  [unweighted synthetic cells]")
    print(f"  Trend corrected N      : {_fmt_interval_scaled(np.array(trend_alive_list), decimals=3)} [exponential age-intensity fit]")
    print(f"  Trend sampling SE      : {_fmt_interval_scaled(np.array(trend_se_list), decimals=3)} [conditional on trend model]")
    print(f"  Trend eligible ESS     : {_fmt_interval(np.array(trend_ess_list), decimals=1)} [effective birth samples]")
    print(f"  Trend slope (1/Gyr)    : {_fmt_interval(np.array(trend_slope_list), decimals=3)}")
    print(f"  Recent 0.1-Gyr ESS     : {_fmt_interval(np.array(trend_recent_support), decimals=1)} [<8 cannot test abrupt current-rate change]")
    print(f"  Adaptive legacy N      : {_fmt_interval_scaled(np.array(adaptive_alive_list), decimals=3)} [old stationary smoother for comparison]")
    print(f"  Adaptive MC SE         : {_fmt_interval_scaled(np.array(adaptive_se_list), decimals=3)} [approximate within-run sampling noise]")
    print(f"  Adaptive effective cells: {_fmt_interval(np.array(adaptive_cells_list), decimals=1)} [eligible birth-history support]")
    print(f"  Adaptive lookback      : {_fmt_interval(np.array(adaptive_window_list), decimals=2)} Gyr")
    print(f"  Adaptive eligible births: {_fmt_interval(np.array(adaptive_births_list), decimals=1)} [unweighted synthetic events]")
    print(f"  Convolution MC SE      : {_fmt_interval_scaled(np.array(convolution_se_list), decimals=3)} [legacy fixed-bin diagnostic]")
    print(f"  Effective birth cells  : {_fmt_interval(np.array(convolution_cells_list), decimals=1)} [convolution support]")
    if params.alive_now_estimator == "trend_adjusted_birth_history":
        unresolved_runs = int(np.sum(~np.isfinite(na_arr)))
        if unresolved_runs:
            print(f"  Unresolved alive runs  : {unresolved_runs}/{n_mcr} [not counted as zero]")
        if any('time_window_sensitive' in method for method in recent_method_list):
            print("  Trend warning          : present birth rate is sensitive to the fitted epoch window; this is model uncertainty.")
        if any('low_support' in method for method in recent_method_list):
            print("  Resolution warning     : estimated trend has insufficient eligible birth samples in >=1 MCR.")
        if any('recent_100myr_unresolved' in method for method in recent_method_list):
            print("  Short-timescale limit  : <8 effective CETI births within 100 Myr for >=1 MCR; abrupt recent changes are not resolved.")
        if any('recent_100myr_model_mismatch' in method for method in recent_method_list):
            print("  Recent-rate warning    : 100-Myr eligible birth rate contradicts Gyr-scale fitted trend in >=1 MCR.")
        print("  Trend interpretation   : fitted exponential age-trend extrapolation; not a nonparametric present-day observation.")
    elif params.alive_now_estimator == "adaptive_birth_history":
        if any(v < max(1, params.alive_rate_min_unweighted_births) for v in adaptive_cells_list):
            print("  Resolution warning     : adaptive estimate has insufficient eligible birth support in >=1 MCR; the present rate is poorly constrained.")
        if any('bandwidth_sensitive' in method for method in adaptive_method_list):
            print("  Temporal trend warning : adaptive present rate changes >35% with a broader window; check age-history dependence.")
    elif any(v < 20 for v in convolution_cells_list) and params.alive_now_estimator == "birth_history_convolution":
        print("  Resolution warning     : legacy convolution has <20 effective cells; near-zero is unresolved, not evidence of an empty Galaxy.")
    print("  Uncertainty scope      : repeated-run spread is Monte Carlo variation at fixed parameters; it is not a scientific confidence interval.")
    method_counts = {m: recent_method_list.count(m) for m in sorted(set(recent_method_list))}
    print(f"  Alive estimator methods: {method_counts}")
    _print_spatial_support(run_diagnostics)
    if nearest_alive_civ_list:
        print(f"  Closest extant CETI    : {_fmt_interval(np.array(nearest_alive_civ_list, dtype=float), decimals=0)} ly  [median nearest from Solar position, conditional on >=1]")
    else:
        print("  Closest extant CETI    : unresolved  [no extant spatial intensity in sampled realization]")
    if probability_any_alive_civ_list:
        print(f"  P(any extant CETI)     : {_fmt_interval(100.0 * np.array(probability_any_alive_civ_list, dtype=float), decimals=2)} %  [Poisson count approximation]")
    print(f"  Effective T_civ mean   : {t_eff * 1000:.3f} Myr  [after lifetime floor]")
    print(f"  Expected death gap     : {_fmt_gap(gl_arr)}  [stationary Poisson approximation from estimated present birth rate]")
    print(f"  Expected birth gap     : {_fmt_gap(gn_arr)}  [stationary Poisson approximation from estimated present birth rate]")
    print(f"  Stage 4 reached        : {_fmt_interval(np.array(all_hab['4'], dtype=float))} [eligible snapshots, independent of survival]")
    print(
        f"  Horizon hab=4 worlds   : {_fmt_interval(np.array(all_hab_horizon['4'], dtype=float))}  "
        f"[at T_NOW+{params.future_simulation_horizon_gyr:g} Gyr or earlier HZ exit]"
    )
    _print_high_o2_ceti_bracket(
        n_arr, na_arr, neve_arr,
        np.asarray(high_o2_intel_list, dtype=float),
        np.asarray(high_o2_alive_list, dtype=float),
        np.asarray(high_o2_ever_list, dtype=float),
        np.asarray(high_o2_nearest_list, dtype=float),
        np.asarray(high_o2_p_any_list, dtype=float),
    )
    _print_f_life_sensitivity(f_life_sensitivity_runs)

    if print_extragalactic_scaling:
        _print_extragalactic_scaling(
            n_arr,
            na_arr,
            neve_arr,
            local_supercluster_mw_equiv,
            observable_universe_mw_equiv,
        )

    if fast_intel_list:
        fi = np.array(fast_intel_list, dtype=float)
        fa = np.array(fast_alive_list, dtype=float)
        fe = np.array(fast_ever_list, dtype=float)
        print(f"  Fast comparison N_intel: {_fmt_interval(fi)}  [fast_no_extinction_effect]")
        print(f"  Fast comparison N_alive: {_fmt_interval(fa, decimals=1)}  [fast_no_extinction_effect]")
        print(f"  Fast comparison N_ever : {_fmt_interval(fe)}  [fast_no_extinction_effect]")

    if all_icp_dx.size > 0:
        ds2 = all_icp_ds2
        dx = all_icp_dx
        pct = 100.0 * np.sum(ds2 >= 0) / len(ds2)
        kpc_to_ly = 3261.56
        print(f"  ICP co-temporal contact: {pct:.2f}%  ({np.sum(ds2 >= 0):,} / {len(ds2):,} sampled pairs)")
        print(
            f"  ICP sampled mean dist  : {dx.mean() * kpc_to_ly:,.0f} ly  "
            f"(median {np.median(dx) * kpc_to_ly:,.0f} ly | min {dx.min() * kpc_to_ly:,.0f} ly)"
        )

    if last_validation:
        s = last_validation.get("serial_reference", {})
        v = last_validation.get("vectorized_full_extinction", {})
        f = last_validation.get("fast_no_extinction_effect", {})
        print("  Serial validation      :")
        print(f"    serial   hab>=civ={s.get('rate_hab_ge_civ', float('nan')):.5f}, hab=4={s.get('rate_hab_eq_4', float('nan')):.5f}, ann={s.get('rate_annihilated', float('nan')):.5f}")
        print(f"    vector   hab>=civ={v.get('rate_hab_ge_civ', float('nan')):.5f}, hab=4={v.get('rate_hab_eq_4', float('nan')):.5f}, ann={v.get('rate_annihilated', float('nan')):.5f}")
        print(f"    fast     hab>=civ={f.get('rate_hab_ge_civ', float('nan')):.5f}, hab=4={f.get('rate_hab_eq_4', float('nan')):.5f}, ann={f.get('rate_annihilated', float('nan')):.5f}")

    _print_metric_intervals("Filter attrition", filter_count_intervals)
    _print_high_o2_candidate_bracket(filter_count_intervals)
    _print_metric_intervals("Sampling diagnostics", sampling_diagnostic_intervals)
    _print_metric_intervals("Filter configuration", filter_configuration_intervals)

    return {
        "label": label,
        "params": asdict(params),
        "n_alive_convolution": np.array(convolution_list),
        "n_alive_trend": np.array(trend_alive_list),
        "trend_mc_se": np.array(trend_se_list),
        "trend_slope_per_gyr": np.array(trend_slope_list),
        "trend_effective_cells": np.array(trend_ess_list),
        "trend_recent_support": np.array(trend_recent_support),
        "run_diagnostics": run_diagnostics,
        "n_alive_adaptive": np.array(adaptive_alive_list),
        "adaptive_mc_se": np.array(adaptive_se_list),
        "adaptive_effective_cells": np.array(adaptive_cells_list),
        "adaptive_window_gyr": np.array(adaptive_window_list),
        "adaptive_eligible_births": np.array(adaptive_births_list),
        "adaptive_method": adaptive_method_list,
        "convolution_mc_se": np.array(convolution_se_list),
        "convolution_effective_cells": np.array(convolution_cells_list),
        "n_intel": n_arr,
        "n_alive": na_arr,
        "birth_hist_runs": birth_hist_runs if len(birth_hist_runs) == len(n_arr) else [],
        "birth_hist_bin_gyr": float(params.alive_rate_bin_width_gyr),
        "n_technological_scenario": tech_arr,
        "scientific_scope": "unvalidated_hypothesis_scenario_not_population_measurement",
        "physics_version": MODEL_VERSION,
        "n_alive_survival_raw": np.array(survival_alive_list, dtype=float),
        "n_alive_recent_rate": np.array(recent_alive_list, dtype=float),
        "n_alive_rate_check": np.array(rate_alive_list, dtype=float),
        "n_ever": neve_arr,
        "nearest_alive_civ_ly": np.array(nearest_alive_civ_list, dtype=float),
        "probability_any_alive_civ": np.array(probability_any_alive_civ_list, dtype=float),
        "high_o2_optimistic_n_intel": np.array(high_o2_intel_list, dtype=float),
        "high_o2_optimistic_n_alive": np.array(high_o2_alive_list, dtype=float),
        "high_o2_optimistic_n_ever": np.array(high_o2_ever_list, dtype=float),
        "high_o2_optimistic_nearest_alive_civ_ly": np.array(high_o2_nearest_list, dtype=float),
        "high_o2_optimistic_probability_any_alive_civ": np.array(high_o2_p_any_list, dtype=float),
        "f_life_sensitivity": f_life_sensitivity_runs,
        "extragalactic_scaling": {
            "local_supercluster_mw_equiv": float(local_supercluster_mw_equiv),
            "observable_universe_mw_equiv": float(observable_universe_mw_equiv),
            "n_intel_local_supercluster": n_arr * float(local_supercluster_mw_equiv),
            "n_alive_local_supercluster": na_arr * float(local_supercluster_mw_equiv),
            "n_ever_local_supercluster": neve_arr * float(local_supercluster_mw_equiv),
            "n_intel_observable_universe": n_arr * float(observable_universe_mw_equiv),
            "n_alive_observable_universe": na_arr * float(observable_universe_mw_equiv),
            "n_ever_observable_universe": neve_arr * float(observable_universe_mw_equiv),
        },
        "hab": all_hab,
        "hab_present": all_hab,
        "hab_horizon": all_hab_horizon,
        "r_intel": all_r,
        "icp_dx": all_icp_dx,
        "icp_ds2": all_icp_ds2,
        "icp_fc": all_icp_fc,
        "filter_counts": filter_counts,
        "filter_count_intervals": filter_count_intervals,
        "sampling_diagnostics": sampling_diagnostics,
        "sampling_diagnostic_intervals": sampling_diagnostic_intervals,
        "filter_configuration": filter_configuration,
        "filter_configuration_intervals": filter_configuration_intervals,
        "spatial_diagnostics_available": spatial_diagnostics_available,
        "validation": last_validation,
    }


# ==============================================================================
# Optional parameter uncertainty sampling
# ==============================================================================


def _draw_uncertainty_deviates(rng: np.random.Generator) -> Dict[str, float]:
    """One shared outer-parameter draw used for every scenario in a set."""
    keys = (
        "f_life", "t_civ", "tau_mu", "tau_sigma", "extinction", "extinction_complex", "extinction_early_severity", "recovery",
        "rocky_host", "rocky_feh", "westby_age", "westby_feh", "moon",
        "outer_giant", "outer_giant_life", "planet_min", "planet_max", "star_min", "star_max",
        "hz_inner", "hz_outer", "eta_hz", "pms_loss",
        "water_inventory", "water_width", "basin", "escape", "outgas", "carbon_inventory",
        "radiogenic", "core_heat", "mantle_temp", "oxygen_delay", "oxygen_rise",
        "eta_m", "eta_k", "eta_g", "eta_f", "geology_duration",
        "tectonic_mobile_mix", "tectonic_episodic_mix", "tectonic_stagnant_mix",
        "galactic_fraction", "co2_weathering", "co2_outgassing", "co2_response", "sterilization",
        # v5.2.14 keys are appended so earlier deviates keep their values.
        "reset_threshold", "escape_threshold", "broad_tau_step", "broad_f_life", "broad_t_civ",
        "broad_tech", "broad_reset_rule", "broad_reset_threshold", "broad_radiation",
        "broad_escape_threshold",
        "wind_exponent", "uv_factor", "par_exponent", "feh_slope", "ice_albedo", "warm_fraction",
        "collapse_pressure", "broad_wind_exponent", "broad_uv_factor", "broad_par_exponent",
        "broad_feh_slope", "broad_ice_albedo", "broad_warm_fraction", "broad_collapse_pressure",
        "broad_tech_adoption", "broad_limit_cycle_policy",
        "reducing_gas", "broad_reducing_gas", "broad_snowball_evolution", "snowball_evolution",
    )
    return {key: float(rng.normal()) for key in keys}


# Inputs reported by the outer-loop variance attribution when they vary.
UNCERTAINTY_ATTRIBUTION_INPUTS = (
    "tau_step_mu", "f_life", "t_civ_mean", "technological_phase_duration_gyr",
    "extinction_reset_mode", "biodiv_reset_threshold", "extinction_radiation_speedup",
    "extinction_rate_earth", "extinction_complex_rate_earth", "recovery_rate",
    "atmosphere_escape_hydro_threshold_xuv", "atmosphere_escape_bar_gyr",
    "climate_co2_temperature_response_k_per_wm2", "climate_co2_outgassing_reference",
    "climate_co2_weathering_reference", "pms_initial_water_median_oceans", "basin_capacity_oceans",
    "atmosphere_mantle_inventory_bar", "copt_mantle_present_radiogenic_tw", "moon_probability",
    "eta_hz_m", "eta_hz_k", "eta_hz_g", "galactic_extinction_fraction", "bio_oxygenation_delay_gyr",
    "stellar_wind_escape_exponent", "abiogenesis_cool_star_uv_factor", "photosynthesis_par_delay_exponent",
    "rocky_occurrence_feh_slope", "climate_ice_albedo", "climate_limit_cycle_min_warm_fraction",
    "climate_limit_cycle_policy", "tidal_lock_min_pressure_bar", "technological_adoption_probability",
    "climate_reducing_gas_warming_k", "climate_snowball_evolution_rate",
)


@lru_cache(maxsize=1)
def _earth_consistent_escape_threshold() -> float:
    """Young-Sun peak XUV at 1 AU after disk dispersal (present-Earth units).

    Earth kept its atmosphere, so in this model an effective hydrodynamic
    threshold must exceed this value (about 113x present).
    """
    p = ModelParams()
    ages = np.geomspace(p.pms_disk_dispersal_gyr, 1.0, 400)
    one = np.ones_like(ages)
    lum = _pms_luminosity(one, ages, np.zeros_like(ages))
    xuv = lum * _xuv_luminosity_fraction(one, ages) * SOLAR_CONSTANT_W_M2
    return float(np.max(xuv) / _present_earth_xuv_w_m2())


def _deviate_uniform(deviates: Dict[str, float], key: str) -> float:
    z = float(deviates.get(key, 0.0))
    return float(np.clip(0.5 * (1.0 + math.erf(z / math.sqrt(2.0))), 1e-12, 1.0 - 1e-12))


def _log_uniform_from_deviate(deviates: Dict[str, float], key: str, lo: float, hi: float) -> float:
    u = _deviate_uniform(deviates, key)
    return float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))


def sample_uncertain_params(
    base: ModelParams,
    rng: Optional[np.random.Generator] = None,
    deviates: Optional[Dict[str, float]] = None,
) -> ModelParams:
    """Apply a paired outer-loop uncertainty draw to one scenario.

    Supplying the same ``deviates`` to baseline, Rare Earth, and Westby scenarios
    keeps scenario comparisons paired rather than confounding them with separate
    parameter realizations.
    """
    if deviates is None:
        if rng is None:
            rng = np.random.default_rng()
        deviates = _draw_uncertainty_deviates(rng)
    p = copy.deepcopy(base)

    def lognormal_z(value: float, sigma: float, lo: float, hi: float, key: str) -> float:
        if value <= 0:
            return value
        return float(np.clip(value * math.exp(sigma * deviates[key]), lo, hi))

    if base.sample_f_life_uncertainty:
        f_sigma = 0.55 if base.rare_scenario_name in ("strict", "moderate", "loose", "ultra_strict") else 1.0
        p.f_life = lognormal_z(base.f_life, f_sigma, 1e-6, 1.0, "f_life")
    else:
        p.f_life = float(base.f_life)
    p.t_civ_mean = lognormal_z(base.t_civ_mean, 1.0, base.t_civ_min, 1.0, "t_civ")
    p.tau_step_mu = lognormal_z(base.tau_step_mu, 0.25, 0.05, 5.0, "tau_mu")
    p.tau_step_sigma = lognormal_z(max(base.tau_step_sigma, 0.01), 0.25, 0.01, 3.0, "tau_sigma")
    p.extinction_rate_earth = lognormal_z(base.extinction_rate_earth, 0.35, 0.01, 20.0, "extinction")
    p.extinction_complex_rate_earth = lognormal_z(
        base.extinction_complex_rate_earth, 0.30, 0.1, 30.0, "extinction_complex"
    )
    p.extinction_early_severity_mean = float(np.clip(
        base.extinction_early_severity_mean + 0.08 * deviates["extinction_early_severity"], 0.05, 0.60
    ))
    if base.rare_scenario_name == "ultra_strict":
        p.galactic_extinction_fraction = float(np.clip(
            base.galactic_extinction_fraction + 0.075 * deviates["galactic_fraction"], 0.0, 0.20
        ))
    else:
        p.galactic_extinction_fraction = float(np.clip(
            base.galactic_extinction_fraction + 0.05 * deviates["galactic_fraction"], 0.0, 0.5
        ))
    p.recovery_rate = lognormal_z(base.recovery_rate, 0.50, 1.0, 500.0, "recovery")
    p.rocky_host_base = float(np.clip(base.rocky_host_base + 0.08 * deviates["rocky_host"], 0.05, 1.0))
    p.rocky_host_feh_slope = float(np.clip(base.rocky_host_feh_slope + 0.05 * deviates["rocky_feh"], -0.5, 0.8))
    p.westby_age_min = float(np.clip(base.westby_age_min + 0.5 * deviates["westby_age"], 1.0, 8.0))
    p.westby_feh_min = float(np.clip(base.westby_feh_min + 0.15 * deviates["westby_feh"], -1.0, 0.5))
    if base.rare_scenario_name == "ultra_strict":
        p.moon_probability = lognormal_z(base.moon_probability, 0.75, 0.02, 0.25, "moon")
    else:
        p.moon_probability = float(np.clip(base.moon_probability + 0.05 * deviates["moon"], 0.0, 1.0))
    p.rare_outer_giant_probability = float(np.clip(base.rare_outer_giant_probability + 0.03 * deviates["outer_giant"], 0.0, 1.0))
    if base.rare_outer_giant_mode == "life_penalty":
        # The sign/magnitude of a generic outer-giant habitability effect is not
        # established, so keep the Ultra Strict penalty weak and explicitly
        # uncertain rather than treating the central value as measured.
        p.rare_outer_giant_no_giant_life_multiplier = float(np.clip(
            base.rare_outer_giant_no_giant_life_multiplier
            + 0.10 * deviates["outer_giant_life"], 0.50, 1.0
        ))
    p.rare_planet_mass_min = float(np.clip(base.rare_planet_mass_min + 0.05 * deviates["planet_min"], 0.05, base.rare_planet_mass_max - 0.05))
    p.rare_planet_mass_max = float(np.clip(base.rare_planet_mass_max + 0.25 * deviates["planet_max"], p.rare_planet_mass_min + 0.05, 10.0))
    p.rare_star_mass_min = float(np.clip(base.rare_star_mass_min + 0.05 * deviates["star_min"], 0.08, base.rare_star_mass_max - 0.05))
    p.rare_star_mass_max = float(np.clip(base.rare_star_mass_max + 0.10 * deviates["star_max"], p.rare_star_mass_min + 0.05, 3.0))
    p.hz_inner = float(np.clip(base.hz_inner + 0.03 * deviates["hz_inner"], 0.5, 1.5))
    p.hz_outer = float(np.clip(base.hz_outer + 0.08 * deviates["hz_outer"], p.hz_inner + 0.05, 2.5))
    eta_factor = math.exp(0.35 * deviates["eta_hz"])
    p.eta_hz_m = float(np.clip(base.eta_hz_m * eta_factor, 0.01, 3.0))
    p.eta_hz_k = float(np.clip(base.eta_hz_k * eta_factor, 0.01, 3.0))
    p.eta_hz_g = float(np.clip(base.eta_hz_g * eta_factor, 0.01, 3.0))
    p.eta_hz_f = float(np.clip(base.eta_hz_f * eta_factor, 0.005, 2.0))
    p.eta_hz_hot = float(np.clip(base.eta_hz_hot * eta_factor, 0.001, 1.0))
    p.pms_water_loss_strength = float(np.clip(base.pms_water_loss_strength * math.exp(0.35 * deviates["pms_loss"]), 0.0, 5.0))

    # Illustrative structural/parameter sensitivities, NOT posterior probabilities.
    if base.sample_geophysical_uncertainty and base.climate_model == 'carbon_cycle_0d':
        p.climate_co2_weathering_reference = lognormal_z(
            base.climate_co2_weathering_reference,0.5,0.05,20.,'co2_weathering')
        p.climate_co2_outgassing_reference = lognormal_z(
            base.climate_co2_outgassing_reference,0.5,0.01,20.,'co2_outgassing')
        p.climate_co2_temperature_response_k_per_wm2 = lognormal_z(
            base.climate_co2_temperature_response_k_per_wm2,0.25,0.1,3.,'co2_response')
    # A speculative sterilization fraction must remain user-controlled in the
    # nominal run. Outer draws explore alternatives only when nonzero.
    if base.sterilization_probability_per_event > 0.:
        p.sterilization_probability_per_event = lognormal_z(
            base.sterilization_probability_per_event,0.7,1e-6,1.,'sterilization')
    if base.sample_geophysical_uncertainty:
        for name,key,sigma,lo,hi in [
            ("pms_initial_water_median_oceans","water_inventory",.6,.01,100.),
            ("copt_water_median_oceans","water_inventory",.6,.01,100.),
            ("pms_initial_water_sigma_dex","water_width",.2,.05,2.),
            ("copt_water_sigma_dex","water_width",.2,.05,2.),
            ("basin_capacity_oceans","basin",.4,.1,30.),
            ("atmosphere_escape_bar_gyr","escape",.7,.001,100.),
            ("atmosphere_outgassing_rate_gyr","outgas",.5,.001,10.),
            ("atmosphere_mantle_inventory_bar","carbon_inventory",.8,.01,1000.),
            ("copt_mantle_present_radiogenic_tw","radiogenic",.35,.1,50.),
            ("copt_mantle_core_heat_tw","core_heat",.35,.1,30.),
            ("bio_oxygenation_delay_gyr","oxygen_delay",.5,.01,12.),
            ("bio_oxygenation_rise_gyr","oxygen_rise",.4,.01,5.),
            ("copt_tectonics_required_duration_gyr","geology_duration",.3,.01,3.)]:
            z=deviates.get(key,0.)
            value=getattr(base,name)
            setattr(p,name,float(np.clip(value*math.exp(sigma*z),lo,hi)) if value>0. else 0.)
        p.copt_mantle_initial_temp_k=float(np.clip(base.copt_mantle_initial_temp_k+100.*deviates.get("mantle_temp",0.),1400.,2600.))
        # Within-type uncertainty is distinct from the shared occurrence draw.
        for suffix in ["m","k","g","f"]:
            name="eta_hz_"+suffix
            setattr(p,name,float(np.clip(getattr(p,name)*math.exp(.3*deviates.get("eta_"+suffix,0.)),.001,3.)))

    if base.tectonic_regime == "mixture":
        base_mix = np.array([
            base.tectonic_mobile_fraction,
            base.tectonic_episodic_fraction,
            max(1.0 - base.tectonic_mobile_fraction - base.tectonic_episodic_fraction, 1e-6),
        ], dtype=float)
        base_mix = np.maximum(base_mix, 1e-6)
        logits = np.log(base_mix) + 0.60 * np.array([
            deviates["tectonic_mobile_mix"],
            deviates["tectonic_episodic_mix"],
            deviates["tectonic_stagnant_mix"],
        ])
        probs = np.exp(logits - np.max(logits))
        probs /= probs.sum()
        p.tectonic_mobile_fraction = float(probs[0])
        p.tectonic_episodic_fraction = float(probs[1])

    # Previously unsampled controls that the result is sensitive to.
    p.biodiv_reset_threshold = lognormal_z(base.biodiv_reset_threshold, 0.7, 1e-4, 0.2, "reset_threshold")
    escape_floor = _earth_consistent_escape_threshold()
    if base.atmosphere_escape_model == 'xuv_threshold':
        p.atmosphere_escape_hydro_threshold_xuv = lognormal_z(
            base.atmosphere_escape_hydro_threshold_xuv, 0.6, escape_floor, 1000.0, "escape_threshold")
        p.stellar_wind_escape_exponent = float(np.clip(
            base.stellar_wind_escape_exponent + 0.2 * deviates.get("wind_exponent", 0.), 0.0, 1.0))
    # M-dwarf, metallicity and limit-cycle structure (narrow widths).
    p.abiogenesis_cool_star_uv_factor = lognormal_z(base.abiogenesis_cool_star_uv_factor, 0.7, 0.01, 1.0, "uv_factor")
    p.photosynthesis_par_delay_exponent = float(np.clip(
        base.photosynthesis_par_delay_exponent + 0.2 * deviates.get("par_exponent", 0.), 0.0, 1.5))
    p.rocky_occurrence_feh_slope = float(np.clip(
        base.rocky_occurrence_feh_slope + 0.15 * deviates.get("feh_slope", 0.), 0.0, 1.0))
    p.climate_ice_albedo = float(np.clip(base.climate_ice_albedo + 0.05 * deviates.get("ice_albedo", 0.), 0.45, 0.70))
    p.climate_ice_albedo_cool_star = float(np.clip(
        base.climate_ice_albedo_cool_star + 0.05 * deviates.get("ice_albedo", 0.), 0.25, p.climate_ice_albedo))
    p.climate_limit_cycle_min_warm_fraction = float(np.clip(
        base.climate_limit_cycle_min_warm_fraction + 0.15 * deviates.get("warm_fraction", 0.), 0.0, 1.0))
    p.tidal_lock_min_pressure_bar = lognormal_z(base.tidal_lock_min_pressure_bar, 0.5, 0.01, 1.0, "collapse_pressure")
    p.climate_reducing_gas_warming_k = float(np.clip(
        base.climate_reducing_gas_warming_k + 5.0 * deviates.get("reducing_gas", 0.), 0.0, 40.0))
    p.climate_snowball_evolution_rate = float(np.clip(
        base.climate_snowball_evolution_rate + 0.15 * deviates.get("snowball_evolution", 0.), 0.0, 1.0))

    if base.uncertainty_prior_mode == 'broad_epistemic':
        # Orders-of-magnitude priors for quantities with no empirical anchor.
        # Ranges span the easy regime and the classic hard-step regime in which
        # typical stage waits exceed the habitable window (Carter 1983; Watson
        # 2008; Snyder-Beattie et al. 2021). They are NOT posteriors.
        p.tau_step_mu = _log_uniform_from_deviate(deviates, "broad_tau_step", 0.3, 100.0)
        p.tau_step_sigma = 0.5 * p.tau_step_mu
        p.min_step_duration = min(base.min_step_duration, 0.5 * p.tau_step_mu)
        if base.sample_f_life_uncertainty:
            p.f_life = _log_uniform_from_deviate(deviates, "broad_f_life", 1e-4, 1.0 - 1e-9)
        civ_lo = max(1.5 * base.t_civ_min, 1.5e-4)
        p.t_civ_mean = _log_uniform_from_deviate(deviates, "broad_t_civ", civ_lo, 1e-2)
        p.technological_phase_duration_gyr = _log_uniform_from_deviate(deviates, "broad_tech", 1e-7, 1e-3)
        p.extinction_reset_mode = ('full_reset' if _deviate_uniform(deviates, "broad_reset_rule") < 0.5
                                   else 'rollback')
        p.biodiv_reset_threshold = _log_uniform_from_deviate(deviates, "broad_reset_threshold", 1e-3, 0.05)
        p.extinction_radiation_speedup = 0.5 * _deviate_uniform(deviates, "broad_radiation")
        if base.atmosphere_escape_model == 'xuv_threshold':
            p.atmosphere_escape_hydro_threshold_xuv = _log_uniform_from_deviate(
                deviates, "broad_escape_threshold", escape_floor, 1000.0)
            p.stellar_wind_escape_exponent = _deviate_uniform(deviates, "broad_wind_exponent")
        p.abiogenesis_cool_star_uv_factor = _log_uniform_from_deviate(deviates, "broad_uv_factor", 0.01, 1.0)
        p.photosynthesis_par_delay_exponent = _deviate_uniform(deviates, "broad_par_exponent")
        p.rocky_occurrence_feh_slope = 0.6 * _deviate_uniform(deviates, "broad_feh_slope")
        p.climate_ice_albedo = 0.45 + 0.25 * _deviate_uniform(deviates, "broad_ice_albedo")
        p.climate_ice_albedo_cool_star = min(p.climate_ice_albedo, 0.25 + 0.25 * _deviate_uniform(deviates, "broad_ice_albedo"))
        p.climate_limit_cycle_min_warm_fraction = 0.5 * _deviate_uniform(deviates, "broad_warm_fraction")
        p.climate_reducing_gas_warming_k = 25.0 * _deviate_uniform(deviates, "broad_reducing_gas")
        p.climate_snowball_evolution_rate = _deviate_uniform(deviates, "broad_snowball_evolution")
        p.tidal_lock_min_pressure_bar = _log_uniform_from_deviate(deviates, "broad_collapse_pressure", 0.01, 1.0)
        p.technological_adoption_probability = _log_uniform_from_deviate(deviates, "broad_tech_adoption", 0.01, 1.0)
        u_policy = _deviate_uniform(deviates, "broad_limit_cycle_policy")
        p.climate_limit_cycle_policy = ('habitable' if u_policy < 0.2 else
                                        ('uninhabitable' if u_policy > 0.8 else 'duty_cycle'))

    # Explicit scenario knobs remain fixed unless set by the user.
    p.strict_geology_probability = base.strict_geology_probability
    p.ultra_geology_probability = base.ultra_geology_probability
    p.geological_complexity_factor = base.geological_complexity_factor
    p.geological_complexity_name = base.geological_complexity_name
    validate_params(p)
    return p


# ==============================================================================
# Plotting
# ==============================================================================

# Display names follow Earth's chronology for the default five stages:
# stage 1 is early microbial, stages 2-3 are Proterozoic-grade (eukaryotes,
# multicellularity), stage 4 is the animal/complex grade that precedes
# intelligence (and where Phanerozoic extinction rates begin), 5 is CETI.
HAB_LABELS = {
    "-1": "annihilated",
    "0": "no completed step",
    "0.5": "early microbial",
    "1": "Proterozoic-grade",
    "2": "animal/complex",
    "4": "final stage reached",
}
COLORS = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4", "#795548", "#607D8B"]


def plot_results(experiments: List[dict], outfile: str = "galactic_census_results.png") -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(
        "Monte Carlo ETI Realisation - physics-fixed version "
        "(Forgan & Rice style | Snaith SFH | Juric density)",
        fontsize=11,
        y=1.01,
    )

    ax = axes[0, 0]
    for i, exp in enumerate(experiments):
        col = COLORS[i % len(COLORS)]
        ax.hist(exp["n_intel"], bins=15, alpha=0.65, label=exp["label"], color=col, edgecolor="white", lw=0.5)
    ax.set_xlabel("N_CETI per MCR / MW estimate")
    ax.set_ylabel("Count")
    ax.set_title("Civilisations per MCR")
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    for i, exp in enumerate(experiments):
        col = COLORS[i % len(COLORS)]
        finite_alive = np.asarray(exp["n_alive"], dtype=float)
        finite_alive = finite_alive[np.isfinite(finite_alive)]
        if finite_alive.size:
            ax.hist(finite_alive, bins=15, alpha=0.65, label=exp["label"], color=col, edgecolor="white", lw=0.5)
    ax.set_xlabel("N_alive at t = now")
    ax.set_ylabel("Count")
    ax.set_title("Currently alive CETIs")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7)
    else:
        ax.text(.5, .5, "Alive-now estimate unresolved", transform=ax.transAxes,
                ha="center", va="center", color="#607D8B")

    ax = axes[0, 2]
    vals = ["-1", "0", "0.5", "1", "2", "4"]
    xlabs = [HAB_LABELS[v] for v in vals]
    x = np.arange(len(vals))
    w = 0.8 / max(len(experiments), 1)
    for i, exp in enumerate(experiments):
        col = COLORS[i % len(COLORS)]
        counts = [np.mean(exp["hab"].get(v, [0])) for v in vals]
        ax.bar(x + i * w - 0.4 + w / 2, counts, w, label=exp["label"], color=col, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabs, rotation=30, ha="right", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("Mean count per MCR (log)")
    ax.set_title("Stages in eligible episodes today\nIndependent of species survival")
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    r_bins = np.linspace(0, 20, 50)
    for i, exp in enumerate(experiments):
        col = COLORS[i % len(COLORS)]
        if len(exp["r_intel"]) > 0:
            ax.hist(exp["r_intel"], bins=r_bins, density=True, alpha=0.6, label=exp["label"], color=col)
    ax.axvline(R_SUN, color="gold", ls="--", lw=1.5, label=f"Sun ({R_SUN} kpc)")
    ax.set_xlabel("Galactocentric radius (kpc)")
    ax.set_ylabel("Density")
    ax.set_title("Radial distribution of CETI biospheres")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    for i, exp in enumerate(experiments):
        col = COLORS[i % len(COLORS)]
        if len(exp["icp_dx"]) > 0:
            ax.hist(exp["icp_dx"], bins=40, density=True, alpha=0.6, label=exp["label"], color=col)
    ax.set_xlabel("ICP separation dx (kpc)")
    ax.set_ylabel("Density")
    ax.set_title("Sampled civilisation-pair separation")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=7)

    ax = axes[1, 2]
    for i, exp in enumerate(experiments):
        col = COLORS[i % len(COLORS)]
        ds2 = exp["icp_ds2"]
        if len(ds2) == 0:
            continue
        connected = np.sum(ds2 >= 0)
        unconnected = np.sum(ds2 < 0)
        pct = 100 * connected / len(ds2) if len(ds2) > 0 else 0
        ax.bar([exp["label"]], [connected], bottom=[0], color=col, alpha=0.9, label=f"{exp['label']} ({pct:.1f}% conn.)")
        ax.bar([exp["label"]], [unconnected], bottom=[connected], color=col, alpha=0.3)
    ax.set_yscale("log")
    ax.set_ylabel("ICP count (log)")
    ax.set_title("Co-temporal light-contact (sampled real pairs)")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=6, loc="upper right")

    plt.tight_layout()
    plt.savefig(outfile, dpi=150, bbox_inches="tight")
    if "agg" not in plt.get_backend().lower():
        plt.show()
    else:
        plt.close(fig)
    print(f"\nPlot saved -> {outfile}")


# ==============================================================================
# CLI
# ==============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Galactic Census: an ETI Monte Carlo model after Forgan (2009) and Forgan & Rice (2010)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--galaxy_mode", type=str, default="sampled_monte_carlo", choices=["sampled_monte_carlo", "weighted_galaxy"], help="Run the sampled estimator or the weighted full-galaxy estimator")
    parser.add_argument("--n_mcr", type=int, default=10, help="Number of Monte Carlo realisations per experiment")
    parser.add_argument("--workers", type=int, default=0, help="Parallel MCR worker processes; 0 automatically uses up to four cores")
    parser.add_argument("--n_stars", type=int, default=500_000, help="Stars per MCR in sampled_monte_carlo mode")
    parser.add_argument("--n_cells", type=int, default=2_000_000, help="Synthetic weighted cells per MCR in weighted_galaxy mode")
    parser.add_argument("--n_stars_mw", type=float, default=N_STARS_MW_DEFAULT, help="Number of Milky Way stars represented")
    parser.add_argument("--local_supercluster_mw_equiv", type=float, default=LOCAL_SUPERCLUSTER_MW_EQUIV_DEFAULT, help="End-of-run Local Supercluster scale as Milky-Way-equivalent systems")
    parser.add_argument("--observable_universe_mw_equiv", type=float, default=None, help="End-of-run observable-universe scale as Milky-Way-equivalent systems. Overrides --n_stars_observable_universe / --n_stars_mw.")
    parser.add_argument("--n_stars_observable_universe", type=float, default=OBSERVABLE_UNIVERSE_STARS_DEFAULT, help="Estimated total stars in the observable universe used to derive observable-universe MW-equivalent scale when --observable_universe_mw_equiv is omitted")
    parser.add_argument("--no_extragalactic_scaling", action="store_true", help="Do not print Local Supercluster / observable-universe proportional scaling summaries")
    parser.add_argument(
        "--hypothesis",
        type=str,
        default="both",
        choices=[
            "baseline",
            "rare_earth",
            "rare_earth_strict",
            "rare_earth_moderate",
            "rare_earth_loose",
            "rare_earth_ultra_strict",
            "ultra_strict",
            "rare_earth_all",
            "rare_earth_all_plus_ultra",
            "both",
            "all",
            "all_plus_ultra",
        ],
        help="Which hypothesis/scenario to run. rare_earth is an alias for rare_earth_strict. Use rare_earth_ultra_strict for the extra geological-complexity filter; rare_earth_all_plus_ultra includes it.",
    )
    parser.add_argument("--westby", type=str, default="both", choices=["none", "weak", "strong", "both"], help="Westby-style filter to apply")
    parser.add_argument("--life_model", type=str, default="full_extinction_model", choices=["fast_no_extinction_effect", "full_extinction_model"], help="Life evolution model")
    parser.add_argument("--filter_mode", type=str, default="smooth", choices=["hard", "smooth"], help="Hard thresholds or smooth probability transitions")
    parser.add_argument("--lifetime_model", type=str, default="lognormal", choices=["lognormal", "normal_clamped"], help="Civilisation lifetime distribution")
    parser.add_argument("--civilisation_hab_min", type=float, default=4.0, help="Minimum habitation index counted as a civilisation/CETI. Use 2.0 for looser pre-technological intelligence.")
    parser.add_argument("--alive_now_estimator", type=str, default=ModelParams().alive_now_estimator, choices=MODEL_ENUMS["alive_now_estimator"], help="trend_adjusted_birth_history (default) fits a local exponential rate trend for habitat-eligible CETIs; adaptive_birth_history preserves the previous temporal smoother; birth_history_convolution is a sparse legacy diagnostic.")
    parser.add_argument("--alive_rate_window_gyr", type=float, default=ModelParams().alive_rate_window_gyr, help="Initial recent lookback window for weighted-galaxy alive-now birth-rate estimate")
    parser.add_argument("--alive_rate_max_window_gyr", type=float, default=8.0, help="Maximum lookback window for weighted-galaxy alive-now birth-rate estimate")
    parser.add_argument("--alive_rate_min_unweighted_births", type=int, default=30, help="Widen recent window until at least this many synthetic civilisation births are available")
    parser.add_argument("--alive_rate_bin_width_gyr", type=float, default=0.01, help="Histogram bin width for weighted-galaxy alive-now birth-rate estimate")
    parser.add_argument("--no_alive_rate_fallback", action="store_true", help="Do not fall back to full-history rate estimate if recent window has too few synthetic births")
    parser.add_argument("--t_civ", type=float, default=0.00035, help="Mean civilisation lifetime in Gyr")
    parser.add_argument("--t_civ_std", type=float, default=0.0006, help="Civilisation lifetime standard deviation in Gyr")
    parser.add_argument("--f_life", type=float, default=0.04, help="Probability that life arises on a viable planet")
    parser.add_argument("--stellar_population_model", type=str, default="component_conditioned", choices=["component_conditioned", "legacy_independent"], help="Joint Galactic component-age-position-metallicity model")
    parser.add_argument("--stellar_accounting_scope", type=str, default="full_history", choices=["full_history", "present_day_cohort"], help="Full stellar birth history normalised to current stars, or legacy present-day surviving cohort only")
    parser.add_argument("--future_sfr_relative", type=float, default=ModelParams().future_sfr_relative, help="Future star-formation rate relative to the present rate through the configured horizon")
    parser.add_argument("--birth_history_batch_factor", type=float, default=ModelParams().birth_history_batch_factor, help="Initial birth-history oversampling factor used to obtain enough present-day survivors")
    parser.add_argument("--no_radial_migration", action="store_true", help="Disable age-dependent disk radial migration in full-history stellar sampling")
    parser.add_argument("--radial_migration_sigma_kpc_sqrt_gyr", type=float, default=ModelParams().radial_migration_sigma_kpc_sqrt_gyr, help="Disk radial-migration diffusion amplitude in kpc/sqrt(Gyr)")
    parser.add_argument("--planet_occurrence_model", type=str, default="hz_occurrence", choices=["hz_occurrence", "legacy_system"], help="Occurrence-informed rocky-HZ model or legacy all-planet generator")
    parser.add_argument("--hz_model", type=str, default="kopparapu", choices=["kopparapu", "legacy_distance"], help="Temperature-dependent Kopparapu HZ or legacy fixed-distance scaling")
    parser.add_argument("--eta_hz_m", type=float, default=ModelParams().eta_hz_m, help="Mean rocky conservative-HZ planets per M dwarf")
    parser.add_argument("--eta_hz_k", type=float, default=ModelParams().eta_hz_k, help="Mean rocky conservative-HZ planets per K dwarf")
    parser.add_argument("--eta_hz_g", type=float, default=ModelParams().eta_hz_g, help="Mean rocky conservative-HZ planets per G dwarf")
    parser.add_argument("--eta_hz_f", type=float, default=ModelParams().eta_hz_f, help="Mean rocky conservative-HZ planets per F dwarf")
    parser.add_argument("--rocky_radius_power", type=float, default=ModelParams().rocky_radius_power, help="Power-law exponent for retained rocky-planet radii")
    parser.add_argument("--hz_flux_power", type=float, default=ModelParams().hz_flux_power, help="Power-law exponent for incident flux within the conservative HZ; -1 is log-uniform")
    parser.add_argument("--no_binary_stability", action="store_true", help="Disable binary-companion planet suppression and circumprimary stability filtering")
    parser.add_argument("--no_pms_water_loss", action="store_true", help="Disable pre-main-sequence water-loss retention filter")
    parser.add_argument("--pms_water_loss_strength", type=float, default=ModelParams().pms_water_loss_strength, help="Multiplicative PMS escape-strength control; 0.75 is the nominal physical calibration")
    parser.add_argument("--pms_xuv_heating_efficiency", type=float, default=ModelParams().pms_xuv_heating_efficiency, help="Energy-limited atmospheric-escape XUV heating efficiency")
    parser.add_argument("--pms_disk_dispersal_gyr", type=float, default=ModelParams().pms_disk_dispersal_gyr, help="Start time for unshielded PMS escape after disk dispersal, in Gyr")
    parser.add_argument("--pms_initial_water_median_oceans", type=float, default=ModelParams().pms_initial_water_median_oceans, help="Median initial surface-water inventory for PMS retention, in Earth oceans")
    parser.add_argument("--pms_initial_water_sigma_dex", type=float, default=ModelParams().pms_initial_water_sigma_dex, help="Log10 scatter of initial water inventory for PMS retention")
    parser.add_argument("--pms_min_surface_water_oceans", type=float, default=ModelParams().pms_min_surface_water_oceans, help="Minimum water remaining after PMS escape, in Earth oceans")
    parser.add_argument("--future_simulation_horizon_gyr", type=float, default=ModelParams().future_simulation_horizon_gyr, help="How far beyond the present biological evolution and future births are simulated")
    parser.add_argument("--extinction_rate_earth", type=float, default=ModelParams().extinction_rate_earth, help="Early/simple-biosphere disturbance rate per Gyr at the Solar neighbourhood")
    parser.add_argument("--extinction_complex_rate_earth", type=float, default=ModelParams().extinction_complex_rate_earth, help="Animal/complex-biosphere major-extinction rate per Gyr at the Solar neighbourhood")
    parser.add_argument("--extinction_early_severity_mean", type=float, default=ModelParams().extinction_early_severity_mean, help="Mean fractional biodiversity loss for early/simple-biosphere disturbance events")
    parser.add_argument("--galactic_extinction_fraction", type=float, default=ModelParams().galactic_extinction_fraction, help="Fraction of the early Solar-neighbourhood extinction normalization assigned to spatially/time-varying Galactic hazards")
    parser.add_argument("--sterilization_probability_per_event", type=float, default=0.0, help="Separate probability that an extinction event truly sterilises a biosphere")
    parser.add_argument("--extinction_max_events", type=int, default=ModelParams().extinction_max_events, help="Maximum reset events simulated per biosphere; cap binding is reported")
    parser.add_argument("--extinction_progress_recovery_target", type=float, default=ModelParams().extinction_progress_recovery_target, help="Biodiversity fraction to recover before hard-step progress resumes after an ordinary extinction")
    parser.add_argument("--no_galactic_hazard_time_dependence", action="store_true", help="Disable Galactic-epoch modulation of extinction hazards")
    parser.add_argument("--galactic_hazard_sfr_weight", type=float, default=ModelParams().galactic_hazard_sfr_weight, help="Fraction of the Galactic hazard field that follows the star-formation history")
    parser.add_argument("--galactic_hazard_floor", type=float, default=ModelParams().galactic_hazard_floor, help="Time-independent/delayed-channel floor in the Galactic hazard field")
    parser.add_argument("--galactic_hazard_vertical_scale_kpc", type=float, default=ModelParams().galactic_hazard_vertical_scale_kpc, help="Vertical exponential scale height of the transient hazard field")
    parser.add_argument("--strict_geology_probability", type=float, default=ModelParams().strict_geology_probability, help="Legacy expected geology/tectonics factor; retained for compatibility, not applied by strict Rare Earth unless using a proxy mode")
    parser.add_argument("--ultra_geology_probability", type=float, default=ModelParams().ultra_geology_probability, help="Legacy expected geological-complexity factor used only by rare_earth_ultra_strict when --copt_mode none")
    parser.add_argument("--copt_mode", type=str, default="none", choices=["none", "conditional", "drake_proxy"], help="Continents-oceans-plate-tectonics model. conditional is the recommended non-double-counted planet-level model; drake_proxy applies one post-hoc multiplier for Stern/Gerya-style comparisons.")
    parser.add_argument("--copt_stage", type=str, default="pre_civilisation", choices=["pre_civilisation", "pre_life"], help="Where conditional COPT acts. pre_civilisation caps ACC outcomes but keeps earlier life; pre_life removes failed COPT planets before the life model.")
    parser.add_argument("--copt_water_model", type=str, default=ModelParams().copt_water_model, choices=["lognormal", "kimura_ikoma_approx"], help="Conditional water-inventory sampler for already selected rocky HZ planets")
    parser.add_argument("--copt_kimura_ikoma_data_path", type=str, default=ModelParams().copt_kimura_ikoma_data_path, help="Kimura-Ikoma 2022 raw-data directory or zip. Relative paths are resolved against the model package directory; the bundled Kimura-Ikoma2022-main.zip is the default.")
    parser.add_argument("--copt_water_min_oceans", type=float, default=0.3, help="Lower COPT surface-water bound in Earth-ocean masses before optional radius scaling")
    parser.add_argument("--copt_water_max_oceans", type=float, default=3.0, help="Upper COPT surface-water bound in Earth-ocean masses before optional radius scaling. Use 1.2 to reproduce Stern/Gerya's conservative cap.")
    parser.add_argument("--copt_water_median_oceans", type=float, default=1.0, help="Median of the lognormal COPT water sampler in Earth-ocean masses")
    parser.add_argument("--copt_water_sigma_dex", type=float, default=0.8, help="Log10 scatter of the lognormal COPT water sampler")
    parser.add_argument("--copt_water_smooth_width_dex", type=float, default=0.15, help="Smooth transition width at COPT water-window boundaries, in dex")
    parser.add_argument("--no_copt_radius_scaling", action="store_true", help="Do not scale COPT water bounds by rocky radius squared")
    parser.add_argument("--copt_tectonics_mode", type=str, default="archean_permissive", choices=["none", "archean_permissive", "manual", "stern_delayed"], help="Conditional tectonics model. archean_permissive avoids Stern/Gerya's delayed-onset assumption; stern_delayed uses a late-onset delay.")
    parser.add_argument("--copt_tectonics_manual_probability", type=float, default=1.0, help="Base conditional tectonics probability applied after the mass/time terms")
    parser.add_argument("--copt_tectonics_required_duration_gyr", type=float, default=0.5, help="Required duration of useful tectonics in Gyr")
    parser.add_argument("--copt_tectonics_onset_delay_gyr", type=float, default=0.0, help="Additional tectonics onset delay in Gyr. For stern_delayed, 0 means use 3.5 Gyr.")
    parser.add_argument("--copt_tectonics_min_heat_flux_earth", type=float, default=ModelParams().copt_tectonics_min_heat_flux_earth, help="Minimum internal heat flux for useful tectonics, relative to present Earth")
    parser.add_argument("--copt_tectonics_max_heat_flux_earth", type=float, default=ModelParams().copt_tectonics_max_heat_flux_earth, help="Maximum internal heat flux for useful tectonics, relative to present Earth")
    parser.add_argument("--copt_failed_hab_cap", type=float, default=2.0, help="Maximum habitation index for failed COPT worlds when --copt_stage pre_civilisation")
    parser.add_argument("--copt_drake_proxy_factor", type=float, default=0.002, help="Single post-hoc expected multiplier used only by --copt_mode drake_proxy")
    parser.add_argument("--rocky_host_base", type=float, default=0.85, help="Base probability that a star has a rocky planetary system")
    parser.add_argument("--rocky_host_feh_slope", type=float, default=0.15, help="Weak metallicity slope for rocky-system host probability")
    parser.add_argument("--hz_inner", type=float, default=0.95, help="HZ inner edge at L=1 in AU")
    parser.add_argument("--hz_outer", type=float, default=1.67, help="HZ outer edge at L=1 in AU; use 1.37 for a stricter climate assumption")
    parser.add_argument("--scale", type=float, default=None, help="Sampled-mode scaling. Default is n_stars_mw / n_stars.")
    parser.add_argument("--star_chunk", type=int, default=500_000, help="Stars/cells processed per chunk")
    parser.add_argument("--life_chunk", type=int, default=100_000, help="Life-model candidates processed per chunk")
    parser.add_argument("--serial_validation_subset", type=int, default=1000, help="Planets sampled for serial _evolve_life validation")
    parser.add_argument("--no_serial_validation", action="store_true", help="Disable serial validation")
    parser.add_argument("--no_fast_comparison", action="store_true", help="Do not compute fast_no_extinction_effect comparison when using full mode")
    parser.add_argument("--sample_uncertain_params", action="store_true", help="Perturb key model parameters for each parameter set")
    parser.add_argument("--param_sets", type=int, default=1, help="Number of outer parameter sets when --sample_uncertain_params is used")
    parser.add_argument("--checkpoint", action="store_true", help="Save lightweight JSONL checkpoint after every MCR")
    parser.add_argument("--resume", action="store_true", help="Resume from matching completed JSONL checkpoint rows and skip completed MCRs")
    parser.add_argument("--checkpoint_fsync", action="store_true", help="Flush checkpoint rows to disk with os.fsync after every MCR; safer for power loss but slower")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory for JSONL checkpoints")
    parser.add_argument("--checkpoint_prefix", type=str, default="galactic_census", help="Checkpoint filename prefix")
    parser.add_argument("--stop_request_file", type=str, default="", help=argparse.SUPPRESS)
    parser.add_argument("--no_plot", action="store_true", help="Skip all figure generation")
    parser.add_argument("--gallery_dir", type=str, default="results/figures", help="Directory for automatically generated scientific PNG/SVG plots")
    parser.add_argument("--no_gallery", action="store_true", help="Skip the additional scientific figure gallery, but keep the legacy plot")
    parser.add_argument("--gallery_png_only", action="store_true", help="Create gallery PNGs only (omit vector SVGs)")
    parser.add_argument("--outfile", type=str, default="galactic_census_results.png", help="Output figure filename")
    parser.add_argument("--seed_offset", type=int, default=0, help="Base seed offset")
    parser.add_argument("--science_suite", choices=["none", "clocks", "structure"], default="none", help="Separate exploratory structural scenarios; never pooled as a posterior")
    parser.add_argument("--summary_json", default="", help="Write compact, separated uncertainty summaries to this JSON path")
    parser.add_argument("--settings_file", type=str, default="", help="JSON settings file created by the GUI or supplied manually")
    parser.add_argument("--earth_history_report", action="store_true", help="Print how likely Earth's own history (early origin, intelligence by Earth's age) is under each selected preset, then exit")
    existing = {a.dest for a in parser._actions}
    for name, default in asdict(ModelParams()).items():
        if name in existing:
            continue
        kwargs = dict(default=default, help="Model parameter: "+name)
        if isinstance(default, bool):
            kwargs["action"] = argparse.BooleanOptionalAction
        else:
            kwargs["type"] = type(default)
            if name in MODEL_ENUMS:
                kwargs["choices"] = MODEL_ENUMS[name]
        parser.add_argument("--"+name, **kwargs)
    return parser


def _load_settings_file(path: str) -> Dict[str, object]:
    """Load a GUI/settings JSON file and validate its top-level structure."""
    if not path:
        return {}
    settings_path = Path(path).expanduser()
    if not settings_path.exists():
        raise FileNotFoundError(f"Settings file not found: {settings_path}")
    with settings_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Settings file must contain a JSON object")
    allowed = {"schema_version", "run_options", "model_params", "post_preset_model_params", "metadata"}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"Unknown settings-file top-level key(s): {', '.join(unknown)}")
    if "run_options" in payload and not isinstance(payload["run_options"], dict):
        raise ValueError("settings_file.run_options must be an object")
    if "model_params" in payload and not isinstance(payload["model_params"], dict):
        raise ValueError("settings_file.model_params must be an object")
    if "post_preset_model_params" in payload and not isinstance(payload["post_preset_model_params"], dict):
        raise ValueError("settings_file.post_preset_model_params must be an object")
    return payload


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments, using an optional settings file as default values.

    Explicit command-line flags override ``run_options`` stored in the settings
    file.  Full ``ModelParams`` overrides are applied by ``params_from_args``.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--settings_file", type=str, default="")
    pre_args, _ = pre.parse_known_args(argv)
    settings = _load_settings_file(pre_args.settings_file) if pre_args.settings_file else {}

    parser = build_arg_parser()
    run_options = dict(settings.get("run_options", {}))
    known_dests = {action.dest for action in parser._actions}
    unknown = sorted(set(run_options) - known_dests)
    if unknown:
        raise ValueError(f"Unknown run option(s) in settings file: {', '.join(unknown)}")
    run_options.pop("settings_file", None)
    for action in parser._actions:
        if action.dest not in run_options:
            continue
        value = run_options[action.dest]
        if action.choices is not None and value not in action.choices:
            raise ValueError(f"Invalid setting for {action.dest}: {value!r}")
        if isinstance(action.default, bool) and not isinstance(value,bool):
            raise ValueError(f"{action.dest} must be a JSON boolean")
        if action.type is int and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or int(value)!=value):
            raise ValueError(f"{action.dest} must be an integer")
        if action.type is float and value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)):
            raise ValueError(f"{action.dest} must be finite and numeric")
    if run_options:
        parser.set_defaults(**run_options)

    args = parser.parse_args(argv)
    aliases = {"t_civ":"t_civ_mean", "no_radial_migration":"include_radial_migration",
               "no_binary_stability":"include_binary_stability", "no_pms_water_loss":"include_pre_main_sequence_water_loss",
               "no_galactic_hazard_time_dependence":"galactic_hazard_time_dependence",
               "no_copt_radius_scaling":"copt_scale_water_window_by_radius",
               "no_serial_validation":"serial_validation_subset", "no_alive_rate_fallback":"alive_rate_fallback_to_galactic", "no_fast_comparison":"compare_fast_when_full"}
    argv_values = list(sys.argv[1:] if argv is None else argv)
    flags = {token.split("=",1)[0] for token in argv_values if token.startswith("--")}
    explicit = {}
    for action in parser._actions:
        if not flags.intersection(action.option_strings):
            continue
        name = aliases.get(action.dest, action.dest)
        if name in ModelParams.__dataclass_fields__:
            value = getattr(args, action.dest)
            explicit[name] = 0 if action.dest == "no_serial_validation" else ((not value) if action.dest.startswith("no_") else value)
    setattr(args, "_explicit_model_params", explicit)
    setattr(args, "_settings_model_params", dict(settings.get("model_params", {})))
    post = dict(settings.get("post_preset_model_params", {}))
    # A single-scenario GUI file repeats its entire visible state after the
    # preset. When switching to a comparison, let each hypothesis choose its
    # own architecture, retaining shared inputs and explicit CLI overrides.
    saved = run_options.get("hypothesis")
    if saved and len(_expand_hypotheses(saved)) == 1 and _expand_hypotheses(saved) != _expand_hypotheses(args.hypothesis):
        for key in list(post):
            if key.startswith(("rare_", "geological_complexity_")) or key in {"f_life", "moon_probability"}:
                del post[key]
        print("Using the selected hypotheses' architecture and origin priors. Explicit CLI values still apply.")
    setattr(args, "_settings_post_preset_model_params", {**post, **explicit})
    setattr(args, "_settings_metadata", dict(settings.get("metadata", {})))
    return args


def _apply_model_param_overrides(params: ModelParams, overrides: Dict[str, object]) -> ModelParams:
    """Apply validated JSON overrides to a ModelParams instance."""
    if not overrides:
        return params
    fields = ModelParams.__dataclass_fields__
    unknown = sorted(set(overrides) - set(fields))
    if unknown:
        raise ValueError(f"Unknown ModelParams field(s) in settings file: {', '.join(unknown)}")
    for name, value in overrides.items():
        current = getattr(params, name)
        if isinstance(current, bool):
            if not isinstance(value, bool):
                raise ValueError(f"ModelParams.{name} must be true or false")
            coerced = value
        elif isinstance(current, int) and not isinstance(current, bool):
            if isinstance(value, bool):
                raise ValueError(f"ModelParams.{name} must be an integer")
            numeric = float(value)
            if not math.isfinite(numeric) or not numeric.is_integer():
                raise ValueError(f"ModelParams.{name} must be a finite integer")
            coerced = int(numeric)
        elif isinstance(current, float):
            if isinstance(value, bool):
                raise ValueError(f"ModelParams.{name} must be numeric")
            coerced = float(value)
        elif isinstance(current, str):
            coerced = str(value)
        else:
            coerced = value
        setattr(params, name, coerced)
    return params


def params_from_args(args: argparse.Namespace) -> ModelParams:
    params = ModelParams()
    params.t_civ_mean = args.t_civ
    params.t_civ_std = args.t_civ_std
    params.f_life = args.f_life
    params.stellar_population_model = args.stellar_population_model
    params.stellar_accounting_scope = args.stellar_accounting_scope
    params.future_sfr_relative = args.future_sfr_relative
    params.birth_history_batch_factor = args.birth_history_batch_factor
    params.include_radial_migration = not args.no_radial_migration
    params.radial_migration_sigma_kpc_sqrt_gyr = args.radial_migration_sigma_kpc_sqrt_gyr
    params.planet_occurrence_model = args.planet_occurrence_model
    params.hz_model = args.hz_model
    params.eta_hz_m = args.eta_hz_m
    params.eta_hz_k = args.eta_hz_k
    params.eta_hz_g = args.eta_hz_g
    params.eta_hz_f = args.eta_hz_f
    params.rocky_radius_power = args.rocky_radius_power
    params.hz_flux_power = args.hz_flux_power
    params.include_binary_stability = not args.no_binary_stability
    params.include_pre_main_sequence_water_loss = not args.no_pms_water_loss
    params.pms_water_loss_strength = args.pms_water_loss_strength
    params.pms_xuv_heating_efficiency = args.pms_xuv_heating_efficiency
    params.pms_disk_dispersal_gyr = args.pms_disk_dispersal_gyr
    params.pms_initial_water_median_oceans = args.pms_initial_water_median_oceans
    params.pms_initial_water_sigma_dex = args.pms_initial_water_sigma_dex
    params.pms_min_surface_water_oceans = args.pms_min_surface_water_oceans
    params.future_simulation_horizon_gyr = args.future_simulation_horizon_gyr
    params.extinction_rate_earth = args.extinction_rate_earth
    params.extinction_complex_rate_earth = args.extinction_complex_rate_earth
    params.extinction_early_severity_mean = args.extinction_early_severity_mean
    params.galactic_extinction_fraction = args.galactic_extinction_fraction
    params.sterilization_probability_per_event = args.sterilization_probability_per_event
    params.extinction_max_events = args.extinction_max_events
    params.extinction_progress_recovery_target = args.extinction_progress_recovery_target
    params.galactic_hazard_time_dependence = not args.no_galactic_hazard_time_dependence
    params.galactic_hazard_sfr_weight = args.galactic_hazard_sfr_weight
    params.galactic_hazard_floor = args.galactic_hazard_floor
    params.galactic_hazard_vertical_scale_kpc = args.galactic_hazard_vertical_scale_kpc
    params.strict_geology_probability = args.strict_geology_probability
    params.ultra_geology_probability = args.ultra_geology_probability
    params.copt_mode = args.copt_mode
    params.copt_stage = args.copt_stage
    params.copt_water_model = args.copt_water_model
    params.copt_kimura_ikoma_data_path = args.copt_kimura_ikoma_data_path
    params.copt_water_min_oceans = args.copt_water_min_oceans
    params.copt_water_max_oceans = args.copt_water_max_oceans
    params.copt_water_median_oceans = args.copt_water_median_oceans
    params.copt_water_sigma_dex = args.copt_water_sigma_dex
    params.copt_water_smooth_width_dex = args.copt_water_smooth_width_dex
    params.copt_scale_water_window_by_radius = not args.no_copt_radius_scaling
    params.copt_tectonics_mode = args.copt_tectonics_mode
    params.copt_tectonics_manual_probability = args.copt_tectonics_manual_probability
    params.copt_tectonics_required_duration_gyr = args.copt_tectonics_required_duration_gyr
    params.copt_tectonics_onset_delay_gyr = args.copt_tectonics_onset_delay_gyr
    params.copt_tectonics_min_heat_flux_earth = args.copt_tectonics_min_heat_flux_earth
    params.copt_tectonics_max_heat_flux_earth = args.copt_tectonics_max_heat_flux_earth
    params.copt_failed_hab_cap = args.copt_failed_hab_cap
    params.copt_drake_proxy_factor = args.copt_drake_proxy_factor
    if params.copt_mode == "drake_proxy":
        params.geological_complexity_name = "copt_drake_proxy"
        params.geological_complexity_factor = float(np.clip(params.copt_drake_proxy_factor, 0.0, 1.0))
    params.rocky_host_base = args.rocky_host_base
    params.rocky_host_feh_slope = args.rocky_host_feh_slope
    params.hz_inner = args.hz_inner
    params.hz_outer = args.hz_outer
    params.civilisation_hab_min = args.civilisation_hab_min
    params.alive_now_estimator = args.alive_now_estimator
    params.alive_rate_window_gyr = args.alive_rate_window_gyr
    params.alive_rate_max_window_gyr = args.alive_rate_max_window_gyr
    params.alive_rate_min_unweighted_births = args.alive_rate_min_unweighted_births
    params.alive_rate_bin_width_gyr = args.alive_rate_bin_width_gyr
    params.alive_rate_fallback_to_galactic = not args.no_alive_rate_fallback
    params.filter_mode = args.filter_mode
    params.lifetime_model = args.lifetime_model
    params.star_chunk = args.star_chunk
    params.life_chunk = args.life_chunk
    params.serial_validation_subset = 0 if args.no_serial_validation else args.serial_validation_subset
    params.compare_fast_when_full = not args.no_fast_comparison
    # New generic CLI fields plus old hand-mapped flags. Explicit CLI values
    # win over both saved base values and saved post-preset overrides.
    for name in ModelParams.__dataclass_fields__:
        if hasattr(args, name) and name not in {"serial_validation_subset", "t_civ_mean", "include_radial_migration", "include_binary_stability", "include_pre_main_sequence_water_loss", "galactic_hazard_time_dependence", "copt_scale_water_window_by_radius", "alive_rate_fallback_to_galactic", "compare_fast_when_full"}:
            setattr(params,name,getattr(args,name))
    params = _apply_model_param_overrides(params, getattr(args, "_settings_model_params", {}))
    params = _apply_model_param_overrides(params, getattr(args, "_explicit_model_params", {}))
    return params


def _science_variants(params, suite):
    if suite == "none":
        return [("configured", params)]
    variants = []
    for clock in ["legacy_normal", "hard_steps", "environmental_windows", "hybrid"]:
        p = copy.deepcopy(params)
        p.environment_model = "coupled"
        p.evolution_clock_model = clock
        variants.append(("clock="+clock, p))
    if suite == "structure":
        for regime in ["mobile", "episodic", "stagnant"]:
            p = copy.deepcopy(params)
            p.environment_model = "coupled"
            p.evolution_clock_model = "hybrid"
            p.tectonic_regime = regime
            variants.append(("hybrid/regime="+regime, p))
    return variants


def _uncertainty_summary(experiments):
    """Keep finite-cell noise, prior sensitivity and structure in separate axes."""
    records, grouped = [], {}
    metrics = ("n_intel", "n_alive", "n_ever", "n_technological_scenario")
    for exp in experiments:
        stats = {}
        for metric in metrics:
            if metric not in exp:
                continue
            arr = np.asarray(exp[metric], dtype=float)
            stats[metric] = dict(mean=float(np.mean(arr)),
                                mc_se_of_mean=float(np.std(arr, ddof=1)/math.sqrt(len(arr))) if len(arr)>1 else None,
                                runs=arr.tolist())
        records.append(dict(label=exp["label"], parameter_set=exp["parameter_set"],
                            params=exp["params"], metrics=stats,
                            run_metadata=exp.get("run_metadata", {}),
                            run_diagnostics=exp.get("run_diagnostics", []),
                            earth_history_diagnostic=exp.get("earth_history_diagnostic"),
                            convolution_mc_se=exp["convolution_mc_se"].tolist(),
                            convolution_effective_cells=exp["convolution_effective_cells"].tolist()))
        grouped.setdefault(exp["label"], []).append(stats)
    sensitivity = {}
    for label, items in grouped.items():
        sensitivity[label] = {metric: dict(zip(["p05", "median", "p95"],
              map(float, np.percentile([v[metric]["mean"] for v in items], [5,50,95]))))
              for metric in metrics if all(metric in item for item in items)} if len(items)>1 else None
    attribution = {label: _variance_attribution([e for e in experiments if e["label"] == label])
                   for label in grouped}
    return dict(model_version=MODEL_VERSION,
                source_sha256=MODEL_SOURCE_SHA256,
                interpretation="MC SE is numerical noise. Parameter quantiles describe chosen priors and still contain residual MC noise. Structural scenarios are separate hypotheses, not a pooled probability distribution. Zero with sparse support is unresolved. Variance attribution ranks sampled inputs by their first-order share of the spread in log10(count) across parameter sets; shares are estimates with sampling noise, not a formal Sobol decomposition.",
                runs=records, parameter_sensitivity_by_scenario=sensitivity,
                variance_attribution_by_scenario=attribution)


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    # Average ties so categorical inputs are handled consistently.
    uniq, inverse = np.unique(values, return_inverse=True)
    if len(uniq) < len(values):
        for k in range(len(uniq)):
            idx = inverse == k
            ranks[idx] = ranks[idx].mean()
    return ranks


def _variance_attribution(experiments, min_sets: int = 8) -> Optional[Dict[str, object]]:
    """Which sampled inputs drive the spread of log10 outputs across sets?

    For every input that varies across parameter sets, report the Spearman
    rank correlation with log10(metric) and a first-order variance share
    (correlation ratio eta^2 of log10(metric) on quantile bins of the input;
    exact groups for categorical inputs). Requires >= ``min_sets`` sets.
    """
    if len(experiments) < min_sets:
        return None
    out: Dict[str, object] = {"parameter_sets": len(experiments)}
    for metric in ("n_intel", "n_alive"):
        y_raw = np.array([float(np.nanmean(np.asarray(e[metric], dtype=float))) if np.any(np.isfinite(np.asarray(e[metric], dtype=float))) else float('nan')
                          for e in experiments])
        good = np.isfinite(y_raw)
        if np.sum(good) < min_sets:
            out[metric] = None
            continue
        positive = y_raw[good & (y_raw > 0)]
        floor = (float(np.min(positive)) / 10.0) if len(positive) else 1e-12
        y = np.log10(np.maximum(y_raw, floor))
        total_var = float(np.var(y[good]))
        ranking = []
        for name in UNCERTAINTY_ATTRIBUTION_INPUTS:
            vals = [e["params"].get(name) for e in experiments]
            if any(v is None for v in vals):
                continue
            if isinstance(vals[0], str):
                cats = sorted(set(vals))
                x = np.array([cats.index(v) for v in vals], dtype=float)
                categorical = True
            else:
                x = np.array(vals, dtype=float)
                categorical = False
            x, yy = x[good], y[good]
            if np.ptp(x) <= 0 or total_var <= 0:
                continue
            rx, ry = _rank(x), _rank(yy)
            rho = float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 0 and np.std(ry) > 0 else float('nan')
            if categorical:
                groups = x
            else:
                bins = max(2, int(round(math.sqrt(len(x)))))
                edges = np.quantile(x, np.linspace(0, 1, bins + 1))
                groups = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
            between = 0.0
            for g in np.unique(groups):
                sel = groups == g
                between += np.sum(sel) * (float(np.mean(yy[sel])) - float(np.mean(yy))) ** 2
            eta2 = float(between / (len(yy) * total_var))
            # Binned eta^2 is biased upward by ~(k-1)/(N-1) even for an input
            # with no effect; report a bias-corrected share and rank by it.
            k_groups = len(np.unique(groups))
            null = (k_groups - 1) / max(len(yy) - 1, 1)
            adjusted = max(0.0, (eta2 - null) / max(1.0 - null, 1e-12))
            ranking.append(dict(input=name, spearman_rho=rho, first_order_share=eta2,
                                first_order_share_adjusted=adjusted, groups=k_groups))
        ranking.sort(key=lambda r: (-r["first_order_share_adjusted"], -abs(r["spearman_rho"]) if math.isfinite(r["spearman_rho"]) else 0.0))
        zero_sets = int(np.sum(good & (y_raw <= 0)))
        out[metric] = dict(log10_variance=total_var, ranking=ranking,
                           zero_count_sets=zero_sets, finite_sets=int(np.sum(good)),
                           # Zero counts are censored at one decade below the
                           # smallest positive count; at low cell resolution they
                           # usually mean "below detection", not a true zero.
                           censoring_warning=bool(zero_sets > 0.25 * max(int(np.sum(good)), 1)))
    return out


def _print_variance_attribution(summary: Dict[str, object]) -> None:
    for label, att in (summary.get("variance_attribution_by_scenario") or {}).items():
        if not att:
            continue
        print()
        print(f"Variance attribution ({label}; {att['parameter_sets']} parameter sets, log10 counts):")
        for metric in ("n_intel", "n_alive"):
            block = att.get(metric)
            if not block:
                continue
            print(f"  {metric}: total var(log10) = {block['log10_variance']:.3g}"
                  f" ({block['zero_count_sets']}/{block['finite_sets']} sets with zero sampled count)")
            if block.get('censoring_warning'):
                print("    WARNING: many sets have zero sampled count; shares mostly reflect detection at this"
                      " resolution. Increase n_cells/n_mcr before interpreting the ranking.")
            for row in block["ranking"][:8]:
                print(f"    {row['input']:<42s} share={row['first_order_share_adjusted']:.2f}"
                      f" (raw {row['first_order_share']:.2f})  rho={row['spearman_rho']:+.2f}")


def _attach_earth_history(exp: dict, params: ModelParams) -> None:
    """Store and print the Earth-history consistency check for one experiment."""
    if params.earth_history_diagnostic_samples <= 0:
        return
    diag = earth_history_diagnostic(params)
    exp["earth_history_diagnostic"] = diag
    print(f"[{exp.get('label', '')}]")
    print(_format_earth_history_line(diag))


def _print_earth_history_report(base_params: ModelParams, args: argparse.Namespace) -> None:
    """Tabulate Earth-history likelihoods for the selected presets and exit."""
    print(f"Earth-history consistency (model v{MODEL_VERSION}); observer selection weakens inference from one history.")
    header = f"{'preset':<26s}{'f_life':>8s}{'P(orig<=.5)':>13s}{'P(int|orig)':>13s}{'timing q':>10s}{'proxy':>11s}{'no-ext P(int)':>15s}"
    print(header)
    for hypothesis in _expand_hypotheses(args.hypothesis):
        p = apply_hypothesis_preset(base_params, hypothesis)
        p = _apply_model_param_overrides(p, getattr(args, "_settings_post_preset_model_params", {}))
        validate_params(p)
        d = earth_history_diagnostic(p)
        ne = d.get("no_extinction_comparison", {})
        print(f"{hypothesis:<26s}{p.f_life:>8.3g}{d['p_origin_within_0p5_gyr']:>13.3g}"
              f"{d.get('p_intelligence_by_earth_age_given_earth_origin', float('nan')):>13.3g}"
              f"{d.get('earth_timing_quantile', float('nan')):>10.3g}{d.get('p_earth_like_history', float('nan')):>11.3g}"
              f"{ne.get('p_intelligence_by_earth_age_given_earth_origin', float('nan')):>15.3g}")


def main() -> None:
    args = parse_args()
    base_params = params_from_args(args)
    validate_params(base_params)
    if getattr(args, "earth_history_report", False):
        _print_earth_history_report(base_params, args)
        return
    if args.n_mcr <= 0 or args.n_stars <= 0 or args.n_cells <= 0 or args.n_stars_mw <= 0:
        raise ValueError("n_mcr, n_stars, n_cells, and n_stars_mw must be positive")
    if args.workers < 0:
        raise ValueError("workers must be zero (automatic) or a positive integer")
    if args.param_sets <= 0:
        raise ValueError("param_sets must be positive")
    checkpoint_writer = CheckpointWriter(
        args.checkpoint or args.resume,
        args.checkpoint_dir,
        args.checkpoint_prefix,
        fsync=args.checkpoint_fsync,
    )

    experiments = []
    param_rng = np.random.default_rng(args.seed_offset + 11_000_003)
    n_param_sets = max(1, args.param_sets if args.sample_uncertain_params else 1)

    selected_hypotheses = _expand_hypotheses(args.hypothesis)
    observable_universe_mw_equiv = (
        float(args.observable_universe_mw_equiv)
        if args.observable_universe_mw_equiv is not None
        else float(args.n_stars_observable_universe) / max(float(args.n_stars_mw), 1.0)
    )
    extragalactic_kwargs = dict(
        local_supercluster_mw_equiv=float(args.local_supercluster_mw_equiv),
        observable_universe_mw_equiv=observable_universe_mw_equiv,
        print_extragalactic_scaling=not args.no_extragalactic_scaling,
    )

    for p_i in range(n_param_sets):
        seed_offset = args.seed_offset + p_i * 1_000_000
        shared_deviates = _draw_uncertainty_deviates(param_rng) if args.sample_uncertain_params else None

        if args.galaxy_mode == "weighted_galaxy":
            runner = run_weighted_galaxy_experiment
            common_kwargs = dict(
                n_mcr=args.n_mcr,
                n_cells=args.n_cells,
                n_stars_mw=args.n_stars_mw,
                life_model=args.life_model,
                checkpoint_writer=checkpoint_writer,
                seed_offset=seed_offset,
                resume=args.resume,
                workers=args.workers,
                stop_request_file=args.stop_request_file,
                **extragalactic_kwargs,
            )
        else:
            runner = run_experiment
            sampled_scale = args.scale if args.scale is not None else args.n_stars_mw / max(args.n_stars, 1)
            common_kwargs = dict(
                n_mcr=args.n_mcr,
                n_stars=args.n_stars,
                life_model=args.life_model,
                scale=sampled_scale,
                checkpoint_writer=checkpoint_writer,
                seed_offset=seed_offset,
                resume=args.resume,
                workers=args.workers,
                stop_request_file=args.stop_request_file,
                **extragalactic_kwargs,
            )

        for hypothesis in selected_hypotheses:
            scenario_base = apply_hypothesis_preset(base_params, hypothesis)
            scenario_base = _apply_model_param_overrides(scenario_base, getattr(args, "_settings_post_preset_model_params", {}))
            params = sample_uncertain_params(scenario_base, deviates=shared_deviates) if args.sample_uncertain_params else scenario_base
            for science_label, science_params in _science_variants(params, args.science_suite):
                validate_params(science_params)
                exp = runner(hypothesis=hypothesis, westby_mode=None, params=science_params, **common_kwargs)
                exp["label"] += "/"+science_label
                exp["parameter_set"] = p_i
                exp["run_metadata"] = {
                    "galaxy_mode": args.galaxy_mode,
                    "n_mcr": args.n_mcr,
                    "cells_per_mcr": args.n_cells if args.galaxy_mode == "weighted_galaxy" else args.n_stars,
                    "seed_offset": seed_offset,
                    "n_stars_mw": args.n_stars_mw if args.galaxy_mode == "weighted_galaxy" else sampled_scale * args.n_stars,
                    "physics_version": MODEL_VERSION,
                    "source_sha256": MODEL_SOURCE_SHA256,
                }
                _attach_earth_history(exp, science_params)
                experiments.append(exp)

        if args.westby in ("weak", "both"):
            scenario_base = apply_hypothesis_preset(base_params, "baseline")
            scenario_base = _apply_model_param_overrides(scenario_base, getattr(args, "_settings_post_preset_model_params", {}))
            params = sample_uncertain_params(scenario_base, deviates=shared_deviates) if args.sample_uncertain_params else scenario_base
            for science_label, science_params in _science_variants(params, args.science_suite):
                validate_params(science_params)
                exp = runner(hypothesis="baseline", westby_mode="weak", params=science_params, **common_kwargs)
                exp["label"] += "/"+science_label
                exp["parameter_set"] = p_i
                exp["run_metadata"] = {
                    "galaxy_mode": args.galaxy_mode,
                    "n_mcr": args.n_mcr,
                    "cells_per_mcr": args.n_cells if args.galaxy_mode == "weighted_galaxy" else args.n_stars,
                    "seed_offset": seed_offset,
                    "n_stars_mw": args.n_stars_mw if args.galaxy_mode == "weighted_galaxy" else sampled_scale * args.n_stars,
                    "physics_version": MODEL_VERSION,
                    "source_sha256": MODEL_SOURCE_SHA256,
                }
                _attach_earth_history(exp, science_params)
                experiments.append(exp)

        if args.westby in ("strong", "both"):
            scenario_base = apply_hypothesis_preset(base_params, "baseline")
            scenario_base = _apply_model_param_overrides(scenario_base, getattr(args, "_settings_post_preset_model_params", {}))
            params = sample_uncertain_params(scenario_base, deviates=shared_deviates) if args.sample_uncertain_params else scenario_base
            for science_label, science_params in _science_variants(params, args.science_suite):
                validate_params(science_params)
                exp = runner(hypothesis="baseline", westby_mode="strong", params=science_params, **common_kwargs)
                exp["label"] += "/"+science_label
                exp["parameter_set"] = p_i
                exp["run_metadata"] = {
                    "galaxy_mode": args.galaxy_mode,
                    "n_mcr": args.n_mcr,
                    "cells_per_mcr": args.n_cells if args.galaxy_mode == "weighted_galaxy" else args.n_stars,
                    "seed_offset": seed_offset,
                    "n_stars_mw": args.n_stars_mw if args.galaxy_mode == "weighted_galaxy" else sampled_scale * args.n_stars,
                    "physics_version": MODEL_VERSION,
                    "source_sha256": MODEL_SOURCE_SHA256,
                }
                _attach_earth_history(exp, science_params)
                experiments.append(exp)

    if args.summary_json:
        target = Path(args.summary_json)
        target.parent.mkdir(parents=True, exist_ok=True)
        summary = _uncertainty_summary(experiments)
        target.write_text(json.dumps(_json_sanitize(summary), indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved uncertainty summary: {target}")
        _print_variance_attribution(summary)
    elif args.sample_uncertain_params and n_param_sets >= 8:
        _print_variance_attribution(_uncertainty_summary(experiments))
    if not args.no_plot and experiments:
        if not args.no_gallery:
            from galactic_census_gallery import render_gallery
            render_gallery(experiments, args.gallery_dir, svg=not args.gallery_png_only)
        Path(args.outfile).expanduser().parent.mkdir(parents=True, exist_ok=True)
        plot_results(experiments, outfile=args.outfile)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except GracefulStopRequested as exc:
        print(f"\nSAFE STOP COMPLETE: {exc}", flush=True)
        print("Full in-progress MCR checkpoints were preserved. Re-run with Resume enabled to continue.", flush=True)
        raise SystemExit(130)
    except KeyboardInterrupt:
        print("\nInterrupted. The latest completed stellar-chunk checkpoints remain on disk.", flush=True)
        raise SystemExit(130)
