"""v5.2.14 regression checks for the external scientific review.

Each test pins one reviewed defect so it cannot silently return. These are
internal-consistency checks, NOT observational validation of the biology.
"""
import copy
import math
import unittest

import numpy as np

import galactic_census as m


def _equilibrium_surface(flux, params, teff=5772., q=1.0, land=0.30):
    tb = m._reference_background_temperature_k(np.array([flux]), params)
    k = m._co2_quadratic_coefficient(np.array([teff]), params)
    co2, ts, regulated, saturated = m._carbon_cycle_0d_equilibrium(
        tb, np.array([q]), np.array([land]), params, quadratic_k=k)
    return float(ts[0]), float(co2[0]), bool(regulated[0]), bool(saturated[0])


class ClimateReachesKopparapuEdge(unittest.TestCase):
    """Review issue 1: the 0-D climate froze at 0.64 S_earth, far inside 0.355."""

    def test_reducing_gases_warm_the_outer_edge_but_not_present_earth(self):
        pure = m.ModelParams(climate_reducing_gas_warming_k=0.0)
        mixed = m.ModelParams()
        s_out = float(m._kopparapu_flux(np.array([5772.]), m._KOPPARAPU_MAX_GREENHOUSE)[0])
        self.assertLess(_equilibrium_surface(s_out * 0.97, pure)[0], 273.15)
        self.assertGreaterEqual(_equilibrium_surface(s_out * 0.97, mixed)[0], 273.15)
        self.assertAlmostEqual(_equilibrium_surface(1.0, pure)[0], _equilibrium_surface(1.0, mixed)[0], places=3)

    def test_reference_planet_is_warm_up_to_the_outer_edge(self):
        p = m.ModelParams(climate_reducing_gas_warming_k=0.0)  # pure CO2-H2O calibration
        for teff in (3300., 4500., 5772., 6500.):
            s_out = float(m._kopparapu_flux(np.array([teff]), m._KOPPARAPU_MAX_GREENHOUSE)[0])
            ts, co2, regulated, _ = _equilibrium_surface(s_out * 1.002, p, teff=teff)
            self.assertGreaterEqual(ts, p.climate_min_surface_temp_k, teff)
            self.assertTrue(regulated)
            self.assertLessEqual(co2, p.climate_co2_max_bar * (1 + 1e-9))
            ts_out, _, _, saturated = _equilibrium_surface(s_out * 0.95, p, teff=teff)
            self.assertLess(ts_out, p.climate_min_surface_temp_k, teff)
            self.assertTrue(saturated)

    def test_legacy_response_reproduces_the_reported_mismatch(self):
        legacy = m.ModelParams(climate_co2_response_model='earth_log_linear',
                               climate_weathering_freeze_mode='continuous', climate_co2_max_bar=1.0)
        ts, co2, _, _ = _equilibrium_surface(0.60, legacy)
        self.assertLess(ts, 273.15)
        self.assertLess(co2, 0.05)

    def test_earth_today_is_unchanged_by_calibration(self):
        ts, co2, regulated, saturated = _equilibrium_surface(1.0, m.ModelParams())
        self.assertLess(abs(ts - 288.15), 1.0)
        self.assertAlmostEqual(co2 / m.ModelParams().climate_co2_reference_bar, 1.0, delta=0.05)
        self.assertFalse(regulated or saturated)

    def test_integrated_outer_hz_planet_stays_habitable(self):
        x = np.ones(6)
        a = np.full(6, 1.60)  # S ~ 0.39 at the solar age: outer half of the HZ
        def run(params):
            return m._planet_environment_history(
                x, x, a, np.zeros(6), np.zeros(6), np.full(6, 6.0), np.full(6, 2.), x,
                np.zeros(6), np.zeros(6), np.random.default_rng(5), params)
        # Kopparapu warm-state view: CO2-regulated worlds count as habitable.
        p = m.ModelParams(climate_bond_albedo_sigma=0., climate_ir_optical_depth_scatter_dex=0.,
                          sample_geophysical_uncertainty=False, climate_limit_cycle_policy='habitable')
        env = run(p)
        late = env['ages'] >= 4.0
        self.assertTrue(np.all(env['climate_proxy_viable'][:, late]))
        self.assertGreater(env['carbon_cycle_freeze_regulated_planets'], 0)
        legacy = copy.copy(p)
        legacy.climate_co2_response_model = 'earth_log_linear'
        legacy.climate_weathering_freeze_mode = 'continuous'
        legacy.climate_co2_max_bar = 1.0
        self.assertFalse(np.any(run(legacy)['climate_proxy_viable'][:, late]))

    def test_upper_co2_bound_is_physical_saturation_not_unresolved(self):
        x = np.ones(4)
        p = m.ModelParams(climate_bond_albedo_sigma=0., climate_ir_optical_depth_scatter_dex=0.)
        env = m._planet_environment_history(
            x, x, np.full(4, 1.75), np.zeros(4), np.zeros(4), np.full(4, 6.0), np.full(4, 2.), x,
            np.zeros(4), np.zeros(4), np.random.default_rng(3), p)
        self.assertEqual(env['carbon_cycle_unresolved_planets'], 0)
        self.assertGreater(env['carbon_cycle_max_greenhouse_planets'], 0)

    def test_limit_cycle_policy_is_a_structural_switch(self):
        x = np.ones(4)
        base = m.ModelParams(climate_bond_albedo_sigma=0., climate_ir_optical_depth_scatter_dex=0.,
                             basin_capacity_scatter_dex=0., climate_limit_cycle_policy='habitable')
        strict = copy.copy(base)
        strict.climate_limit_cycle_policy = 'uninhabitable'
        def viable(params):
            env = m._planet_environment_history(
                x, x, np.full(4, 1.55), np.zeros(4), np.zeros(4), np.full(4, 6.0), np.full(4, 2.), x,
                np.zeros(4), np.zeros(4), np.random.default_rng(3), params)
            return env['climate_proxy_viable'][:, env['ages'] >= 4.0]
        self.assertTrue(np.all(viable(base)))
        self.assertFalse(np.any(viable(strict)))


class SnowballLimitCycles(unittest.TestCase):
    """Ice-albedo hysteresis decides whether outer-HZ worlds can thaw."""

    def state(self, flux, teff=5772., q=1.0, **kw):
        p = m.ModelParams(**kw)
        tb = m._reference_background_temperature_k(np.array([flux]), p)
        k = m._co2_quadratic_coefficient(np.array([teff]), p)
        reg = m._carbon_cycle_0d_equilibrium(tb, np.array([q]), np.array([.3]), p, quadratic_k=k)[2]
        frac, locked, _ = m._limit_cycle_state(tb, np.array([q]), np.array([.3]), np.array([p.climate_bond_albedo]),
                                               p, k, reg, ice_albedo=m._snowball_albedo(np.array([teff]), p))
        return bool(reg[0]), float(frac[0]), bool(locked[0])

    def test_no_hysteresis_limit_is_outgassing_over_weathering(self):
        p = m.ModelParams(climate_ice_albedo=0.30, climate_ice_albedo_cool_star=0.30)
        tb = m._reference_background_temperature_k(np.array([0.58]), p)
        k = m._co2_quadratic_coefficient(np.array([5772.]), p)
        reg = m._carbon_cycle_0d_equilibrium(tb, np.array([1.]), np.array([.3]), p, quadratic_k=k)[2]
        frac, locked, _ = m._limit_cycle_state(tb, np.array([1.]), np.array([.3]), np.array([.3]), p, k, reg,
                                               ice_albedo=np.array([0.30]))
        self.assertTrue(reg[0]); self.assertFalse(locked[0])
        self.assertTrue(0.0 < frac[0] < 1.0)

    def test_snowball_phase_length_follows_the_co2_supply(self):
        out = {}
        for supply in (60.0, 120.0):
            p = m.ModelParams(climate_co2_outgassing_bar_gyr=supply)
            tb = m._reference_background_temperature_k(np.array([0.60, 0.45, 1.0]), p)
            k = m._co2_quadratic_coefficient(np.full(3, 4500.), p)
            q = np.ones(3)
            reg = m._carbon_cycle_0d_equilibrium(tb, q, np.full(3, .3), p, quadratic_k=k)[2]
            out[supply] = m._limit_cycle_state(tb, q, np.full(3, .3), np.full(3, p.climate_bond_albedo), p, k, reg,
                                               ice_albedo=m._snowball_albedo(np.full(3, 4500.), p),
                                               with_duration=True)
        frac, locked, _, snow = out[60.0]
        self.assertTrue(np.isfinite(snow[0]) and snow[0] > 0.0)
        self.assertAlmostEqual(float(out[120.0][3][0]), float(snow[0]) / 2.0, places=9)
        self.assertEqual(float(snow[2]), 0.0)  # warm-stable world has no snowball phase

    def test_warm_time_clock_stretches_evolution_exactly(self):
        # Stretching every stage by s over a window W must equal the
        # unstretched process over W/s, including under importance sampling.
        p = m.ModelParams(evolution_clock_model='hard_steps', tau_step_mu=3.0, tau_step_sigma=1.5,
                          min_step_duration=0.05)
        n, window, s = 200000, 6.0, 2.5
        ones = np.ones(n)
        res_s = m._evolve_life_trajectory_fast(np.full(n, window), ones, np.random.default_rng(5), p,
                                               life_probability_arr=ones, clock_stretch=np.full(n, s))
        res_u = m._evolve_life_trajectory_fast(np.full(n, window / s), ones, np.random.default_rng(6), p,
                                               life_probability_arr=ones)

        def weighted(res):
            w = res.importance_weight
            done = np.isfinite(res.first_ceti_time)
            return float(np.sum(w[done]) / n), float(np.sum((w * np.nan_to_num(res.first_ceti_time))[done]) / max(np.sum(w[done]), 1e-300))

        p_s, t_s = weighted(res_s)
        p_u, t_u = weighted(res_u)
        self.assertGreater(p_u, 0.0)
        self.assertAlmostEqual(p_s / p_u, 1.0, delta=0.05)
        self.assertAlmostEqual(t_s / (s * t_u), 1.0, delta=0.03)

    def test_sunlike_outer_hz_locks_unless_outgassing_is_high(self):
        reg, frac, locked = self.state(0.45)
        self.assertTrue(reg and locked)
        reg3, _, locked3 = self.state(0.55, q=3.0)
        self.assertFalse(locked3)
        self.assertFalse(self.state(0.80)[0])

    def test_cool_star_ice_is_darker_so_fewer_planets_lock(self):
        s_out = float(m._kopparapu_flux(np.array([3300.]), m._KOPPARAPU_MAX_GREENHOUSE)[0])
        self.assertFalse(self.state(1.3 * s_out, teff=3300.)[2])
        self.assertTrue(self.state(1.3 * 0.356, teff=5772.)[2])
        self.assertLess(float(m._snowball_albedo(np.array([3300.]), m.ModelParams())[0]), 0.45)

    def test_duty_cycle_policy_excludes_locked_outer_planets(self):
        x = np.ones(4)
        p = m.ModelParams(climate_bond_albedo_sigma=0., climate_ir_optical_depth_scatter_dex=0.,
                          basin_capacity_scatter_dex=0.)
        env = m._planet_environment_history(
            x, x, np.full(4, 1.55), np.zeros(4), np.zeros(4), np.full(4, 6.0), np.full(4, 2.), x,
            np.zeros(4), np.zeros(4), np.random.default_rng(3), p)
        self.assertGreater(env['carbon_cycle_snowball_locked_planets'], 0)
        self.assertFalse(np.any(env['climate_proxy_viable'][:, env['ages'] >= 4.0]))


class MDwarfHazards(unittest.TestCase):

    def test_tidal_locking_times(self):
        p = m.ModelParams()
        self.assertGreater(float(m._tidal_lock_time_gyr(np.array([1.]), np.array([1.]), np.array([1.]), p)[0]), 50.)
        self.assertLess(float(m._tidal_lock_time_gyr(np.array([.3]), np.array([1.]), np.array([.14]), p)[0]), 0.1)

    def test_locked_thin_atmosphere_collapses(self):
        ms = np.full(3, .3); mp = np.ones(3); lum = float(m._pms_luminosity(np.array([.3]), np.array([5.]), np.array([0.]))[0])
        a = np.full(3, math.sqrt(lum / 0.7))
        # CO2-free grey climate isolates the collapse test from carbon-cycle CO2.
        p = m.ModelParams(stellar_wind_escape_exponent=0., atmosphere_escape_hydro_threshold_xuv=1000.,
                          atmosphere_initial_bar=0.07, atmosphere_mantle_inventory_bar=0.,
                          atmosphere_outgassing_rate_gyr=0., atmosphere_escape_bar_gyr=0.,
                          climate_model='grey_energy_balance')
        env = m._planet_environment_history(ms, mp, a, np.zeros(3), np.full(3, .3), np.full(3, 8.), np.full(3, 2.),
                                            np.ones(3), np.zeros(3), np.zeros(3), np.random.default_rng(2), p)
        self.assertGreater(env['tidal_collapse_planets'], 0)
        free = copy.copy(p); free.tidal_locking = False
        env2 = m._planet_environment_history(ms, mp, a, np.zeros(3), np.full(3, .3), np.full(3, 8.), np.full(3, 2.),
                                             np.ones(3), np.zeros(3), np.zeros(3), np.random.default_rng(2), free)
        self.assertEqual(env2['tidal_collapse_planets'], 0)

    def test_wind_pressure_and_earth_consistent_escape(self):
        p = m.ModelParams()
        self.assertAlmostEqual(float(m._stellar_wind_pressure_ratio(np.array([1.]), np.array([m.SUN_PRESENT_AGE_GYR]),
                                                                    np.array([0.]), np.array([1.]), p)[0]), 1.0, places=6)
        self.assertGreater(float(m._stellar_wind_pressure_ratio(np.array([.3]), np.array([.5]), np.array([0.]),
                                                                np.array([.14]), p)[0]), 50.)
        floor = m._earth_consistent_escape_threshold()
        self.assertTrue(90. < floor < 150.)
        self.assertGreaterEqual(p.atmosphere_escape_hydro_threshold_xuv, floor)
        rng = np.random.default_rng(4)
        for _ in range(50):
            q = m.sample_uncertain_params(m.ModelParams(uncertainty_prior_mode='broad_epistemic'), rng=rng)
            self.assertGreaterEqual(q.atmosphere_escape_hydro_threshold_xuv, floor - 1e-9)

    def test_uv_par_and_metallicity_factors(self):
        p = m.ModelParams()
        uv = m._cool_star_uv_life_factor(np.array([3000., 4000., 5772.]), p)
        self.assertAlmostEqual(float(uv[0]), p.abiogenesis_cool_star_uv_factor)
        self.assertAlmostEqual(float(uv[2]), 1.0)
        par = m._par_photon_ratio(np.array([3300., 5772.]), np.ones(2))
        self.assertLess(float(par[0]), 0.5); self.assertAlmostEqual(float(par[1]), 1.0, places=3)
        z = m._rocky_metallicity_factor(np.array([-1.5, 0.0, 1.0]), p)
        self.assertLess(float(z[0]), 0.5); self.assertAlmostEqual(float(z[1]), 1.0)
        self.assertLessEqual(float(z[2]), p.rocky_occurrence_feh_max_factor)


class HabitabilityContinuityAndLabels(unittest.TestCase):

    def test_short_survivable_gap_is_bridged_but_not_dry_or_long_ones(self):
        ages = np.arange(10) * 0.05
        valid = np.array([[1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
                          [1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
                          [1, 1, 0, 0, 0, 0, 1, 1, 1, 1]], dtype=bool)
        survivable = np.ones_like(valid); survivable[1, 2] = False
        out, count = m._bridge_survivable_gaps(valid, survivable, ages, 0.1)
        self.assertTrue(out[0].all())
        self.assertFalse(out[1, 2])
        self.assertFalse(out[2, 3])
        self.assertEqual(count, 1)

    def test_no_background_gas_escape_during_steam_phase(self):
        # Inside the runaway limit the XUV energy goes to H/O escape (PMS water
        # model); background gas must not be stripped with the same energy.
        p = m.ModelParams()
        ms, a = np.array([0.3, 0.3]), np.array([0.02, 0.15])
        out = m._planet_environment_history(
            ms, np.ones(2), a, np.zeros(2), np.zeros(2), np.full(2, 0.6), np.ones(2), np.ones(2),
            np.zeros(2), np.zeros(2), np.random.default_rng(3), p)
        steam = m._kopparapu_runaway_flux(m._pms_teff(ms, np.full(2, 0.3), np.zeros(2)), np.ones(2))
        flux = m._pms_luminosity(ms, np.full(2, 0.3), np.zeros(2)) / a ** 2
        self.assertTrue(flux[0] > steam[0] and flux[1] < steam[1])
        self.assertGreater(float(out['background_pressure'][0, 6]), 0.9)
        self.assertLess(float(out['background_pressure'][1, 6]), float(out['background_pressure'][0, 6]))

    def test_gap_bridging_with_non_viable_record_edges(self):
        # Real planets start non-viable (before HZ entry) and often end so.
        ages = np.arange(12) * 0.05
        valid = np.array([[0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0],
                          [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]], dtype=bool)
        survivable = np.ones_like(valid)
        out, count = m._bridge_survivable_gaps(valid, survivable, ages, 0.1)
        self.assertTrue(out[0, 4] and out[0, 8])        # interior gaps bridged
        self.assertFalse(out[0, :2].any() or out[0, 10:].any())  # edges untouched
        np.testing.assert_array_equal(out[1], valid[1])  # nothing to bridge
        self.assertEqual(count, 1)

    def test_labels_follow_earth_chronology(self):
        self.assertNotIn('animal', m.HAB_LABELS['1'])
        self.assertIn('animal', m.HAB_LABELS['2'])
        self.assertEqual(m._extinction_complex_onset_steps(m.ModelParams()),
                         m._steps_required_for_hab_threshold(5, 2.0))


class ExtinctionsDoNotEraseInnovations(unittest.TestCase):
    """Review issue 2: collapses reset all steps; one obscure threshold dominated."""

    def ultra(self):
        p = m.apply_hypothesis_preset(m.ModelParams(), 'rare_earth_ultra_strict')
        p.evolution_clock_model = 'hybrid'
        return p

    @staticmethod
    def p_intelligence(params, n=20000, seed=11):
        res = m._evolve_life_trajectory_extinction(
            np.full(n, 12.0), np.full(n, m.R_SUN), np.random.default_rng(seed), params,
            life_probability_arr=np.ones(n))
        return float(np.mean(np.isfinite(res.first_ceti_time)))

    def test_rollback_target(self):
        p = m.ModelParams()
        np.testing.assert_array_equal(m._collapse_rollback_target(np.array([0, 1, 2, 3, 4]), p), [0, 1, 2, 2, 3])
        p.extinction_reset_mode = 'full_reset'
        np.testing.assert_array_equal(m._collapse_rollback_target(np.array([0, 1, 2, 3, 4]), p), [0, 0, 0, 0, 0])

    def test_phanerozoic_rates_start_at_the_animal_grade_stage(self):
        self.assertEqual(m._extinction_complex_onset_steps(m.ModelParams()), 4)
        self.assertEqual(m._extinction_complex_onset_steps(m.ModelParams(n_steps=8)), 7)

    def test_reset_threshold_no_longer_dominates(self):
        p = self.ultra()
        hi = self.p_intelligence(p)
        p_low = copy.copy(p); p_low.biodiv_reset_threshold = 0.005
        lo = self.p_intelligence(p_low)
        self.assertLess(abs(hi - lo) / max(hi, lo), 0.10)
        legacy = copy.copy(p); legacy.extinction_reset_mode = 'full_reset'; legacy.extinction_complex_onset_steps = 2
        legacy_low = copy.copy(legacy); legacy_low.biodiv_reset_threshold = 0.005
        self.assertGreater(self.p_intelligence(legacy_low) / self.p_intelligence(legacy), 2.0)

    def test_serial_reference_uses_same_rollback(self):
        p = self.ultra()
        p.galactic_hazard_time_dependence = False
        rng = np.random.default_rng(4)
        serial = np.mean([m._evolve_life(12.0, m.R_SUN, rng, p)[0] >= 4.0 for _ in range(3000)])
        p.f_life = 1.0
        rng2 = np.random.default_rng(5)
        serial_all = np.mean([m._evolve_life(12.0, m.R_SUN, rng2, p)[0] >= 4.0 for _ in range(3000)])
        self.assertGreater(serial_all, 0.8)
        self.assertLessEqual(serial, serial_all + 0.05)

    def test_radiation_speedup_shortens_evolution(self):
        p = self.ultra()
        slow = m._evolve_life_trajectory_extinction(np.full(20000, 12.), np.full(20000, m.R_SUN),
                                                    np.random.default_rng(9), p, life_probability_arr=np.ones(20000))
        fast_p = copy.copy(p); fast_p.extinction_radiation_speedup = 0.5
        fast = m._evolve_life_trajectory_extinction(np.full(20000, 12.), np.full(20000, m.R_SUN),
                                                    np.random.default_rng(9), fast_p, life_probability_arr=np.ones(20000))
        self.assertLess(np.nanmedian(fast.first_ceti_time), np.nanmedian(slow.first_ceti_time))


class EpistemicOuterLoop(unittest.TestCase):
    """Review issues 3 and 'what I'd change': sample biology over decades."""

    def test_broad_prior_spans_hard_and_easy_regimes(self):
        base = m.ModelParams(uncertainty_prior_mode='broad_epistemic')
        rng = np.random.default_rng(1)
        draws = [m.sample_uncertain_params(base, rng=rng) for _ in range(400)]
        taus = np.array([d.tau_step_mu for d in draws])
        lives = np.array([d.f_life for d in draws])
        self.assertLess(taus.min(), 0.6); self.assertGreater(taus.max(), 50.)
        self.assertLess(lives.min(), 1e-3); self.assertGreater(lives.max(), 0.3)
        self.assertEqual({d.extinction_reset_mode for d in draws}, {'rollback', 'full_reset'})
        self.assertGreater(np.ptp(np.log10([d.biodiv_reset_threshold for d in draws])), 1.0)
        self.assertGreater(np.ptp(np.log10([d.t_civ_mean for d in draws])), 1.0)

    def test_narrow_prior_now_varies_reset_threshold_and_escape_threshold(self):
        rng = np.random.default_rng(2)
        draws = [m.sample_uncertain_params(m.ModelParams(), rng=rng) for _ in range(50)]
        self.assertGreater(np.std([d.biodiv_reset_threshold for d in draws]), 0.)
        self.assertGreater(np.std([d.atmosphere_escape_hydro_threshold_xuv for d in draws]), 0.)

    def test_variance_attribution_finds_the_driver(self):
        rng = np.random.default_rng(3)
        exps = []
        for i in range(40):
            tau = float(10 ** rng.uniform(-0.5, 2))
            noise = float(rng.uniform(0.5, 2.0))
            value = 1e6 * tau ** -3 * noise
            params = dict(m.asdict(m.ModelParams()), tau_step_mu=tau, recovery_rate=100. * noise)
            exps.append(dict(label='x', n_intel=np.array([value]), n_alive=np.array([value * 1e-4]), params=params))
        att = m._variance_attribution(exps)
        self.assertEqual(att['n_intel']['ranking'][0]['input'], 'tau_step_mu')
        self.assertGreater(att['n_intel']['ranking'][0]['first_order_share'], 0.7)
        self.assertLess(att['n_intel']['ranking'][0]['spearman_rho'], -0.9)


class EarthHistoryAndPresets(unittest.TestCase):
    """Review issue 4: report Earth's likelihood; fix the preset ordering."""

    def test_rare_earth_f_life_is_monotone_in_strictness(self):
        f = [m.apply_hypothesis_preset(m.ModelParams(), h).f_life
             for h in ('rare_earth_strict', 'rare_earth_moderate', 'rare_earth_loose')]
        self.assertTrue(f[0] <= f[1] <= f[2], f)

    def test_earth_history_diagnostic(self):
        p = m.ModelParams(f_life=0.5)
        d = m.earth_history_diagnostic(p, n=4000)
        self.assertAlmostEqual(d['p_origin_within_0p5_gyr'], 1 - 0.5 ** (0.5 / 4.5), places=12)
        for key in ('p_intelligence_by_earth_age_given_earth_origin', 'earth_timing_quantile', 'p_earth_like_history'):
            self.assertTrue(0.0 <= d[key] <= 1.0, key)
        self.assertLessEqual(d['p_intelligence_by_earth_age_given_earth_origin'],
                             d['p_intelligence_within_window_given_earth_origin'])
        hard = copy.copy(p); hard.evolution_clock_model = 'hard_steps'; hard.tau_step_mu = 3.0
        easy = copy.copy(p); easy.evolution_clock_model = 'hard_steps'; easy.tau_step_mu = 0.3
        dh = m.earth_history_diagnostic(hard, n=8000)
        de = m.earth_history_diagnostic(easy, n=8000)
        # Carter regime: success is rare and, given success, Earth's timing is
        # typical (~(4/5)^5); easy steps make Earth atypically late (q -> 1).
        self.assertLess(dh['p_intelligence_by_earth_age_given_earth_origin'], 0.05)
        self.assertGreater(de['p_intelligence_by_earth_age_given_earth_origin'], 0.9)
        self.assertLess(dh['earth_timing_quantile'], 0.6)
        self.assertGreater(de['earth_timing_quantile'], 0.95)


class EscapeAndGeophysics(unittest.TestCase):
    """Review issue 6 and smaller items."""

    def test_present_earth_escape_is_kg_per_second_scale(self):
        p = m.ModelParams()
        bar_kg = 4 * math.pi * m.R_EARTH_M ** 2 * 1e5 / 9.80665
        xe = m._present_earth_xuv_w_m2()
        rate = float(m._bulk_atmosphere_escape_rate_bar_gyr(np.array([xe]), np.array([1.]), p)[0])
        self.assertAlmostEqual(rate * bar_kg / m.GYR_S, 1.0, delta=0.05)
        legacy = m.ModelParams(atmosphere_escape_model='illustrative_power_law')
        old = float(m._bulk_atmosphere_escape_rate_bar_gyr(np.array([xe]), np.array([1.]), legacy)[0])
        self.assertGreater(old * bar_kg / m.GYR_S, 30.)

    def test_hydrodynamic_term_only_above_threshold(self):
        p = m.ModelParams()
        xe = m._present_earth_xuv_w_m2()
        below = m._bulk_atmosphere_escape_rate_bar_gyr(np.array([0.9 * p.atmosphere_escape_hydro_threshold_xuv * xe]), np.array([1.]), p)
        above = m._bulk_atmosphere_escape_rate_bar_gyr(np.array([2.0 * p.atmosphere_escape_hydro_threshold_xuv * xe]), np.array([1.]), p)
        self.assertLess(float(below[0]), 5.)
        self.assertGreater(float(above[0]), 100.)

    def test_radiogenic_budget_depends_on_formation_epoch(self):
        p = m.ModelParams()
        f = m._radiogenic_formation_factors(np.array([3.0, m.T_NOW - m.SUN_PRESENT_AGE_GYR, m.T_NOW]), p)
        np.testing.assert_allclose(f[1], 1.0, atol=1e-6)
        h = m._radiogenic_heat_ratio(np.full(3, m.SUN_PRESENT_AGE_GYR), f)
        self.assertGreater(h[0], h[1]); self.assertGreater(h[1], h[2])
        self.assertAlmostEqual(float(m._radiogenic_heat_ratio(np.array([m.SUN_PRESENT_AGE_GYR]))[0]), 1.0, places=12)

    def test_water_cycling_exposes_land_on_overfull_planets(self):
        x = np.ones(20)
        def final_land(kappa):
            p = m.ModelParams(climate_bond_albedo_sigma=0., climate_ir_optical_depth_scatter_dex=0.,
                              basin_capacity_scatter_dex=0., water_sea_level_feedback_exponent=kappa)
            env = m._planet_environment_history(
                x, x, x, np.zeros(20), np.zeros(20), np.full(20, 4.55), np.full(20, 3.), np.full(20, 1.5),
                np.zeros(20), np.zeros(20), np.random.default_rng(8), p)
            return float(np.median(env['land'][:, 0])), float(np.median(env['land'][:, -1]))
        start, with_feedback = final_land(1.0)
        _, without = final_land(0.0)
        self.assertLess(start, 0.05)
        self.assertGreater(with_feedback, 0.10)
        self.assertGreater(with_feedback, without)

    def test_radial_migration_matches_frankel_2018(self):
        self.assertAlmostEqual(m.ModelParams().radial_migration_sigma_kpc_sqrt_gyr * math.sqrt(8.0), 3.6, delta=0.05)

    def test_new_defaults_validate(self):
        m.validate_params(m.ModelParams())
        m.validate_params(m.ModelParams(uncertainty_prior_mode='broad_epistemic'))
        with self.assertRaises(ValueError):
            m.validate_params(m.ModelParams(extinction_radiation_speedup=2.0))


def _gamma_cdf(x, k, theta):
    if x <= 0:
        return 0.0
    y = x / theta
    return 1.0 - sum(math.exp(-y) * y ** j / math.factorial(j) for j in range(k))


class RareEventImportanceSampling(unittest.TestCase):
    """Low-resolution floor: rare outcomes must be resolved, and unbiased."""

    @staticmethod
    def estimate(fn, params, n, tau, seed, life=1.0):
        res = fn(np.full(n, tau), np.full(n, m.R_SUN), np.random.default_rng(seed), params,
                 life_probability_arr=np.full(n, life))
        w = np.ones(n) if res.importance_weight is None else res.importance_weight
        hit = np.isfinite(res.first_ceti_time)
        return float(np.sum(w * hit) / n), float(np.std(w * hit, ddof=1) / math.sqrt(n)), int(hit.sum()), res, w

    def test_hard_steps_match_exact_gamma_tail(self):
        for mu, tau in ((10.0, 5.0), (30.0, 5.0), (100.0, 8.0)):
            p = m.ModelParams(evolution_clock_model='hard_steps', tau_step_mu=mu, extinction_rate_earth=0.0)
            exact = _gamma_cdf(tau - p.n_steps * p.min_step_duration, p.n_steps, mu - p.min_step_duration)
            est, se, hits, _, w = self.estimate(m._evolve_life_trajectory_fast, p, 20000, tau, 1)
            self.assertGreater(hits, 1000)
            self.assertLess(abs(est - exact), 4 * se + 1e-3 * exact, (mu, est, exact))
            self.assertLessEqual(float(w.max()), 2.0 + 1e-9)
            off = copy.copy(p); off.importance_sampling = False
            if exact < 1e-6:
                self.assertEqual(self.estimate(m._evolve_life_trajectory_fast, off, 20000, tau, 1)[2], 0)

    def test_rare_life_origin_is_unbiased(self):
        p = m.apply_hypothesis_preset(m.ModelParams(), 'rare_earth_ultra_strict'); p.evolution_clock_model = 'hybrid'
        given_life, se_full, *_ = self.estimate(m._evolve_life_trajectory_extinction, p, 30000, 12.0, 2, life=1.0)
        est, se, hits, _, w = self.estimate(m._evolve_life_trajectory_extinction, p, 30000, 12.0, 3, life=1e-4)
        self.assertGreater(hits, 5000)
        self.assertLess(abs(est - 1e-4 * given_life), 5 * math.hypot(se, 1e-4 * se_full))
        self.assertLessEqual(float(w.max()), 2.0 + 1e-9)

    def test_extinction_solver_agrees_with_plain_sampling(self):
        p = m.apply_hypothesis_preset(m.ModelParams(), 'rare_earth_ultra_strict')
        p.evolution_clock_model = 'hard_steps'; p.tau_step_mu = 8.0
        est, se, _, res, w = self.estimate(m._evolve_life_trajectory_extinction, p, 30000, 10.0, 4)
        off = copy.copy(p); off.importance_sampling = False
        est0, se0, _, res0, _ = self.estimate(m._evolve_life_trajectory_extinction, off, 60000, 10.0, 5)
        self.assertLess(abs(est - est0), 4 * math.hypot(se, se0))
        for state in (0.0, 0.5, 1.0, 2.0):
            weighted = float(np.sum(w[res.hab_horizon == state]) / len(w))
            plain = float(np.mean(res0.hab_horizon == state))
            self.assertLess(abs(weighted - plain), 0.015, state)

    def test_disabled_sampler_reproduces_plain_model(self):
        p = m.ModelParams(evolution_clock_model='hard_steps', tau_step_mu=1.0, importance_sampling=False)
        a = m._evolve_life_trajectory_extinction(np.full(500, 9.), np.full(500, m.R_SUN), np.random.default_rng(6), p,
                                                 life_probability_arr=np.full(500, 0.3))
        self.assertTrue(np.all(a.importance_weight == 1.0))
        # Common regimes (p above the floor, ample time) are not reweighted at all.
        q = m.ModelParams(evolution_clock_model='hard_steps', tau_step_mu=1.0)
        b = m._evolve_life_trajectory_extinction(np.full(500, 9.), np.full(500, m.R_SUN), np.random.default_rng(6), q,
                                                 life_probability_arr=np.full(500, 0.6))
        self.assertTrue(np.all(b.importance_weight == 1.0))

    def test_weighted_accounting_uses_history_weights(self):
        result = m.MCRResult()
        p = m.ModelParams()
        first = np.array([1.0, 2.0, np.nan])
        start = np.array([10.0, 10.0, 10.0])
        m._account_civilisations_weighted(result, first, start, np.full(3, 8.), np.zeros(3), np.zeros(3),
                                          np.full(3, 20.), 5.0, np.random.default_rng(1), p,
                                          {"last_past_death": -np.inf, "first_future_birth": np.inf},
                                          importance=np.array([0.1, 0.3, 2.0]))
        self.assertAlmostEqual(result.n_ever, 5.0 * 0.4)
        self.assertAlmostEqual(result.n_intelligent, 5.0 * 0.4)


if __name__ == '__main__':
    unittest.main()
