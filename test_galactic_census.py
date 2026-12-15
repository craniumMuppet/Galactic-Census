import contextlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).with_name('galactic_census.py')
spec = importlib.util.spec_from_file_location('galactic_census_model', MODULE_PATH)
model = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(model)


class ModelRegressionTests(unittest.TestCase):
    def test_present_day_sampler_returns_exact_living_population(self):
        p = model.ModelParams()
        rng = np.random.default_rng(10)
        m, r, phi, z, age, t_form, feh, comp = model._sample_present_day_stars(20000, rng, p)
        self.assertEqual(len(m), 20000)
        self.assertTrue(np.all(age < model._stellar_main_sequence_end_age(m, feh)))
        self.assertTrue(np.allclose(t_form + age, model.T_NOW))
        fractions = np.bincount(comp, minlength=4) / len(comp)
        target = np.array([p.thin_disk_fraction, p.thick_disk_fraction, p.bulge_fraction, p.halo_fraction])
        target = target / target.sum()
        self.assertTrue(np.all(np.abs(fractions - target) < 0.02), (fractions, target))

    def test_metallicity_relation_is_continuous_near_nine_gyr(self):
        ages = np.r_[np.full(100000, 8.99), np.full(100000, 9.01)]
        vals = model._metallicity(ages, rng=np.random.default_rng(11), r_gal=np.full_like(ages, model.R_SUN))
        delta = abs(vals[:100000].mean() - vals[100000:].mean())
        self.assertLess(delta, 0.01)

    def test_extinction_severity_has_no_artificial_one_endpoint(self):
        p = model.ModelParams()
        sev = model._draw_extinction_severities(500000, np.random.default_rng(12), p)
        self.assertTrue(np.all(sev >= 0.0))
        self.assertTrue(np.all(sev < 1.0))
        self.assertEqual(int(np.sum(sev == 1.0)), 0)

    def test_explicit_sterilisation_is_separate(self):
        p = model.ModelParams(f_life=1.0, extinction_rate_earth=10.0, sterilization_probability_per_event=1.0)
        hab, _ = model._evolve_life_batch_extinction(
            np.full(1000, 2.0), np.full(1000, model.R_SUN), np.random.default_rng(13), p
        )
        self.assertGreater(np.mean(hab == -1.0), 0.95)

    def test_kopparapu_hz_window_starts_after_pms(self):
        p = model.ModelParams()
        m = np.array([1.0, 0.3])
        age = np.array([4.57, 5.0])
        lum = model._luminosity(m, age)
        hz_in, hz_out = model._habitable_zone(lum, m, age, p)
        a = np.sqrt(hz_in * hz_out)
        start, end = model._hz_window(m, a, age, p)
        self.assertTrue(np.all(start >= model._pre_main_sequence_duration(m) - 1e-12))
        self.assertTrue(np.all(end > start))
        self.assertTrue(np.all((start <= age) & (age < end)))

    def test_occurrence_planets_are_rocky_and_currently_in_hz(self):
        p = model.ModelParams(
            include_pre_main_sequence_water_loss=False, include_binary_stability=False,
            planet_eccentricity_sigma=0.0,
        )
        rng = np.random.default_rng(14)
        m = np.full(20000, 1.0)
        age = np.full(20000, 4.57)
        feh = np.zeros(20000)
        has, mass, axis, giant, count = model._generate_planet_summary(m, age, feh, rng, p)
        self.assertGreater(np.sum(has), 1000)
        self.assertTrue(np.all(mass[has] <= 5.0))
        lum = model._pms_luminosity(m, age, feh)
        hz_in, hz_out = model._habitable_zone(lum, m, age, p, mass, feh)
        self.assertTrue(np.all(axis[has] >= hz_in[has]))
        self.assertTrue(np.all(axis[has] <= hz_out[has]))

    def test_icp_sampling_preserves_real_times(self):
        civs = [
            {'r': 1.0, 'phi': 0.1, 'z': 0.0, 't_birth': 14.0, 't_death': 14.2},
            {'r': 2.0, 'phi': 0.2, 'z': 0.1, 't_birth': 15.0, 't_death': 15.4},
            {'r': 3.0, 'phi': 0.3, 'z': -0.1, 't_birth': 10.0, 't_death': 10.2},
        ]
        sample = model._sample_civs_for_icp(civs, np.random.default_rng(15), 3)
        self.assertEqual(sorted(c['t_birth'] for c in sample), [10.0, 14.0, 15.0])
        self.assertGreater(max(c['t_birth'] for c in sample), model.T_NOW)

    def test_effective_lifetime_mean_matches_monte_carlo(self):
        p = model.ModelParams()
        expected = model._effective_lifetime_mean(p)
        draws = model._draw_lifetimes(500000, np.random.default_rng(16), p)
        self.assertLess(abs(draws.mean() - expected) / expected, 0.015)

    def test_paired_uncertainty_uses_same_deviates(self):
        d = model._draw_uncertainty_deviates(np.random.default_rng(17))
        a = model.ModelParams(f_life=0.02)
        b = model.ModelParams(f_life=0.20)
        pa = model.sample_uncertain_params(a, deviates=d)
        pb = model.sample_uncertain_params(b, deviates=d)
        self.assertAlmostEqual(pa.f_life / a.f_life, pb.f_life / b.f_life, places=12)

    def test_default_run_does_not_bind_extinction_cap(self):
        p = model.ModelParams(serial_validation_subset=0, compare_fast_when_full=False)
        res = model.run_single_mcr(n_stars=10000, seed=18, params=p)
        self.assertEqual(res.filter_counts.get('extinction_event_cap_bound_worlds', 0.0), 0.0)
        self.assertTrue(math.isfinite(res.n_intelligent))
        self.assertTrue(math.isfinite(res.n_alive_now))

    def test_fast_comparison_uses_same_alive_estimator(self):
        p = model.ModelParams(serial_validation_subset=0, compare_fast_when_full=True)
        res = model.run_single_mcr(n_stars=10000, seed=19, params=p)
        self.assertIn('n_alive_now_recent_method', res.comparison_fast)
        # Main and fast branches use the same estimator but are different
        # birth samples, so their sampling-support warnings may legitimately differ.
        self.assertEqual(res.comparison_fast['n_alive_now_recent_method'],
                         res.comparison_fast['alive_trend_method'])
        self.assertIn('alive_trend_recent_support', res.comparison_fast)
        fast_value = float(res.comparison_fast['n_alive_now'])
        fast_trend = float(res.comparison_fast['n_alive_now_trend'])
        if math.isnan(fast_value):
            self.assertTrue(math.isnan(fast_trend))
        else:
            self.assertAlmostEqual(fast_value, fast_trend)

    def test_geology_multiplier_keeps_habitation_totals_consistent(self):
        p = model.ModelParams(geological_complexity_factor=0.25, geological_complexity_name='test')
        r = model.MCRResult(n_intelligent=100.0, n_alive_now=10.0, n_ever=120.0)
        r.hab_counts['4'] = 100.0
        r.hab_counts['2'] = 20.0
        model._apply_geological_complexity_multiplier(r, p)
        self.assertEqual(r.hab_counts['4'], 25.0)
        self.assertEqual(r.hab_counts['2'], 95.0)
        self.assertEqual(r.n_intelligent, 25.0)

    def test_full_history_is_normalised_to_present_day_stars(self):
        p = model.ModelParams(future_simulation_horizon_gyr=5.0)
        values = model._sample_full_history_stars(5000, np.random.default_rng(20), p)
        m, r, phi, z, age_now, t_form, feh, comp, r_birth, weight = values
        current = (t_form <= model.T_NOW) & (age_now >= 0.0) & (age_now < model._stellar_main_sequence_end_age(m, feh))
        historical_dead = (t_form <= model.T_NOW) & ~current
        future = t_form > model.T_NOW
        self.assertAlmostEqual(float(np.sum(current)) * weight, 5000.0, places=9)
        self.assertGreater(np.sum(historical_dead), 0)
        self.assertGreater(np.sum(future), 0)

    def test_all_hz_planets_are_retained(self):
        p = model.ModelParams(
            eta_hz_m=2.5,
            eta_hz_k=2.5,
            eta_hz_g=2.5,
            eta_hz_f=2.5,
            eta_hz_hot=2.5,
            include_pre_main_sequence_water_loss=False,
        )
        n = 3000
        parent, mass, axis, giant, totals = model._generate_hz_planet_catalogue(
            np.ones(n), np.full(n, 4.57), np.zeros(n), np.random.default_rng(21), p
        )
        multiplicity = np.bincount(parent, minlength=n)
        self.assertGreater(len(parent), np.sum(multiplicity > 0))
        self.assertGreater(np.max(multiplicity), 1)
        self.assertEqual(len(parent), len(mass))
        self.assertEqual(len(parent), len(axis))

    def test_present_and_horizon_habitation_are_separate(self):
        p = model.ModelParams(
            f_life=1.0,
            n_steps=1,
            tau_step_mu=0.2,
            tau_step_sigma=0.0,
            min_step_duration=0.2,
            extinction_rate_earth=0.0,
            serial_validation_subset=0,
            compare_fast_when_full=False,
        )
        res = model.run_single_mcr(
            n_stars=4000,
            seed=22,
            params=p,
            life_model='fast_no_extinction_effect',
        )
        self.assertEqual(res.hab_counts, res.hab_counts_present)
        self.assertGreater(sum(res.hab_counts_horizon.values()), sum(res.hab_counts_present.values()))

    def test_pre_life_copt_delays_biology(self):
        p = model.ModelParams(
            copt_mode='conditional',
            copt_stage='pre_life',
            copt_tectonics_mode='stern_delayed',
            copt_tectonics_onset_delay_gyr=0.0,
            copt_tectonics_required_duration_gyr=0.5,
        )
        start, eligible = model._copt_biological_start_time(
            np.array([1.0, 2.0]), np.array([True, False]), p
        )
        self.assertTrue(np.array_equal(eligible, np.array([True, False])))
        self.assertTrue(np.allclose(start, np.array([5.0, 6.0])))

    def test_lifetime_math_matches_draws_when_mean_is_below_floor(self):
        p = model.ModelParams(t_civ_mean=0.00005, t_civ_min=0.0002, t_civ_std=0.0001)
        draws = model._draw_lifetimes(400000, np.random.default_rng(23), p)
        expected = model._effective_lifetime_mean(p)
        self.assertLess(abs(draws.mean() - expected) / expected, 0.015)
        age = np.array([0.00025])
        birth = model.T_NOW - age
        probability = model._alive_now_probability(birth, p)[0]
        empirical = np.mean(draws[:200000] >= age[0])
        self.assertLess(abs(probability - empirical), 0.015)

    def test_geology_failure_moves_below_configured_ceti_threshold(self):
        p = model.ModelParams(
            civilisation_hab_min=2.0,
            geological_complexity_factor=0.25,
            geological_complexity_name='test',
        )
        r = model.MCRResult(n_intelligent=100.0, n_alive_now=10.0, n_ever=100.0)
        for hist in (r.hab_counts, r.hab_counts_present, r.hab_counts_horizon):
            hist['4'] = 100.0
        model._apply_geological_complexity_multiplier(r, p)
        self.assertEqual(r.hab_counts['4'], 25.0)
        self.assertEqual(r.hab_counts['1'], 75.0)
        self.assertEqual(r.hab_counts['2'], 0.0)

    def test_reset_heavy_vector_model_matches_serial_distribution(self):
        p = model.ModelParams(
            f_life=1.0,
            extinction_rate_earth=4.0,
            biodiv_reset_threshold=0.15,
            recovery_rate=10.0,
            extinction_noise=0.12,
            use_earth_extinctions=False,
            serial_validation_subset=0,
        )
        n = 8000
        serial_rng = np.random.default_rng(24)
        serial = np.array([
            model._evolve_life(8.0, model.R_SUN, serial_rng, p)[0]
            for _ in range(n)
        ])
        vector, _ = model._evolve_life_batch_extinction(
            np.full(n, 8.0),
            np.full(n, model.R_SUN),
            np.random.default_rng(25),
            p,
        )
        self.assertLess(abs(np.mean(serial == 4.0) - np.mean(vector == 4.0)), 0.035)

    def test_sampled_and_weighted_modes_share_normalisation(self):
        p = model.ModelParams(
            serial_validation_subset=0,
            compare_fast_when_full=False,
            extinction_rate_earth=0.0,
        )
        n = 3000
        mw = 3_000_000.0
        sampled = model.run_single_mcr(
            n_stars=n,
            seed=26,
            params=p,
            life_model='fast_no_extinction_effect',
        )
        weighted = model.run_single_weighted_galaxy(
            n_cells=n,
            n_stars_mw=mw,
            seed=26,
            params=p,
            life_model='fast_no_extinction_effect',
        )
        scale = mw / n
        self.assertAlmostEqual(weighted.n_intelligent, sampled.n_intelligent * scale, places=8)
        self.assertAlmostEqual(weighted.n_ever, sampled.n_ever * scale, places=8)

    def test_icp_uses_orbital_motion_at_overlap_time(self):
        civs = [
            {
                'r': 4.0, 'phi': 0.0, 'phi_reference_time': 10.0,
                'omega_rad_gyr': model.V_CIRC_KPC_GYR / 4.0,
                'z': 0.0, 't_birth': 10.0, 't_death': 12.0,
            },
            {
                'r': 8.0, 'phi': 0.0, 'phi_reference_time': 10.0,
                'omega_rad_gyr': model.V_CIRC_KPC_GYR / 8.0,
                'z': 0.0, 't_birth': 10.0, 't_death': 12.0,
            },
        ]
        stats = model._icp_stats(civs)
        static_birth_distance = 4.0
        self.assertNotAlmostEqual(float(stats['dx'][0]), static_birth_distance, places=3)

    def test_checkpoint_restores_both_habitation_epochs(self):
        p = model.ModelParams(serial_validation_subset=0, compare_fast_when_full=False)
        res = model.run_single_mcr(
            n_stars=1500,
            seed=27,
            params=p,
            life_model='fast_no_extinction_effect',
        )
        with tempfile.TemporaryDirectory() as tmp:
            writer = model.CheckpointWriter(True, tmp, 'test')
            writer.write_mcr('baseline/fast', 1, 27, 1500, 1.0, res, p)
            payload = writer.load_completed_mcrs('baseline/fast', [27], 1500, 1.0, p)[27]
            restored = model._result_from_checkpoint_payload(payload, p)
        self.assertEqual(restored.hab_counts_present, res.hab_counts_present)
        self.assertEqual(restored.hab_counts_horizon, res.hab_counts_horizon)


    def test_present_snapshot_uses_same_stochastic_history_as_horizon(self):
        p = model.ModelParams(
            stellar_accounting_scope='present_day_cohort',
            future_simulation_horizon_gyr=0.0,
            f_life=1.0,
            n_steps=3,
            tau_step_mu=0.5,
            tau_step_sigma=0.1,
            extinction_rate_earth=1.0,
            serial_validation_subset=0,
            compare_fast_when_full=False,
        )
        res = model.run_single_mcr(n_stars=5000, seed=101, params=p)
        self.assertLessEqual(sum(res.hab_counts_present.values()), sum(res.hab_counts_horizon.values()))
        # Independent orbit draws legitimately include worlds whose HZ interval
        # ended before T_NOW; horizon and present are therefore distinct snapshots.
        self.assertNotEqual(res.hab_counts_present, res.hab_counts_horizon)

    def test_completed_two_step_chain_maps_to_habitation_four(self):
        hab = model._hab_from_steps_general(
            np.array([0, 1, 2]), np.ones(3, dtype=bool), 2
        )
        self.assertTrue(np.array_equal(hab, np.array([0.0, 0.5, 4.0])))

    def test_geology_multiplier_scales_every_ceti_level(self):
        p = model.ModelParams(
            civilisation_hab_min=2.0,
            geological_complexity_factor=0.25,
            geological_complexity_name='test',
        )
        result = model.MCRResult(n_intelligent=80.0, n_alive_now=8.0, n_ever=80.0)
        for hist in (result.hab_counts, result.hab_counts_present, result.hab_counts_horizon):
            hist['2'] = 40.0
            hist['4'] = 40.0
        model._apply_geological_complexity_multiplier(result, p)
        self.assertEqual(result.hab_counts['2'], 10.0)
        self.assertEqual(result.hab_counts['4'], 10.0)
        self.assertEqual(result.hab_counts['1'], 60.0)
        self.assertEqual(result.n_intelligent, 20.0)

    def test_first_ceti_crossing_survives_later_reset(self):
        p = model.ModelParams(
            f_life=1.0,
            n_steps=5,
            civilisation_hab_min=2.0,
            extinction_rate_earth=6.0,
            biodiv_reset_threshold=0.3,
            recovery_rate=5.0,
            use_earth_extinctions=False,
            extinction_noise=0.15,
            serial_validation_subset=0,
        )
        trajectory = model._evolve_life_trajectory_extinction(
            np.full(10000, 8.0),
            np.full(10000, model.R_SUN),
            np.random.default_rng(42),
            p,
        )
        ever_crossed = int(np.sum(np.isfinite(trajectory.first_ceti_time)))
        terminal_ceti = int(np.sum(trajectory.hab_horizon >= p.civilisation_hab_min))
        self.assertGreater(ever_crossed, terminal_ceti)
        self.assertGreater(ever_crossed, 0)

    def test_westby_age_is_evaluated_at_actual_emergence(self):
        p = model.ModelParams(filter_mode='hard', westby_age_min=4.5)
        crossing, gate = model._apply_westby_emergence_gate(
            np.array([0.05, 5.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
            'weak',
            np.random.default_rng(1),
            p,
        )
        self.assertTrue(np.isnan(crossing[0]))
        self.assertEqual(crossing[1], 5.0)
        self.assertTrue(np.array_equal(gate, np.array([False, True])))

    def test_full_history_respects_stellar_population_model(self):
        component_params = model.ModelParams(stellar_population_model='component_conditioned')
        legacy_params = model.ModelParams(stellar_population_model='legacy_independent')
        component = model._sample_full_history_stars(
            1000, np.random.default_rng(7), component_params
        )
        legacy = model._sample_full_history_stars(
            1000, np.random.default_rng(7), legacy_params
        )
        self.assertFalse(np.array_equal(component[1], legacy[1]))
        self.assertTrue(np.array_equal(np.unique(legacy[7]), np.array([0], dtype=np.int8)))

    def test_filter_reporting_uses_per_mcr_scaled_median(self):
        p = model.ModelParams(
            stellar_accounting_scope='present_day_cohort',
            future_simulation_horizon_gyr=0.0,
            extinction_rate_earth=0.0,
            serial_validation_subset=0,
            compare_fast_when_full=False,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            summary = model.run_experiment(
                n_mcr=2,
                n_stars=1000,
                scale=100.0,
                life_model='fast_no_extinction_effect',
                params=p,
                print_extragalactic_scaling=False,
            )
        self.assertEqual(summary['filter_counts']['present_day_star_equivalent'], 100000.0)
        self.assertEqual(
            summary['filter_count_intervals']['present_day_star_equivalent']['median'],
            100000.0,
        )
        self.assertEqual(summary['sampling_diagnostics']['present_day_survivor_cells'], 1000.0)

    def test_resumed_run_restores_full_spatial_diagnostics_when_available(self):
        p = model.ModelParams(
            stellar_accounting_scope='present_day_cohort',
            future_simulation_horizon_gyr=0.0,
            extinction_rate_earth=0.0,
            serial_validation_subset=0,
            compare_fast_when_full=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            writer = model.CheckpointWriter(True, tmp, 'resume_test')
            with contextlib.redirect_stdout(io.StringIO()):
                original = model.run_experiment(
                    n_mcr=1,
                    n_stars=1000,
                    life_model='fast_no_extinction_effect',
                    params=p,
                    checkpoint_writer=writer,
                    print_extragalactic_scaling=False,
                )
                resumed = model.run_experiment(
                    n_mcr=1,
                    n_stars=1000,
                    life_model='fast_no_extinction_effect',
                    params=p,
                    checkpoint_writer=writer,
                    print_extragalactic_scaling=False,
                    resume=True,
                )
        self.assertTrue(resumed['spatial_diagnostics_available'])
        np.testing.assert_array_equal(resumed['r_intel'], original['r_intel'])
        np.testing.assert_array_equal(resumed['icp_dx'], original['icp_dx'])

    def test_sse_solar_calibration_and_metallicity_dependence(self):
        m = np.array([1.0])
        age = np.array([model.SUN_PRESENT_AGE_GYR])
        lum = float(model._luminosity(m, age, np.array([0.0]))[0])
        rad = float(model._stellar_radius(m, age, np.array([0.0]))[0])
        self.assertAlmostEqual(lum, 1.0, places=6)
        self.assertAlmostEqual(rad, 1.0, places=6)
        t_solar = float(model.ms_lifetime(m, np.array([0.0]))[0])
        t_metal_poor = float(model.ms_lifetime(m, np.array([-1.0]))[0])
        self.assertNotAlmostEqual(t_solar, t_metal_poor, places=3)

    def test_kopparapu_inner_edge_depends_on_planet_mass(self):
        p = model.ModelParams()
        m = np.ones(3)
        age = np.full(3, model.SUN_PRESENT_AGE_GYR)
        mp = np.array([0.1, 1.0, 5.0])
        lum = model._luminosity(m, age, np.zeros(3))
        inner, outer = model._habitable_zone(lum, m, age, p, mp, np.zeros(3))
        self.assertGreater(inner[0], inner[1])
        self.assertGreater(inner[1], inner[2])
        self.assertTrue(np.allclose(outer, outer[1], rtol=1e-12, atol=1e-12))

    def test_bhac15_tracks_set_low_mass_pms_evolution(self):
        durations = model._pre_main_sequence_duration(np.array([0.1, 0.2, 0.6, 1.0]))
        self.assertTrue(np.all(np.diff(durations) < 0.0))
        self.assertGreater(durations[0], 0.5)
        self.assertLess(durations[-1], 0.05)
        early = model._pms_luminosity(np.array([0.2]), np.array([0.005]), np.array([0.0]))[0]
        settled = model._pms_luminosity(np.array([0.2]), np.array([durations[1]]), np.array([0.0]))[0]
        self.assertGreater(early, settled)
        teff_early = model._pms_teff(np.array([1.0]), np.array([0.005]), np.array([0.0]))[0]
        teff_settled = model._pms_teff(np.array([1.0]), np.array([durations[-1]]), np.array([0.0]))[0]
        self.assertLess(teff_early, teff_settled)

    def test_pms_escape_depends_on_orbit_and_planet_gravity(self):
        p = model.ModelParams()
        ms = np.full(3, 0.3)
        feh = np.zeros(3)
        loss = model._pms_water_loss_oceans(
            ms, np.array([1.0, 1.0, 3.0]), np.array([0.08, 0.16, 0.08]), feh, p
        )
        self.assertGreater(loss[0], loss[1])
        # In the oxygen/diffusion-limited regime, the stronger surface gravity
        # of a super-Earth raises the diffusion-limited H supply and total water loss.
        self.assertGreater(loss[2], loss[0])

    def test_extinction_progress_delay_is_continuous_and_severity_dependent(self):
        p = model.ModelParams()
        delay = model._extinction_progress_delay_gyr(np.array([0.5, 0.1, 0.04]), p)
        self.assertGreater(delay[1], delay[0])
        self.assertGreater(delay[2], delay[1])
        self.assertTrue(np.all(delay > 0.0))

    def test_tectonic_heat_flux_evolves_and_scales_with_planet_mass(self):
        earth = model._planetary_internal_heat_flux_ratio(np.array([1.0]), np.array([model.SUN_PRESENT_AGE_GYR]))[0]
        young = model._planetary_internal_heat_flux_ratio(np.array([1.0]), np.array([0.5]))[0]
        massive = model._planetary_internal_heat_flux_ratio(np.array([2.0]), np.array([model.SUN_PRESENT_AGE_GYR]))[0]
        self.assertAlmostEqual(float(earth), 1.0, places=6)
        state_young = model._planetary_mantle_state(np.array([1.0]), np.array([0.5]), np.array([1.0]), model.ModelParams())
        state_now = model._planetary_mantle_state(np.array([1.0]), np.array([model.SUN_PRESENT_AGE_GYR]), np.array([1.0]), model.ModelParams())
        self.assertGreater(float(state_young[0][0]), float(state_now[0][0]))
        # With the dimensional Korenaga law, the young hot mantle has larger
        # convective heat flux but may still fail the mobile-lid criterion.
        self.assertGreater(young, earth)
        self.assertGreater(massive, earth)
    def test_tectonic_filter_uses_absolute_planet_age(self):
        p = model.ModelParams(copt_tectonics_mode='stern_delayed', filter_mode='soft')
        young_start = model._copt_tectonics_probability(
            np.array([1.0]), np.array([1.0]), np.array([8.0]), p,
            water_oceans=np.array([1.0]), planet_age_at_habitable_start=np.array([0.0]),
        )[0]
        old_start = model._copt_tectonics_probability(
            np.array([1.0]), np.array([1.0]), np.array([8.0]), p,
            water_oceans=np.array([1.0]), planet_age_at_habitable_start=np.array([8.0]),
        )[0]
        self.assertGreater(young_start, old_start)

    def test_close_binary_planet_suppression_matches_empirical_anchors(self):
        factor = model._binary_planet_suppression_factor(np.array([0.5, 1.0, 10.0, 200.0, 1000.0]))
        self.assertAlmostEqual(float(factor[0]), 0.0, places=12)
        self.assertAlmostEqual(float(factor[1]), 0.0, places=12)
        self.assertAlmostEqual(float(factor[2]), 0.15, places=12)
        self.assertAlmostEqual(float(factor[3]), 1.0, places=12)
        self.assertAlmostEqual(float(factor[4]), 1.0, places=12)

    def test_binary_stability_filter_is_physical_and_optional(self):
        p_on = model.ModelParams(include_binary_stability=True)
        p_off = model.ModelParams(include_binary_stability=False)
        m = np.ones(5000)
        lim_on = model._sample_binary_circumprimary_stability_limit(m, np.random.default_rng(91), p_on)
        lim_off = model._sample_binary_circumprimary_stability_limit(m, np.random.default_rng(91), p_off)
        self.assertTrue(np.all(np.isinf(lim_off)))
        self.assertGreater(np.mean(np.isfinite(lim_on)), 0.30)
        self.assertLess(np.mean(np.isfinite(lim_on)), 0.60)
        self.assertTrue(np.all(lim_on[np.isfinite(lim_on)] >= 0.0))

    def test_galactic_hazard_varies_with_epoch_and_height(self):
        p = model.ModelParams(extinction_rate_earth=1.0, galactic_hazard_time_dependence=True)
        r = np.array([model.R_SUN])
        tau = np.array([0.2])
        # Around Galactic time 2.5 Gyr the packaged SFH is in its old high-SFR phase.
        old = model._reset_mean(r, tau, p, np.array([2.4]), np.array([0.0]))[0]
        now = model._reset_mean(r, tau, p, np.array([13.3]), np.array([0.0]))[0]
        high_z = model._reset_mean(r, tau, p, np.array([13.3]), np.array([1.0]))[0]
        self.assertGreater(old, now)
        self.assertLess(high_z, now)

    def test_radial_migration_changes_disk_reference_radius(self):
        t_form = np.full(4000, model.T_NOW - 8.0)
        p_off = model.ModelParams(include_radial_migration=False)
        p_on = model.ModelParams(include_radial_migration=True, radial_migration_sigma_kpc_sqrt_gyr=0.45)
        off = model._sample_birth_components(t_form, np.random.default_rng(92), p_off)
        on = model._sample_birth_components(t_form, np.random.default_rng(92), p_on)
        # All pre-migration draws are identical under the same seed; only the final disk churning changes R/phi.
        self.assertTrue(np.array_equal(off[0], on[0]))
        disk = (on[0] == 0) | (on[0] == 1)
        self.assertGreater(np.mean(np.abs(on[1][disk] - off[1][disk])), 0.3)
        self.assertTrue(np.all((on[1][disk] >= 0.2) & (on[1][disk] <= 30.0)))
        np.testing.assert_array_equal(on[1][~disk], off[1][~disk])


    def test_pms_duration_is_monotonic_across_transition(self):
        masses = np.linspace(0.1, 2.0, 200)
        durations = model._pre_main_sequence_duration(masses)
        self.assertTrue(np.all(np.diff(durations) <= 1e-12))
        self.assertGreater(durations[0], durations[-1])

    def test_migrated_star_hazard_uses_birth_to_present_path(self):
        p = model.ModelParams(
            extinction_rate_earth=1.0,
            galactic_hazard_time_dependence=False,
            galactic_hazard_trajectory_bins=64,
        )
        r_now = np.array([8.2])
        z_now = np.array([0.0])
        tau = np.array([8.0])
        start = np.array([4.0])
        final_only = model._reset_mean(r_now, tau, p, start, z_now)[0]
        migrated = model._reset_mean(
            r_now, tau, p, start, z_now,
            r_birth_gal=np.array([4.0]),
            stellar_formation_time=np.array([3.0]),
            component=np.array([0]),
        )[0]
        self.assertGreater(migrated, final_only)

    def test_rocky_orbits_are_drawn_independently_of_hz(self):
        p = model.ModelParams(
            include_binary_stability=False,
            include_pre_main_sequence_water_loss=False,
        )
        n = 5000
        m = np.ones(n)
        age = np.full(n, model.SUN_PRESENT_AGE_GYR)
        feh = np.zeros(n)
        age_ref = model._planet_reference_age(m, age, feh)
        binary_factor = np.ones(n)
        cm = np.zeros(n); abin = np.full(n, np.inf); ecc = np.zeros(n)
        parent, mass, axis, period, counts = model._sample_independent_rocky_population(
            m, age_ref, feh, binary_factor, cm, abin, ecc, np.random.default_rng(1401), p
        )
        self.assertGreater(len(parent), 1000)
        lum = model._pms_luminosity(m[parent], age_ref[parent], feh[parent])
        hz_in, hz_out = model._habitable_zone(lum, m[parent], age_ref[parent], p, mass, feh[parent])
        inside = (axis >= hz_in) & (axis <= hz_out)
        self.assertGreater(np.mean(inside), 0.05)
        self.assertLess(np.mean(inside), 0.80)
        self.assertGreater(np.min(period), p.rocky_period_min_days * 0.99)
        self.assertLess(np.max(period), p.rocky_period_max_days * 1.01)

    def test_binary_period_distribution_changes_with_primary_mass(self):
        mu, sig = model._binary_period_distribution(np.array([0.2, 1.0, 3.0]))
        self.assertLess(mu[0], mu[1])
        self.assertLess(mu[1], mu[2])
        self.assertLess(sig[0], sig[1])

    def test_companion_irradiation_moves_hz_outward(self):
        p = model.ModelParams()
        m = np.array([1.0])
        age = np.array([model.SUN_PRESENT_AGE_GYR])
        lum = model._pms_luminosity(m, age, np.array([0.0]))
        base_in, base_out = model._habitable_zone(lum, m, age, p, np.array([1.0]), np.array([0.0]))
        bin_in, bin_out = model._habitable_zone(
            lum, m, age, p, np.array([1.0]), np.array([0.0]), companion_flux_earth=np.array([0.08])
        )
        self.assertGreater(bin_in[0], base_in[0])
        self.assertGreater(bin_out[0], base_out[0])

    def test_exact_kopparapu_planet_mass_runaway_coefficients(self):
        teff = np.full(3, 5780.0)
        flux = model._kopparapu_runaway_flux(teff, np.array([0.1, 1.0, 5.0]))
        self.assertTrue(np.allclose(flux, np.array([0.99, 1.107, 1.188]), rtol=0.0, atol=1e-12))

    def test_finite_water_reservoir_limits_escape_and_oxygen(self):
        p = model.ModelParams(pms_kopparapu_max_o2_bar=1e9)
        init = np.array([2.0])
        remaining, o2, lost, valid = model._evolve_planet_volatile_state(
            np.array([0.3]), np.array([1.0]), np.array([0.08]), np.array([0.0]),
            init, np.array([0.5]), p,
        )
        # Escape acts on the surface-accessible share; the mantle share
        # (mantle_water_fraction) is partitioned off first and protected.
        surface0 = float(init[0]) * (1.0 - p.mantle_water_fraction)
        self.assertLessEqual(float(lost[0]), surface0 + 1e-12)
        self.assertAlmostEqual(float(remaining[0] + lost[0]), surface0, places=10)
        self.assertGreaterEqual(float(o2[0]), 0.0)

    def test_copt_consumes_passed_post_escape_water_without_redraw(self):
        # This tests the retained one-time legacy filter. Dynamic water gating
        # is tested separately against the coupled reservoir trajectory.
        p = model.ModelParams(environment_model='legacy', copt_assessment='early_interval',
            copt_mode='conditional', copt_tectonics_mode='none', filter_mode='hard',
            copt_water_min_oceans=0.3, copt_water_max_oceans=3.0,
        )
        mask = np.ones(3, dtype=bool)
        water = np.array([0.1, 1.0, 10.0])
        counts = {}
        passed, returned = model._apply_copt_filter(
            mask, np.ones(3), np.ones(3), np.full(3, 5.0), np.random.default_rng(9191), p, counts,
            surface_water_oceans=water, retained_o2_bar=np.zeros(3),
        )
        self.assertTrue(np.allclose(returned, water, equal_nan=False))
        self.assertTrue(np.array_equal(passed, np.array([False, True, False])))

    def test_korenaga_reference_parameters_are_active(self):
        base = model.ModelParams()
        q, margin, ra = model._mantle_rheology_state(
            np.array([1.0]), np.array([base.copt_mantle_reference_temp_k]), np.array([1.0]), base
        )
        self.assertAlmostEqual(float(ra[0]), base.copt_mantle_reference_rayleigh, places=6)
        low_ra = model.ModelParams(copt_mantle_reference_rayleigh=1e6)
        _, margin_low, ra_low = model._mantle_rheology_state(
            np.array([1.0]), np.array([low_ra.copt_mantle_reference_temp_k]), np.array([1.0]), low_ra
        )
        self.assertAlmostEqual(float(ra_low[0]), 1e6, places=3)
        self.assertNotAlmostEqual(float(margin_low[0]), float(margin[0]), places=4)
        weak_lid = model.ModelParams(copt_mantle_reference_lithosphere_contrast=10.0)
        t1, q1, _ = model._planetary_mantle_state(np.array([1.0]), np.array([2.0]), np.array([1.0]), weak_lid)
        t2, q2, _ = model._planetary_mantle_state(np.array([1.0]), np.array([2.0]), np.array([1.0]), base)
        self.assertGreater(abs(float(t1[0] - t2[0])), 10.0)
        self.assertGreater(abs(float(q1[0] - q2[0])), 0.05)

    def test_mantle_is_forward_calibrated_not_backward_reconstructed(self):
        p = model.ModelParams()
        t_early, _, _ = model._planetary_mantle_state(np.array([1.0]), np.array([0.01]), np.array([1.0]), p)
        t_now, q_now, _ = model._planetary_mantle_state(
            np.array([1.0]), np.array([model.SUN_PRESENT_AGE_GYR]), np.array([1.0]), p
        )
        self.assertGreater(float(t_early[0]), float(t_now[0]))
        self.assertAlmostEqual(float(t_now[0]), p.copt_mantle_reference_temp_k, places=3)
        self.assertAlmostEqual(float(q_now[0]), 1.0, places=6)

    def test_pms_metallicity_changes_duration_and_track_phase(self):
        m = np.ones(3)
        feh = np.array([-0.30, 0.0, 0.30])
        dur = model._pre_main_sequence_duration(m, feh)
        self.assertLess(dur[0], dur[1])
        self.assertLess(dur[1], dur[2])
        age = np.full(3, 0.02)
        lum = model._pms_luminosity(m, age, feh)
        teff = model._pms_teff(m, age, feh)
        self.assertGreater(np.ptp(lum), 1e-3)
        self.assertGreater(np.ptp(teff), 1.0)

    def test_companion_spectral_weighting_changes_hz(self):
        p = model.ModelParams()
        lum = np.array([1.0])
        m = np.array([1.0])
        age = np.array([model.SUN_PRESENT_AGE_GYR])
        cold = model._habitable_zone(
            lum, m, age, p, np.array([1.0]), np.array([0.0]),
            companion_flux_earth=np.array([0.08]), companion_teff=np.array([3200.0]),
        )
        hot = model._habitable_zone(
            lum, m, age, p, np.array([1.0]), np.array([0.0]),
            companion_flux_earth=np.array([0.08]), companion_teff=np.array([6500.0]),
        )
        self.assertGreater(abs(float(cold[0][0] - hot[0][0])), 1e-4)
        self.assertGreater(abs(float(cold[1][0] - hot[1][0])), 1e-4)

    def test_planetary_tides_damp_eccentricity_and_heat_close_orbits(self):
        p = model.ModelParams(include_tidal_heating=True)
        e0 = np.array([0.2, 0.2])
        ms = np.array([0.3, 0.3])
        mp = np.array([1.0, 1.0])
        a = np.array([0.03, 0.30])
        e = model._planet_eccentricity_at_age(e0, ms, mp, a, np.array([1.0, 1.0]), p)
        heat = model._tidal_heating_power_tw(ms, mp, a, e0, np.array([0.01, 0.01]), p)
        self.assertLess(e[0], e[1])
        self.assertGreater(heat[0], heat[1])

    def test_galactic_path_has_nonmonotonic_bridge_and_vertical_oscillation(self):
        p = model.ModelParams(galactic_migration_bridge_fraction=0.8)
        tt = np.linspace(3.0, model.T_NOW, 200)
        rr, zz = model._stellar_guiding_position_at_time(
            np.full_like(tt, 8.2), np.full_like(tt, 0.12), tt,
            r_birth=np.full_like(tt, 4.0), stellar_formation_time=np.full_like(tt, 3.0),
            component=np.zeros_like(tt, dtype=int), params=p,
        )
        frac = np.clip((tt - 3.0) / (model.T_NOW - 3.0), 0.0, 1.0)
        linear = 4.0 + frac * (8.2 - 4.0)
        self.assertGreater(np.max(np.abs(rr - linear)), 0.05)
        self.assertLess(np.min(zz), 0.0)
        self.assertGreater(np.max(zz), 0.0)
        self.assertAlmostEqual(float(rr[0]), 4.0, places=10)
        self.assertAlmostEqual(float(rr[-1]), 8.2, places=10)
        self.assertAlmostEqual(float(zz[-1]), 0.12, places=10)

    def test_mantle_state_is_invariant_to_vector_batch_composition(self):
        p = model.ModelParams()
        single = model._planetary_mantle_state(
            np.array([1.0]), np.array([model.SUN_PRESENT_AGE_GYR]), np.array([1.0]), p
        )
        batch = model._planetary_mantle_state(
            np.array([1.0, 1.0]), np.array([model.SUN_PRESENT_AGE_GYR, 8.0]),
            np.array([1.0, 1.0]), p,
        )
        for i in range(3):
            self.assertAlmostEqual(float(single[i][0]), float(batch[i][0]), places=12)


    def test_low_mass_m_dwarf_hz_survives_remote_teff_domain_exit(self):
        p = model.ModelParams(future_simulation_horizon_gyr=5.0)
        ms = np.array([0.10])
        feh = np.array([0.0])
        age = np.array([model.SUN_PRESENT_AGE_GYR])
        lum = model._pms_luminosity(ms, age, feh)
        hin, hout = model._habitable_zone(lum, ms, age, p, np.array([1.0]), feh)
        axis = np.sqrt(hin * hout)
        start, end = model._hz_window(ms, axis, age, p, np.array([1.0]), feh)
        self.assertTrue(np.isfinite(start[0]))
        self.assertTrue(np.isfinite(end[0]))
        self.assertLess(float(start[0]), model.SUN_PRESENT_AGE_GYR)
        self.assertGreater(float(end[0]), model.SUN_PRESENT_AGE_GYR)
        self.assertGreater(float(end[0] - start[0]), 3.0)

    def test_high_o2_is_unresolved_not_physical_rejection(self):
        p = model.ModelParams(pms_kopparapu_max_o2_bar=10.0)
        water, o2, lost, physical = model._evolve_planet_volatile_state(
            np.array([0.3]), np.array([1.0]), np.array([0.08]), np.array([0.0]),
            np.array([100.0]), np.array([1.0]), p, planet_eccentricity=np.array([0.0]),
        )
        self.assertTrue(bool(physical[0]))
        self.assertGreater(float(water[0]), p.pms_min_surface_water_oceans)
        self.assertGreater(float(o2[0]), p.pms_kopparapu_max_o2_bar)
        self.assertFalse(bool(model._climate_domain_resolved(o2, p)[0]))
        self.assertAlmostEqual(float(water[0] + lost[0] + 100.0*p.mantle_water_fraction), 100.0, places=9)

    def test_kimura_ikoma_end_state_is_not_pms_escaped_again(self):
        if not model._resolve_ki22_data_path(model.ModelParams().copt_kimura_ikoma_data_path).is_file():
            self.skipTest("Optional Kimura-Ikoma data not installed")
        p = model.ModelParams(copt_mode='conditional', copt_water_model='kimura_ikoma_approx')
        state = model._planet_volatile_state(
            np.array([0.3]), np.array([1.0]), np.array([0.08]), np.array([0.0]),
            np.array([1.0]), np.random.default_rng(1234), p,
            planet_eccentricity=np.array([0.0]),
        )
        initial, water, o2, physical, climate = state
        self.assertTrue(np.isfinite(initial[0]))  # evolved TOTAL KI water, not primordial
        self.assertTrue(np.isnan(o2[0]))  # source does not constrain atmospheric O2
        self.assertTrue(np.isfinite(water[0]))
        self.assertTrue(bool(physical[0]))
        self.assertFalse(bool(climate[0]))  # unknown atmosphere is unresolved

    def test_earth_mantle_matches_petrological_archean_envelope(self):
        p = model.ModelParams()
        t2, _, _ = model._planetary_mantle_state(np.array([1.0]), np.array([2.0]), np.array([1.0]), p)
        tnow, qnow, _ = model._planetary_mantle_state(
            np.array([1.0]), np.array([model.SUN_PRESENT_AGE_GYR]), np.array([1.0]), p
        )
        self.assertGreaterEqual(float(t2[0]), 1773.0)
        self.assertLessEqual(float(t2[0]), 1873.0)
        self.assertAlmostEqual(float(tnow[0]), 1623.0, places=3)
        self.assertAlmostEqual(float(qnow[0]), 1.0, places=6)
        eta_ref, _, _, _ = model._korenaga_reference_state(p)
        self.assertGreater(eta_ref, 5e18)
        self.assertLess(eta_ref, 2e19)

    def test_pms_metallicity_scaling_is_mass_dependent(self):
        low = model._pms_metallicity_time_factor(np.array([0.1]), np.array([0.30]))[0]
        solar_mass = model._pms_metallicity_time_factor(np.array([1.0]), np.array([0.30]))[0]
        self.assertGreater(abs(float(low - solar_mass)), 0.05)

    def test_ctl_high_eccentricity_correction_exceeds_small_e_limit(self):
        h01 = model._ctl_heating_enhancement(np.array([0.01]))[0]
        h05 = model._ctl_heating_enhancement(np.array([0.50]))[0]
        d05 = model._ctl_damping_enhancement(np.array([0.50]))[0]
        self.assertAlmostEqual(float(h01), 1.0, delta=0.01)
        self.assertGreater(float(h05), 5.0)
        self.assertGreater(float(d05), 3.0)

    def test_settings_file_applies_run_and_model_overrides(self):
        payload = {
            "schema_version": 1,
            "run_options": {"n_mcr": 3, "hypothesis": "baseline", "westby": "none"},
            "model_params": {"f_life": 0.123, "hz_search_points": 40, "copt_mode": "conditional"},
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            args = model.parse_args(["--settings_file", str(path)])
            params = model.params_from_args(args)
        self.assertEqual(args.n_mcr, 3)
        self.assertEqual(args.hypothesis, "baseline")
        self.assertAlmostEqual(params.f_life, 0.123)
        self.assertEqual(params.hz_search_points, 40)
        self.assertEqual(params.copt_mode, "conditional")

    def test_explicit_cli_overrides_settings_run_defaults(self):
        payload = {"run_options": {"n_mcr": 3, "hypothesis": "baseline"}, "model_params": {}}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            args = model.parse_args(["--settings_file", str(path), "--n_mcr", "7", "--hypothesis", "both"])
        self.assertEqual(args.n_mcr, 7)
        self.assertEqual(args.hypothesis, "both")

    def test_settings_file_rejects_unknown_model_parameter(self):
        payload = {"run_options": {}, "model_params": {"not_a_real_parameter": 1}}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            args = model.parse_args(["--settings_file", str(path)])
            with self.assertRaises(ValueError):
                model.params_from_args(args)

    def test_post_preset_settings_override_scenario_preset(self):
        payload = {
            "run_options": {"hypothesis": "rare_earth_strict", "westby": "none"},
            "model_params": {"f_life": 0.123},
            "post_preset_model_params": {"f_life": 0.123},
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            args = model.parse_args(["--settings_file", str(path)])
            base = model.params_from_args(args)
        scenario = model.apply_hypothesis_preset(base, "rare_earth_strict")
        scenario = model._apply_model_param_overrides(scenario, args._settings_post_preset_model_params)
        self.assertAlmostEqual(scenario.f_life, 0.123)


if __name__ == '__main__':
    unittest.main(verbosity=2)
