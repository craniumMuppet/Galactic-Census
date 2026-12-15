"""Regression checks for the causal clock, emergence windows, and estimators."""
import dataclasses
import unittest
from unittest.mock import patch

import numpy as np

import galactic_census as m


SOLVERS = (m._evolve_life_trajectory_fast, m._evolve_life_trajectory_extinction)


def _environment(params, end, axis=1., n=1):
    def row(value):
        return np.full(n, value, dtype=float)

    return m._planet_environment_history(
        row(1.), row(1.), row(axis), row(0.), row(0.), row(end), row(2.),
        row(1.), row(0.), row(0.), np.random.default_rng(42), params,
    )


def _controlled_params(**kwargs):
    settings = dict(
        climate_bond_albedo_sigma=0., climate_ir_optical_depth_scatter_dex=0.,
        basin_capacity_scatter_dex=0., radiogenic_scatter_dex=0.,
        sample_geophysical_uncertainty=False, extinction_rate_earth=0.,
        importance_sampling=False, copt_mode="none", evolution_clock_model="hard_steps",
    )
    settings.update(kwargs)
    return m.ModelParams(**settings)


class CausalEvolution(unittest.TestCase):
    def test_calendar_inversion_handles_instant_boundaries_and_partial_origin_steps(self):
        clock = m._BiologicalClock(np.arange(5.), np.array([[.5, 0., 1., 1., 1.]]), np.array([.5]))
        row = np.array([0])
        self.assertAlmostEqual(clock.advance(np.array([0.]), np.array([.25]), row)[0], .5)
        self.assertAlmostEqual(clock.advance(np.array([0.]), np.array([.75]), row)[0], 2.)
        self.assertAlmostEqual(clock.advance(np.array([1.]), np.array([0.]), row)[0], 1.)

    def test_unchanged_past_climate_produces_the_same_snapshot(self):
        params = _controlled_params(abiogenesis_clock="legacy_per_planet")
        histories = [_environment(params, end, axis=1.16) for end in (4., 8.)]
        for key in ("surface_temperature_proxy", "pressure", "water", "heat", "viable", "clock_rates"):
            np.testing.assert_array_equal(histories[0][key], histories[1][key][:, :len(histories[0]["ages"])])
        self.assertTrue(np.any(histories[0]["clock_rates"] < 1.))
        for solver in SOLVERS:
            results = []
            for h in histories:
                clock = m._BiologicalClock(h["ages"], h["clock_rates"], h["entry"])
                with patch.object(m, "_draw_stage_durations", side_effect=lambda shape, rng, params: np.full(shape, .57)):
                    results.append(solver(h["end"] - h["entry"], np.array([8.]), np.random.default_rng(11), params,
                                          snapshot_tau_arr=4. - h["entry"], life_probability_arr=np.ones(1),
                                          biological_clock=clock))
            self.assertTrue(results[0].snapshot_valid[0] and results[1].snapshot_valid[0])
            np.testing.assert_array_equal(results[0].hab_snapshot, results[1].hab_snapshot)
            np.testing.assert_allclose(results[0].t_elapsed_snapshot, results[1].t_elapsed_snapshot)

    def test_future_clock_capacity_cannot_change_recovery_speedup(self):
        params = _controlled_params()
        row = np.array([0])
        for end in (4, 8):
            ages = np.arange(end + 1.)
            rates = np.ones((1, len(ages))) * .5
            clock = m._BiologicalClock(ages, rates, np.zeros(1))
            recovery = m._EvolutionRecovery(clock, params)
            recovery.begin(np.zeros(1), np.zeros(1), np.array([3.]), row)
            finish = recovery.setback(np.array([1.]), np.array([.25]), np.array([.5]), row)
            self.assertAlmostEqual(finish[0], 3.75)

    def test_importance_weights_are_for_biological_waits(self):
        params = _controlled_params(importance_sampling=True, tau_step_mu=4.)
        n = 1200
        ages = np.arange(9.)
        rates = np.full((n, len(ages)), .5)
        clock = m._BiologicalClock(ages, rates, np.zeros(n))
        for solver in SOLVERS:
            constant = solver(np.full(n, 4.), np.full(n, 8.), np.random.default_rng(11), params,
                              life_probability_arr=np.ones(n))
            variable = solver(np.full(n, 8.), np.full(n, 8.), np.random.default_rng(11), params,
                              life_probability_arr=np.ones(n), biological_clock=clock)
            np.testing.assert_array_equal(variable.hab_horizon, constant.hab_horizon)
            np.testing.assert_allclose(variable.importance_weight, constant.importance_weight)
            np.testing.assert_allclose(variable.first_ceti_time, 2. * constant.first_ceti_time)


class EnvironmentalWindows(unittest.TestCase):
    def test_either_trajectory_can_emerge_in_a_later_window(self):
        ages = np.arange(0., 6.01, .05)
        quality = ((ages >= .5) & (ages < 1.5)) | ((ages >= 2.5) & (ages < 5.))
        limits = m._copt_eligibility_windows(quality, quality, ages, .0, 6., .5)
        np.testing.assert_allclose(limits, [(1., 1.5), (3., 5.)])
        windows = m._EmergenceWindows([limits, limits], np.zeros(2))
        params = _controlled_params(n_steps=1, copt_mode="conditional")
        for solver in SOLVERS:
            with patch.object(m, "_draw_stage_durations", return_value=np.array([[2.], [3.2]])):
                outcome = solver(np.full(2, 6.), np.full(2, 8.), np.random.default_rng(2), params,
                                 snapshot_tau_arr=np.full(2, 2.8), life_probability_arr=np.ones(2),
                                 emergence_windows=windows)
            np.testing.assert_allclose(outcome.first_ceti_time, [3., 3.2])
            self.assertTrue(np.all(outcome.hab_snapshot < params.civilisation_hab_min))
            _, end = m._gate_environment_trajectory(outcome, {}, np.zeros(2), np.zeros(2),
                                                   np.full(2, 6.), np.full(2, 2.8),
                                                   np.ones(2, dtype=bool), params, emergence_windows=windows)
            np.testing.assert_allclose(end, [5., 5.])

    def test_episodic_tectonics_credit_resets_after_unsuitable_gap(self):
        ages = np.arange(7.)
        base = np.array([True, True, False, True, True, True, False])
        mobile = np.array([True, False, False, True, False, True, False])
        windows = m._copt_eligibility_windows(base, mobile, ages, .25, 5.75, 1.5)
        np.testing.assert_allclose(windows, [(5.5, 5.75)])

    def test_tectonics_off_retains_land_gate(self):
        params = _controlled_params(copt_mode="conditional", copt_assessment="through_emergence",
                                    copt_tectonics_mode="none", land_model="basin_capacity",
                                    land_fraction_min=.98, land_fraction_max=1.)
        env = _environment(params, 5.)
        self.assertTrue(np.any(env["viable"]))
        self.assertLess(np.max(env["land"]), .98)
        self.assertEqual(env["copt_windows"][0], [])
        self.assertTrue(np.isnan(env["episode_candidates"]["earliest_ceti"][0, 0]))

    def test_gap_can_preserve_life_without_creating_origins(self):
        def luminosity(ms, age, feh):
            return np.where((age >= .2 - 1e-8) & (age < .3 - 1e-8), .6, 1.)

        for mode in ("first_origin_only", "independent_episodes", "after_sterilization"):
            with self.subTest(mode=mode):
                params = _controlled_params(climate_model="grey_energy_balance", atmosphere_escape_bar_gyr=0.,
                                            abiogenesis_restart_mode=mode)
                with patch.object(m, "_pms_luminosity", side_effect=luminosity):
                    env = _environment(params, .6, n=128)
                self.assertEqual(env["bridged_gap_planets"], 128)
                np.testing.assert_allclose(env["opportunity_duration_gyr"], .5)
                ages = env["entry"] if mode == "first_origin_only" else env["episode_candidates"]["entry"]
                self.assertTrue(np.all(np.isfinite(ages)))
                self.assertFalse(np.any((ages >= .2) & (ages < .3)))


class CountsAndSwitches(unittest.TestCase):
    def test_direct_technological_count_respects_age_environment_and_adoption(self):
        params = m.ModelParams(alive_now_estimator="survival_sample",
                               technological_adoption_probability=.25)
        result = m.MCRResult()
        start = m.T_NOW - np.array([.0001, .000005, .000005, -.000005])
        hab_end = m.T_NOW + np.array([1., 1., -.000001, 1.])
        m._account_civilisations_weighted(
            result, np.zeros(4), start, np.full(4, 8.), np.zeros(4), np.zeros(4), hab_end,
            2., np.random.default_rng(12), params,
            {"last_past_death": -np.inf, "first_future_birth": np.inf})
        m._finalize_result_estimators(result, params)
        self.assertGreater(result.n_alive_now, 2.)
        self.assertEqual(result.n_technological_now_upper_bound, 2.)
        self.assertEqual(result.n_technological_now_scenario, .5)
        restored = m._result_from_checkpoint_payload({"n_technological_now_scenario": .5}, params)
        self.assertEqual(restored.n_technological_now_scenario, .5)

    def test_technological_trend_integrates_only_within_the_phase(self):
        params = m.ModelParams(technological_phase_duration_gyr=.02, t_civ_min=.10, t_civ_mean=.20)
        result = m.MCRResult(alive_trend_birth_rate=17., alive_trend_slope_per_gyr=2.)
        expected = 17. * np.expm1(2. * .02) / 2.
        self.assertAlmostEqual(m._technological_phase_estimate(result, params), expected, places=7)

    def test_summary_retains_the_independent_technological_count(self):
        run = dict(label="baseline", parameter_set=0, params={}, n_intel=[2.], n_alive=[1.], n_ever=[2.],
                   n_technological_scenario=[0.], convolution_mc_se=np.zeros(1),
                   convolution_effective_cells=np.zeros(1))
        record = m._uncertainty_summary([run])["runs"][0]
        self.assertEqual(record["metrics"]["n_technological_scenario"]["runs"], [0.])

    def test_radial_migration_switch_controls_the_hazard_history(self):
        params = m.ModelParams(include_radial_migration=False)
        ages = np.linspace(2., m.T_NOW, 64)
        current = np.full_like(ages, 8.)
        origin = np.full_like(ages, 2.)
        r, _ = m._stellar_guiding_position_at_time(
            current, np.zeros_like(ages), ages, r_birth=current, stellar_formation_time=origin, params=params)
        np.testing.assert_array_equal(r, current)
        r_on, _ = m._stellar_guiding_position_at_time(
            current, np.zeros_like(ages), ages, r_birth=current, stellar_formation_time=origin,
            params=dataclasses.replace(params, include_radial_migration=True))
        self.assertGreater(np.ptp(r_on), 1.)

    def test_broad_prior_respects_fixed_origin_probability(self):
        params = m.apply_hypothesis_preset(m.ModelParams(uncertainty_prior_mode="broad_epistemic"),
                                          "rare_earth_ultra_strict")
        self.assertFalse(params.sample_f_life_uncertainty)
        rng = np.random.default_rng(3)
        for _ in range(8):
            self.assertEqual(m.sample_uncertain_params(params, rng=rng).f_life, .5)
        varying = dataclasses.replace(params, sample_f_life_uncertainty=True)
        self.assertNotEqual(m.sample_uncertain_params(varying, rng=rng).f_life, .5)


if __name__ == "__main__":
    unittest.main()
