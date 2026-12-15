"""v5.2.16 Galactic calibration, scenario isolation and output regressions."""
import dataclasses
import json
import unittest
from pathlib import Path

import numpy as np

import galactic_census as g
from galactic_census_gui import PRESETS


ROOT = Path(__file__).parent


def scenario(*flags, name="stress_test"):
    args = g.parse_args(["--settings_file", str(ROOT / f"settings_ultra_strict_{name}.json"), *flags])
    base = g.params_from_args(args)
    options = [
        g._apply_model_param_overrides(g.apply_hypothesis_preset(base, h),
                                       args._settings_post_preset_model_params)
        for h in g._expand_hypotheses(args.hypothesis)
    ]
    return args, options


class TestUltraStrictCalibration(unittest.TestCase):
    def test_named_preset_matches_gui_and_sterilization_variant(self):
        preset = PRESETS["Ultra Strict realistic stress test"]
        for name in ("stress_test", "sterilization_sensitivity"):
            args, (p,) = scenario(name=name)
            g.validate_params(p)
            self.assertEqual(args.n_stars_mw, preset["run_options"]["n_stars_mw"])
            for key, value in preset["model_params"].items():
                self.assertEqual(getattr(p, key), value, key)
            self.assertEqual(args._settings_metadata["model_version"], g.MODEL_VERSION)

    def test_history_preserves_old_stars_and_recent_integral(self):
        _, (p,) = scenario()
        ages = (np.arange(13000) + .5) / 1000.
        original = g._snaith_sfh(ages)
        adjusted = g._snaith_sfh(ages, p.recent_sfr_fraction)
        self.assertAlmostEqual(adjusted[:8000].mean(), 1.)
        self.assertAlmostEqual(adjusted[:1000].mean(), .324)
        np.testing.assert_array_equal(adjusted[8000:], original[8000:])
        times = g.T_NOW - np.array([-.5, 0., .5, 5.])
        hazard = g._galactic_hazard_epoch_scale(times, p)
        np.testing.assert_allclose(hazard[:3], 1.)
        self.assertGreater(hazard[3], 1.)
        solar = g.T_NOW - g.SUN_PRESENT_AGE_GYR
        np.testing.assert_allclose(g._radiogenic_formation_factors(solar, p), 1.)
        self.assertFalse(np.allclose(g._radiogenic_formation_factors(g.T_NOW, p),
                                     g._radiogenic_formation_factors(g.T_NOW)))
        for f in (0., -1., 1.01, np.nan):
            with self.assertRaises(ValueError):
                g.validate_params(dataclasses.replace(p, recent_sfr_fraction=f))

    def test_remnants_and_past_birth_mass_exclude_future_stars(self):
        m = np.array([.5, 1., 3., 12., 42., 45.])
        age = np.array([4., .1, 9., .4, 6., -.3])
        budget = g._stellar_mass_budget(m, age, np.arange(6) < 2)
        self.assertAlmostEqual(budget["living_mass_msun"], 1.5)
        self.assertAlmostEqual(budget["remnant_mass_msun"], .077 * 3 + .48 + 1.4 + 21.)
        self.assertAlmostEqual(budget["sfr_last_gyr_msun_per_year"] * 1e9, 13.)

    def test_stellar_only_normalization(self):
        args, (p,) = scenario()
        n = 400000
        sample = g._sample_model_stars(n, np.random.default_rng(42), p)
        m, _, _, _, age, _, feh, _, _, weight = sample
        live = (age >= 0.) & (age < g._stellar_main_sequence_end_age(m, feh))
        scale = args.n_stars_mw / n * weight
        budget = g._stellar_mass_budget(m, age, live)
        mass = budget["living_mass_msun"] + budget["remnant_mass_msun"]
        self.assertAlmostEqual(mass * scale / 1e9, 60.8, delta=2.)
        # A few massive stars dominate the finite-sample SFR noise.
        self.assertAlmostEqual(budget["sfr_last_gyr_msun_per_year"] * scale, 1.65, delta=.25)

    def test_only_one_mass_prior_and_manual_probability_preserved(self):
        _, (p,) = scenario()
        masses = np.ones(10)
        self.assertFalse(p.copt_apply_mass_filter)
        np.testing.assert_array_equal(g._copt_mass_probability(masses, p), 1.)
        legacy = dataclasses.replace(p, copt_apply_mass_filter=True)
        self.assertAlmostEqual(g._copt_mass_probability(masses, legacy)[0], .8786192, places=6)
        for mode, expected in (("archean_permissive", True), ("manual", False)):
            manual = dataclasses.replace(p, copt_tectonics_mode=mode, copt_tectonics_manual_probability=0.)
            passed, _ = g._apply_copt_filter(np.ones(10, bool), masses, masses, masses,
                                             np.random.default_rng(4), manual, {})
            np.testing.assert_array_equal(passed, expected)

    def test_cli_comparison_and_legacy_inputs(self):
        _, (strict,) = scenario("--hypothesis", "rare_earth_strict")
        self.assertEqual(strict.f_life, .025)
        _, variants = scenario("--hypothesis", "rare_earth_all_plus_ultra")
        self.assertEqual([p.f_life for p in variants], [.025, .05, .1, .5])
        self.assertEqual([p.rare_planet_mass_max for p in variants], [1.5, 1.75, 2., 2.])
        args, variants = scenario("--hypothesis", "rare_earth_all_plus_ultra",
                                  "--f_life", ".4", "--recent_sfr_fraction", "1",
                                  "--n_stars_mw", "2.5e11", "--copt_apply_mass_filter")
        self.assertEqual(args.n_stars_mw, 2.5e11)
        for p in variants:
            self.assertEqual(p.f_life, .4)
            self.assertTrue(p.copt_apply_mass_filter)
            self.assertEqual(p.recent_sfr_fraction, 1.)

    def test_unresolved_trend_support_survives_summary(self):
        _, (p,) = scenario()
        r = g.MCRResult()
        g._finalize_result_estimators(r, p)
        r.filter_counts.update(living_mass_msun=7., remnant_mass_msun=3.,
                               sfr_last_gyr_msun_per_year=.5)
        exp = dict(label="check", parameter_set=0, params=dataclasses.asdict(p),
                   run_metadata={"cells_per_mcr": 1000, "seed_offset": 11},
                   run_diagnostics=[g._run_diagnostics(r, p, 2., 11)],
                   convolution_mc_se=np.zeros(1), convolution_effective_cells=np.zeros(1))
        output = json.loads(json.dumps(g._json_sanitize(g._uncertainty_summary([exp])), allow_nan=False))
        run = output["runs"][0]
        self.assertEqual(run["run_metadata"], exp["run_metadata"])
        diag = run["run_diagnostics"][0]
        self.assertEqual(diag["stellar_budget"]["stellar_mass_msun"], 20.)
        self.assertEqual(diag["stellar_budget"]["sfr_last_gyr_msun_per_year"], 1.)
        self.assertEqual(diag["seed"], 11)
        self.assertEqual(diag["trend_recent_support"], 0.)
        self.assertIn("trend_alive_short_timescale_unresolved_flag", diag["warnings"])
        self.assertEqual(diag["method"], diag["trend_method"])

    def test_disabling_future_births_is_horizon_independent(self):
        p = g.ModelParams(future_sfr_relative=0.)
        a = g._sample_formation_times(100000, np.random.default_rng(42), p)
        p.future_simulation_horizon_gyr = 0.
        b = g._sample_formation_times(100000, np.random.default_rng(42), p)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.all(a <= g.T_NOW))

    def test_nearest_distance_warning_uses_conditional_quantile(self):
        p = g.ModelParams(alive_now_estimator="trend_adjusted_birth_history")
        r = g.MCRResult(n_alive_now=548., alive_trend_effective_cells=28.)
        d = g._run_diagnostics(r, p, 1., 0)
        self.assertAlmostEqual(d["nearest_target_fraction"], np.log(2.) / 548.)
        self.assertIn("nearest_distance_sparse_tail_flag", d["warnings"])
        d = g._run_diagnostics(r, p, .0001, 0)
        self.assertAlmostEqual(d["nearest_target_fraction"], .5, delta=.01)
        self.assertNotIn("nearest_distance_sparse_tail_flag", d["warnings"])


if __name__ == "__main__":
    unittest.main()
