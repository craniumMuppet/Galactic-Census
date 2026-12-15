"""Regression tests for the stellar histories used by the population solver."""
import contextlib
import io
import math
import unittest
from unittest.mock import patch

import numpy as np

import galactic_census as model


class PopulationHistoryTests(unittest.TestCase):
    def test_dead_star_keeps_both_past_hz_windows_in_production(self):
        # A solar twin that formed 13 Gyr ago has left the main sequence.
        # Its 2.4 AU orbit enters the HZ only after the age used to calibrate
        # occurrence plus the default 5 Gyr horizon. Include a living control.
        age = np.array([13.0, 4.5])
        one, zero = np.ones(2), np.zeros(2)
        stars = (one, 8.0 * one, zero, zero, age, model.T_NOW - age, zero,
                 np.zeros(2, dtype=int), 8.0 * one, 1.0)
        axes = np.array([1.65, 2.4])
        planets = (np.array([0, 0]), one, axes, one, np.array([2, 0]))
        expected_start, expected_end = model._hz_window(
            one, axes, np.full(2, 13.0), model.ModelParams(), m_planet=one, feh=zero)
        self.assertGreater(expected_start[1], 10.0)
        self.assertTrue(np.all(expected_end > 11.0))
        for horizon in (0.0, 5.0):
            params = model.ModelParams(future_simulation_horizon_gyr=horizon,
                                       include_binary_stability=False,
                                       include_pre_main_sequence_water_loss=False)
            with self.subTest(horizon=horizon), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(model, "_sample_model_stars", return_value=stars), \
                    patch.object(model, "_sample_independent_rocky_population", return_value=planets), \
                    patch.object(model, "_sample_planet_eccentricities", return_value=zero), \
                    patch.object(model, "_apply_copt_filter", wraps=model._apply_copt_filter) as copt:
                result = model.run_single_weighted_galaxy(
                    n_cells=1, n_stars_mw=1, seed=22, params=params)
                self.assertEqual(result.filter_counts["continuous_hz_planet_equivalent"], 2.0)
                start = copt.call_args.kwargs["planet_age_at_habitable_start"]
                duration = copt.call_args.args[3]
                np.testing.assert_allclose(start, expected_start)
                np.testing.assert_allclose(start + duration, expected_end)

    def test_migrated_distribution_matches_a_truncated_gaussian(self):
        rng = np.random.default_rng(42)
        n = 40000
        for mean, sigma in [(1.0, 4.0), (0.05, 0.1), (12.0, 100.0)]:
            with self.subTest(mean=mean, sigma=sigma):
                r = model._sample_migrated_disk_radii(
                    np.full(n, mean), np.full(n, sigma), rng)
                self.assertTrue(np.all((r > 0.2) & (r < 30.0)))

                def cdf(x):
                    return 0.5 * math.erfc((mean - x) / (sigma * math.sqrt(2.0)))

                for x in (0.25, 1.0, 4.0, 15.0, 25.0):
                    predicted = (cdf(x) - cdf(0.2)) / (cdf(30.0) - cdf(0.2))
                    self.assertAlmostEqual(np.mean(r < x), predicted, delta=0.012)

    def test_disk_migration_does_not_create_a_ring_or_move_unformed_stars(self):
        t = np.repeat([model.T_NOW - 10.0, model.T_NOW, model.T_NOW + 1.0], 20000)
        comp, r, _, _, _, birth = model._sample_birth_components(
            t, np.random.default_rng(48), model.ModelParams(), return_birth_radius=True)
        moved = (comp < 2) & (t < model.T_NOW)
        self.assertTrue(np.all((r[moved] > 0.2) & (r[moved] < 30.0)))
        np.testing.assert_array_equal(r[~moved], birth[~moved])

    def test_radial_bridge_preserves_endpoints_and_non_disk_positions(self):
        times = np.linspace(1.0, model.T_NOW, 300)
        birth = np.array([0.3, 0.1, 0.1, 10.0])
        now = np.array([0.4, 0.5, 0.1, 10.0])
        radii, _ = model._stellar_guiding_position_at_time(
            now, np.zeros(4), times[:, None], r_birth=birth,
            stellar_formation_time=np.ones(4), component=np.arange(4))
        np.testing.assert_allclose(radii[0], birth)
        np.testing.assert_allclose(radii[-1], now)
        np.testing.assert_array_equal(radii[:, 2:], np.broadcast_to(now[2:], (len(times), 2)))
        self.assertTrue(np.all(radii[:, 0] > 0.2))
        self.assertGreater(np.ptp(radii[:, 0]), 0.5)


if __name__ == "__main__":
    unittest.main()
