"""Regression tests for the episodic lid in the coupled environment."""

import unittest
from unittest.mock import patch

import numpy as np

import galactic_census as m


class EpisodicTectonics(unittest.TestCase):
    def setUp(self):
        self.p = m.ModelParams(tectonic_regime="episodic", copt_mode="conditional",
                               copt_require_mobile_lid=True, copt_allow_episodic_lid=True)

    def profile(self, ages, phase, quality=None, margin=None):
        if quality is None:
            quality = np.ones(ages.size, dtype=bool)
        if margin is None:
            margin = np.ones(ages.size, dtype=bool)
        return m._tectonic_eligibility_profile(
            ages, quality, np.ones_like(ages), margin, 1, phase, self.p)

    def test_four_cycles_for_every_phase(self):
        # If the first pulse is already in progress, the missing fraction
        # finishes in the fifth pulse. Starting at the leading edge is special.
        phases = np.arange(2000) * .5 / 2000.
        expected = np.where(phases < .125, 2., 2.125 - phases)
        expected[0] = 1.625
        for dt in (.05, .025, .0125):
            ages = np.arange(round(2. / dt) + 1) * dt
            elapsed = m._episodic_active_duration(
                ages[:-1], ages[1:], phases[:, None], .5, .25).sum(axis=1)
            np.testing.assert_allclose(elapsed, .5, rtol=0., atol=1e-12)
            windows = [m._copt_eligibility_windows(
                *self.profile(ages, phase), 0., 2., .5) for phase in phases]
            self.assertTrue(all(len(row) == 1 for row in windows))
            np.testing.assert_allclose([row[0][0] for row in windows], expected,
                                       rtol=0., atol=1e-12)

    def test_origin_and_end_inside_steps(self):
        # Active intervals end at .085, .585, 1.085. Starting at .082
        # leaves .003 + .125 + .012 of useful time before the trigger.
        profile = self.profile(np.arange(25) * .05, .04)
        self.assertEqual(m._copt_eligibility_windows(*profile, .082, .971, .14), [])
        np.testing.assert_allclose(m._copt_eligibility_windows(*profile, .082, .985, .14),
                                   [(.972, .985)])

    def test_ineligible_gap_resets_credit(self):
        ages = np.arange(41) * .05
        quality = (ages < .6 - 1e-9) | (ages >= .75)
        profile = self.profile(ages, .04, quality)
        windows = m._copt_eligibility_windows(*profile, 0., 2., .16)
        np.testing.assert_allclose(windows, [(.535, .6), (1.495, 2.)])

    def test_continuous_mode_and_thermal_failures_split_windows(self):
        ages = np.arange(7) * .2
        for allow, minimum_heat in ((False, .35), (True, .8)):
            self.p.copt_allow_episodic_lid = allow
            self.p.copt_tectonics_min_heat_flux_earth = minimum_heat
            profile = self.profile(ages, .04)
            self.assertEqual(m._copt_eligibility_windows(*profile, 0., 1.2, .13), [])
            np.testing.assert_allclose(m._copt_eligibility_windows(*profile, 0., 1.2, .1),
                                       [(.56, .585), (1.06, 1.085)])

    def test_many_cycles_in_one_step_and_full_duty(self):
        self.p.tectonic_episode_period_gyr = .04
        ages = np.array([0., .25, .5])
        windows = m._copt_eligibility_windows(*self.profile(ages, .0), 0., .5, .06)
        np.testing.assert_allclose(windows, [(.21, .5)])
        self.p.tectonic_episode_duty = 1.
        self.p.copt_allow_episodic_lid = False
        windows = m._copt_eligibility_windows(*self.profile(ages, .012), .053, .5, .16)
        np.testing.assert_allclose(windows, [(.213, .5)])

    def test_coupled_environment_uses_active_time_for_gates_and_water(self):
        p = self.p
        p.abiogenesis_clock = "legacy_per_planet"
        p.climate_model = "hz_only_legacy"
        p.atmosphere_escape_model = "illustrative_power_law"
        p.atmosphere_escape_bar_gyr = 0.
        p.basin_capacity_scatter_dex = 0.
        p.water_sea_level_feedback_exponent = 0.
        p.water_degassing_rate_gyr = 0.
        p.water_regassing_rate_gyr = .3
        one = np.ones(48)
        zero = np.zeros_like(one)
        phases = np.random.default_rng(42).uniform(0., .5, len(one))
        expected = np.where(phases < .125, 2., 2.125 - phases)
        for dt in (.05, .025):
            p.environment_step_gyr = dt
            with patch.object(m, "_mantle_rheology_state", return_value=(one, one, one)):
                env = m._planet_environment_history(
                    one, one, one, zero, zero, one * 2., one, one, zero, zero,
                    np.random.default_rng(42), p)
            np.testing.assert_allclose(env["earliest_ceti"], expected, rtol=0., atol=1e-12)
            np.testing.assert_allclose(env["optimistic_earliest_ceti"], expected)
            np.testing.assert_allclose(env["water"][:, -1], np.exp(-.3 * .5))
            self.assertLess(env["water_budget_error"], 1e-12)
            self.assertLess(env["atmosphere_budget_error"], 1e-12)


if __name__ == "__main__":
    unittest.main()
