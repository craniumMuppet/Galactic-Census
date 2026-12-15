"""Regression tests for extinction recovery, with fixed draws per planet."""
import math
import unittest
from unittest.mock import Mock, patch

import numpy as np

import galactic_census as m


def _params(**kwargs):
    settings = dict(
        n_steps=1, f_life=1., importance_sampling=False,
        evolution_clock_model="hybrid", extinction_rate_earth=1.,
        extinction_complex_rate_earth=2., galactic_extinction_fraction=0.,
        recovery_rate=100., extinction_progress_recovery_target=.9,
        sterilization_probability_per_event=0., biodiv_reset_threshold=.02,
    )
    settings.update(kwargs)
    return m.ModelParams(**settings)


def _run(p, times, accepted, duration=1., clock=None, **kwargs):
    """Fix early-stage thinning draws below or above the 1/2 acceptance rate."""
    accepted = np.asarray(accepted, dtype=bool)
    n, count = accepted.shape
    rng = Mock()
    rng.poisson.return_value = np.full(n, count)
    rng.random.side_effect = [
        np.zeros(n), np.ones((n, count)), *np.where(accepted.T, .1, .9)]
    with patch.object(m, "_sample_extinction_times", return_value=np.tile(times, (n, 1))), \
            patch.object(m, "_draw_extinction_severities", return_value=np.full((n, count), .8)), \
            patch.object(m, "_draw_stage_durations", return_value=np.full((n, p.n_steps), duration)):
        return m._evolve_life_trajectory_extinction(
            np.full(n, 3.02), np.full(n, m.R_SUN), rng, p,
            biological_clock=clock, **kwargs)


class ExtinctionRecovery(unittest.TestCase):
    def test_warm_planet_unchanged_by_slowed_neighbor(self):
        p = _params(n_steps=5)
        # The final wait finishes before the disturbance, and recovery ends
        # before the readiness gate at 3.0. The window closes at 3.02.
        for rates in ([1.], [1., 1.], [1., .3]):
            with self.subTest(rates=rates):
                n = len(rates)
                clock = None
                if min(rates) < 1.:
                    clock = m._BiologicalClock(np.array([0., 4.]),
                                               np.column_stack((rates, rates)), np.zeros(n))
                result = _run(
                    p, [2.5], [[True]] * n, duration=.2, clock=clock,
                    stage_ready_times=np.tile([0., .6375, 1.35, 2.1375, 3.], (n, 1)),
                    emergence_windows=m._EmergenceWindows([[(.5, 3.02)]] * n, np.zeros(n)))
                self.assertAlmostEqual(result.first_ceti_time[0], 3.)

    def test_rejected_candidate_cannot_recover_biodiversity_twice(self):
        p = _params()
        # Both ordinary disturbances occur during the same recovery pause.
        # The accepted loss at .12 sees exactly .02 Gyr of logistic recovery.
        after = .2 / (1. + 4. * math.exp(-2.))
        delay = math.log(9. * (1. - after) / after) / 100.
        expected = .12 + delay + .9  # .9 Gyr of biological work still pending
        for n in (1, 2):
            clock = m._BiologicalClock(np.array([0., 4.]), np.ones((n, 2)), np.zeros(n))
            for local_clock in (None, clock):
                with self.subTest(n=n, explicit_clock=local_clock is not None):
                    accepted = [[True, False, True], [True, True, True]][:n]
                    out = _run(p, [.1, .11, .12], accepted, clock=local_clock)
                    self.assertAlmostEqual(out.first_ceti_time[0], expected)

    def test_setback_preserves_emergence_floor(self):
        p = _params(extinction_radiation_speedup=.5)
        for clock in (None, m._BiologicalClock(np.array([0., 4.]), np.ones((1, 2)), np.zeros(1))):
            out = _run(p, [.5], [[True]], clock=clock, emergence_floor=np.array([2.]))
            self.assertAlmostEqual(out.first_ceti_time[0], 2.)

    def test_serial_and_vector_pauses_agree_for_overlapping_disturbances(self):
        p = _params(extinction_radiation_speedup=.2)
        vector = _run(p, [.1, .12], [[True, True]])
        rng = Mock()
        rng.poisson.return_value = 2
        rng.random.side_effect = [0., np.ones(2), .1, .1]
        with patch.object(m, "_sample_extinction_times", return_value=np.array([[.1, .12]])), \
                patch.object(m, "_draw_extinction_severities", return_value=np.full(2, .8)), \
                patch.object(m, "_draw_step_duration", return_value=1.):
            level, finish = m._evolve_life(3.02, m.R_SUN, rng, p)
        self.assertEqual(level, 4.)
        self.assertAlmostEqual(finish, vector.first_ceti_time[0])


if __name__ == "__main__":
    unittest.main()
