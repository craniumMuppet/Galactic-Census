"""Regression tests for rare-event alive-now variance reduction (v5.2.9)."""
import math
import unittest

import numpy as np

import galactic_census as m


class AdaptiveAliveNowTests(unittest.TestCase):
    def test_default_and_legacy_both_available(self):
        self.assertEqual(m.ModelParams().alive_now_estimator, 'trend_adjusted_birth_history')
        self.assertIn('adaptive_birth_history', m.MODEL_ENUMS['alive_now_estimator'])
        self.assertIn('birth_history_convolution', m.MODEL_ENUMS['alive_now_estimator'])

    def test_constant_eligible_birth_rate_is_exact_at_multiple_bins(self):
        for width in [0.1, 0.02, 0.01]:
            with self.subTest(width=width):
                p = m.ModelParams(alive_convolution_bin_gyr=width,
                                  alive_rate_window_gyr=2.5,
                                  alive_rate_max_window_gyr=6.,
                                  t_civ_mean=.00035, t_civ_min=.0002)
                edges = np.minimum(np.arange(int(math.ceil(m.T_NOW/width))+1)*width, m.T_NOW)
                r = m.MCRResult()
                r._birth_convolution_weighted = np.diff(edges)*10000.
                r._birth_convolution_weight2 = np.diff(edges)*10000.
                r._birth_convolution_unweighted = np.diff(edges)*10000.
                got, se, ess, rate, h, count, method, sensitivity = m._adaptive_birth_history_estimate(r,p)
                desired = 10000.*float(m._lifetime_integrated_survival([m.T_NOW], p)[0])
                self.assertAlmostEqual(got, desired, places=8)
                self.assertAlmostEqual(rate, 10000., places=7)
                self.assertGreater(ess, 30)
                self.assertEqual(method, 'adaptive_birth_history')
                self.assertLess(sensitivity, 1e-9)

    def test_short_lifetime_no_hits_in_youngest_bin_still_estimates(self):
        p = m.ModelParams(alive_now_estimator='adaptive_birth_history')
        births = m.T_NOW - np.linspace(.1, 2.9, 55)
        a = m.MCRResult()
        m._add_convolution_births(a, births, np.full(len(births), m.T_NOW+2), 250., p)
        raw, _, _ = m._convolution_estimate(a,p)
        self.assertLess(raw, 0.001)
        m._finalize_result_estimators(a,p)
        self.assertGreater(a.n_alive_now, 1.)
        self.assertGreater(a.alive_adaptive_effective_cells, 20.)
        self.assertIn('adaptive_birth_history', a.alive_adaptive_method)

    def test_dead_environments_do_not_inflate_adaptive_births(self):
        p = m.ModelParams()
        eligible = m.MCRResult()
        excluded = m.MCRResult()
        births = m.T_NOW - np.linspace(.1, 2.9, 55)
        m._add_convolution_births(eligible,births,np.full(55, m.T_NOW+1),100.,p)
        m._add_convolution_births(excluded,births,np.full(55, m.T_NOW+1),100.,p)
        m._add_convolution_births(excluded,births,np.full(55, m.T_NOW-.01),99999.,p)
        self.assertEqual(m._adaptive_birth_history_estimate(eligible,p),
                         m._adaptive_birth_history_estimate(excluded,p))

    def test_weight_rescaling_changes_count_and_se_but_not_ess(self):
        p = m.ModelParams()
        births = m.T_NOW - np.linspace(.1, 2.8, 65)
        outputs = []
        for weight in [1., 10., 100.]:
            r=m.MCRResult()
            m._add_convolution_births(r,births,np.full(len(births),m.T_NOW+1),weight,p)
            outputs.append(m._adaptive_birth_history_estimate(r,p))
        for i, factor in [(1,10.),(2,100.)]:
            self.assertAlmostEqual(outputs[i][0], outputs[0][0]*factor)
            self.assertAlmostEqual(outputs[i][1], outputs[0][1]*factor)
            self.assertAlmostEqual(outputs[i][2], outputs[0][2])
            self.assertEqual(outputs[i][4], outputs[0][4])

    def test_invalid_adaptive_controls_are_rejected(self):
        for kwargs in [dict(alive_rate_window_gyr=0.),
                       dict(alive_rate_window_gyr=9., alive_rate_max_window_gyr=8.),
                       dict(alive_rate_min_unweighted_births=0)]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    m.validate_params(m.ModelParams(**kwargs))

    def test_high_o2_subset_replacement_is_consistent(self):
        p=m.ModelParams()
        ages=m.T_NOW-np.linspace(.1,2.9,65)
        base=m.MCRResult(n_intelligent=20000.,n_ever=22000.)
        removed=m.MCRResult(n_intelligent=3000.,n_ever=3300.)
        added=m.MCRResult(n_intelligent=5000.,n_ever=5500.)
        m._add_convolution_births(base,ages,np.full(65,m.T_NOW+1.),100.,p)
        m._add_convolution_births(removed,ages[:10],np.full(10,m.T_NOW+1.),100.,p)
        m._add_convolution_births(added,ages[:15],np.full(15,m.T_NOW+1.),100.,p)
        m._finalize_result_estimators(base,p)
        m._finalize_result_estimators(removed,p)
        m._finalize_result_estimators(added,p)
        upper=m._replace_result_subset(base,removed,added,p)
        self.assertGreater(upper.n_alive_now,base.n_alive_now)
        self.assertAlmostEqual(upper.n_intelligent,22000.)
        self.assertAlmostEqual(upper.n_ever,24200.)
        self.assertTrue(np.isfinite(upper.n_alive_now))

    def test_zero_recent_births_is_marked_unresolved(self):
        p=m.ModelParams(alive_rate_max_window_gyr=4.)
        r=m.MCRResult()
        m._add_convolution_births(r,[m.T_NOW-10.],[m.T_NOW+1],50.,p)
        got=m._adaptive_birth_history_estimate(r,p)
        self.assertTrue(math.isnan(got[0]))
        self.assertTrue(math.isnan(got[1]))
        self.assertEqual(got[6],'unresolved_no_recent_eligible_births')

    def test_low_support_cannot_be_mistaken_for_resolved_estimate(self):
        p=m.ModelParams()
        r=m.MCRResult()
        m._add_convolution_births(r,[m.T_NOW-1.],[m.T_NOW+1],100.,p)
        got=m._adaptive_birth_history_estimate(r,p)
        self.assertGreater(got[0],0.)
        self.assertEqual(got[2],1.)
        self.assertIn('low_support', got[6])

    def test_fast_comparison_uses_same_adaptive_method(self):
        p=m.ModelParams()
        births=m.T_NOW-np.linspace(.1,2.9,80)
        comp={}
        m._ensure_fast_comparison(comp,p)
        m._add_fast_convolution(comp,births,np.full(80,m.T_NOW+2),200.,p)
        comp['n_intelligent']=16000.
        m._finalize_fast_comparison(comp,p)
        r=m.MCRResult()
        m._add_convolution_births(r,births,np.full(80,m.T_NOW+2),200.,p)
        m._finalize_result_estimators(r,p)
        self.assertAlmostEqual(comp['n_alive_now'], r.n_alive_now)
        self.assertAlmostEqual(comp['alive_adaptive_effective_cells'],r.alive_adaptive_effective_cells)

    def test_adaptive_spatial_distribution_uses_eligible_recent_births(self):
        p=m.ModelParams(alive_now_estimator='adaptive_birth_history')
        r=m.MCRResult(n_alive_now=3.,alive_adaptive_window_gyr=3.)
        r._alive_distance_hist_weighted=np.zeros(len(m.ALIVE_DISTANCE_BIN_EDGES_KPC)-1)
        r._alive_distance_hist_weighted[-1]=1.  # misleading extremely sparse raw survivor
        for t in np.linspace(.1, 1.5, 40):
            r.civs.append({'r':m.R_SUN+1.,'phi':0.,'phi_reference_time':m.T_NOW,
                           'omega_rad_gyr':0.,'z':0.,'t_birth':m.T_NOW-t,
                           't_hab_end':m.T_NOW+1.,'statistical_weight':1.})
        r.civs_seen=len(r.civs)
        m._finalize_nearest_alive_civ(r,p)
        self.assertTrue(2000. < r.nearest_alive_civ_ly < 5000.)
        self.assertIn('eligible_birth_reservoir',r.nearest_alive_civ_method)


if __name__ == '__main__':
    unittest.main()
