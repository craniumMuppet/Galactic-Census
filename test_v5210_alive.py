"""v5.2.10 regression tests: trend estimation, unresolved semantics and spatial pairing."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import galactic_census as m


class TrendAndSpatialTests(unittest.TestCase):
    def hist(self, rate, width=.02, weight=1., params=None):
        p=params or m.ModelParams(alive_convolution_bin_gyr=width)
        edges=np.minimum(np.arange(int(math.ceil(m.T_NOW/width))+1)*width,m.T_NOW)
        x=.5*(edges[:-1]+edges[1:]); w=np.diff(edges)
        counts=np.asarray(rate(x),dtype=float)*w
        r=m.MCRResult()
        r._birth_convolution_weighted=counts*weight
        r._birth_convolution_weight2=counts*weight*weight
        r._birth_convolution_unweighted=counts
        return p,r

    def test_new_default_and_legacy_available(self):
        self.assertEqual(m.ModelParams().alive_now_estimator,'trend_adjusted_birth_history')
        self.assertIn('adaptive_birth_history',m.MODEL_ENUMS['alive_now_estimator'])
        self.assertIn('birth_history_convolution',m.MODEL_ENUMS['alive_now_estimator'])

    def test_constant_birth_rate_is_unbiased_at_different_bins(self):
        for width in [.1,.02,.01]:
            with self.subTest(width=width):
                p,r=self.hist(lambda x: np.full_like(x,10000.),width)
                out=m._trend_adjusted_birth_history_estimate(r,p)
                expected=10000.*float(m._lifetime_integrated_survival([m.T_NOW],p)[0])
                self.assertAlmostEqual(out[0],expected,places=5)
                self.assertAlmostEqual(out[3],10000.,places=4)
                self.assertAlmostEqual(out[6],0.,places=5)

    def test_growing_and_declining_exponential_birth_history_is_trend_corrected(self):
        for beta in [-.5, .3, 1., 1.6]:
            with self.subTest(slope=beta):
                rate=lambda x: 1000.*np.exp(beta*x)
                p,r=self.hist(rate)
                val=m._trend_adjusted_birth_history_estimate(r,p)
                # Present expected alive count is 0.35; stationary smoothing
                # would instead use many older births, potentially >4x high.
                self.assertLess(abs(val[0]-.35)/.35,.025)
                self.assertLess(abs(val[6]-beta),.01)
                self.assertGreater(val[2],30.)

    def test_weight_scaling_changes_count_and_se_not_slope_or_ess(self):
        rows=[]
        for weight in [1.,10.,1000.]:
            p,r=self.hist(lambda x: 1500.*np.exp(.5*x),weight=weight)
            rows.append(m._trend_adjusted_birth_history_estimate(r,p))
        for i,w in ((1,10.),(2,1000.)):
            self.assertAlmostEqual(rows[i][0],rows[0][0]*w,delta=rows[0][0]*w*1e-5)
            self.assertAlmostEqual(rows[i][1],rows[0][1]*w,delta=rows[0][1]*w*1e-5)
            self.assertAlmostEqual(rows[i][2],rows[0][2],places=5)
            self.assertAlmostEqual(rows[i][6],rows[0][6],places=8)

    def test_no_recent_birth_is_unresolved_not_zero_count_or_probability(self):
        p=m.ModelParams(alive_rate_max_window_gyr=4.)
        r=m.MCRResult()
        m._add_convolution_births(r,[m.T_NOW-10],[m.T_NOW+1],100.,p)
        m._finalize_result_estimators(r,p)
        self.assertTrue(math.isnan(r.n_alive_now))
        self.assertTrue(math.isnan(r.probability_any_alive_civ))
        self.assertIsNone(r.nearest_alive_civ_ly)
        self.assertIn('unresolved',r.n_alive_now_recent_method)

    def test_empty_histogram_is_unresolved_not_zero(self):
        p=m.ModelParams()
        r=m.MCRResult()
        m._finalize_result_estimators(r,p)
        self.assertTrue(math.isnan(r.n_alive_now))
        self.assertTrue(math.isnan(r.probability_any_alive_civ))

    def test_extremely_low_support_marked_unresolved(self):
        p=m.ModelParams()
        r=m.MCRResult()
        m._add_convolution_births(r,m.T_NOW-np.array([.2,1.,2.]),
                                  np.full(3,m.T_NOW+1),1000.,p)
        m._finalize_result_estimators(r,p)
        self.assertTrue(math.isnan(r.n_alive_now))
        self.assertTrue(math.isnan(r.probability_any_alive_civ))
        self.assertIn('unresolved_extremely_low_support',r.alive_trend_method)

    def test_short_epoch_step_detected_with_sufficient_recent_events(self):
        p,r=self.hist(lambda x: np.where(x<.1,1000.,8000.))
        m._finalize_result_estimators(r,p)
        self.assertIn('recent_100myr_model_mismatch',r.alive_trend_method)
        self.assertEqual(r.filter_counts['trend_alive_short_timescale_mismatch_flag'],1.)

    def test_rapid_step_undetectable_with_low_support_is_explicitly_flagged(self):
        p,r=self.hist(lambda x: np.where(x<.1,1.,100.),weight=200.)
        m._finalize_result_estimators(r,p)
        self.assertIn('recent_100myr_unresolved',r.alive_trend_method)
        self.assertEqual(r.filter_counts['trend_alive_short_timescale_unresolved_flag'],1.)

    def test_lifetime_time_trend_integrates_survival_not_mean_for_long_lifetimes(self):
        p=m.ModelParams(t_civ_mean=.2,t_civ_std=0.,t_civ_min=.2)
        self.assertAlmostEqual(m._trend_survival_exposure(1.,p),math.expm1(.2),delta=.0005)

    def test_fast_comparison_same_trend_method(self):
        p=m.ModelParams()
        births=m.T_NOW-np.linspace(.03,2.98,120)
        comp={};m._ensure_fast_comparison(comp,p)
        m._add_fast_convolution(comp,births,np.full(120,m.T_NOW+2.),100.,p)
        comp['n_intelligent']=12000.
        m._finalize_fast_comparison(comp,p)
        r=m.MCRResult()
        m._add_convolution_births(r,births,np.full(120,m.T_NOW+2),100.,p)
        m._finalize_result_estimators(r,p)
        self.assertAlmostEqual(comp['n_alive_now'],r.n_alive_now,places=9)
        self.assertEqual(comp['alive_trend_method'].split('_recent_')[0],
                         r.alive_trend_method.split('_recent_')[0])

    def test_exact_additive_spatial_hist_and_high_o2_replacement(self):
        p=m.ModelParams()
        base=m.MCRResult(n_intelligent=2000.,n_ever=2200.)
        removed=m.MCRResult(n_intelligent=400.,n_ever=450.)
        added=m.MCRResult(n_intelligent=600.,n_ever=700.)
        t=m.T_NOW-np.linspace(.1,2.5,75)
        for result,offset,count,weight in ((base,0.,75,100.),(removed,0.,15,100.),(added,1.,25,100.)):
            times=t[:count]
            rg=np.full(count,m.R_SUN+offset+.6)
            phi=np.zeros(count);z=np.zeros(count)
            end=np.full(count,m.T_NOW+2.)
            m._add_convolution_births(result,times,end,weight,p)
            m._add_eligible_age_distance(result,times,end,rg,phi,z,weight)
        # Make the removed spatial subset exactly a slice of base (same bins).
        removed._alive_eligible_age_distance_hist=np.zeros_like(base._alive_eligible_age_distance_hist)
        # Replace constructed subset by exact full-base sample contribution.
        extracted=m.MCRResult()
        m._add_eligible_age_distance(extracted,t[:15],np.full(15,m.T_NOW+2.),
                                     np.full(15,m.R_SUN+.6),np.zeros(15),np.zeros(15),100.)
        removed._alive_eligible_age_distance_hist=extracted._alive_eligible_age_distance_hist
        for r in (base,removed,added):
            m._finalize_result_estimators(r,p)
        upper=m._replace_result_subset(base,removed,added,p)
        expected=np.maximum(base._alive_eligible_age_distance_hist-
                            removed._alive_eligible_age_distance_hist+
                            added._alive_eligible_age_distance_hist,0.)
        np.testing.assert_allclose(upper._alive_eligible_age_distance_hist,expected)
        self.assertTrue(math.isfinite(upper.nearest_alive_civ_ly))
        self.assertIn('complete_eligible_age_distance_intensity',upper.nearest_alive_civ_method)
        self.assertAlmostEqual(upper.n_intelligent,2200.)

    def test_legacy_paired_spatial_does_not_disappear(self):
        p=m.ModelParams()
        base=m.MCRResult(n_alive_now=3.,alive_trend_window_gyr=3.,alive_trend_slope_per_gyr=0.)
        removed=m.MCRResult()
        added=m.MCRResult()
        for age in np.linspace(.1,2.5,50):
            base.civs.append({'r':m.R_SUN+1.,'phi':0.,'phi_reference_time':m.T_NOW,
                              'omega_rad_gyr':0.,'z':0.,'t_birth':m.T_NOW-age,
                              't_hab_end':m.T_NOW+1.,'statistical_weight':1.})
        base.civs_seen=50
        upper=m.MCRResult(n_alive_now=3.,alive_trend_window_gyr=3.,alive_trend_slope_per_gyr=0.)
        upper._legacy_spatial_mix=(base,removed,added)
        m._finalize_nearest_alive_civ(upper,p)
        self.assertTrue(2500.<upper.nearest_alive_civ_ly<5000.)
        self.assertIn('approximate_legacy_high_o2_reservoir_mixture',upper.nearest_alive_civ_method)

    def test_mixture_reservoir_is_unresolved_if_no_spatial_support(self):
        p=m.ModelParams()
        r=m.MCRResult(n_alive_now=2.,alive_trend_window_gyr=3.,alive_trend_slope_per_gyr=0.)
        r._legacy_spatial_mix=(m.MCRResult(),m.MCRResult(),m.MCRResult())
        m._finalize_nearest_alive_civ(r,p)
        self.assertIsNone(r.nearest_alive_civ_ly)
        self.assertAlmostEqual(r.probability_any_alive_civ,1.-math.exp(-2))

    def test_geological_multiplier_scales_exact_spatial_histogram_and_counts(self):
        p=m.ModelParams(geological_complexity_factor=.5,geological_complexity_name='test')
        r=m.MCRResult(n_alive_now=3.,n_alive_now_trend=3.,alive_trend_mc_se=1.,
                      alive_trend_birth_rate=3000.,alive_trend_window_gyr=3.,alive_trend_slope_per_gyr=.5)
        r._alive_eligible_age_distance_hist=np.ones((len(m.ALIVE_AGE_DISTANCE_BIN_EDGES_GYR)-1,
                                                     len(m.ALIVE_COARSE_DISTANCE_BIN_EDGES_KPC)-1))
        m._apply_geological_complexity_multiplier(r,p)
        self.assertAlmostEqual(r.n_alive_now,1.5)
        self.assertTrue(np.all(r._alive_eligible_age_distance_hist==.5))
        self.assertAlmostEqual(r.alive_trend_birth_rate,1500.)

    def test_json_checkpoint_sanitizer_preserves_missing_values_as_null(self):
        data={'nested':{'unknown':float('nan'),'uncertainty':float('inf'),'real':2.}}
        serial=json.dumps(m._json_sanitize(data),allow_nan=False)
        self.assertEqual(json.loads(serial)['nested']['unknown'],None)
        self.assertEqual(json.loads(serial)['nested']['real'],2.)
        self.assertTrue(math.isnan(m._float_or_nan(None)))

    def test_resolved_probability_any_matches_poisson_intensity(self):
        val,p_any,_=m._nearest_alive_from_intensity(2.,np.ones(len(m.ALIVE_COARSE_DISTANCE_BIN_EDGES_KPC)-1))
        self.assertTrue(val>0.)
        self.assertAlmostEqual(p_any,1.-math.exp(-2.))


if __name__=='__main__':
    unittest.main()
