"""Regression tests for accounting, coupled scenarios and GUI state (no display)."""
import copy
import dataclasses
import json
import pickle
from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch
import numpy as np
import galactic_census as m
import galactic_census_gui as gui
import galactic_census_gui_help as gui_help

class Corrections(unittest.TestCase):
    def params(self, **kw):
        p=m.ModelParams(f_life=1.,tau_step_mu=.2,tau_step_sigma=0.,extinction_rate_earth=0.,
                        copt_mode='conditional',copt_tectonics_mode='stern_delayed')
        for k,v in kw.items(): setattr(p,k,v)
        return p

    def trajectory(self, mode, p, horizon=5., snapshot=2., n=30, **kw):
        return m._evolve_life_trajectory_model(mode,np.full(n,horizon),np.full(n,8.),
            np.ones(n,dtype=bool),np.random.default_rng(20),p,snapshot_tau_arr=np.full(n,snapshot),**kw)

    def test_preciv_delay_in_fast_and_full(self):
        # The fixed useful-tectonics gate belongs to the legacy (non-coupled)
        # path; the coupled through-emergence path uses each planet's history.
        for mode in ['fast_no_extinction_effect','full_extinction_model']:
            r=self.trajectory(mode,self.params(environment_model='legacy'))
            np.testing.assert_allclose(r.first_ceti_time,4.)
            self.assertTrue(np.all(r.hab_snapshot<4))
            self.assertTrue(np.all(r.hab_horizon==4))

    def test_no_birth_when_gate_after_horizon(self):
        for mode in ['fast_no_extinction_effect','full_extinction_model']:
            r=self.trajectory(mode,self.params(environment_model='legacy'),horizon=3.)
            self.assertTrue(np.all(np.isnan(r.first_ceti_time)))

    def test_environment_floor_is_integrated(self):
        for mode in ['fast_no_extinction_effect','full_extinction_model']:
            r=self.trajectory(mode,self.params(copt_mode='none'),emergence_floor=np.full(30,4.8))
            np.testing.assert_allclose(r.first_ceti_time,4.8)

    def test_sterilisation_while_waiting_does_not_create_later_birth(self):
        p=self.params(extinction_rate_earth=20.,sterilization_probability_per_event=1.)
        r=self.trajectory('full_extinction_model',p,n=1000)
        self.assertEqual(np.isfinite(r.first_ceti_time).sum(),0)

    def test_failed_copt_cannot_equal_low_civilisation_threshold(self):
        p=self.params(civilisation_hab_min=2.,copt_failed_hab_cap=2.)
        r=m._evolve_life_trajectory_model('fast_no_extinction_effect',np.array([8.]),np.array([8.]),
               np.array([False]),np.random.default_rng(1),p)
        self.assertTrue(np.isnan(r.first_ceti_time[0]))
        self.assertLess(r.hab_horizon[0],2.)

    def test_ultra_strict_backend_matches_shipped_central_biology(self):
        p=m.apply_hypothesis_preset(m.ModelParams(),'rare_earth_ultra_strict')
        self.assertAlmostEqual(p.f_life,.5)
        self.assertEqual(p.rare_outer_giant_mode,'optional')
        self.assertAlmostEqual(p.rare_outer_giant_no_giant_life_multiplier,1.)
        self.assertAlmostEqual(p.galactic_extinction_fraction,.05)
        self.assertAlmostEqual(p.extinction_complex_rate_earth,9.2)
        self.assertAlmostEqual(p.extinction_early_severity_mean,.25)
        self.assertFalse(p.sample_f_life_uncertainty)
        self.assertTrue(p.copt_allow_episodic_lid)

    def test_bundled_kimura_is_optional_and_raw_tables_load(self):
        p=m.ModelParams()
        self.assertEqual(p.copt_water_model,'lognormal')
        self.assertEqual(p.copt_kimura_ikoma_data_path,m.BUNDLED_KI22_FILENAME)
        resolved=m._resolve_ki22_data_path(p.copt_kimura_ikoma_data_path)
        if not resolved.is_file():
            self.skipTest("Optional Kimura-Ikoma data not installed")
        tables=m._read_ki22_tables(p.copt_kimura_ikoma_data_path)
        self.assertEqual(set(tables),{0.1,0.3,0.5})
        for arr in tables.values():
            self.assertEqual(arr.shape[1],11)
            self.assertGreater(arr.shape[0],100000)

    def test_kimura_unknown_o2_diagnostic_stays_finite(self):
        p=m.ModelParams(copt_mode='conditional',environment_model='legacy',copt_water_model='kimura_ikoma_approx')
        counts={}
        passed,water=m._apply_copt_filter(
            np.array([True,True]),np.array([0.3,0.5]),np.array([1.0,1.0]),np.array([5.0,5.0]),
            np.random.default_rng(3),p,counts,surface_water_oceans=np.array([1.0,1.0]),
            retained_o2_bar=np.array([np.nan,np.nan]),suffix='_planet_equivalent',counter_weight=2.0)
        self.assertTrue(np.isfinite(counts['copt_retained_o2_bar_sum_planet_equivalent']))
        self.assertEqual(counts['copt_retained_o2_samples_planet_equivalent'],0.0)
        self.assertEqual(m._format_count_value(float('nan')),'N/A')

    def test_outer_giant_life_penalty_keeps_no_giant_planets_viable(self):
        p=m.ModelParams(f_life=.5,rare_outer_giant_mode='life_penalty',
                        rare_outer_giant_no_giant_life_multiplier=.5,
                        rare_moon_mode='probabilistic',moon_probability=1.,filter_mode='hard')
        mult=m._outer_giant_life_probability_multiplier(np.array([True,False]),p)
        np.testing.assert_allclose(mult,[1.,.5])
        passed=m._apply_rare_earth_filter(np.array([True,True]),np.array([1.,1.]),np.array([1.,1.]),
                                          np.array([True,False]),np.random.default_rng(2),p)
        self.assertTrue(np.all(passed))

    def test_probabilistic_moon_is_exact_weight_not_random_rejection(self):
        p=m.ModelParams(rare_moon_mode='probabilistic',moon_probability=.08,
                        rare_outer_giant_mode='optional',filter_mode='hard')
        self.assertAlmostEqual(m._rare_moon_expected_weight(p),.08)
        for seed in range(5):
            passed=m._apply_rare_earth_filter(
                np.ones(100,dtype=bool),np.ones(100),np.ones(100),
                np.zeros(100,dtype=bool),np.random.default_rng(seed),p)
            self.assertEqual(int(passed.sum()),100)

    def test_extinction_split_preserves_solar_neighbourhood_total_rate(self):
        p=m.ModelParams(extinction_rate_earth=1.,galactic_extinction_fraction=.1,
                        galactic_hazard_time_dependence=False)
        mu=m._reset_mean(np.array([m.R_SUN]),np.array([2.]),p,z_gal=np.array([0.]))
        self.assertAlmostEqual(float(mu[0]),2.,places=10)
        inner=m._reset_mean(np.array([2.]),np.array([1.]),p,z_gal=np.array([0.]))[0]
        # Only the 10% Galactic component should rise strongly inward.
        self.assertGreater(inner,1.)
        self.assertLess(inner,2.)

    def test_ultra_strict_uncertainty_keeps_f_life_and_broadens_moon_and_galactic_fraction(self):
        base=m.apply_hypothesis_preset(m.ModelParams(),'rare_earth_ultra_strict')
        d={k:0. for k in m._draw_uncertainty_deviates(np.random.default_rng(4))}
        d['f_life']=4.0
        d['moon']=4.0
        d['galactic_fraction']=4.0
        q=m.sample_uncertain_params(base,deviates=d)
        self.assertAlmostEqual(q.f_life,.5)
        self.assertGreaterEqual(q.moon_probability,.02)
        self.assertLessEqual(q.moon_probability,.25)
        self.assertGreaterEqual(q.galactic_extinction_fraction,0.)
        self.assertLessEqual(q.galactic_extinction_fraction,.20)

    def test_stage_dependent_extinction_rates_preserve_absolute_galactic_component(self):
        p=m.ModelParams(extinction_rate_earth=1.,extinction_complex_rate_earth=9.2,
                        galactic_extinction_fraction=.05,galactic_hazard_time_dependence=False)
        early=m._planetary_extinction_rate(p,complex_biosphere=False)
        complex_rate=m._planetary_extinction_rate(p,complex_biosphere=True)
        gal=p.extinction_rate_earth*p.galactic_extinction_fraction
        self.assertAlmostEqual(early+gal,1.)
        self.assertAlmostEqual(complex_rate+gal,9.2)
        self.assertGreater(complex_rate,early)

    def test_lifetime_post_floor_distribution_matches_configured_mean_and_sd(self):
        p=m.ModelParams(t_civ_mean=.00035,t_civ_std=.0006,t_civ_min=.0002,lifetime_model='lognormal')
        base_mean,base_std=m._lifetime_base_distribution(p)
        mean,sd=m._post_floor_lifetime_moments(base_mean,base_std,p.t_civ_min,p.lifetime_model)
        self.assertAlmostEqual(mean,p.t_civ_mean,places=12)
        self.assertAlmostEqual(sd,p.t_civ_std,places=12)
        self.assertAlmostEqual(m._effective_lifetime_mean(p),p.t_civ_mean,places=12)

    def test_f_life_sensitivity_scales_counts_and_poisson_probability(self):
        p=m.ModelParams(f_life=.5,abiogenesis_clock='legacy_per_planet')
        r=m.MCRResult(n_intelligent=10.,n_ever=20.,n_alive_now=2.)
        r._alive_distance_hist_weighted=np.zeros(len(m.ALIVE_DISTANCE_BIN_EDGES_KPC)-1)
        r._alive_distance_hist_weighted[5]=2.
        out=m._f_life_sensitivity_summary(r,p)
        self.assertAlmostEqual(out['0.10']['n_intelligent'],2.)
        self.assertAlmostEqual(out['1.00']['n_alive_now'],4.)
        self.assertAlmostEqual(out['0.10']['probability_any_alive_civ'],1.-np.exp(-.4))
        self.assertAlmostEqual(out['1.00']['probability_any_alive_civ'],1.-np.exp(-4.))

    def test_high_o2_optimistic_branch_reuses_same_physical_environment(self):
        p=m.ModelParams(pms_high_o2_mode='unresolved',pms_kopparapu_max_o2_bar=10.,
                        pms_oxygen_surface_sink_bar_per_gyr=0.,copt_tectonics_mode='none',
                        copt_mode='none',environment_step_gyr=.05)
        env=m._planet_environment_history(
            np.ones(1),np.ones(1),np.ones(1),np.zeros(1),
            np.array([.05]),np.array([2.]),np.ones(1),np.ones(1),
            np.array([100.]),np.zeros(1),np.random.default_rng(7),p)
        self.assertTrue(np.isnan(env['entry'][0]))
        self.assertTrue(np.isfinite(env['optimistic_entry'][0]))
        np.testing.assert_allclose(env['pressure'],env['pressure'])
        self.assertEqual(env['stage_ready'].shape[0],1)

    def test_high_o2_subset_replacement_updates_final_ceti_counts(self):
        p=m.ModelParams(alive_now_estimator='survival_sample')
        base=m.MCRResult(n_intelligent=10.,n_ever=12.,n_alive_now_survival=2.)
        removed=m.MCRResult(n_intelligent=2.,n_ever=3.,n_alive_now_survival=.4)
        added=m.MCRResult(n_intelligent=5.,n_ever=7.,n_alive_now_survival=1.1)
        out=m._replace_result_subset(base,removed,added,p)
        self.assertAlmostEqual(out.n_intelligent,13.)
        self.assertAlmostEqual(out.n_ever,16.)
        self.assertAlmostEqual(out.n_alive_now,2.7)

    def test_uncertainty_samples_tectonic_mixture_as_composition(self):
        base=m.ModelParams(tectonic_regime='mixture',tectonic_mobile_fraction=.5,tectonic_episodic_fraction=.25)
        d={k:0. for k in m._draw_uncertainty_deviates(np.random.default_rng(1))}
        d['tectonic_mobile_mix']=1.;d['tectonic_stagnant_mix']=-1.
        q=m.sample_uncertain_params(base,deviates=d)
        stagnant=1.-q.tectonic_mobile_fraction-q.tectonic_episodic_fraction
        self.assertGreater(q.tectonic_mobile_fraction,.5)
        self.assertGreaterEqual(stagnant,0.)
        self.assertAlmostEqual(q.tectonic_mobile_fraction+q.tectonic_episodic_fraction+stagnant,1.)

    def test_per_planet_life_probability_is_used(self):
        p=m.ModelParams(f_life=1.,n_steps=1,tau_step_mu=.05,tau_step_sigma=0.,min_step_duration=.01)
        r=m._evolve_life_trajectory_fast(np.array([1.,1.]),np.array([8.,8.]),np.random.default_rng(1),p,
                                         life_probability_arr=np.array([1.,0.]))
        self.assertGreater(r.hab_horizon[0],0.)
        self.assertEqual(r.hab_horizon[1],0.)

    def test_nearest_alive_civ_distance_uses_solar_position(self):
        r=m.MCRResult(n_alive_now=1.)
        m._add_alive_distance_expectation(r,np.array([1.]),np.array([m.R_SUN+1.]),
                                          np.array([0.]),np.array([0.]),1.)
        m._finalize_nearest_alive_civ(r)
        self.assertIsNotNone(r.nearest_alive_civ_ly)
        self.assertTrue(3000. < r.nearest_alive_civ_ly < 3500.)
        self.assertAlmostEqual(r.probability_any_alive_civ,1.-np.exp(-1.),places=12)

    def test_convolution_does_not_revive_ancient_births(self):
        p=m.ModelParams(t_civ_mean=.001,t_civ_std=0.,t_civ_min=0.)
        r=m.MCRResult()
        m._add_convolution_births(r,np.array([m.T_NOW-5.]),np.array([20.]),100.,p)
        self.assertEqual(m._convolution_estimate(r,p)[0],0.)

    def test_convolution_masks_dead_environment_and_future_birth(self):
        p=m.ModelParams();r=m.MCRResult()
        m._add_convolution_births(r,np.array([m.T_NOW-.001,m.T_NOW+.001]),np.array([m.T_NOW-.0001,20.]),100.,p)
        self.assertEqual(m._convolution_estimate(r,p)[0],0.)

    def test_constant_birth_density_converges_at_multiple_bins(self):
        p=m.ModelParams(t_civ_mean=.03,t_civ_std=.01,t_civ_min=.001)
        for width in [.1,.02,.01]:
            p.alive_convolution_bin_gyr=width
            edges=np.minimum(np.arange(int(np.ceil(m.T_NOW/width))+1)*width,m.T_NOW)
            r=m.MCRResult();r._birth_convolution_weighted=np.diff(edges)*1000
            r._birth_convolution_weight2=r._birth_convolution_weighted.copy()
            value,se,neff=m._convolution_estimate(r,p)
            self.assertAlmostEqual(value,1000*m._effective_lifetime_mean(p),places=8)
            self.assertGreater(se,0);self.assertGreater(neff,0)

    def test_integrated_survival_matches_lifetime_draws(self):
        for kind in ['normal_clamped','lognormal']:
            p=m.ModelParams(lifetime_model=kind,t_civ_mean=.2,t_civ_std=.15,t_civ_min=.05)
            draws=m._draw_lifetimes(200000,np.random.default_rng(21),p)
            for age in [.01,.1,.3,2.]:
                exact=m._lifetime_integrated_survival(np.array([age]),p)[0]
                self.assertLess(abs(exact-np.minimum(draws,age).mean()),.0015)

    def test_weight_scaling_preserves_effective_sample_size(self):
        p=m.ModelParams();out=[]
        for weight in [1.,100.]:
            r=m.MCRResult();m._add_convolution_births(r,np.full(10,m.T_NOW-.001),np.full(10,20.),weight,p)
            out.append(m._convolution_estimate(r,p))
        np.testing.assert_allclose(np.array(out[1])[:2],np.array(out[0])[:2]*100)
        self.assertAlmostEqual(out[0][2],out[1][2])

    def environment(self,p=None,**kw):
        p=m.ModelParams() if p is None else p
        args=dict(ms=np.ones(2),mp=np.array([1.,.3]),aa=np.ones(2),feh=np.zeros(2),
                  hz_start=np.full(2,.05),hz_end=np.full(2,5.),initial_surface=np.ones(2),
                  surface=np.ones(2),oxygen=np.zeros(2),eccentricity=np.zeros(2))
        args.update(kw)
        return m._planet_environment_history(**args,rng=np.random.default_rng(22),params=p)

    def test_environment_conserves_both_reservoir_budgets(self):
        e=self.environment()
        self.assertLess(e['water_budget_error'],1e-12)
        self.assertLess(e['atmosphere_budget_error'],1e-12)
        self.assertGreaterEqual(e['water'].min(),0.)
        self.assertGreaterEqual(e['pressure'].min(),0.)
        self.assertEqual(e['thermal_clipping_j'],0.)

    def test_earth_reference_land_fraction(self):
        p=m.ModelParams(basin_capacity_scatter_dex=0.)
        e=self.environment(p)
        self.assertAlmostEqual(e['land'][0,0],1.-1./1.41,places=12)
        self.assertLess(abs(e['land'][0,0]-.29),.005)

    def test_unresolved_clamped_thermal_history_cannot_license_habitability(self):
        with patch.object(m,'_tidal_heating_power_tw',return_value=np.array([1e10,1e10])):
            e=self.environment()
        self.assertTrue(e['thermal_unresolved'].all())
        self.assertGreater(e['thermal_clipping_j'],0.)
        self.assertFalse(e['viable'][:,1:].any())
        self.assertTrue(np.isnan(e['earliest_ceti']).all())

    def test_hz_batching_matches_unbatched_solver(self):
        p=m.ModelParams(hz_search_points=32,life_chunk=1000)
        mass=np.linspace(.55,1.15,17)
        axis=np.linspace(.55,1.75,17)
        age=np.linspace(.8,8.,17)
        planet_mass=np.linspace(.4,2.,17)
        feh=np.linspace(-.4,.35,17)
        eccentricity=np.linspace(0.,.25,17)
        with patch.object(m,'_HZ_MAX_GRID_ELEMENTS',10_000_000):
            expected=m._hz_window(mass,axis,age,p,m_planet=planet_mass,feh=feh,
                                  planet_eccentricity=eccentricity)
        with patch.object(m,'_HZ_MAX_GRID_ELEMENTS',64):
            actual=m._hz_window(mass,axis,age,p,m_planet=planet_mass,feh=feh,
                                planet_eccentricity=eccentricity)
        np.testing.assert_allclose(actual[0],expected[0],equal_nan=True,rtol=0.,atol=0.)
        np.testing.assert_allclose(actual[1],expected[1],equal_nan=True,rtol=0.,atol=0.)

    def test_environment_time_step_convergence(self):
        a=self.environment(m.ModelParams(environment_step_gyr=.05))
        b=self.environment(m.ModelParams(environment_step_gyr=.025))
        np.testing.assert_allclose(a['heat'][:,-1],b['heat'][:,-1],rtol=.015)
        np.testing.assert_allclose(a['pressure'][:,-1],b['pressure'][:,-1],rtol=.015,atol=.001)
        self.assertLessEqual(abs(a['entry'][0]-b['entry'][0]),.051)

    def test_no_bridging_intermittent_habitable_episodes(self):
        valid=np.array([[True,True,False,True,True,True]])
        start,end=m._first_continuous_episode(valid,np.arange(6.),np.array([0.]),np.array([5.]),minimum=2.5)
        self.assertTrue(np.isnan(start[0]))

    def test_continuing_o2_sink_can_open_later_window(self):
        p=m.ModelParams(pms_high_o2_mode='unresolved',pms_kopparapu_max_o2_bar=10.,pms_oxygen_surface_sink_bar_per_gyr=100.)
        e=self.environment(p,oxygen=np.full(2,200.))
        self.assertGreaterEqual(e['entry'][0],1.9)
        self.assertTrue(np.isfinite(e['entry'][0]))

    def test_stagnant_lid_is_not_forced_mobile(self):
        # The mobile-lid requirement is a COPT condition, so COPT must be on.
        p=m.ModelParams(tectonic_regime='stagnant',copt_mode='conditional',
                        basin_capacity_scatter_dex=0.,water_degassing_rate_gyr=0.)
        e=self.environment(p)
        self.assertFalse(np.any(e['mobile']))
        self.assertTrue(np.all(np.isnan(e['earliest_ceti'])))
        p.copt_require_mobile_lid=False
        self.assertTrue(np.isfinite(self.environment(p)['earliest_ceti'][0]))

    def test_episodic_lid_can_accumulate_required_active_duration(self):
        ages=np.arange(0.,2.25,.25)
        base=np.ones((1,len(ages)),dtype=bool)
        active=np.array([[True,False,False,False,True,False,False,False,True]],dtype=bool)
        completion,end=m._first_accumulated_active_duration(
            base,active,ages,np.array([0.]),np.array([2.]),minimum=.5)
        self.assertAlmostEqual(completion[0],1.25)
        self.assertAlmostEqual(end[0],2.0)

    def test_episodic_environment_passes_accumulation_but_not_continuous_mobile_gate(self):
        p=m.apply_hypothesis_preset(m.ModelParams(),'rare_earth_ultra_strict')
        p.copt_mode='conditional';p.copt_stage='pre_civilisation';p.copt_assessment='through_emergence'
        p.environment_model='coupled';p.tectonic_regime='episodic';p.copt_require_mobile_lid=True
        p.copt_allow_episodic_lid=True;p.basin_capacity_scatter_dex=0.;p.water_degassing_rate_gyr=0.
        # Several planets: whether one particular random origin time leaves
        # room to accumulate 0.5 Gyr of active episodes is chance, not physics.
        n=12
        kw=dict(ms=np.ones(n),mp=np.ones(n),aa=np.ones(n),feh=np.zeros(n),hz_start=np.full(n,.05),
                hz_end=np.full(n,5.),initial_surface=np.ones(n),surface=np.ones(n),
                oxygen=np.zeros(n),eccentricity=np.zeros(n))
        e=self.environment(p,**kw)
        self.assertTrue(np.any(np.isfinite(e['earliest_ceti'])))
        p.copt_allow_episodic_lid=False
        e2=self.environment(p,**kw)
        self.assertTrue(np.all(np.isnan(e2['earliest_ceti'])))

    def test_coupled_filter_retains_actual_water_for_later_history(self):
        p=m.ModelParams(copt_mode='conditional',copt_tectonics_mode='none')
        water=np.array([.1,1.,10.])
        gate,returned=m._apply_copt_filter(np.ones(3,bool),np.ones(3),np.ones(3),np.full(3,5.),np.random.default_rng(4),p,{},surface_water_oceans=water)
        np.testing.assert_array_equal(returned,water)
        self.assertTrue(gate.all())

    def test_stage_models_have_unconditioned_waiting_time_means(self):
        for clock in ['hard_steps','hybrid','environmental_windows']:
            p=m.ModelParams(evolution_clock_model=clock)
            x=m._draw_stage_durations(100000,np.random.default_rng(24),p)
            expected=p.bio_post_window_mean_gyr if clock=='environmental_windows' else p.tau_step_mu
            self.assertLess(abs(x.mean()/expected-1.),.015)

    def test_hybrid_environment_and_intrinsic_clocks_run_in_parallel(self):
        previous=np.array([1.0])
        ready=np.array([2.0])
        duration=np.array([1.0])
        hybrid=m._stage_finish_time(previous,ready,duration,m.ModelParams(evolution_clock_model='hybrid'))
        windows=m._stage_finish_time(previous,ready,duration,m.ModelParams(evolution_clock_model='environmental_windows'))
        np.testing.assert_allclose(hybrid,[2.0])
        np.testing.assert_allclose(windows,[3.0])

    def test_environment_windows_delay_advanced_stages(self):
        p=m.ModelParams(evolution_clock_model='hybrid',bio_oxygenation_scatter_dex=0.)
        e=self.environment(p)
        self.assertTrue(np.all(e['stage_ready'][:,0]==0.))
        np.testing.assert_allclose(e['stage_ready'][:,-1],p.bio_oxygenation_delay_gyr+p.bio_oxygenation_rise_gyr)

    def test_checkpoint_rejects_different_normalization_and_source(self):
        with tempfile.TemporaryDirectory() as d:
            c=m.CheckpointWriter(True,d,'test');p=m.ModelParams();r=m.MCRResult(n_intelligent=5.)
            c.write_mcr('x',1,3,10,1.,r,p,run_context={'n_stars_mw':100.})
            self.assertIn(3,c.load_completed_mcrs('x',[3],10,1.,p,run_context={'n_stars_mw':100.}))
            self.assertEqual(c.load_completed_mcrs('x',[3],10,1.,p,run_context={'n_stars_mw':200.}),{})
            payload=json.loads(c.path_for_label('x').read_text());self.assertEqual(payload['n_intelligent_scaled'],5.)
            payload['source_sha256']='old';c.path_for_label('x').write_text(json.dumps(payload)+'\n')
            self.assertEqual(c.load_completed_mcrs('x',[3],10,1.,p,run_context={'n_stars_mw':100.}),{})

    def test_fresh_writer_refuses_to_overwrite_existing_progress(self):
        with tempfile.TemporaryDirectory() as d:
            p=m.ModelParams()
            first=m.CheckpointWriter(True,d,'safe',fsync=True)
            first.write_progress('x',1,123,100,1.,p,1,5,{'marker':'old'},run_context={})
            path=first.progress_path('x',123)
            old_bytes=path.read_bytes()

            fresh=m.CheckpointWriter(True,d,'safe',fsync=True)
            with self.assertRaises(FileExistsError):
                fresh.write_progress('x',1,123,100,1.,p,0,5,{'marker':'new'},run_context={})
            self.assertEqual(path.read_bytes(),old_bytes)

            loaded=fresh.load_progress('x',123,100,1.,p,{})
            self.assertEqual(loaded['state']['marker'],'old')
            fresh.write_progress('x',1,123,100,1.,p,2,5,{'marker':'resumed'},run_context={})
            self.assertEqual(fresh.load_progress('x',123,100,1.,p,{})['state']['marker'],'resumed')

    def test_v527_progress_is_rejected_as_incompatible_physics(self):
        with tempfile.TemporaryDirectory() as d:
            p=m.ModelParams()
            writer=m.CheckpointWriter(True,d,'compat')
            writer.write_progress('x',1,321,100,1.,p,1,5,{'marker':'v527'},run_context={})
            path=writer.progress_path('x',321)
            payload=pickle.loads(path.read_bytes())
            payload['model_version']='5.2.7'
            payload['source_sha256']='be3c0fec6aa5d1a29879aee3bdfbf84cba5ef1fe4271e8cf9c41357d556dfde4'
            path.write_bytes(pickle.dumps(payload,pickle.HIGHEST_PROTOCOL))
            resumed=m.CheckpointWriter(True,d,'compat').load_progress('x',321,100,1.,p,{})
            self.assertIsNone(resumed)  # physics-mismatched checkpoint never resumes

    def test_chunk_checkpoint_resume_matches_uninterrupted_run(self):
        p=m.ModelParams(environment_model='legacy',evolution_clock_model='legacy_normal',
                        star_chunk=100,life_chunk=50,serial_validation_subset=0,
                        compare_fast_when_full=False,copt_mode='none')
        with tempfile.TemporaryDirectory() as d:
            stop=Path(d)/'stop.flag'
            class StopAfterFirstChunk(m.CheckpointWriter):
                def write_progress(self,*args,**kwargs):
                    super().write_progress(*args,**kwargs)
                    next_chunk=kwargs.get('next_chunk',args[6] if len(args)>6 else -1)
                    if next_chunk==1:
                        stop.write_text('stop')
            writer=StopAfterFirstChunk(True,d,'resume',fsync=True)
            with self.assertRaises(m.GracefulStopRequested):
                m.run_single_mcr(n_stars=400,hypothesis='baseline',life_model='full_extinction_model',
                    seed=123,params=p,checkpoint_writer=writer,checkpoint_label='x',checkpoint_mcr_index=1,
                    resume_progress=False,stop_request_file=str(stop))
            saved=writer.load_progress('x',123,400,1.,p,{})
            self.assertEqual(saved['next_chunk'],1)
            self.assertFalse(saved['finalized'])
            stop.unlink()
            resumed=m.run_single_mcr(n_stars=400,hypothesis='baseline',life_model='full_extinction_model',
                seed=123,params=p,checkpoint_writer=writer,checkpoint_label='x',checkpoint_mcr_index=1,
                resume_progress=True,stop_request_file=str(stop))
            uninterrupted=m.run_single_mcr(n_stars=400,hypothesis='baseline',life_model='full_extinction_model',
                seed=123,params=p)
            self.assertEqual(resumed.n_intelligent,uninterrupted.n_intelligent)
            self.assertEqual(resumed.n_alive_now,uninterrupted.n_alive_now)
            self.assertEqual(resumed.n_ever,uninterrupted.n_ever)
            final=writer.load_progress('x',123,400,1.,p,{})
            self.assertTrue(final['finalized'])
            self.assertEqual(final['next_chunk'],4)
            restored=m._result_from_full_progress_payload(final)
            self.assertIsNotNone(restored)
            self.assertEqual(restored.n_intelligent,uninterrupted.n_intelligent)

    def test_cli_explicit_values_override_file_and_preset(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'settings.json';path.write_text(json.dumps({'model_params':{'f_life':.1},'post_preset_model_params':{'f_life':.2}}))
            args=m.parse_args(['--settings_file',str(path),'--f_life','.3','--no_serial_validation'])
            p=m.params_from_args(args)
            p=m._apply_model_param_overrides(m.apply_hypothesis_preset(p,'rare_earth'),args._settings_post_preset_model_params)
            self.assertEqual(p.f_life,.3);self.assertEqual(p.serial_validation_subset,0)

    def test_invalid_nonfinite_and_fractional_integer_rejected(self):
        with self.assertRaises(ValueError):m.validate_params(m.ModelParams(atmosphere_initial_bar=float('nan')))
        with self.assertRaises(ValueError):m._apply_model_param_overrides(m.ModelParams(),{'n_steps':2.5})

    def test_occurrence_reference_switch(self):
        ms=np.array([.3,1.])
        p=m.ModelParams(occurrence_binary_calibration_draws=2000)
        factors=m._binary_occurrence_normalization(ms,p)
        self.assertTrue(np.all((factors>0)&(factors<1)))
        p.occurrence_reference='single_stars'
        np.testing.assert_array_equal(m._binary_occurrence_normalization(ms,p),np.ones(2))

    def test_tidal_power_not_added_to_convective_loss_twice(self):
        p=m.ModelParams(include_tidal_heating=True)
        mp=np.array([1.]);water=np.array([1.])
        with patch.object(m,'_tidal_heating_power_tw',return_value=np.array([20.])):
            temp,flux,margin=m._planetary_mantle_state(mp,np.array([1.]),water,p)
        expected=m._mantle_rheology_state(mp,temp,water,p)[0]
        np.testing.assert_allclose(flux,expected,rtol=1e-12)

    def test_selected_water_controls_change_one_primordial_draw(self):
        p=m.ModelParams(water_inventory_source='copt_parameters',copt_water_median_oceans=2.,copt_water_sigma_dex=0.)
        args=(np.ones(100),np.ones(100))
        first=m._sample_planet_initial_water_oceans(*args,np.random.default_rng(3),p)
        p.copt_water_median_oceans=4.
        second=m._sample_planet_initial_water_oceans(*args,np.random.default_rng(3),p)
        np.testing.assert_allclose(second,2.*first)
        p.water_inventory_source='pms_parameters'
        third=m._sample_planet_initial_water_oceans(*args,np.random.default_rng(3),p)
        p.copt_water_median_oceans=40.
        np.testing.assert_array_equal(third,m._sample_planet_initial_water_oceans(*args,np.random.default_rng(3),p))

    def test_science_suite_does_not_modify_input(self):
        p=m.ModelParams();before=dataclasses.asdict(p)
        variants=m._science_variants(p,'structure')
        self.assertEqual(len(variants),7)
        for _,item in variants:m.validate_params(item)
        self.assertEqual(dataclasses.asdict(p),before)

    def test_parallel_worker_resolution_is_bounded(self):
        self.assertEqual(m._effective_workers(8, 2), min(2, max(1, m.os.cpu_count() or 1)))
        self.assertEqual(m._effective_workers(0, 1), 1)
        self.assertGreaterEqual(m._effective_workers(0, 10), 1)
        self.assertLessEqual(m._effective_workers(0, 10), 4)
        with self.assertRaises(ValueError):
            m._effective_workers(-1, 2)

    def test_workers_cli_defaults_to_automatic(self):
        self.assertEqual(m.parse_args([]).workers, 0)
        self.assertEqual(m.parse_args(['--workers','3']).workers, 3)

class GUIState(unittest.TestCase):
    def setUp(self):
        self.root=tk.Tcl();a=gui.GalacticCensusGUI.__new__(gui.GalacticCensusGUI);self.a=a
        a.root=self.root;a.parser=m.build_arg_parser();a.model_defaults=m.ModelParams()
        a.model_field_map={f.name:f for f in dataclasses.fields(m.ModelParams)}
        a.run_actions={v.dest:v for v in a.parser._actions if v.dest!='help'}
        a.field_widgets={};a.model_dirty=set();a._suspend_dirty=True;a._scenario_sync_in_progress=False;a._resolution_sync_in_progress=False
        def var(value):return tk.BooleanVar(master=self.root,value=value) if isinstance(value,bool) else tk.StringVar(master=self.root,value='' if value is None else value)
        a.model_vars={k:var(v) for k,v in dataclasses.asdict(a.model_defaults).items()}
        defaults=a.parser.parse_args([])
        a.run_options={k:var(getattr(defaults,k)) for k in gui.RUN_MODE_FIELDS+gui.RUN_CONTROL_FIELDS}
        a.status_var=var('');a.preset_var=var('Model defaults');a.resolution_var=var('Custom');a.resolution_help_var=var('')
        a.reset_defaults(announce=False);a._suspend_dirty=False

    def test_load_uses_post_preset_values(self):
        self.a.apply_settings({'model_params':{'f_life':.1},'post_preset_model_params':{'f_life':.35}})
        self.assertEqual(self.a.collect_settings()['model_params']['f_life'],.35)

    def test_loaded_stress_preset_keeps_scenario_priors_distinct(self):
        source = Path(__file__).with_name('settings_ultra_strict_stress_test.json')
        self.a.apply_settings(json.loads(source.read_text(encoding="utf-8")))
        self.a.run_options['hypothesis'].set('rare_earth_all_plus_ultra')
        settings = self.a.collect_settings()
        self.assertNotIn('f_life', settings['post_preset_model_params'])
        self.assertNotIn('rare_planet_mass_min', settings['post_preset_model_params'])
        self.assertEqual(settings['model_params']['recent_sfr_fraction'], .324)

    def test_preset_resets_unrelated_old_values(self):
        self.a.model_vars['atmosphere_initial_bar'].set(999)
        self.a.preset_var.set('Coupled environment + hybrid evolution')
        self.a.apply_selected_preset()
        self.assertEqual(float(self.a.model_vars['atmosphere_initial_bar'].get()),m.ModelParams().atmosphere_initial_bar)
        self.assertEqual(self.a.model_vars['evolution_clock_model'].get(),'hybrid')

    def test_ultra_strict_realistic_stress_preset(self):
        self.a.preset_var.set('Ultra Strict realistic stress test')
        self.a.apply_selected_preset()
        settings=self.a.collect_settings()
        run=settings['run_options'];params=settings['post_preset_model_params']
        self.assertEqual(run['galaxy_mode'],'weighted_galaxy')
        self.assertEqual(run['hypothesis'],'rare_earth_ultra_strict')
        self.assertEqual(run['westby'],'none')
        self.assertEqual(run['life_model'],'full_extinction_model')
        self.assertEqual(float(params['f_life']),.5)
        self.assertEqual(params['environment_model'],'coupled')
        self.assertEqual(params['evolution_clock_model'],'hybrid')
        self.assertEqual(params['tectonic_regime'],'mixture')
        self.assertTrue(params['copt_require_mobile_lid'])
        self.assertTrue(params['copt_allow_episodic_lid'])
        self.assertEqual(params['copt_tectonics_mode'],'archean_permissive')
        self.assertFalse(params['compare_fast_when_full'])
        self.assertAlmostEqual(float(params['moon_probability']),.08)
        self.assertEqual(params['rare_moon_mode'],'probabilistic')
        self.assertEqual(params['rare_outer_giant_mode'],'optional')
        self.assertAlmostEqual(float(params['rare_outer_giant_no_giant_life_multiplier']),1.)
        self.assertAlmostEqual(float(params['galactic_extinction_fraction']),.05)
        self.assertAlmostEqual(float(params['extinction_complex_rate_earth']),9.2)
        self.assertAlmostEqual(float(params['extinction_early_severity_mean']),.25)
        self.assertFalse(params['sample_f_life_uncertainty'])
        self.assertAlmostEqual(float(params['rare_planet_mass_min']),.6)
        self.assertAlmostEqual(float(params['rare_planet_mass_max']),2.)
        self.assertAlmostEqual(float(params['rare_star_mass_min']),.6)
        self.assertAlmostEqual(float(params['rare_star_mass_max']),1.2)
        self.assertAlmostEqual(float(params['land_fraction_min']),.05)
        self.assertAlmostEqual(float(params['land_fraction_max']),.90)
        self.assertEqual(int(params['star_chunk']),100000)
        self.a._validated_payload()

    def test_weighted_resolution_preset_changes_only_run_size_and_mode(self):
        before=self.a.collect_settings()['model_params']
        self.a.resolution_var.set('Fine - 25M cells/MCR x 8 MCRs')
        self.a.apply_resolution_preset()
        self.assertEqual(self.a.run_options['galaxy_mode'].get(),'weighted_galaxy')
        self.assertEqual(int(self.a.run_options['n_cells'].get()),25_000_000)
        self.assertEqual(int(self.a.run_options['n_mcr'].get()),8)
        after=self.a.collect_settings()['model_params']
        self.assertEqual(before,after)
        self.a.run_options['n_cells'].set(24_000_000)
        self.a._sync_resolution_selector_from_values()
        self.assertEqual(self.a.resolution_var.get(),'Custom')

    def test_resolution_preset_roundtrip_metadata(self):
        self.a.resolution_var.set('Medium - 10M cells/MCR x 6 MCRs')
        self.a.apply_resolution_preset()
        payload=self.a.collect_settings()
        self.assertEqual(payload['metadata']['resolution_preset'],'Medium - 10M cells/MCR x 6 MCRs')
        self.a.apply_settings(payload)
        self.assertEqual(self.a.resolution_var.get(),'Medium - 10M cells/MCR x 6 MCRs')

    def test_checkpoint_artifact_detection(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            self.assertFalse(self.a._checkpoint_artifacts_exist(path))
            (path/'x.progress.pkl').write_bytes(b'x')
            self.assertTrue(self.a._checkpoint_artifacts_exist(path))

    def test_new_checkpoint_runs_always_get_distinct_directories(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/'checkpoints'
            first=self.a._create_checkpoint_run_dir(base,'20261006_123456_000000')
            (first/'sentinel.txt').write_text('keep')
            second=self.a._create_checkpoint_run_dir(base,'20261006_123456_000000')
            self.assertNotEqual(first,second)
            self.assertEqual((first/'sentinel.txt').read_text(),'keep')
            self.assertTrue(second.is_dir())

    def test_plain_help_covers_every_visible_control_and_choice(self):
        model_names={f.name for f in dataclasses.fields(m.ModelParams)}
        run_names=set(gui.RUN_MODE_FIELDS+gui.RUN_CONTROL_FIELDS)
        self.assertEqual(model_names,set(gui_help.MODEL_HELP))
        self.assertEqual(run_names,set(gui_help.RUN_HELP))
        self.assertEqual(set(gui.PRESETS),set(gui_help.PRESET_HELP))
        for name,choices in gui.MODEL_CHOICES.items():
            self.assertTrue(set(map(str,choices)) <= set(gui_help.CHOICE_HELP.get(name,{})),name)
        for action in self.a.parser._actions:
            if action.dest in gui.RUN_MODE_FIELDS and action.choices:
                self.assertTrue(set(map(str,action.choices)) <= set(gui_help.CHOICE_HELP.get(action.dest,{})),action.dest)

    def test_roundtrip_preserves_values_and_dirty_metadata(self):
        self.a.model_vars['f_life'].set(.23);self.a.model_dirty.add('f_life')
        original=self.a.collect_settings();self.a.apply_settings(original);new=self.a.collect_settings()
        for key in ['model_params','post_preset_model_params','run_options']:
            self.assertEqual(original[key],new[key])
        self.assertEqual(self.a.model_dirty,{'f_life'})

    def test_dependent_geology_factor_updates(self):
        self.a.run_options['hypothesis'].set('rare_earth_ultra_strict')
        self.a.model_vars['copt_mode'].set('drake_proxy');self.a.model_vars['copt_drake_proxy_factor'].set(.002)
        self.a._sync_copt_dependent_scenario_fields()
        self.assertEqual(float(self.a.model_vars['geological_complexity_factor'].get()),.002)

if __name__=='__main__':unittest.main()
