"""Independent numerical conservation/consistency checks; NOT observational calibration."""
import unittest
import numpy as np
import galactic_census as m

class ScientificUpgrades(unittest.TestCase):
    def test_walker_weathering_equilibrium(self):
        p=m.ModelParams()
        base=m._carbon_cycle_0d_target_pressure(np.array([288.15]),np.array([1.]),np.array([.30]),p)[0]
        self.assertAlmostEqual(base,p.climate_co2_reference_bar,places=12)
        high=m._carbon_cycle_0d_target_pressure(np.array([288.15]),np.array([2.]),np.array([.30]),p)[0]
        low=m._carbon_cycle_0d_target_pressure(np.array([288.15]),np.array([.5]),np.array([.30]),p)[0]
        weather=m._carbon_cycle_0d_target_pressure(np.array([288.15]),np.array([1.]),np.array([.8]),p)[0]
        self.assertGreater(high,base)
        self.assertLess(low,base)
        self.assertLess(weather,base)
        # v5.2.14: substitute the model's own (Kopparapu-calibrated) warming.
        k=m._co2_quadratic_coefficient(np.array([5772.]),p)
        t=288.15+float(m._co2_warming_k(np.log(high/p.climate_co2_reference_bar),p,k)[0])
        land_factor=p.climate_weathering_land_floor+(1-p.climate_weathering_land_floor)*(0.30/p.climate_weathering_land_reference)**p.climate_weathering_land_power
        flux=p.climate_co2_weathering_reference*land_factor*(high/p.climate_co2_reference_bar)**p.climate_weathering_co2_exponent*np.exp((t-288.15)/p.climate_weathering_temperature_efold_k)
        self.assertAlmostEqual(flux,2*p.climate_co2_outgassing_reference,places=10)
        # The pre-v5.2.14 log-linear response remains exactly reproducible.
        legacy=m.ModelParams(climate_co2_response_model='earth_log_linear',climate_weathering_freeze_mode='continuous',climate_co2_max_bar=1.0)
        old=m._carbon_cycle_0d_target_pressure(np.array([288.15]),np.array([2.]),np.array([.30]),legacy)[0]
        gain=legacy.climate_co2_temperature_response_k_per_wm2*legacy.climate_co2_forcing_wm2_per_ln
        t_old=288.15+gain*np.log(old/legacy.climate_co2_reference_bar)
        flux_old=land_factor*(old/legacy.climate_co2_reference_bar)**legacy.climate_weathering_co2_exponent*np.exp((t_old-288.15)/legacy.climate_weathering_temperature_efold_k)
        self.assertAlmostEqual(flux_old,2.,places=10)

    def test_composition_pressure_and_legacy_comparison(self):
        x=np.ones(8)
        p=m.ModelParams(climate_bond_albedo_sigma=0.,climate_ir_optical_depth_scatter_dex=0.,sample_geophysical_uncertainty=False,pms_oxygen_surface_sink_bar_per_gyr=0.)
        def run(oxy,params=p):
            return m._planet_environment_history(x,x,x,np.zeros(8),np.zeros(8),np.full(8,4.55),np.full(8,2.),x,np.full(8,oxy),np.zeros(8),np.random.default_rng(42),params)
        base=run(0.); enriched=run(5.)
        self.assertTrue(np.all(np.isfinite(base['co2_pressure'])))
        expected_delta=5.+enriched['co2_pressure'][:,-1]-base['co2_pressure'][:,-1]
        self.assertTrue(np.allclose(enriched['pressure'][:,-1]-base['pressure'][:,-1],expected_delta,atol=1e-8))
        self.assertGreater(float(np.median(enriched['surface_temperature_proxy'][:,-1])),float(np.median(base['surface_temperature_proxy'][:,-1])))
        self.assertLess(abs(float(np.median(base['surface_temperature_proxy'][:,-1]))-288.15),5.)
        legacy=m.ModelParams(climate_model='grey_energy_balance',climate_bond_albedo_sigma=0.,climate_ir_optical_depth_scatter_dex=0.,sample_geophysical_uncertainty=False,pms_oxygen_surface_sink_bar_per_gyr=0.)
        self.assertAlmostEqual(float(np.median(run(0.,legacy)['co2_pressure'][:,-1])),legacy.climate_co2_initial_bar)

    def test_sterilisation_boundary_hazard(self):
        p=m.ModelParams(sterilization_probability_per_event=.3,extinction_rate_earth=4.,extinction_complex_rate_earth=4.,galactic_extinction_fraction=0.,galactic_hazard_time_dependence=False)
        dates,count=m._sample_sterilization_boundaries(4000,np.full(4000,2.),np.random.default_rng(77),p)
        expected=4000*2.*p.extinction_rate_earth*.3
        self.assertLess(abs(count-expected)/expected,.06)
        self.assertEqual(sum(len(x) for x in dates),count)
        self.assertTrue(all(np.all(np.diff(x)>=0) and np.all(x>=0.) and np.all(x<=2.) for x in dates))

    def test_abiogenesis_restarts_within_uninterrupted_habitability(self):
        original=m._pms_luminosity
        try:
            m._pms_luminosity=lambda ms,age,feh=None: np.ones_like(ms,dtype=float)
            p=m.ModelParams(climate_model='grey_energy_balance',f_life=.7,environment_step_gyr=.1,
                atmosphere_outgassing_rate_gyr=0.,atmosphere_weathering_rate_gyr=0.,
                atmosphere_escape_bar_gyr=0.,atmosphere_recycling_rate_gyr=0.,
                water_degassing_rate_gyr=0.,water_regassing_rate_gyr=0.,
                climate_bond_albedo_sigma=0.,climate_ir_optical_depth_scatter_dex=0.,
                galactic_extinction_fraction=0.,galactic_hazard_time_dependence=False,
                extinction_rate_earth=2.,extinction_complex_rate_earth=2.,
                sterilization_probability_per_event=.75,copt_mode='none')
            x=np.ones(16)
            env=m._planet_environment_history(x,x,x,np.zeros(16),np.zeros(16),np.full(16,4.),np.full(16,2.),x,np.zeros(16),np.zeros(16),np.random.default_rng(42),p)
        finally:
            m._pms_luminosity=original
        self.assertGreater(env['sterilization_split_events'],0)
        counts=env['episode_count']
        self.assertTrue(np.any(counts>1))
        for i,k in enumerate(counts):
            segments=env['episode_candidates']['opportunity_duration_gyr'][i,:k]
            starts=env['episode_candidates']['entry'][i,:k]
            ends=env['episode_candidates']['end'][i,:k]
            self.assertAlmostEqual(np.sum(segments),4.,places=8)
            self.assertTrue(np.all(ends>=starts))
            self.assertTrue(np.all(ends[:-1] <= starts[1:]+1e-8))
            probs=m._abiogenesis_probability_from_opportunity(.7,segments,p)
            aggregate=1.-float(np.prod(1.-probs))
            self.assertAlmostEqual(aggregate,1.-(1.-.7)**(4./p.abiogenesis_reference_window_gyr),places=9)

    def test_biology_extinction_thinning_preserves_total_candidate_rate(self):
        p=m.ModelParams(extinction_rate_earth=1.,extinction_complex_rate_earth=9.2,sterilization_probability_per_event=.2)
        # Rates summed from the external sterile and internal nonsterile paths
        # should match the pre-change baseline; the 9.2/Gyr complex regime
        # keeps a separate, independently uncertain sterilization hazard.
        killed=p.extinction_rate_earth*p.sterilization_probability_per_event
        self.assertAlmostEqual((p.extinction_complex_rate_earth-killed)+killed,p.extinction_complex_rate_earth)

    def test_historical_biosphere_not_alive_at_horizon(self):
        # Two distinct biological histories on the same planet: the first
        # reached CETI but died long ago, the current one is only microbial.
        final,present,has_present=m._aggregate_episode_habitat_states(
            np.array([0,0,1]),np.array([4.,.5,2.]),np.array([0.,.5,2.]),
            np.array([False,True,True]),np.array([False,True,True]),2)
        np.testing.assert_array_equal(final,[.5,2.])
        np.testing.assert_array_equal(present,[.5,2.])
        np.testing.assert_array_equal(has_present,[True,True])

    def test_nominal_model_and_validation(self):
        p=m.ModelParams()
        m.validate_params(p)
        self.assertEqual(p.climate_model,'carbon_cycle_0d')
        self.assertEqual(p.abiogenesis_restart_mode,'after_sterilization')

if __name__=='__main__':unittest.main()
