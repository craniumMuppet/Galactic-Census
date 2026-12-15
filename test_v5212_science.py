"""Scientific-path checks for v5.2.12; *not* empirical ETI validation."""
import unittest
import numpy as np
import galactic_census as m


class ScientificCorrections(unittest.TestCase):
    @staticmethod
    def earth(params=None, oxygen_bar=0., star_age=4.55, seed=37):
        p = params or m.ModelParams(
            climate_bond_albedo_sigma=0.,
            climate_ir_optical_depth_scatter_dex=0.,
            sample_geophysical_uncertainty=False,
        )
        x = np.ones(10)
        return m._planet_environment_history(
            x,x,x,np.zeros(10),np.zeros(10),np.full(10,star_age),
            np.full(10,2.),np.ones(10),np.full(10,oxygen_bar),np.zeros(10),
            np.random.default_rng(seed),p,
        )

    def test_present_day_mixture_calibrated(self):
        p=m.ModelParams()
        arrays=m._sample_full_history_stars(40000,np.random.default_rng(42),p)
        mass,_,_,_,ages,formation,feh,component,_,_ = arrays
        alive=(formation<=m.T_NOW)&(ages>=0)&(ages<m._stellar_main_sequence_end_age(mass,feh))
        measured=np.bincount(component[alive],minlength=4)/np.sum(alive)
        self.assertTrue(np.all(np.abs(measured-np.array([.84,.11,.04,.01]))<.01),measured)

    def test_composition_pressure_conservation_and_climate(self):
        p=m.ModelParams(climate_model='grey_energy_balance',climate_bond_albedo_sigma=0.,climate_ir_optical_depth_scatter_dex=0.,
              sample_geophysical_uncertainty=False,pms_oxygen_surface_sink_bar_per_gyr=0.)
        zero=self.earth(p,0.)
        high=self.earth(p,5.)
        self.assertAlmostEqual(float(np.median(high['pressure'][:,-1]-zero['pressure'][:,-1])),5.,places=8)
        self.assertGreater(float(np.median(high['surface_temperature_proxy'][:,-1]-zero['surface_temperature_proxy'][:,-1])),.1)
        self.assertTrue(np.allclose(high['oxygen_pressure'][:,-1],5.))
        self.assertTrue(np.allclose(high['background_pressure'][:,-1],zero['background_pressure'][:,-1]))
        self.assertLess(float(np.max(high['atmosphere_budget_error'])),1e-8)

    def test_earth_reference_climate(self):
        e=self.earth()
        self.assertLess(abs(float(np.median(e['pressure'][:,-1]))-1.013),.25)
        self.assertLess(abs(float(np.median(e['surface_temperature_proxy'][:,-1]))-288.15),4.)

    def test_unknown_oxygen_stays_unresolved(self):
        e=self.earth(oxygen_bar=float('nan'))
        self.assertTrue(np.isnan(e['pressure']).all())
        self.assertFalse(e['viable'].any())
        self.assertTrue(np.isfinite(e['background_pressure']).all())

    def test_two_independent_habitability_episodes(self):
        original=m._pms_luminosity
        def seasonal(ms, age, feh=None):
            return np.where((np.asarray(age)>=1.) & (np.asarray(age)<2.),3.5,1.)*np.ones_like(ms,dtype=float)
        try:
            m._pms_luminosity=seasonal
            p=m.ModelParams(f_life=.9,environment_step_gyr=.1,climate_model='grey_energy_balance',
                climate_bond_albedo_sigma=0.,climate_ir_optical_depth_scatter_dex=0.,
                copt_mode='none',atmosphere_outgassing_rate_gyr=0.,
                atmosphere_weathering_rate_gyr=0.,atmosphere_escape_bar_gyr=0.,
                atmosphere_recycling_rate_gyr=0.,water_degassing_rate_gyr=0.,
                water_regassing_rate_gyr=0.)
            x=np.ones(6)
            e=m._planet_environment_history(x,x,x,np.zeros(6),np.zeros(6),
                np.full(6,4.),np.full(6,2.),x,np.zeros(6),np.zeros(6),
                np.random.default_rng(42),p)
        finally:
            m._pms_luminosity=original
        self.assertTrue(np.all(e['episode_count']==2))
        origins=e['episode_candidates']['entry']
        ends=e['episode_candidates']['end']
        self.assertTrue(np.all(origins[:,0]<1.))
        self.assertTrue(np.all(origins[:,1]>2.))
        self.assertTrue(np.all(ends[:,0]==1.))
        self.assertTrue(np.all(ends[:,1]==4.))
        self.assertTrue(np.allclose(e['episode_candidates']['opportunity_duration_gyr'],[1.,2.]))
        # Independent episode probabilities compose exactly under Poisson hazard.
        prob=m._abiogenesis_probability_from_opportunity(.9,np.array([1.,2.]),p)
        aggregate=1.-float(np.prod(1.-prob))
        self.assertAlmostEqual(aggregate,1.-.1**(3./4.5))

    def test_new_mode_is_available_with_previous_comparison(self):
        p=m.ModelParams()
        self.assertEqual(p.abiogenesis_restart_mode,'after_sterilization')
        self.assertEqual(p.birth_component_prior,'calibrated_present_day')
        self.assertIn('first_origin_only',m.MODEL_ENUMS['abiogenesis_restart_mode'])
        m.validate_params(p)


if __name__=='__main__':
    unittest.main()
