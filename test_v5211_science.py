"""Scientific invariant and domain checks for v5.2.11.

These are physics consistency checks with known limiting results, NOT evidence
that unmeasured astrobiological probabilities are empirically calibrated.
"""
import math
import unittest
import warnings
import numpy as np
import galactic_census as m

class ScienceInvariantChecks(unittest.TestCase):
    def test_stellar_source_not_extrapolated(self):
        ms=np.array([.1,.3,.5,.6,1.]); mp=np.ones(5)
        np.testing.assert_array_equal(m._ki22_eligible_rocky_domain(ms,mp), [1,1,1,0,0])
        self.assertEqual(m.ModelParams().copt_water_model,'lognormal')

    def test_m_dwarf_raw_water_is_resampled_from_bundled_data(self):
        if not m._resolve_ki22_data_path(m.ModelParams().copt_kimura_ikoma_data_path).is_file():
            self.skipTest("Optional Kimura-Ikoma data not installed")
        p=m.ModelParams(copt_mode='conditional',copt_water_model='kimura_ikoma_approx')
        tot,core,atm=m._ki22_evolved_water_state(np.array([.3]*30),np.ones(30),np.full(30,.15),np.random.default_rng(41),p)
        self.assertTrue(np.all(np.isfinite(tot)))
        self.assertTrue(np.all(core >= 0))
        self.assertTrue(np.all(atm >= 0))
        self.assertTrue(np.all(core + atm <= tot + 6.0))  # table rounding and core partition

    def test_non_ki_gate_is_array_and_uses_pms_oxygen(self):
        p=m.ModelParams(copt_mode='none',copt_water_model='kimura_ikoma_approx')
        a=np.array([.3,.8,1.])
        with warnings.catch_warnings(record=True) as w:
            v=m._planet_volatile_state(a,np.ones(3),np.array([.08,.7,1.]),np.zeros(3),np.full(3,.3),np.random.default_rng(51),p)
        self.assertFalse(any('Bitwise inversion' in str(e.message) for e in w))
        self.assertTrue(np.all(np.isfinite(v[2])))

    def test_ki_unknown_oxygen_not_zero(self):
        if not m._resolve_ki22_data_path(m.ModelParams().copt_kimura_ikoma_data_path).is_file():
            self.skipTest("Optional Kimura-Ikoma data not installed")
        p=m.ModelParams(copt_mode='conditional',copt_water_model='kimura_ikoma_approx')
        tot,surf,o2,physical,climate=m._planet_volatile_state(np.array([.3]),np.ones(1),np.array([.15]),np.zeros(1),np.array([.3]),np.random.default_rng(9),p)
        self.assertTrue(np.isnan(o2[0]))
        self.assertFalse(climate[0])

    def test_pms_total_water_not_creating_mantle_water(self):
        p=m.ModelParams()
        initial=np.array([4.0,10.0])
        surface,o2,lost,valid=m._evolve_planet_volatile_state(np.ones(2),np.ones(2),np.array([1.0,0.75]),np.zeros(2),initial,np.array([.5,.5]),p)
        np.testing.assert_allclose(surface + lost + p.mantle_water_fraction*initial, initial,rtol=1e-12)
        self.assertTrue(np.all(surface>=0))

    def test_hazard_composes_across_episodes(self):
        p=m.ModelParams(abiogenesis_clock='time_hazard',f_life=.5,abiogenesis_reference_window_gyr=4.5)
        pref=np.full(3,.5)
        vals=m._abiogenesis_probability_from_opportunity(pref,np.array([2.,4.5,9.]),p)
        self.assertAlmostEqual(vals[1], .5,places=12)
        self.assertAlmostEqual(vals[2], .75,places=12)
        self.assertAlmostEqual(vals[0]+(1-vals[0])*m._abiogenesis_probability_from_opportunity(np.array([.5]),np.array([2.5]),p)[0], .5,places=12)

    def test_no_f_life_linear_extrapolation_for_hazard(self):
        p=m.ModelParams(abiogenesis_clock='time_hazard')
        r=m.MCRResult(n_intelligent=15.,n_alive_now=3.)
        sens=m._f_life_sensitivity_summary(r,p)
        self.assertIsNone(sens['0.50']['n_alive_now'])
        self.assertEqual(sens['0.50']['method'],'requires_paired_rerun_for_time_hazard')

    def test_galactic_old_birth_prior(self):
        p=m.ModelParams(stellar_population_model='galactic_components',birth_component_prior='epoch_only')
        ages=np.full(60000,m.T_NOW-10.0)
        comp,*_=m._sample_birth_components(ages,np.random.default_rng(91),p)
        self.assertAlmostEqual(np.mean(comp==1), .55, delta=.015)
        self.assertAlmostEqual(np.mean(comp==0), .15, delta=.015)

    def test_lifetime_technology_is_shorter_separate_scenario(self):
        p=m.ModelParams(t_civ_mean=.00035,t_civ_min=.0001,technological_phase_duration_gyr=.00001)
        species=m._effective_lifetime_mean(p)
        technology=m._lifetime_integrated_survival(np.array([p.technological_phase_duration_gyr]),p)[0]
        self.assertAlmostEqual(species,.00035,places=8)
        self.assertLess(technology, species)
        self.assertLess(technology/species, .04)

    def test_earth_energy_balance_and_mass_budgets(self):
        p=m.ModelParams(environment_model='coupled',climate_model='grey_energy_balance',copt_mode='none',
                        copt_tectonics_mode='none',environment_step_gyr=.05,
                        include_pre_main_sequence_water_loss=False)
        env=m._planet_environment_history(np.ones(1),np.ones(1),np.ones(1),np.zeros(1),np.array([.1]),np.array([4.8]),
                                          np.array([2.]),np.array([1.]),np.zeros(1),np.zeros(1),np.random.default_rng(1),p)
        # Solar-age value for this simple forcing must be in a plausible
        # Earth-like interval. It is not a detailed climate-model validation.
        ts=env['surface_temperature_proxy'][0]
        self.assertTrue(np.any((ts>270)&(ts<330)))
        self.assertLess(env['water_budget_error'], 1e-8)
        self.assertLess(env['atmosphere_budget_error'], 1e-8)

    def test_coupled_geology_delay_not_applied_twice(self):
        p=m.ModelParams(copt_mode='conditional',copt_stage='pre_civilisation',
                        environment_model='coupled',copt_assessment='through_emergence',
                        copt_tectonics_required_duration_gyr=.5)
        # Tectonic readiness has already been enforced by the environment
        # trajectory; the accounting layer must not add another .5 Gyr.
        sampled=m._copt_emergence_times(np.array([.1]),np.array([3.]),np.array([4.]),p)
        self.assertAlmostEqual(sampled[0],.1)
        np.testing.assert_allclose(m._apply_copt_hab_cap(np.array([4.]),np.array([True]),p,
                                                          np.array([.1])),[4.])
        p.environment_model='legacy'
        sampled=m._copt_emergence_times(np.array([.1]),np.array([3.]),np.array([4.]),p)
        self.assertAlmostEqual(sampled[0],.5)

    def test_environmental_stage_readiness_referenced_to_origin(self):
        p=m.ModelParams(copt_mode='none',copt_tectonics_mode='none',evolution_clock_model='hybrid',
                        bio_oxygenation_delay_gyr=2.4,bio_oxygenation_scatter_dex=0.,environment_step_gyr=.1)
        env=m._planet_environment_history(np.ones(1),np.ones(1),np.ones(1),np.zeros(1),np.array([.2]),np.array([6.]),
                                          np.array([2.]),np.array([1.]),np.zeros(1),np.zeros(1),np.random.default_rng(3),p)
        self.assertGreater(env['stage_ready'][0,-1],2.4)
        self.assertAlmostEqual(env['stage_ready'][0,0],0.)

if __name__=='__main__':unittest.main()
