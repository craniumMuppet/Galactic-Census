#!/usr/bin/env python3
"""Rare-event calibration of v5.2.10 alive-now intensity (not a Galaxy fit).

Each synthetic birth represents 1,000 Galactic births. The expected present
population is 3.5 despite only about 30 sampled recent eligible births; an
unlucky direct survivor draw could be zero even for a nonzero expectation.

Run directly from any working directory, no external data downloads needed:
    python validation/validate_rare_event_calibration.py
"""
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import galactic_census as model


def main():
    params=model.ModelParams()
    width=params.alive_convolution_bin_gyr
    count=int(round(params.alive_rate_max_window_gyr/width))
    ages=(np.arange(count)+0.5)*width
    base_rate=10_000.0  # births/Gyr, weighted Galactic population
    cell_weight=1_000.0
    real_alive=base_rate*float(model._lifetime_integrated_survival([model.T_NOW],params)[0])
    rng=np.random.default_rng(31003)
    out={'model_version':model.MODEL_VERSION,'true_expected_alive_now':real_alive,
         'sampled_events_mean_last_3gyr':30,'per_sample_weight':cell_weight,
         'realizations_per_history':150,'histories':[]}
    for slope in (-0.3,0.0,0.3):
        alive=[];unresolved=0
        for run in range(150):
            draws=rng.poisson(base_rate/cell_weight*np.exp(slope*ages)*width)
            result=model.MCRResult()
            result._birth_convolution_weighted=draws.astype(float)*cell_weight
            result._birth_convolution_weight2=draws.astype(float)*cell_weight**2
            result._birth_convolution_unweighted=draws.astype(float)
            expected=model._trend_adjusted_birth_history_estimate(result,params)[0]
            if np.isfinite(expected):
                alive.append(float(expected))
            else:
                unresolved+=1
        avg=float(np.mean(alive))
        if unresolved or abs(avg-real_alive)>.35:
            raise AssertionError(f'Calibration failed for slope {slope}: {avg}, unresolved {unresolved}')
        out['histories'].append({'slope_per_gyr':slope,'mean_estimated_alive_now':avg,
                                 'relative_bias':(avg/real_alive-1.),
                                 'median_estimated_alive_now':float(np.median(alive)),
                                 'unresolved':unresolved})
    p=Path(__file__).with_name('rare_event_calibration_v5210.json')
    p.write_text(json.dumps(out,indent=2)+'\n')
    print('PASS: 450 independent rare-event MCR populations; true E[N] =',real_alive)
    for row in out['histories']:
        print(f"  slope={row['slope_per_gyr']:+.1f}/Gyr  ensemble mean={row['mean_estimated_alive_now']:.3f}  "
              f"bias={row['relative_bias']:+.1%}  unresolved={row['unresolved']}")
    print(p)


if __name__=='__main__':
    main()
