"""Fit the bauer models the paper uses (bauer v0.4.0, tag = commit e406694).

    python pipelines/behaviour_model/fit_bauer.py rdm_max_cont_hn --out model-rdm_max_cont_hn_trace.nc

Labels (trace names as in dyscalculic_ddm/collect_overview.py; models in models.py):
  rdm_max_cont_hn   main PMC-RDM: race diffusion, w_d = 1, group on all 6 parameters
  choice_pm_hn      choice-only PMC (Supp Note 1)
  ddm_full_cont_hn  DDM, group on 4 parameters (no w_0/w_s in a DDM); LOO vs rdm_max, Supp Fig 4

Extracted from github.com/ruffgroup/dyscalculic_ddm (Gilles de Hollander), fit_ddm.py +
run_fit.sh / notes/sciencecloud_choice_fit_howto.md: numpyro, 4 chains x (2000 tune +
1000 draws), target_accept 0.99, seed 42. The full repo has the model sweep and diagnostics.
The RDM runs on CPU (analytic likelihood; ~half a day) or a cluster GPU; the DDM needs hssm.
"""
import argparse
from pathlib import Path

import arviz as az
import pymc as pm

from models import MODELS, bauer_trials, build

ap = argparse.ArgumentParser()
ap.add_argument('label', choices=MODELS)
ap.add_argument('--out', type=Path, required=True)   # required: never overwrite a paper trace
ap.add_argument('--seed', type=int, default=42)
args = ap.parse_args()

df = bauer_trials().reset_index(['run', 'trial_nr'], drop=True)   # index: subject
model = build(args.label, df)
idata = model.sample(draws=1000, tune=2000, chains=4, target_accept=0.99,
                     backend='numpyro', random_seed=args.seed)
with model.estimation_model:
    pm.compute_log_likelihood(idata)                            # for LOO (Supp Fig 4)
az.to_netcdf(idata, args.out)

summ = az.summary(idata)
print(f"max r_hat {summ['r_hat'].max():.3f} | min ess_bulk {summ['ess_bulk'].min():.0f} | "
      f"divergences {int(idata.sample_stats['diverging'].sum())}")
