"""Fit probit model 2 to the magnitude-comparison choices.

    python pipelines/behaviour_model/fit_probit.py --out probit_model-2_trace.netcdf [--seed N]

From numrisk behavior_magjudge/probit_model1.ipynb (model_label 2). The paper's trace was fit
there on 2024-05-16 (bambi 0.9.2, PyMC 4.3.0) without a seed, on the same 11,668 trials.
Needs an env with bambi.
"""
import argparse
import sys
from pathlib import Path

import arviz as az
import bambi

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'analysis'))
from behaviour_data import load_trials  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', type=Path, required=True)   # required: never overwrite the paper trace
ap.add_argument('--seed', type=int)
args = ap.parse_args()

df = load_trials().reset_index().rename(columns={'log(n2/n1)': 'x'})
model = bambi.Model('chose_n2 ~ x + x*n1*group + (x*n1|subject)', data=df,
                    family='bernoulli', link='probit')
idata = model.fit(init='adapt_diag', target_accept=0.9, draws=1000, tune=1000,
                  random_seed=args.seed)
az.to_netcdf(idata, args.out)
