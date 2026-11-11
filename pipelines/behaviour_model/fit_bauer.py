"""Fit the bauer models the paper uses (bauer v0.4.0, tag = commit e406694).

    python pipelines/behaviour_model/fit_bauer.py rdm_max_cont_hn --out model-rdm_max_cont_hn_trace.nc

Labels (trace names as in dyscalculic_ddm/collect_overview.py):
  rdm_max_cont_hn   main PMC-RDM: race diffusion, w_d = 1, group on all 6 parameters
  choice_pm_hn      choice-only PMC (Supp Note 1)
  ddm_full_cont_hn  DDM, group on 4 parameters (no w_0/w_s in a DDM); LOO vs rdm_max, Supp Fig 4

Extracted from github.com/ruffgroup/dyscalculic_ddm (Gilles de Hollander), fit_ddm.py, with
the production flags of run_fit.sh / notes/sciencecloud_choice_fit_howto.md: rt >= 0.20 s,
cell-means group design `0 + C(group)`, fixed empirical prior, HalfNormal group SDs,
p_outlier = 0.05 (bauer default), numpyro, 4 chains x (2000 tune + 1000 draws),
target_accept 0.99, seed 42. The full repo has the model sweep and diagnostics.

Trials come from analysis/behaviour_data.load_trials, which is identical to the
dyscalculic_ddm input CSV (11,668 trials, checked 2026-11-11). The RDM runs on CPU
(analytic likelihood; ~half a day) or a cluster GPU; the DDM needs hssm.
"""
import argparse
import sys
from pathlib import Path

import arviz as az
import pymc as pm
from bauer.models import DDMMagnitudeComparisonRegressionModel, MagnitudeComparisonRegressionModel
from bauer.models.race import RaceDiffusionMagnitudeComparisonModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'analysis'))
from behaviour_data import load_trials  # noqa: E402


class RaceMagnitudeComparisonRegressionModel(RaceDiffusionMagnitudeComparisonModel,
                                             MagnitudeComparisonRegressionModel):
    """Race-diffusion model with bauer's regression front-end (bauer ships only the DDM
    variant). Advantage drift w_0 + w_d * difference + w_s * sum; fit_w_d=False fixes w_d = 1."""

    def __init__(self, paradigm=None, regressors=None, advantage=True,
                 fit_w_s=True, fit_w_d=True, **kwargs):
        self.advantage, self.fit_w_s, self.fit_w_d = advantage, fit_w_s, fit_w_d
        MagnitudeComparisonRegressionModel.__init__(self, paradigm, regressors=regressors, **kwargs)


NOISE = ['perceptual_noise_sd', 'memory_noise_sd']
MODELS = {   # label -> (class, extra kwargs, parameters with a group term)
    'rdm_max_cont_hn': (RaceMagnitudeComparisonRegressionModel, {'fit_w_d': False},
                        NOISE + ['a', 't0', 'w_0', 'w_s']),
    'choice_pm_hn': (MagnitudeComparisonRegressionModel, {}, NOISE),
    'ddm_full_cont_hn': (DDMMagnitudeComparisonRegressionModel, {}, NOISE + ['a', 't0']),
}

ap = argparse.ArgumentParser()
ap.add_argument('label', choices=MODELS)
ap.add_argument('--out', type=Path, required=True)   # required: never overwrite a paper trace
ap.add_argument('--seed', type=int, default=42)
args = ap.parse_args()

df = load_trials().reset_index()
df = df[df['rt'] >= 0.20]
df['choice'] = df['chose_n2']                                   # bauer: True = chose n2
df['group'] = df['group'].map({0: 'control', 1: 'dyscalc'})     # -> C(group)[control|dyscalc]
df = df[['subject', 'rt', 'n1', 'n2', 'choice', 'group']].set_index('subject')

cls, extra, grouped = MODELS[args.label]
model = cls(df, random_regressors={p: '0 + C(group)' for p in grouped}, fit_prior=False,
            fit_separate_evidence_sd=True, memory_model='shared_perceptual_noise', **extra)
model.group_sd_dist = 'halfnormal'
model.build_estimation_model(data=df, hierarchical=True)
idata = model.sample(draws=1000, tune=2000, chains=4, target_accept=0.99,
                     backend='numpyro', random_seed=args.seed)
with model.estimation_model:
    pm.compute_log_likelihood(idata)                            # for LOO (Supp Fig 4)
az.to_netcdf(idata, args.out)

summ = az.summary(idata)
print(f"max r_hat {summ['r_hat'].max():.3f} | min ess_bulk {summ['ess_bulk'].min():.0f} | "
      f"divergences {int(idata.sample_stats['diverging'].sum())}")
