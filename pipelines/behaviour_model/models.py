"""The bauer models the paper uses, shared by fit_bauer.py (fitting) and
analysis/supplement/ (posterior predictive simulations from the fitted traces).

Extracted from github.com/ruffgroup/dyscalculic_ddm (Gilles de Hollander), fit_ddm.py,
with its production settings: rt >= 0.20 s, cell-means group design `0 + C(group)`,
fixed empirical prior, shared perceptual/memory noise, HalfNormal group SDs,
p_outlier = 0.05 (bauer default). bauer v0.4.0 (tag = commit e406694).
"""
import sys
from pathlib import Path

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
MODELS = {   # trace label -> (class, extra kwargs, parameters with a group term)
    'rdm_max_cont_hn': (RaceMagnitudeComparisonRegressionModel, {'fit_w_d': False},
                        NOISE + ['a', 't0', 'w_0', 'w_s']),
    'choice_pm_hn': (MagnitudeComparisonRegressionModel, {}, NOISE),
    'ddm_full_cont_hn': (DDMMagnitudeComparisonRegressionModel, {}, NOISE + ['a', 't0']),
}


def bauer_trials():
    """Trials as bauer expects them: rt >= 0.20 s, `choice` True = chose n2, group as
    'control' / 'dyscalc' (-> C(group)[control|dyscalc]). Index (subject, run, trial_nr).
    Identical to dyscalculic_ddm's input CSV (11,668 trials, 11,665 after the rt cut)."""
    df = load_trials()
    df = df[df['rt'] >= 0.20].copy()
    df['choice'] = df['chose_n2']
    df['group'] = df['group'].map({0: 'control', 1: 'dyscalc'})
    return df[['rt', 'n1', 'n2', 'choice', 'group']]


def build(label, df):
    """Configured bauer model for a trace label, with its estimation model built."""
    cls, extra, grouped = MODELS[label]
    model = cls(df, random_regressors={p: '0 + C(group)' for p in grouped}, fit_prior=False,
                fit_separate_evidence_sd=True, memory_model='shared_perceptual_noise', **extra)
    model.group_sd_dist = 'halfnormal'
    model.build_estimation_model(data=df, hierarchical=True)
    return model
