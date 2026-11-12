"""Loaders for the behavioural analyses: magjudge trials, raw performance, cognitive tests,
and subject-level estimates from the fitted traces.

Replaces numrisk's behavior_magjudge.utils.get_data and behavior_general.measures_registry
for this paper: same derivations, paths from config.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

GROUP_LEVELS = {0: 'C(group)[control]', 1: 'C(group)[dyscalc]'}
GROUP_LABELS = {0: 'Control', 1: 'Dyscalculia'}
LINKS = {'softplus': lambda x: np.logaddexp(0.0, x),   # log(1 + e^x), overflow-safe
         'identity': lambda x: x}


def load_groups():
    """subject -> group code (0 control, 1 dyscalculia)."""
    return pd.read_csv(config.GROUP_FILE).set_index('subject')['group']


# --- trials -------------------------------------------------------------------------------

def _clean_run(d):
    """One run's events (rows: trial_nr x trial_type) -> one row per trial.
    Same as numrisk behavior_magjudge.utils.cleanup_behavior."""
    w = d.set_index(['trial_nr', 'trial_type']).unstack('trial_type')
    out = pd.DataFrame(index=w.index)
    out['rt'] = w[('onset', 'choice')] - w[('onset', 'stimulus 2')]
    out['n1'] = w[('n1', 'stimulus 1')]
    out['n2'] = w[('n2', 'stimulus 1')]
    out['choice'] = w[('choice', 'choice')]
    return out


def load_trials(bids=None, session=1, runs=range(1, 7)):
    """All magjudge trials with a response, for subjects in config.GROUP_FILE.

    Trials without a response are dropped (numrisk get_data did this via dropna()).
    Columns: rt, n1, n2, chose_n2, correct, log(n2/n1), group.
    """
    bids = Path(bids or config.BIDS_RAW)
    groups = load_groups()
    frames = []
    for sub in groups.index:
        for run in runs:
            fn = bids / f'sub-{sub:02d}' / f'ses-{session}' / 'func' / \
                f'sub-{sub:02d}_ses-{session}_task-magjudge_run-{run}_events.tsv'
            if fn.exists():
                d = _clean_run(pd.read_csv(fn, sep='\t'))
                d['subject'], d['run'] = sub, run
                frames.append(d.reset_index())
    df = pd.concat(frames).set_index(['subject', 'run', 'trial_nr']).sort_index()
    df = df.dropna(subset=['rt', 'n1', 'n2', 'choice'])
    df['chose_n2'] = df['choice'] == 2.0
    df['correct'] = (df['n2'] > df['n1']) == df['chose_n2']
    df['log(n2/n1)'] = np.log(df['n2'] / df['n1'])
    df['group'] = df.index.get_level_values('subject').map(groups)
    return df


def missed_responses(bids=None, session=1, runs=range(1, 7)):
    """Per subject: trials presented (n1/n2 shown), trials without a response (missed the
    deadline), and the percentage missed. Counted from the events, not assumed (180 each)."""
    bids = Path(bids or config.BIDS_RAW)
    groups = load_groups()
    rows = []
    for sub in groups.index:
        n = missed = 0
        for run in runs:
            fn = bids / f'sub-{sub:02d}' / f'ses-{session}' / 'func' / \
                f'sub-{sub:02d}_ses-{session}_task-magjudge_run-{run}_events.tsv'
            if fn.exists():
                d = _clean_run(pd.read_csv(fn, sep='\t')).dropna(subset=['n1', 'n2'])
                n += len(d)
                missed += int(d['choice'].isna().sum())
        rows.append({'subject': sub, 'n_trials': n, 'n_missed': missed})
    df = pd.DataFrame(rows).set_index('subject')
    df['pct_missed'] = 100 * df['n_missed'] / df['n_trials']
    return df


def raw_performance(trials):
    """Subject means of accuracy and RT (as numrisk paper_dnumrisk_01.ipynb, cell 4)."""
    return (trials.groupby('subject')[['correct', 'rt']].mean()
            .rename(columns={'correct': 'accuracy', 'rt': 'rt'}))


# --- cognitive tests ----------------------------------------------------------------------

def load_cognitive():
    """me, kn (IDS-2), skill_score (DEMAT), erfassungsspanne (Corsi), weber_transformed
    (log Panamath Weber fraction) -- the measures and transforms of numrisk's
    measures_registry (mean_iq left out: it is the mean of me and kn)."""
    f = config.COGNITIVE_FILES
    iq = pd.read_csv(f['iq']).set_index('subject')[['me', 'kn']]
    math = pd.read_csv(f['math']).set_index('subject')[['skill_score']]
    corsi = pd.read_csv(f['corsi']).set_index('subject')[['erfassungsspanne']]
    pana = (pd.read_csv(f['panamath']).rename(columns={'Subject ID': 'subject'})
            .set_index('subject').drop(index=999, errors='ignore'))
    pana = np.log(pana[['Weber Fraction']]).rename(columns={'Weber Fraction': 'weber_transformed'})
    return iq.join(math, how='outer').join(corsi, how='outer').join(pana, how='outer').sort_index()


# --- probit model 2 --------------------------------------------------------------------------

def probit_subject_params(post, groups, n1_values):
    """Subject-level probit estimates from model 2 (bambi, probit link):
        chose_n2 ~ x + x*n1*group + (x*n1|subject),  x = log(n2/n1), n1 and group numeric.

    Same quantities as numrisk probit_model1.ipynb (cells 19-21), computed straight from
    the posterior instead of through bambi's predict:
      gamma      slope on x, averaged over the n1 values of the task, own group
      intercept  linear predictor at x = 0, averaged the same way
      n1_slope   effect of n1 on the linear predictor (the number-range effect)
    each a posterior mean.
    """
    n1 = np.asarray(sorted(n1_values), dtype=float)
    subs = post['subject__factor_dim'].values.astype(int)
    g = groups.loc[subs].values.astype(float)                      # (S,)

    def fx(name):                                                  # (draws,)
        return post[name].values.reshape(-1)

    def rx(name):                                                  # (draws, S)
        v = post[name].values
        return v.reshape(-1, v.shape[-1])

    slope_at = lambda k: (fx('x')[:, None] + fx('x:n1')[:, None] * k
                          + g * (fx('x:group')[:, None] + fx('x:n1:group')[:, None] * k)
                          + rx('x|subject') + rx('x:n1|subject') * k)
    icpt_at = lambda k: (fx('Intercept')[:, None] + fx('n1')[:, None] * k
                         + g * (fx('group')[:, None] + fx('n1:group')[:, None] * k)
                         + rx('1|subject') + rx('n1|subject') * k)
    gamma = np.mean([slope_at(k) for k in n1], axis=0).mean(0)
    intercept = np.mean([icpt_at(k) for k in n1], axis=0).mean(0)
    n1_slope = (fx('n1')[:, None] + g * fx('n1:group')[:, None] + rx('n1|subject')).mean(0)
    return pd.DataFrame({'gamma': gamma, 'intercept': intercept, 'n1_slope': n1_slope},
                        index=pd.Index(subs, name='subject')).sort_index()


# --- traces ---------------------------------------------------------------------------------

def check_group_mapping(post, groups, param='perceptual_noise_sd'):
    """Cell-means traces have a value per subject for both group levels, but only the
    own-group one is informed by the subject's data; the other is the population prior and
    therefore wider. Use that to confirm the group file matches the trace, so a swapped
    coding can't pass silently."""
    sd = post[param].std(('chain', 'draw')).to_pandas()          # subject x level
    own = np.array([sd.loc[s, GROUP_LEVELS[g]] for s, g in groups.items()])
    other = np.array([sd.loc[s, GROUP_LEVELS[1 - g]] for s, g in groups.items()])
    bad = groups.index[own >= other].tolist()
    if bad:
        raise ValueError(f'group coding disagrees with the trace for subjects {bad}')


def cellmeans_subject_params(post, groups, params):
    """Posterior mean per subject on the natural scale, own-group level only.

    params: {name: link}. The link is applied per draw before averaging. Columns are
    named '<param>_<link>'."""
    cols = {}
    for param, link in params.items():
        x = LINKS[link](post[param]).mean(('chain', 'draw')).to_pandas()   # subject x level
        cols[f'{param}_{link}'] = pd.Series({s: x.loc[s, GROUP_LEVELS[g]]
                                             for s, g in groups.items()})
    df = pd.DataFrame(cols)
    df.index.name = 'subject'
    return df.sort_index()


def cellmeans_group_summary(post, params, ci=95):
    """Group-level posteriors of the *_mu parameters on the natural scale:
    per-group mean + percentile interval, dyscalculia - control difference,
    p_bayes = min(P(diff<0), P(diff>0)). Returns (DataFrame, dict for numbers.json)."""
    q = [(100 - ci) / 2, 100 - (100 - ci) / 2]

    def summ(x):
        lo, hi = np.percentile(x, q)
        return float(np.mean(x)), float(lo), float(hi)

    rows, values = [], {}
    for param, link in params.items():
        mu = LINKS[link](post[f'{param}_mu'])
        rdim = f'{param}_regressors'
        ctrl = mu.sel({rdim: GROUP_LEVELS[0]}).values.ravel()
        dys = mu.sel({rdim: GROUP_LEVELS[1]}).values.ravel()
        diff = dys - ctrl
        p = float(min(np.mean(diff < 0), np.mean(diff > 0)))
        row, val = {'parameter': param, 'scale': link}, {'scale': link}
        for name, x in [('control', ctrl), ('dyscalculia', dys),
                        ('diff_dyscalculia_minus_control', diff)]:
            m, lo, hi = summ(x)
            short = 'diff' if name.startswith('diff') else name
            row.update({f'{short}_mean': m, f'{short}_ci_lo': lo, f'{short}_ci_hi': hi})
            val[name] = {'mean': m, f'ci{ci}': [lo, hi]}
        row['p_bayes'] = val['p_bayes'] = p
        rows.append(row)
        values[param] = val
    return pd.DataFrame(rows), values
