"""Raw behaviour and probit model: Fig 1B, group tests, subject-level measures.

    python analysis/01_behaviour_raw_probit.py

Environment: the `dyscalculic_ddm` conda env.

Inputs (config.py): magjudge events under BIDS_RAW (trials with a response, via
behaviour_data.load_trials) and PROBIT_TRACE (probit model 2, fit by
pipelines/behaviour_model/fit_probit.py).

Outputs (config.OUT_BEHAVIOUR):
  fig1B_raw_behaviour_probit.pdf    Fig 1B
  raw_probit_subject_measures.csv   accuracy, rt, missed responses, gamma, intercept, n1_slope
                                    per subject
                                    (read by 02_behaviour_pmc.py for Supp Fig 1)
and section 'fig1B_raw_behaviour_probit' of config.NUMBERS_FILE.

Converted from parietal_patterns/prep_results/paperDD_behavFig1.ipynb (panel B).

Group tests are one-sided by design: the a-priori hypothesis is that dyscalculic
participants are less accurate, slower, and miss the response deadline more often
(ALTERNATIVE, phrased for control vs dyscalculia). Missed responses (Supp Note 1) are
counted from the events; the text quotes U with the dyscalculia group first
(U_dyscalculia_first = n_control * n_dyscalculia - U), first computed by Gilles in
w0_vs_missing.py (2026-08-17). Test choice as in numrisk paper_dnumrisk_01.ipynb: t-test if the pooled
measure passes normaltest at alpha = .05, else Mann-Whitney U. Don't drop `alternative=`:
two-sided moves RT from p = .026 to .051.
Probit p_bayes = min(P(beta < 0), P(beta > 0)) of the group-interaction coefficient.
"""
import sys
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu, normaltest, ttest_ind

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import config  # noqa: E402
from behaviour_data import (GROUP_LABELS, load_trials, raw_performance,  # noqa: E402
                            missed_responses, probit_subject_params)
from paper_numbers import write_section  # noqa: E402
from plotting import (set_style, format_pvalue, plot_group_comparison_panel,  # noqa: E402
                      GROUP_ORDER, GROUP_PALETTE)

ALPHA = 0.05
ALTERNATIVE = {'accuracy': 'greater', 'rt': 'less', 'pct_missed': 'less'}   # control vs dyscalculia
PROBIT_TERMS = {'x:group': 'slope x group', 'n1:group': 'range x group'}
PROBIT_MAIN = ['x', 'n1']   # slope and number range (reference group: control)
N_BOOT = 1000   # bootstrap reps for the logistic-fit CI band (display only)


def group_test(subj, measure):
    ctrl = subj.loc[subj['group'] == 0, measure]
    dys = subj.loc[subj['group'] == 1, measure]
    normal = normaltest(subj[measure].dropna()).pvalue > ALPHA
    test = ttest_ind if normal else mannwhitneyu
    res = test(ctrl, dys, alternative=ALTERNATIVE[measure])
    extra = ({'U_dyscalculia_first': float(len(ctrl) * len(dys) - res.statistic)}
             if test is mannwhitneyu else {})
    return res, {**extra,
        'test': 't-test' if normal else 'Mann-Whitney U', 'alternative': ALTERNATIVE[measure],
        'statistic': float(res.statistic), 'p': float(res.pvalue),
        'control': {'mean': float(ctrl.mean()), 'sd': float(ctrl.std()), 'n': int(len(ctrl))},
        'dyscalculia': {'mean': float(dys.mean()), 'sd': float(dys.std()), 'n': int(len(dys))},
    }


def probit_term(post, term):
    b = post[term].values.ravel()
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {'mean': float(b.mean()), 'ci95': [float(lo), float(hi)],
            'p_bayes': float(min(np.mean(b < 0), np.mean(b > 0)))}


def subtitle(ax, name, note):
    ax.set_title(name, fontsize=8, pad=17)
    ax.text(0.5, 1.01, note, transform=ax.transAxes, ha='center', va='bottom',
            fontsize=6.5, color='0.35')


def fig1B(trials, subj, tests, probit):
    fig, axes = plt.subplots(2, 2, figsize=(4.35, 3.7))
    (ax_acc, ax_rt), (ax_curve, ax_range) = axes
    fig.subplots_adjust(wspace=0.42, hspace=0.90, left=0.13, right=0.99, top=0.93, bottom=0.11)

    # row 1: raw behaviour, house bar+swarm idiom
    plot_group_comparison_panel(ax_acc, subj, 'accuracy', 'Prop. correct', tests['accuracy'], ymin=0.5)
    plot_group_comparison_panel(ax_rt, subj, 'rt', 'Reaction time (s)', tests['rt'])
    for ax in (ax_acc, ax_rt):
        ax.tick_params(axis='x', labelsize=7)

    # row 2: choice curves, each carrying its probit interaction p_bayes
    for label in GROUP_ORDER:
        sns.regplot(data=trials[trials['group_label'] == label], x='x', y='chose_n2',
                    logistic=True, scatter=False, ci=95, n_boot=N_BOOT,
                    color=GROUP_PALETTE[label], line_kws={'linewidth': 1.4}, ax=ax_curve)
    ax_curve.axvline(0, color='0.6', ls='--', lw=0.8)
    ax_curve.axhline(0.5, color='0.6', ls='--', lw=0.8)
    ax_curve.set_xlim(-0.5, 0.5)
    ax_curve.set_yticks([0, 0.5, 1])
    ax_curve.set_xlabel('log(n2/n1)')
    ax_curve.set_ylabel('Prop. chose n2')
    handles = [plt.Line2D([], [], color=GROUP_PALETTE[g], lw=1.4, label=g) for g in GROUP_ORDER]
    ax_curve.legend(handles=handles, loc='upper left', fontsize=6.5, handlelength=1.1,
                    borderpad=0.15, labelspacing=0.2, borderaxespad=0.2)
    subtitle(ax_curve, 'Psychophysical curves',
             f'slope $\\times$ group: {format_pvalue(probit["x:group"]["p_bayes"], "p$_{bayes}$")}')
    sns.despine(ax=ax_curve)

    sns.pointplot(data=trials.reset_index(), x='n1', y='chose_n2', hue='group_label',
                  hue_order=GROUP_ORDER, palette=GROUP_PALETTE, dodge=0.25,
                  errorbar=('ci', 95), markersize=3, linewidth=1.2,
                  err_kws={'linewidth': 1.0}, ax=ax_range)
    ax_range.axhline(0.5, color='0.6', ls='--', lw=0.8)
    ax_range.set_yticks([0.3, 0.4, 0.5, 0.6])
    ax_range.set_xlabel('Number range (n1)')
    ax_range.set_ylabel('Prop. chose n2')
    ax_range.legend_.remove()   # shared with the curve panel
    subtitle(ax_range, 'Number range interaction',
             f'range $\\times$ group: {format_pvalue(probit["n1:group"]["p_bayes"], "p$_{bayes}$")}')
    sns.despine(ax=ax_range)
    return fig


def main():
    out = Path(config.OUT_BEHAVIOUR)
    out.mkdir(parents=True, exist_ok=True)
    set_style()

    trials = load_trials()
    trials['group_label'] = trials['group'].map(GROUP_LABELS)
    trials['n1'] = trials['n1'].astype(int)
    trials['x'] = trials['log(n2/n1)']

    post = az.from_netcdf(config.PROBIT_TRACE).posterior
    groups = trials.groupby('subject')['group'].first()
    subj = (raw_performance(trials).join(missed_responses())
            .join(probit_subject_params(post, groups, trials['n1'].unique())))
    subj.insert(0, 'group', groups)
    subj.insert(1, 'group_label', groups.map(GROUP_LABELS))
    subj.to_csv(config.RAW_PROBIT_SUBJECT)

    tests, test_values = {}, {}
    for m in ALTERNATIVE:
        tests[m], test_values[m] = group_test(subj, m)
    probit = {term: probit_term(post, term) for term in PROBIT_TERMS}

    fig1B(trials, subj, tests, probit).savefig(out / 'fig1B_raw_behaviour_probit.pdf')

    write_section('fig1B_raw_behaviour_probit', __file__,
                  {'events': str(config.BIDS_RAW), 'probit_trace': str(config.PROBIT_TRACE)}, {
        'n_trials': int(len(trials)), 'n_subjects': int(subj.index.nunique()),
        'group_tests': test_values,
        'probit_group_interactions': probit,
        'probit_main_effects': {term: probit_term(post, term) for term in PROBIT_MAIN},
    })

    for m, v in test_values.items():
        print(f"{m}: {v['test']} ({v['alternative']}) = {v['statistic']:.2f}, p = {v['p']:.4f} | "
              f"control {v['control']['mean']:.3f} ± {v['control']['sd']:.3f}, "
              f"dyscalculia {v['dyscalculia']['mean']:.3f} ± {v['dyscalculia']['sd']:.3f}")
    for t, v in probit.items():
        print(f"probit {t}: {v['mean']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}], "
              f"p_bayes = {v['p_bayes']:.4f}")
    print(f'wrote {out}/ and {config.NUMBERS_FILE}')


if __name__ == '__main__':
    main()
