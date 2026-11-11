"""PMC-RDM results: Supp Table 1, Fig 1E, Supp Figs 1-2, and the numbers of Supp Note 1.

    python analysis/02_behaviour_pmc.py [--trace PATH]

Environment: the `dyscalculic_ddm` conda env (arviz 0.23, scipy, statsmodels). bauer is
not imported, but the link functions are those of bauer v0.4.0 (tag, commit e406694 -- the
version the PMC traces were fit with; see the dyscalculic_ddm README).

Inputs (config.py):
  PMC_RDM_TRACE     model-rdm_max_cont_hn_trace.nc -- main fit ("RDM (full drift)" in
                    dyscalculic_ddm: race diffusion, w_d = 1, cell-means group design
                    `0 + C(group)` on all 6 parameters)
  PMC_CHOICE_TRACE  model-choice_pm_hn_trace.nc -- choice-only PMC (Supp Note 1)
  RAW_PROBIT_SUBJECT  raw accuracy/RT and probit estimates per subject (written by
                    01_behaviour_raw_probit.py -- run that first)
  COGNITIVE_FILES   standardized tests (Supp Fig 2)
  GROUP_FILE        subject -> group, cross-checked against each PMC trace

Outputs (config.OUT_BEHAVIOUR):
  supp_table1_pmc_rdm_group_params.csv    Supp Table 1
  pmc_choice_group_params.csv             choice-only PMC, group level (Supp Note 1)
  pmc_rdm_subject_params.csv              subject-level PMC-RDM, natural scale
  task_subject_measures.csv               all subject-level task measures of Supp Fig 1
  supp_fig1_task_measure_correlations.{pdf,csv}
  supp_fig2_cognitive_x_pmcrdm_correlations.{pdf,csv}
  fig1E_pmc_rdm_group_posteriors.pdf
and these sections of config.NUMBERS_FILE: pmc_rdm_group, pmc_choice_group,
supp_fig1_task_correlations, supp_fig2_cognitive_correlations.

Scales. bauer fits every parameter on an unconstrained scale and maps it through a link:
softplus for perceptual_noise_sd, memory_noise_sd, w_0, a, t0; identity for w_s
(bauer/models/race.py, get_free_parameters). Everything here is on the natural scale: the
link is applied to each posterior draw, and means, intervals and differences are taken
afterwards. (The older numrisk CSVs applied softplus to the posterior *mean* and left a,
t0 and w_0 untransformed, so their columns don't match these exactly.) In the likelihood t0
is additionally capped at a data-derived value; reported here is the parameter as sampled.

Interval convention: 95% equal-tailed percentile interval; p_bayes = min(P(diff < 0),
P(diff > 0)), resolution 1 / n_draws. dyscalculic_ddm's own summaries use 94% HDIs and
P(diff > 0) instead, so the digits differ.

Correlations: partial Spearman, group partialled out, Benjamini-Hochberg over each
matrix (analysis/correlations.py). Validated 2026-11-11: with the old inputs
(rdm_full_cont_hn CSV) this reproduces the values in the submitted Supp Note 1.
"""
import argparse
import sys
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import config  # noqa: E402
from behaviour_data import (GROUP_LABELS, GROUP_LEVELS, load_groups, load_cognitive,  # noqa: E402
                            check_group_mapping, cellmeans_subject_params,
                            cellmeans_group_summary)
from correlations import within_matrix, cross_matrix, to_square, MC_METHOD  # noqa: E402
from paper_numbers import write_section  # noqa: E402
from plotting import set_style, format_pvalue, GROUP_ORDER, GROUP_PALETTE  # noqa: E402

# parameter -> link. Order = order in Supp Table 1.
RDM_PARAMS = {'perceptual_noise_sd': 'softplus', 'memory_noise_sd': 'softplus',
              'a': 'softplus', 't0': 'softplus', 'w_0': 'softplus', 'w_s': 'identity'}
CHOICE_PARAMS = {'perceptual_noise_sd': 'softplus', 'memory_noise_sd': 'softplus'}

FIG1E_PARAMS = ['perceptual_noise_sd', 'memory_noise_sd', 'a']   # w_0: Supp Note only

# Supp Fig 1 rows/columns, ordered by increasing model commitment: raw -> probit -> PMC-RDM,
# choice-only PMC last (a convergence check, not the reported model). w_s is not shown,
# as in the submitted figure.
TASK_VARS = ['accuracy', 'rt', 'gamma', 'n1_slope',
             'perceptual_noise_sd', 'memory_noise_sd', 'a', 'w_0', 't0',
             'perceptual_noise_sd_choice', 'memory_noise_sd_choice']
MODEL_CLASS = {'accuracy': 'Raw', 'rt': 'Raw', 'gamma': 'Probit', 'n1_slope': 'Probit',
               'perceptual_noise_sd': 'PMC-RDM', 'memory_noise_sd': 'PMC-RDM', 'a': 'PMC-RDM',
               'w_0': 'PMC-RDM', 't0': 'PMC-RDM',
               'perceptual_noise_sd_choice': 'PMC', 'memory_noise_sd_choice': 'PMC'}
COG_VARS = ['skill_score', 'me', 'kn', 'erfassungsspanne', 'weber_transformed']
SUPP2_PMC_VARS = ['perceptual_noise_sd', 'memory_noise_sd', 'a']

LABEL = {
    'accuracy': 'Raw: Accuracy', 'rt': 'Raw: Reaction time',
    'gamma': r'Probit: slope ($\gamma$)', 'n1_slope': 'Probit: number-range effect',
    'perceptual_noise_sd': 'PMC-RDM: Perceptual noise', 'memory_noise_sd': 'PMC-RDM: Memory noise',
    'a': 'PMC-RDM: Boundary separation ($a$)', 'w_0': 'PMC-RDM: Drift intercept ($w_0$)',
    't0': 'PMC-RDM: Non-decision time ($t_0$)', 'w_s': 'PMC-RDM: Magnitude-sum drift ($w_s$)',
    'perceptual_noise_sd_choice': 'PMC: Perceptual noise',
    'memory_noise_sd_choice': 'PMC: Memory noise',
    'skill_score': 'Math skill (DEMAT)', 'me': 'Visuospatial IQ (Matrizen)',
    'kn': 'Verbal IQ (Kategorien nennen)', 'erfassungsspanne': 'Visuospatial WM (Corsi span)',
    'weber_transformed': 'Weber fraction (log)',
}
SHORT = {'perceptual_noise_sd': 'Perceptual noise', 'memory_noise_sd': 'Memory noise',
         'a': 'Boundary separation ($a$)'}

CBAR_LABEL = r'|partial Spearman $\rho$|'
SEQ_CMAP = LinearSegmentedColormap.from_list('purple_seq', ['#f0efec', '#832ad6'])


def sig_stars(p):
    if pd.isna(p):
        return ''
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''


# --- subject-level measures ------------------------------------------------------------------

def load_pmc(trace, groups):
    post = az.from_netcdf(trace).posterior
    missing = set(post['subject'].values) - set(groups.index)
    if missing:
        raise ValueError(f'{trace.name}: no group for subjects {sorted(missing)}')
    g = groups.loc[post['subject'].values]
    check_group_mapping(post, g)
    return post, g


def task_measures(rdm_subj, choice_subj, groups):
    """One table, one row per subject, bare parameter names (scale in the docs above)."""
    raw_probit = pd.read_csv(config.RAW_PROBIT_SUBJECT).set_index('subject')
    rdm = rdm_subj.rename(columns=lambda c: c.rsplit('_', 1)[0])
    ch = choice_subj.rename(columns=lambda c: c.rsplit('_', 1)[0] + '_choice')
    df = (raw_probit[['accuracy', 'rt', 'gamma', 'n1_slope']]
          .join(rdm, how='outer').join(ch, how='outer'))
    df.insert(0, 'group', groups.reindex(df.index))
    return df


# --- figures ---------------------------------------------------------------------------------

def draw_matrix(ax, corr, pval, vmax, mask=None, cbar_shrink=0.5):
    """|rho| heatmap with signed annotations and stars (from p as given)."""
    annot = corr.map(lambda v: '' if pd.isna(v) else f'{v:.2f}'.replace('-', '−'))
    sns.heatmap(corr.abs().astype(float), mask=mask, cmap=SEQ_CMAP, vmin=0, vmax=vmax,
                square=True, annot=annot.values, fmt='', annot_kws={'size': 8.5},
                linewidths=0.5, linecolor='white',
                cbar_kws={'shrink': cbar_shrink, 'label': CBAR_LABEL, 'pad': 0.02}, ax=ax)
    ax.set_xticklabels([LABEL[c] for c in corr.columns], rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels([LABEL[c] for c in corr.index], rotation=0, fontsize=8)
    ax.tick_params(length=0)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            if mask is not None and mask[i, j]:
                continue
            stars = sig_stars(pval.iloc[i, j])
            if stars:
                ax.text(j + 0.5, i + 0.08, stars, ha='center', va='top',
                        fontsize=13, fontweight='bold', color='0.1')


def supp_fig1(long):
    """Lower triangle without the diagonal; thick lines between model classes."""
    rows, cols = TASK_VARS[1:], TASK_VARS[:-1]
    mask = np.triu(np.ones((len(rows), len(cols)), dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(0.62 * len(cols) + 2.8, 0.62 * len(rows) + 1.6))
    draw_matrix(ax, to_square(long, rows, cols, 'rho'), to_square(long, rows, cols, 'p_fdr'),
                vmax=0.8, mask=mask)
    for k in range(1, len(TASK_VARS)):
        if MODEL_CLASS[TASK_VARS[k]] != MODEL_CLASS[TASK_VARS[k - 1]]:
            ax.plot([0, k], [k - 1, k - 1], color='0.15', lw=1.6, solid_capstyle='butt', zorder=5)
            ax.plot([k, k], [k, len(rows)], color='0.15', lw=1.6, solid_capstyle='butt', zorder=5)
    fig.tight_layout()
    return fig


def supp_fig2(long):
    fig, ax = plt.subplots(figsize=(0.62 * len(SUPP2_PMC_VARS) + 3.4, 0.62 * len(COG_VARS) + 1.6))
    draw_matrix(ax, to_square(long, COG_VARS, SUPP2_PMC_VARS, 'rho'),
                to_square(long, COG_VARS, SUPP2_PMC_VARS, 'p_fdr'), vmax=0.5, cbar_shrink=0.7)
    ax.set_xlabel('PMC-RDM parameters', fontsize=9, labelpad=8)
    ax.set_ylabel('Standardized measures', fontsize=9, labelpad=8)
    fig.tight_layout()
    return fig


def fig1E(post, p_by_param):
    fig, axes = plt.subplots(1, len(FIG1E_PARAMS) + 1, figsize=(5.6, 1.15),
                             gridspec_kw={'width_ratios': [1] * len(FIG1E_PARAMS) + [0.55],
                                          'wspace': 0.3})
    for ax, param in zip(axes, FIG1E_PARAMS):
        mu = np.logaddexp(0.0, post[f'{param}_mu'])           # all three are softplus
        rdim = f'{param}_regressors'
        for code, label in GROUP_LABELS.items():
            sns.kdeplot(x=mu.sel({rdim: GROUP_LEVELS[code]}).values.ravel(),
                        color=GROUP_PALETTE[label], fill=True, lw=1.0, alpha=0.45,
                        legend=False, ax=ax)
        ax.set(yticks=[], xlabel='')
        ax.set_ylabel('Density' if ax is axes[0] else '', fontsize=8)
        ax.set_title(SHORT[param], fontsize=8, pad=17)
        ax.text(0.5, 1.01, format_pvalue(p_by_param[param], 'p$_{bayes}$'),
                transform=ax.transAxes, ha='center', va='bottom', fontsize=7, color='0.35')
        ax.locator_params(axis='x', nbins=3)
        ax.margins(x=0.08)
        sns.despine(ax=ax, left=True, trim=False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=GROUP_PALETTE[g], alpha=0.45,
                             edgecolor=GROUP_PALETTE[g], lw=1.0, label=g) for g in GROUP_ORDER]
    axes[-1].legend(handles=handles, loc='center left', handlelength=1.1, handleheight=1.0,
                    borderpad=0.0, labelspacing=0.5, fontsize=8)
    axes[-1].axis('off')
    return fig


# --- numbers -------------------------------------------------------------------------------

def corr_values(long):
    """{'a ~ b': {rho, p, p_fdr, n}} in the long table's order."""
    return {f'{r.a} ~ {r.b}': {'rho': r.rho, 'p': r.p, 'p_fdr': r.p_fdr, 'n': int(r.n)}
            for r in long.itertuples()}


def group_section(values, post, groups, trace_label):
    return {'trace_label': trace_label,
            'n_subjects': {'control': int((groups == 0).sum()),
                           'dyscalculia': int((groups == 1).sum())},
            'n_draws': int(post.sizes['chain'] * post.sizes['draw']),
            'interval': '95% equal-tailed percentile',
            'p_bayes_definition': 'min(P(diff<0), P(diff>0)); 0 means < 1/n_draws',
            'params': values}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--trace', type=Path, default=config.PMC_RDM_TRACE)
    args = ap.parse_args()
    out = Path(config.OUT_BEHAVIOUR)
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    groups_all = load_groups()

    # PMC-RDM (main fit)
    post, groups = load_pmc(args.trace, groups_all)
    table, values = cellmeans_group_summary(post, RDM_PARAMS)
    table.to_csv(out / 'supp_table1_pmc_rdm_group_params.csv', index=False)
    rdm_subj = cellmeans_subject_params(post, groups, RDM_PARAMS)
    rdm_subj.insert(0, 'group', groups)
    rdm_subj.insert(1, 'group_label', groups.map(GROUP_LABELS))
    rdm_subj.to_csv(config.PMC_RDM_SUBJECT_PARAMS)
    write_section('pmc_rdm_group', __file__, args.trace,
                  group_section(values, post, groups, 'rdm_max_cont_hn'))
    fig1E(post, {k: v['p_bayes'] for k, v in values.items()}).savefig(
        out / 'fig1E_pmc_rdm_group_posteriors.pdf')

    # choice-only PMC
    post_c, groups_c = load_pmc(config.PMC_CHOICE_TRACE, groups_all)
    table_c, values_c = cellmeans_group_summary(post_c, CHOICE_PARAMS)
    table_c.to_csv(out / 'pmc_choice_group_params.csv', index=False)
    choice_subj = cellmeans_subject_params(post_c, groups_c, CHOICE_PARAMS)
    write_section('pmc_choice_group', __file__, config.PMC_CHOICE_TRACE,
                  group_section(values_c, post_c, groups_c, 'choice_pm_hn'))

    # subject-level task measures -> Supp Fig 1
    tasks = task_measures(rdm_subj.drop(columns=['group', 'group_label']),
                                    choice_subj, groups_all)
    tasks.to_csv(config.TASK_SUBJECT_MEASURES)
    long1 = within_matrix(tasks, TASK_VARS)
    long1.to_csv(out / 'supp_fig1_task_measure_correlations.csv', index=False)
    supp_fig1(long1).savefig(out / 'supp_fig1_task_measure_correlations.pdf')
    write_section('supp_fig1_task_correlations', __file__, config.TASK_SUBJECT_MEASURES, {
        'method': f'partial Spearman (group partialled out), {MC_METHOD} over all unique pairs',
        'n_pairs': len(long1),
        'correlations': corr_values(long1)})

    # cognitive tests x PMC-RDM -> Supp Fig 2
    cog = tasks[['group'] + SUPP2_PMC_VARS].join(load_cognitive(), how='left')
    long2 = cross_matrix(cog, COG_VARS, SUPP2_PMC_VARS)
    long2.to_csv(out / 'supp_fig2_cognitive_x_pmcrdm_correlations.csv', index=False)
    supp_fig2(long2).savefig(out / 'supp_fig2_cognitive_x_pmcrdm_correlations.pdf')
    write_section('supp_fig2_cognitive_correlations', __file__,
                  {'pmc_rdm': str(config.TASK_SUBJECT_MEASURES),
                   **{k: str(v) for k, v in config.COGNITIVE_FILES.items()}}, {
        'method': f'partial Spearman (group partialled out), {MC_METHOD} over all cells',
        'n_cells': len(long2), 'correlations': corr_values(long2)})

    pd.set_option('display.width', 200)
    print(table.round(3).to_string(index=False))
    print(table_c.round(3).to_string(index=False))
    print(f'\nSupp Fig 1: {len(long1)} pairs, FDR p<.05: {(long1.p_fdr < .05).sum()}')
    print(f'Supp Fig 2: {len(long2)} cells, FDR p<.05: {(long2.p_fdr < .05).sum()}')
    print(f'wrote {out}/ and {config.NUMBERS_FILE}')


if __name__ == '__main__':
    main()
