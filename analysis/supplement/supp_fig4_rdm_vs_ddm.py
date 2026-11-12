"""Supp Fig 4: the racing-diffusion model reproduces the overall-magnitude effect on
response time; the standard diffusion model does not. Plus the LOO comparison quoted with it.

    python analysis/supplement/supp_fig4_rdm_vs_ddm.py [--n-ppc 60]

Environment: behaviour (`dyscalculic_ddm`; bauer v0.4.0, hssm for the DDM simulator).

Inputs (config.py): PMC_RDM_TRACE (rdm_max_cont_hn) and DDM_TRACE (ddm_full_cont_hn), both
with log-likelihood; trials via pipelines/behaviour_model/models.bauer_trials.

Outputs (config.OUT_BEHAVIOUR):
  supp_fig4_rdm_vs_ddm_magnitude_rt.pdf   median RT by overall magnitude (n1 + n2), data vs
                                          posterior predictive, per group, DDM | RDM
  supp_fig4_rdm_vs_ddm_magnitude_rt.csv   the plotted values
and section 'supp_fig4_rdm_vs_ddm' of config.NUMBERS_FILE (LOO per model + difference).

Ported from dyscalculic_ddm (Gilles de Hollander): collect_overview.py (rt_vs, LOO) and
plot_overview.py (page_ppc, magnitude row). As there: magnitude in 6 quantile bins over all
trials; per posterior-predictive sample the median simulated RT per group x bin. Changes:
the band is the 95% percentile interval of those medians (paper convention; Gilles: 94%
HDI) and the simulation has a fixed seed. LOO: arviz, bad Pareto k = k > 0.7, as Gilles.
"""
import argparse
import sys
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'analysis'), str(REPO / 'pipelines' / 'behaviour_model')]
import config  # noqa: E402
from models import bauer_trials, build  # noqa: E402
from paper_numbers import write_section  # noqa: E402
from plotting import set_style, GROUP_ORDER, GROUP_PALETTE  # noqa: E402

MODELS = {'ddm_full_cont_hn': ('Diffusion model (DDM)', config.DDM_TRACE),
          'rdm_max_cont_hn': ('Racing-diffusion model (RDM)', config.PMC_RDM_TRACE)}
GROUP_NAME = {'control': 'Control', 'dyscalc': 'Dyscalculia'}
N_BINS = 6
SEED = 1


def loo(idata):
    res = az.loo(idata, pointwise=True)
    k = res.pareto_k.values
    return res, {'elpd_loo': float(res.elpd_loo), 'se': float(res.se), 'p_loo': float(res.p_loo),
                 'n_obs': int(k.size), 'n_bad_pareto_k': int((k > 0.7).sum())}


def magnitude_table(df, sims, edges):
    """Observed and simulated median RT per group x magnitude bin."""
    bins = pd.cut(df['magnitude'], edges, include_lowest=True)
    centers = df.groupby(bins, observed=True)['magnitude'].mean()
    obs = df.groupby(['group', bins], observed=True)['rt'].median()
    rows = []
    for label, sim in sims.items():
        s = sim.join(df[['magnitude', 'group']])
        s['bin'] = pd.cut(s['magnitude'], edges, include_lowest=True)
        per = s.groupby(['ppc_sample', 'group', 'bin'], observed=True)['simulated_rt'].median()
        for (g, b), v in per.groupby(['group', 'bin'], observed=True):
            lo, hi = np.percentile(v.values, [2.5, 97.5])
            rows.append({'model': label, 'group': g, 'bin': str(b), 'magnitude': centers[b],
                         'rt_data': obs[(g, b)], 'rt_model': float(np.median(v.values)),
                         'rt_model_lo': lo, 'rt_model_hi': hi})
    return pd.DataFrame(rows)


def figure(table):
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.4), sharey=True)
    for ax, label in zip(axes, MODELS):
        t = table[table['model'] == label]
        for g, name in GROUP_NAME.items():
            tg = t[t['group'] == g].sort_values('magnitude')
            col = GROUP_PALETTE[name]
            ax.fill_between(tg['magnitude'], tg['rt_model_lo'], tg['rt_model_hi'],
                            color=col, alpha=0.22, lw=0)
            ax.plot(tg['magnitude'], tg['rt_model'], color=col, lw=1.2)
            ax.scatter(tg['magnitude'], tg['rt_data'], s=14, facecolor='white',
                       edgecolor=col, lw=1.0, zorder=4)
        ax.set_title(MODELS[label][0], fontsize=9)
        ax.set_xlabel('Overall magnitude (n1 + n2)', fontsize=8)
        sns.despine(ax=ax)
    axes[0].set_ylabel('Median RT (s)', fontsize=8)
    handles = [plt.Line2D([], [], color=GROUP_PALETTE[g], lw=1.2, label=g) for g in GROUP_ORDER]
    handles.append(plt.Line2D([], [], marker='o', ls='', markerfacecolor='white',
                              markeredgecolor='0.3', label='Data'))
    axes[1].legend(handles=handles, loc='upper right', fontsize=6.5, frameon=False)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--n-ppc', type=int, default=60)   # as in dyscalculic_ddm
    args = ap.parse_args()
    out = Path(config.OUT_BEHAVIOUR)
    out.mkdir(parents=True, exist_ok=True)
    set_style()

    df = bauer_trials()
    df['magnitude'] = df['n1'] + df['n2']
    edges = np.unique(np.quantile(df['magnitude'], np.linspace(0, 1, N_BINS + 1)))

    loo_res, loo_vals, sims = {}, {}, {}
    for label, (_, trace) in MODELS.items():
        idata = az.from_netcdf(trace)
        loo_res[label], loo_vals[label] = loo(idata)
        model = build(label, df)
        sims[label] = model.ppc(df, idata, n_posterior_samples=args.n_ppc,
                                random_seed=SEED, progressbar=False)
        print(f"{label}: elpd_loo {loo_vals[label]['elpd_loo']:.1f} "
              f"(se {loo_vals[label]['se']:.1f}), bad k {loo_vals[label]['n_bad_pareto_k']}")

    cmp = az.compare(loo_res)   # rows sorted best first; elpd_diff / dse vs the best model
    worse = cmp.index[1]
    comparison = {'best': cmp.index[0], 'other': worse,
                  'elpd_diff': float(cmp.loc[worse, 'elpd_diff']),
                  'se_diff': float(cmp.loc[worse, 'dse'])}
    print(f"{cmp.index[0]} better by {comparison['elpd_diff']:.1f} (se {comparison['se_diff']:.1f})")

    table = magnitude_table(df, sims, edges)
    table.to_csv(out / 'supp_fig4_rdm_vs_ddm_magnitude_rt.csv', index=False)
    figure(table).savefig(out / 'supp_fig4_rdm_vs_ddm_magnitude_rt.pdf')

    write_section('supp_fig4_rdm_vs_ddm', __file__,
                  {label: str(trace) for label, (_, trace) in MODELS.items()}, {
        'loo': loo_vals, 'comparison': comparison,
        'ppc': {'n_posterior_samples': args.n_ppc, 'seed': SEED, 'n_magnitude_bins': N_BINS,
                'interval': '95% percentile of per-sample medians'},
    })
    print(f'wrote {out}/ and {config.NUMBERS_FILE}')


if __name__ == '__main__':
    main()
