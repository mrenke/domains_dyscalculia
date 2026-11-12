"""Fig 4: behavioural x neural correlations (matrix + surviving pairs), raw vs partial
correlations, Williams specificity tests.

    python analysis/05_brain_behaviour.py

Environment: behaviour (`dyscalculic_ddm`).

Inputs (config.py; per-subject files written by the earlier scripts):
  PMC_RDM_SUBJECT_PARAMS   perceptual noise, memory noise, boundary separation (02, rdm_max)
  COGNITIVE_FILES          standardized tests (DEMAT, IDS-2 Matrizen / Kategorien, Corsi, Panamath)
  NPRF_SUBJECT_MEASURES    decodability, mean R² in the NPC (03)
  PFM_SUBJECT_MEASURES     Visual2 and DAN area in the NPC, R parietal-lateral DAN patch (04)

Method: partial Spearman correlations (group partialled out) per pair on its complete cases,
Benjamini-Hochberg over all cells of the matrix (analysis/correlations.py); scatter plots for
the pairs that survive. Williams tests (one-tailed, a-priori direction) for whether a
behavioural measure tracks its own neural partner more closely than the other one.

Outputs (config.OUT_BRAIN_BEHAVIOUR): fig4_behaviour_neural.pdf (+ standalone matrix and
scatter), tables (CSV), section 'brain_behaviour' of config.NUMBERS_FILE.

Converted from parietal_patterns/prep_results/paperDD_combFig1.ipynb.
"""
import os
import os.path as op
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'analysis')]
import config
from correlations import partial_spearman, cross_matrix, to_square
from plotting import (
    set_style, format_pvalue, add_panel_letter_fig, wrap_label,
    GROUP_LABELS, GROUP_ORDER, GROUP_PALETTE)


def sig_stars(p):
    if pd.isna(p):
        return ''
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''


set_style()

CONTROL_GROUP_VARIANCE = True        # partial out DD-vs-control from every pair
CORRECT_MULTIPLE_COMPARISONS = True  # stars from corrected p instead of raw p
MC_METHOD = 'fdr_bh'                 # correction family, over all cells of the matrix

MIN_N = 10   # a pair with fewer complete cases than this is left blank
VMAX = 0.5   # top of the |rho| colour scale

OUT_DIRS = [str(config.OUT_BRAIN_BEHAVIOUR)]
for d in OUT_DIRS:
    os.makedirs(d, exist_ok=True)

from behaviour_data import load_groups, load_cognitive

group_df = load_groups().to_frame()

# PMC-RDM, rdm_max_cont_hn (02); the three parameters of the noise / caution account
PMC_VARS = ['perceptual_noise_sd', 'memory_noise_sd', 'a']
behav_pmc_rdm = (pd.read_csv(config.PMC_RDM_SUBJECT_PARAMS).set_index('subject')
                 .rename(columns=lambda c: c.rsplit('_', 1)[0])[PMC_VARS])
behav_cognitive = load_cognitive()[['skill_score', 'me', 'kn', 'erfassungsspanne', 'weber_transformed']]

# neural measures of interest (03, 04)
nprf = (pd.read_csv(config.NPRF_SUBJECT_MEASURES).set_index('subject')
        .rename(columns={'decodability_r': 'neural_numsense_precision'})[['neural_numsense_precision', 'mean_R2']])
pfm = (pd.read_csv(config.PFM_SUBJECT_MEASURES).set_index('subject')
       .rename(columns={'npc_visual2_cm2': 'Visual2_size', 'npc_dan_cm2': 'Dorsal-attention_size',
                        'dan_patch_R_parietal_lateral_cm2': 'R_parietal-lateral'})
       [['Visual2_size', 'Dorsal-attention_size', 'R_parietal-lateral']])

df_bn = (behav_pmc_rdm.join(behav_cognitive, how='outer').join(nprf, how='outer')
         .join(pfm, how='outer').join(group_df[['group']], how='inner'))

# numerical precision first (Weber fraction next to perceptual noise), then math skill,
# then the general cognitive tests
behav_vars = ['weber_transformed', 'perceptual_noise_sd', 'memory_noise_sd', 'a',
              'skill_score', 'kn', 'me', 'erfassungsspanne']
neural_vars = ['neural_numsense_precision', 'mean_R2', 'Visual2_size', 'Dorsal-attention_size',
               'R_parietal-lateral']

pretty_names = {
    'perceptual_noise_sd': 'PMC-RDM: Perceptual noise',
    'memory_noise_sd': 'PMC-RDM: Memory noise',
    'a': 'PMC-RDM: Boundary separation ($a$)',
    'me': 'Visuospatial IQ (Matrizen)',
    'kn': 'Verbal IQ (Kategorien nennen)',
    'erfassungsspanne': 'Visuospatial WM (Corsi span)',
    'weber_transformed': 'Weber fraction (log)',
    'skill_score': 'Math skill (DEMAT)',
    'neural_numsense_precision': 'nPRF: Decodability ($r$)',
    'mean_R2': 'nPRF: mean R²',
    'Dorsal-attention_size': 'PFM: DAN area (in NPC mask)',
    'Visual2_size': 'PFM: Visual2 area (in NPC mask)',
    'R_parietal-lateral': 'DAN patch: R parietal-lateral',
}


# partial Spearman (group partialled out) per pair on its own complete cases; correlations.py
# implements the CONTROL_GROUP_VARIANCE = True branch only, which is the one the paper uses
assert CONTROL_GROUP_VARIANCE, 'raw (non-partial) correlations not ported'
long_bn = cross_matrix(df_bn, behav_vars, neural_vars, covar='group')
corr = to_square(long_bn, behav_vars, neural_vars, 'rho')
pval = to_square(long_bn, behav_vars, neural_vars, 'p')
n_obs = to_square(long_bn, behav_vars, neural_vars, 'n')

abs_corr = corr.abs()

# BH over every filled cell of the matrix, one family (computed in cross_matrix)
def correct_matrix(pval, method=MC_METHOD):
    """Correct every filled cell of the matrix as one family, keeping the 2D shape.

    Flattening is what makes the family the *whole* matrix rather than one row or column:
    with 8 behavioural x 6 neural measures that is ~48 tests, and correcting per row would
    understate the search that actually happened.
    """
    assert method == 'fdr_bh'
    return to_square(long_bn, behav_vars, neural_vars, 'p_fdr')


pval_corrected = correct_matrix(pval)
pval_shown = pval_corrected if CORRECT_MULTIPLE_COMPARISONS else pval

n_tests = int(pval.notna().sum().sum())
print(f'{n_tests} tests | raw p<.05: {int((pval < .05).sum().sum())}'
      f' | {MC_METHOD} p<.05: {int((pval_corrected < .05).sum().sum())}')

# pairs to scatter follow the config rather than being hard-coded
sig_pairs = [(b, nv) for b in behav_vars for nv in neural_vars
             if pd.notna(pval_shown.loc[b, nv]) and pval_shown.loc[b, nv] < 0.05]
print('surviving pairs:', sig_pairs)

# r-strings throughout: a bare '\rho' in a normal literal is a carriage return, not mathtext
CBAR_LABEL = (r'|partial Spearman $\rho$|' if CONTROL_GROUP_VARIANCE
              else r'|Spearman $\rho$|')
STAR_NOTE = (f'{MC_METHOD.upper().replace("_", "-")}-corrected'
             if CORRECT_MULTIPLE_COMPARISONS else 'uncorrected')
RHO_SYM = r'\rho_{\mathrm{partial}}' if CONTROL_GROUP_VARIANCE else r'\rho'

sequential_cmap = LinearSegmentedColormap.from_list('purple_seq', ['#f0efec', '#832ad6'])


def draw_heatmap(ax, cbar_ax=None):
    """|rho| heatmap with signed annotations and significance stars."""
    # colour encodes |rho| but the printed number keeps its sign: direction is real
    # information (does more perceptual noise go with *less* nPRF R2?) and there is no
    # reason to throw it away, while a diverging colour scale would spend half its range
    # separating signs instead of separating strengths
    annot_labels = corr.map(lambda v: '' if pd.isna(v) else f'{v:.2f}'.replace('-', '−'))

    sns.heatmap(abs_corr.astype(float), cmap=sequential_cmap, vmin=0, vmax=VMAX,
                square=True, annot=annot_labels.values, fmt='', annot_kws={'size': 8.5},
                linewidths=0.5, linecolor='white', ax=ax,
                cbar=cbar_ax is not None, cbar_ax=cbar_ax,
                cbar_kws={'label': CBAR_LABEL} if cbar_ax is not None else None)

    ax.set_xticklabels([pretty_names.get(c, c) for c in neural_vars], rotation=45,
                       ha='right', fontsize=8)
    # two lines each (wrap_label breaks after 'PMC-RDM:' / before '(Corsi span)'): these
    # labels set the width of the whole left margin, and the combined figure spends that
    # width on the scatter column instead
    ax.set_yticklabels([wrap_label(pretty_names.get(c, c)) for c in behav_vars],
                       rotation=0, fontsize=8)
    ax.set_xlabel('Neural measures', fontsize=9, labelpad=8)
    ax.set_ylabel('Behavioral / cognitive measures', fontsize=9, labelpad=8)
    ax.tick_params(length=0)

    # stars sit just above the number in the same cell, so shade / value / inference are
    # readable as one unit rather than needing a second lookup.
    # The asterisk glyph sits high in its em box and occupies little of it, so it reads
    # far smaller than its nominal size -- it needs a point size well above the numbers'
    # to look comparable, and va='top' to hang it just under the cell's upper edge
    # rather than leaving the visual gap that va='center' produces.
    for i, b in enumerate(behav_vars):
        for j, nv in enumerate(neural_vars):
            stars = sig_stars(pval_shown.loc[b, nv])
            if stars:
                ax.text(j + 0.5, i + 0.08, stars, ha='center', va='top',
                        fontsize=13, fontweight='bold', color='0.1')

    # title deliberately off -- what it used to say (which controls are active, what the
    # stars mean) belongs in the caption, and repeating it above the panel wastes the
    # vertical space that the combined figure needs. Re-enable for a quick standalone look:
    # ax.set_title(f'Behavior $\\times$ neural cross-measure correlations\n'
    #              f'{"group effect removed, " if CONTROL_GROUP_VARIANCE else ""}'
    #              f'stars {STAR_NOTE}', fontsize=9, pad=10)
    return ax


# View-only axis limits, per variable: one subject (sub-46, perceptual noise 1.09 vs. a
# median of 0.39 and a next-highest of 0.79) stretches the axis so far that the rest of
# the sample collapses into a band. Clipping the *view* spreads the bulk out again.
# This changes nothing about the statistics or the fitted line -- both still use all
# subjects, the outlier included -- so the panel must be captioned as showing an
# off-scale point, not as excluding one.
AXIS_CLIP = {'perceptual_noise_sd': (None, 0.85)}


def apply_clip(ax, var, axis):
    """Apply an AXIS_CLIP entry to whichever axis the variable was plotted on.

    Returns how many subjects now fall outside the view, so a clipped panel can never
    silently drop a point without it being reported.
    """
    if var not in AXIS_CLIP:
        return 0
    lo, hi = AXIS_CLIP[var]
    if axis == 'y':
        ax.set_ylim(bottom=lo, top=hi)
    else:
        ax.set_xlim(left=lo, right=hi)

    series = df_bn[var].dropna()
    n_off = 0
    if hi is not None:
        n_off += int((series > hi).sum())
    if lo is not None:
        n_off += int((series < lo).sum())
    return n_off


# What each surviving pair is *about*, as a heading on the panel: the nPRF/perceptual-noise
# link is within the numerical domain, the DAN/visuospatial-IQ link is not. Keyed by pair
# rather than by panel position, so re-running with different config switches (which changes
# which pairs survive) leaves unlabelled panels rather than mislabelled ones.
PANEL_HEADINGS = {
    ('perceptual_noise_sd', 'mean_R2'): 'Domain-specific association',
    ('me', 'Dorsal-attention_size'): 'Domain-general association',
}


def draw_scatter(ax, b, nv, legend=False, heading=None):
    """One behaviour-vs-neural scatter, dots by group, grey pooled fit, heading/rho/p above."""
    sub = df_bn[[b, nv, 'group']].dropna().copy()
    sub['group_label'] = sub['group'].map(GROUP_LABELS)

    # grey pooled fit first, so the subject dots sit on top of it. Fitted before the
    # clip and on the full data, so the off-scale subject still pulls on the line.
    sns.regplot(data=sub, x=nv, y=b, scatter=False, ci=None,
                color='0.45', line_kws={'linewidth': 1.2}, ax=ax)
    sns.scatterplot(data=sub, x=nv, y=b, hue='group_label', hue_order=GROUP_ORDER,
                    palette=GROUP_PALETTE, s=18, linewidth=0.4, edgecolor='white',
                    legend=False, ax=ax)

    n_off = apply_clip(ax, b, 'y') + apply_clip(ax, nv, 'x')
    if n_off:
        print(f'  {b} x {nv}: {n_off} point(s) off-scale (still in the fit and the stats)')

    ax.set_xlabel(pretty_names.get(nv, nv), fontsize=8)
    ax.set_ylabel(pretty_names.get(b, b), fontsize=8)
    ax.tick_params(labelsize=7)
    # header stack, heaviest at the top: what the pair is, then the coefficient, then the
    # uncorrected p as the lighter last line (the same two-text idiom as the behaviour panels).
    # Offsets in *points*, not axes fractions, so the stack keeps the same spacing whether
    # the panel is a 2.5in standalone or a 1.4in cell of the combined figure.
    heading = PANEL_HEADINGS.get((b, nv)) if heading is None else heading
    ax.set_title(heading or '', fontsize=9, pad=24)
    for txt, dy, size, col in [
            (f'${RHO_SYM}$ = {corr.loc[b, nv]:.2f}'.replace('-', '−'), 11, 8, '0.15'),
            (format_pvalue(pval.loc[b, nv]), 2, 7, '0.35')]:
        ax.annotate(txt, xy=(0.5, 1.0), xycoords='axes fraction', xytext=(0, dy),
                    textcoords='offset points', ha='center', va='bottom',
                    fontsize=size, color=col)
    sns.despine(ax=ax)

    if legend:
        handles = [plt.Line2D([], [], marker='o', linestyle='', markersize=4.5,
                              markerfacecolor=GROUP_PALETTE[g], markeredgecolor='white',
                              markeredgewidth=0.4, label=g) for g in GROUP_ORDER]
        ax.legend(handles=handles, loc='best', fontsize=7, handlelength=1.0,
                  borderpad=0.15, labelspacing=0.25, borderaxespad=0.2)
    return ax


# filename records which controls were on, so the four variants never overwrite each other
suffix = ('_group-removed' if CONTROL_GROUP_VARIANCE else '') + \
         (f'_{MC_METHOD}' if CORRECT_MULTIPLE_COMPARISONS else '')

fig_a, ax_a = plt.subplots(figsize=(0.52 * len(neural_vars) + 3.2,
                                    0.52 * len(behav_vars) + 1.8))
draw_heatmap(ax_a, cbar_ax=None)
fig_a.tight_layout()
for d in OUT_DIRS:
    fig_a.savefig(op.join(d, f'fig4_matrix{suffix}.pdf'))

fig_b, axes_b = plt.subplots(1, len(sig_pairs), figsize=(2.55 * len(sig_pairs), 2.5))
for k, ((b, nv), ax) in enumerate(zip(sig_pairs, np.atleast_1d(axes_b))):
    draw_scatter(ax, b, nv, legend=(k == 0))
fig_b.tight_layout()
fig_b.subplots_adjust(wspace=0.45)
for d in OUT_DIRS:
    fig_b.savefig(op.join(d, f'fig4_scatter{suffix}.pdf'))
print('standalone panels written')

# Combined Fig. 4: matrix on the left, the two surviving pairs stacked to its right.
# Laid out in inches with add_axes rather than a GridSpec: the heatmap is square-aspect,
# so a GridSpec cell would only ever bound it and the real box would drift with the figure
# size, taking the colourbar and the panel letters out of alignment with it. Here every box
# is stated in inches, and MAT_W/MAT_H are exactly n_cells x CELL, so 'square' costs nothing.
FIG_W = 7.25                         # 7.25in = journal double-column width (house style)
CELL = 0.39                          # heatmap cell side
MAT_L, MAT_B = 1.32, 1.45            # left margin: two-line row labels; bottom: 45deg column labels
MAT_W, MAT_H = CELL * len(neural_vars), CELL * len(behav_vars)
MAT_T = MAT_B + MAT_H
FIG_H = MAT_T + 0.38                 # follows the matrix, + room for the panel letters

CBAR_GAP, CBAR_W, CBAR_FRAC = 0.14, 0.10, 0.55
SC_L, SC_W = 5.15, 1.95              # scatter column
# Generous margins around each scatter, not tight ones: every panel here is surrounded by
# text that belongs to a *different* panel (the matrix's column labels, the other scatter's
# heading), so the white space is what assigns each label to its own plot.
SC_HEAD, SC_XLAB = 0.50, 0.48        # above: heading/rho/p stack; below: the x label
SC_BOT = 0.45
SC_H = ((MAT_T - SC_HEAD) - SC_BOT - (SC_XLAB + SC_HEAD)) / 2

def _box(x, y, w, h):
    """inches -> figure fraction"""
    return [x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H]

fig = plt.figure(figsize=(FIG_W, FIG_H))
ax_mat = fig.add_axes(_box(MAT_L, MAT_B, MAT_W, MAT_H))
cax = fig.add_axes(_box(MAT_L + MAT_W + CBAR_GAP,
                        MAT_B + MAT_H * (1 - CBAR_FRAC) / 2,
                        CBAR_W, MAT_H * CBAR_FRAC))
ax_top = fig.add_axes(_box(SC_L, MAT_T - SC_HEAD - SC_H, SC_W, SC_H))
ax_bot = fig.add_axes(_box(SC_L, SC_BOT, SC_W, SC_H))

draw_heatmap(ax_mat, cbar_ax=cax)
cax.tick_params(labelsize=7, length=2)
cax.yaxis.label.set_size(8)

for k, ((b, nv), ax) in enumerate(zip(sig_pairs, [ax_top, ax_bot])):
    draw_scatter(ax, b, nv, legend=(k == 0))

# Letters in figure coordinates on one baseline per row -- offsetting from each axes would
# put them at different heights, since the panels differ in size and in how far their labels
# stick out (that is what add_panel_letter_fig exists for).
# Both scatters live under one letter B: they are two instances of the same thing (a pair
# that survived the matrix), and their headings already say which is which, so a second
# letter would imply a distinction that isn't there.
add_panel_letter_fig(fig, 'A', 0.01, (MAT_T + 0.10) / FIG_H)
add_panel_letter_fig(fig, 'B', (SC_L - 0.62) / FIG_W, (MAT_T + 0.10) / FIG_H)

for d in OUT_DIRS:
    fig.savefig(op.join(d, f'fig4_behaviour_neural{suffix}.pdf'))
print(f'fig4_behaviour_neural{suffix}.pdf written to {len(OUT_DIRS)} dirs')


rows = []
for b in behav_vars:
    for nv in neural_vars:
        if pd.isna(pval.loc[b, nv]):
            continue
        rows.append({'behavioral': pretty_names.get(b, b),
                     'neural': pretty_names.get(nv, nv),
                     'rho': corr.loc[b, nv], '|rho|': abs_corr.loc[b, nv],
                     'n': int(n_obs.loc[b, nv]),
                     'p_raw': pval.loc[b, nv], f'p_{MC_METHOD}': pval_corrected.loc[b, nv]})

results = pd.DataFrame(rows).sort_values('p_raw').reset_index(drop=True)
results.to_csv(op.join(OUT_DIRS[0], 'fig4_correlations.csv'), index=False)
results[results['p_raw'] < 0.05].round({'rho': 3, '|rho|': 3, 'p_raw': 4, f'p_{MC_METHOD}': 4})

# SPECIFICITY_BLOCK: raw vs partial correlations, within- and cross-level
from scipy import stats as _st

PAIRS = [
    ('within behav', 'perceptual noise', 'memory noise', 'perceptual_noise_sd', 'memory_noise_sd'),
    ('within behav', 'perceptual noise', 'visuospatial IQ', 'perceptual_noise_sd', 'me'),
    ('within behav', 'memory noise', 'visuospatial IQ', 'memory_noise_sd', 'me'),
    ('within neural', 'nPRF mean R2', 'DAN area (NPC)', 'mean_R2', 'Dorsal-attention_size'),
    ('cross', 'perceptual noise', 'nPRF mean R2', 'perceptual_noise_sd', 'mean_R2'),
    ('cross', 'perceptual noise', 'DAN area (NPC)', 'perceptual_noise_sd', 'Dorsal-attention_size'),
    ('cross', 'visuospatial IQ', 'DAN area (NPC)', 'me', 'Dorsal-attention_size'),
    ('cross', 'visuospatial IQ', 'nPRF mean R2', 'me', 'mean_R2'),
]

rows = []
for level, la, lb, a, b in PAIRS:
    sub = df_bn[[a, b, 'group']].dropna()
    raw = _st.spearmanr(sub[a], sub[b])
    par_r, par_p, _ = partial_spearman(sub[a], sub[b], sub['group'])
    rows.append({'level': level, 'measure A': la, 'measure B': lb,
                 'rho (raw)': round(raw.statistic, 3), 'p (raw)': round(raw.pvalue, 4),
                 'rho (partial)': round(par_r, 3),
                 'p (partial)': round(par_p, 4),
                 'N': len(sub)})

specificity_table = pd.DataFrame(rows)
for d in OUT_DIRS:
    specificity_table.to_csv(op.join(d, 'crossmeasure_raw-vs-partial.csv'), index=False)
specificity_table


# SPECIFICITY_BLOCK: Williams test — is each behavioural measure closer to its own neural partner?
from scipy import stats as _st

def _resid_ranks(sub, cols):
    """Partial Spearman == Pearson on group-residualised ranks."""
    G = np.c_[np.ones(len(sub)), sub['group'].values]
    return {c: (lambda y: y - G @ np.linalg.lstsq(G, y, rcond=None)[0])(_st.rankdata(sub[c].values))
            for c in cols}

EXPECTED_SIGN = {'positive': 1, 'negative': -1}


def _williams(r12, r13, r23, n, sign):
    """Compare dependent correlations r12 and r13 sharing variable 1 (Steiger 1980).

    **One-tailed.** The claim being tested is directional -- each behavioural measure tracks
    its *own* neural partner more closely than the other one -- and a difference in the wrong
    direction would not support it, so the whole alpha goes in the predicted direction rather
    than being split between two tails (the same reasoning as the one-sided group tests in
    Fig. 1B). `sign` is the a-priori sign of the own-partner association: with sign = -1 the
    prediction is r12 *below* r13, so it is the lower tail that counts. Passing it explicitly,
    rather than reading the direction off the data, is what keeps the tail a prediction.
    """
    det = 1 - r12**2 - r13**2 - r23**2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2
    t = (r12 - r13) * np.sqrt(((n - 1) * (1 + r23)) /
                              ((2 * (n - 1) / (n - 3)) * det + rbar**2 * (1 - r23)**3))
    return t, n - 3, _st.t.sf(sign * t, n - 3)

def specificity_test(shared, own, other, expect, n_boot=10000, seed=0):
    """`expect`: the a-priori sign ('positive'/'negative') of the own-partner association."""
    sign = EXPECTED_SIGN[expect]
    sub = df_bn[[shared, own, other, 'group']].dropna()
    n = len(sub)
    R = _resid_ranks(sub, [shared, own, other])
    r12 = np.corrcoef(R[shared], R[own])[0, 1]
    r13 = np.corrcoef(R[shared], R[other])[0, 1]
    r23 = np.corrcoef(R[own], R[other])[0, 1]
    t, dfree, p = _williams(r12, r13, r23, n, sign)
    rng = np.random.default_rng(seed)
    diffs = [np.corrcoef(R[shared][s], R[own][s])[0, 1] - np.corrcoef(R[shared][s], R[other][s])[0, 1]
             for s in (rng.choice(n, n, replace=True) for _ in range(n_boot))]
    # Two-sided 95% CI, kept as the descriptive interval on the size of the difference --
    # it is not the interval that matches the one-tailed test, hence the separate bootstrap
    # p, which is the share of resamples landing on the null side of the predicted direction.
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # ...and the bound that *does* match the one-tailed test, so a two-sided CI straddling
    # zero next to p < .05 reads as the two conventions it is, not as a contradiction
    bound = np.percentile(diffs, 5 if sign > 0 else 95)
    p_boot = float(np.mean(sign * np.asarray(diffs) <= 0))
    return {'behavioural': pretty_names.get(shared, shared),
            'own partner': pretty_names.get(own, own),
            'other': pretty_names.get(other, other),
            'rho own': round(r12, 3), 'rho other': round(r13, 3),
            'difference': round(r12 - r13, 3),
            'CI low': round(lo, 3), 'CI high': round(hi, 3),
            'bound (1-tailed 95%)': round(bound, 3),
            't': round(t, 2), 'df': dfree, 'p (1-tailed)': round(p, 4),
            'p boot (1-tailed)': round(p_boot, 4), 'N': n}

# expect= is the direction each association was predicted to take: more perceptual noise
# with *lower* nPRF R2, higher visuospatial IQ with *larger* DAN area.
williams_table = pd.DataFrame([
    specificity_test('perceptual_noise_sd', 'mean_R2', 'Dorsal-attention_size', expect='negative'),
    specificity_test('me', 'Dorsal-attention_size', 'mean_R2', expect='positive'),
])
for d in OUT_DIRS:
    williams_table.to_csv(op.join(d, 'crossmeasure_specificity_williams.csv'), index=False)
williams_table


# --- numbers ---------------------------------------------------------------------------------
from paper_numbers import write_section  # noqa: E402
write_section('brain_behaviour', __file__, {
    'pmc_rdm': str(config.PMC_RDM_SUBJECT_PARAMS), 'cognitive': {k: str(v) for k, v in config.COGNITIVE_FILES.items()},
    'nprf': str(config.NPRF_SUBJECT_MEASURES), 'pfm': str(config.PFM_SUBJECT_MEASURES)}, {
    'method': f'partial Spearman (group partialled out), {MC_METHOD} over all {n_tests} cells',
    'correlations': {f"{r.behavioral} ~ {r.neural}": {'rho': r.rho, 'p': r.p_raw, 'p_fdr': getattr(r, f'p_{MC_METHOD}'), 'n': int(r.n)}
                     for r in results.itertuples()},
    'surviving_pairs': [f'{b} ~ {nv}' for b, nv in sig_pairs],
    'raw_vs_partial': specificity_table.to_dict(orient='records'),
    'williams': williams_table.to_dict(orient='records'),
})
print(f'wrote {OUT_DIRS[0]}/ and {config.NUMBERS_FILE}')
