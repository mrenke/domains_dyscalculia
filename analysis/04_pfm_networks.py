"""PFM networks: Fig 3 (network areas in the NPC, DAN patches), Supp Fig of the other DAN
patches, tables and per-subject measures.

    python analysis/04_pfm_networks.py [--no-figures]

Environment: neural (`numrefields`; nilearn, neuromaps).

Inputs (config.py): per-subject consensus network maps and individual vertex areas under
PFM_ROOT (pipelines/pfm/), reference atlas PFM_REF, NPC mask, GROUP_FILE.

Method: networks labelled by plurality vote against the reference (as the maps on disk).
Network area = summed individual vertex area (cm²). DAN patches = connected DAN pieces per
hemisphere; reference patches = those of the reference atlas (≥ 10 vertices), named by
centroid; each subject patch is assigned whole to the reference territory holding most of
its vertices; areas of patches in one territory are summed; no patch → missing. The four
largest reference patches per hemisphere are analysed; parietal-lateral (L, R, bilateral)
is the primary region; all eight are in the patch table. Group tests: t-test if the
pooled measure passes normaltest (alpha .05), else Mann-Whitney U (two-sided); both tests
are stored in numbers.json for every measure. For the
8 reference patches also Holm- and FDR-corrected p (family = the 8 patches). Supp Table 3:
whole-brain area per network (networks in >= half of the subjects; missing = 0 cm²),
Holm/FDR over those networks. Cohen's d (analysis/effect_sizes.py) for the NPC networks and
parietal-lateral patches; R parietal-lateral patch ~ NPC DAN area. Supp table: visuospatial
IQ (IDS-2 Matrizen) ~ area of each DAN patch, partial Spearman with group as covariate
(as in Fig 4), FDR over the 8 patches.
Data quality: PFM-NSI (pipelines/pfm step 09) summarised. Supplement: the three findings (Visual2 and DAN in the NPC,
R parietal-lateral patch), and visuospatial IQ ~ NPC DAN, with the maps labelled by Jaccard
per community and one-to-one.

Outputs (config.OUT_PFM): figure panels (PDF), summary tables (CSV), pfm_subject_measures.csv
(read by Fig 4), section 'pfm_networks' of config.NUMBERS_FILE.

Converted from parietal_patterns/prep_results/paperDD_neuralFig2.ipynb; DAN patches now
assigned by territory instead of nearest centroid.
"""
import colorsys
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, ttest_ind

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import config  # noqa: E402
from paper_numbers import write_section  # noqa: E402
from effect_sizes import effect_sizes  # noqa: E402
from correlations import partial_spearman  # noqa: E402
from behaviour_data import load_cognitive  # noqa: E402
from plotting import (set_style, render_surf_panel, plot_group_comparison_panel,  # noqa: E402
                      panel_top, panel_bracket_y, add_subpanel_label,
                      GROUP_LABELS, GROUP_ORDER, GROUP_PALETTE)
from pfm_maps import data, patches, roi, surfaces  # noqa: E402
from pfm_maps.stats import between_group_comparison, compact_summary_table  # noqa: E402
from pfm_maps._settings import CA19_NAMES, ca19_cmap  # noqa: E402

REF = config.PFM_REF
SUBJECTS = list(range(1, 67))
DAN = patches.network_label(REF)
NPC_NETWORKS = ['Dorsal-attention', 'Somatomotor', 'Visual2']   # present in the NPC of every subject
PARIETAL = ['L_parietal-lateral', 'R_parietal-lateral', 'bilateral_parietal-lateral']
OTHER_LOBES = ['frontal-lateral', 'frontal-medial-dorsal', 'temporal']
EXAMPLES_NPC = {1: 'Control', 45: 'Dyscalculia'}
# Supplement: the three findings under the Jaccard labelling rules (same Infomap communities,
# reference, consensus and patch assignment; only community -> network labelling differs)
LABELLING = {'plurality': REF, 'jaccard_per_community': f'{REF}_match-jaccardcomm',
             'jaccard_one_to_one': f'{REF}_match-jaccard'}
FINDINGS = {'npc_visual2': 'Visual2 in NPC', 'npc_dan': 'DAN in NPC',
            'R_parietal-lateral': 'R parietal-lateral DAN patch'}
EXAMPLES_PATCH = [57, 52, 13, 34]
VIEW_L, VIEW_R = (30, 225), (30, -45)      # 'slight posterior-lateral' camera (as Fig 2)
PATCH_COLORS = ['#D6D6D6', '#222E71', '#26828E', '#35B779', '#B9FD25',
                '#F4D63F', '#F3A112', '#8A2219', '#8E44AD']


# --- surfaces --------------------------------------------------------------------------------

def fslr_surfaces():
    """Inflated meshes + sulc with the HCP sign flipped to FreeSurfer convention (as Fig 2)."""
    import tempfile
    import nibabel as nib
    from neuromaps.datasets import fetch_atlas
    fslr = fetch_atlas('fsLR', '32k')
    tmp = tempfile.mkdtemp()
    sulc = {}
    for h in 'LR':
        g = nib.load(getattr(fslr['sulc'], h))
        g.darrays[0].data = -g.darrays[0].data
        sulc[h] = str(Path(tmp) / f'sulc_{h}.shape.gii')
        nib.save(g, sulc[h])
    return {h: str(getattr(fslr['inflated'], h)) for h in 'LR'}, sulc


def mute_cmap(cmap, sat=0.75, val=0.95, unassigned='#BEBEBE'):
    """Desaturate / darken network colours so the sulcal shading stays visible."""
    colors = []
    for r, g, b, a in cmap.colors:
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        colors.append((*colorsys.hsv_to_rgb(h, s * sat, v * val), a))
    colors[0] = mcolors.to_rgba(unassigned)
    return mcolors.ListedColormap(colors)


def surf_pair(infl, sulc, full_map, cmap, vmin, vmax, views, darkness=1.0, hemi_arg=True):
    return {h: render_surf_panel(infl[h], sulc[h], full_map[surfaces.hemi_slice(h)], views[h],
                                 cmap, vmin, vmax, darkness=darkness,
                                 **({'hemi': 'left' if h == 'L' else 'right'} if hemi_arg else {}))
            for h in 'LR'}


def pair_figure(imgs, legend_handles=None, ncol=4, legend_y=-0.18):
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.15), constrained_layout=True)
    for ax, h in zip(axes, 'LR'):
        ax.imshow(imgs[h])
        ax.axis('off')
        ax.text(0.5, 1.0, h, transform=ax.transAxes, ha='center', va='bottom', fontsize=10)
    if legend_handles:
        fig.legend(handles=legend_handles, loc='lower center', ncol=ncol,
                   bbox_to_anchor=(0.5, legend_y), frameon=False, fontsize=8)
    return fig


def grid_figure(imgs, rows, row_label, legend_handles=None, bottom=0.06):
    fig, axes = plt.subplots(2, 2, figsize=(4.4, 4.6))
    for i, key in enumerate(rows):
        for j, h in enumerate('LR'):
            axes[i, j].imshow(imgs[(key, h)])
            axes[i, j].axis('off')
        axes[i, 0].text(-0.08, 0.5, row_label(key), transform=axes[i, 0].transAxes,
                        rotation=90, va='center', ha='center', fontsize=9)
    for j, h in enumerate('LR'):
        axes[0, j].set_title(h, fontsize=9)
    fig.subplots_adjust(wspace=0.0, hspace=0.05, bottom=bottom, top=0.9, left=0.12, right=0.98)
    if legend_handles:
        fig.legend(handles=legend_handles, loc='lower center', ncol=3,
                   bbox_to_anchor=(0.58, 0.0), frameon=False, fontsize=7)
    return fig


# --- measures ----------------------------------------------------------------------------------

def npc_network_areas(npc, ref=REF):
    t = roi.roi_network_table(SUBJECTS, ref, npc)            # size in mm², individual areas
    t = t[t['network'].isin(NPC_NETWORKS)]
    wide = t.pivot(index='subject', columns='network', values='size')       # cm² (roi divides by 100)
    wide.index = [int(s.removeprefix('sub-')) if isinstance(s, str) else int(s) for s in wide.index]
    return wide[list(NPC_NETWORKS)]


def dan_patch_areas(ref_df, top, ref=REF):
    rows = []
    for s in SUBJECTS:
        matched = patches.match_patches(patches.subject_patches(s, ref), ref_df, method='territory')
        rows.append(patches.patch_sizes(matched, top).rename(index=lambda _: s))
    wide = pd.concat(rows)
    wide['bilateral_parietal-lateral'] = wide['L_parietal-lateral'] + wide['R_parietal-lateral']
    return wide


def group_tests(df, measures):
    out, terms = {}, {}
    for m in measures:
        sub = df[[m, 'group']].dropna()
        stat, term = between_group_comparison(sub, m, group_names=(0, 1))
        terms[m] = (stat, term)
        c, d = sub.loc[sub['group'] == 0, m], sub.loc[sub['group'] == 1, m]
        out[m] = {'test': 't-test' if term == 't' else 'Mann-Whitney U',
                  'statistic': float(stat.statistic), 'p': float(stat.pvalue),
                  'all': {'mean': float(sub[m].mean()), 'sd': float(sub[m].std()), 'n': int(len(sub))},
                  'mann_whitney': {'U': float(mannwhitneyu(c, d).statistic), 'p': float(mannwhitneyu(c, d).pvalue)},
                  't_test': {'t': float(ttest_ind(c, d).statistic), 'p': float(ttest_ind(c, d).pvalue)}}
        for g, name in [(0, 'control'), (1, 'dyscalculia')]:
            v = sub.loc[sub['group'] == g, m]
            out[m][name] = {'mean': float(v.mean()), 'sd': float(v.std()), 'n': int(len(v))}
    return out, terms


def group_bars_figure(rows, panel_w=1.55, panel_h=1.85, gap=0.85, left=0.75, bottom=0.42, top=0.35):
    """Bar panels stacked in one column, each the size of the bar panels in Fig 2
    (1.55 x 1.85 in), title centred above each panel."""
    W = left + panel_w + 0.15
    H = bottom + len(rows) * panel_h + (len(rows) - 1) * gap + top
    fig = plt.figure(figsize=(W, H))
    for k, (df, m, terms, title) in enumerate(rows):
        y = H - top - (k + 1) * panel_h - k * gap
        ax = fig.add_axes([left / W, y / H, panel_w / W, panel_h / H])
        plot_group_comparison_panel(ax, long_for_plot(df, m), m, 'Area (cm²)', terms[m][0], dot_size=3)
        ax.yaxis.label.set_size(9)
        ax.set_title(title, fontsize=9, pad=6)
        sns.despine(ax=ax, offset=5, trim=True)
    return fig


def corrected_table(df, measures, stats, terms, family):
    """Summary table + Holm- and FDR-corrected p over `family` (also stored in `stats`)."""
    from statsmodels.stats.multitest import multipletests
    for method in ['holm', 'fdr_bh']:
        for m, pc in zip(family, multipletests([stats[m]['p'] for m in family], method=method)[1]):
            stats[m][f'p_{method}'] = float(pc)
    table = compact_summary_table(df, measures, terms, group_labels=GROUP_LABELS, unit='cm²', decimals=1)
    fmt = lambda p: '<0.001' if p < 0.0005 else f'{p:.3f}'
    for method, col in [('holm', 'p (Holm)'), ('fdr_bh', 'p (FDR)')]:
        table[col] = [fmt(stats[m][f'p_{method}']) if f'p_{method}' in stats[m] else '' for m in table.index]
    return table


def long_for_plot(df, m):
    d = df[[m, 'group']].dropna().copy()
    d['group_label'] = d['group'].map(GROUP_LABELS)
    return d


# --- main --------------------------------------------------------------------------------------

def nsi_quality(groups):
    """PFM-NSI data quality (Lynch et al. 2026): summary NSI, P(PFM-usable), decisions,
    DD vs TD, relation to the retained amount of data."""
    from scipy.stats import spearmanr
    q = pd.read_csv(config.PFM_QC_NSI)
    q['subject'] = q['subject'].str.removeprefix('sub-').astype(int)
    q = q.set_index('subject').join(groups.rename('g'), how='inner')
    c, d = q.loc[q['g'] == 0], q.loc[q['g'] == 1]
    rng = lambda v: {'median': float(v.median()), 'min': float(v.min()), 'max': float(v.max())}
    return {
        'n_subjects': int(len(q)),
        'summary_nsi': rng(q['summary_nsi']), 'p_usable': rng(q['p_hat']),
        'retained_min': rng(q['retained_min']),
        'decisions': q['decision'].value_counts().to_dict(),
        'n_p_usable_below_0.4': int((q['p_hat'] < 0.4).sum()),
        'control': {'summary_nsi_median': float(c['summary_nsi'].median()), 'p_usable_median': float(c['p_hat'].median()),
                    'decisions': c['decision'].value_counts().to_dict()},
        'dyscalculia': {'summary_nsi_median': float(d['summary_nsi'].median()), 'p_usable_median': float(d['p_hat'].median()),
                        'decisions': d['decision'].value_counts().to_dict()},
        'group_test_summary_nsi': {'U': float(mannwhitneyu(c['summary_nsi'], d['summary_nsi']).statistic),
                                   'p': float(mannwhitneyu(c['summary_nsi'], d['summary_nsi']).pvalue)},
        'nsi_vs_retained_min': {'spearman_rho': float(spearmanr(q['summary_nsi'], q['retained_min'])[0]),
                                'p': float(spearmanr(q['summary_nsi'], q['retained_min'])[1])},
    }


def main(FIGURES=True):
    out = Path(config.OUT_PFM)
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    groups = pd.read_csv(config.GROUP_FILE).set_index('subject')['group']
    if FIGURES:
        infl, sulc = fslr_surfaces()
    npc = surfaces.get_NPC_mask()
    atlas = np.load(config.PFM_ROOT / 'atlases' / f'{REF}_space-fsLR_den-32k_cortex.npz')['labels']
    if FIGURES:
        cmap_net = mute_cmap(ca19_cmap())

    if FIGURES:
        # Fig 3: reference network map (lateral)
        imgs = surf_pair(infl, sulc, atlas, cmap_net, 0, 12, {'L': 'lateral', 'R': 'medial'},
                         darkness=2.0, hemi_arg=False)
        handles = [mpatches.Patch(color=cmap_net(i), label=CA19_NAMES[i]) for i in range(1, 13)]
        pair_figure(imgs, handles, legend_y=-0.28).savefig(out / 'fig3_reference_networks_lateral.pdf',
                                                           bbox_inches='tight')

        # Fig 3: network composition of the NPC, two example subjects
        cmap_npc = mute_cmap(ca19_cmap(), unassigned='#D6D6D6')
        imgs, present = {}, set()
        for s in EXAMPLES_NPC:
            m = np.concatenate(roi.npc_masked_network_map(s, REF, npc))
            present |= set(np.unique(m)) - {0}
            imgs.update({(s, h): v for h, v in surf_pair(infl, sulc, m, cmap_npc, 0, 12,
                                                         {'L': VIEW_L, 'R': VIEW_R}).items()})
        handles = [mpatches.Patch(color=cmap_npc(int(l)), label=CA19_NAMES[int(l)]) for l in sorted(present)]
        grid_figure(imgs, list(EXAMPLES_NPC), lambda s: f'Example subject\n{EXAMPLES_NPC[s]}',
                    handles, bottom=0.16).savefig(out / 'fig3_npc_networks_examples.pdf', dpi=300)

    # Fig 3: network areas in the NPC
    npc_areas = npc_network_areas(npc).join(groups, how='inner')
    npc_stats, npc_terms = group_tests(npc_areas, list(NPC_NETWORKS))
    compact_summary_table(npc_areas, list(NPC_NETWORKS), npc_terms, group_labels=GROUP_LABELS,
                          unit='cm²', decimals=1).to_csv(out / 'npc_networks_summary.csv')

    # Supp Table 3: whole-brain network area. A network missing from a subject's map counts
    # as 0 cm²; networks present in fewer than half of the subjects are only counted.
    whole = roi.roi_network_table(SUBJECTS, REF, None).pivot(index='subject', columns='network',
                                                              values='size')
    whole.index = [int(str(s).removeprefix('sub-')) for s in whole.index]
    n_present = whole.notna().sum().astype(int).to_dict()
    whole_nets = [n for n in CA19_NAMES.values() if n_present.get(n, 0) >= len(SUBJECTS) / 2]
    whole = whole[whole_nets].fillna(0).join(groups, how='inner')
    whole_stats, whole_terms = group_tests(whole, whole_nets)
    corrected_table(whole, whole_nets, whole_stats, whole_terms, whole_nets).to_csv(
        out / 'supp_table3_wholebrain_networks.csv')

    # Fig 3: reference DAN patches (top 4 per hemisphere)
    ref_df, patch_map = patches.reference_patches(REF)
    top = patches.top_reference_patches(ref_df, 4)
    if FIGURES:
        names = sorted(top)
        color_idx = {n: i + 1 for i, n in enumerate(names)}
        num_to_name = dict(zip(ref_df['ref_patch'], ref_df['patch_num']))
        colour_map = np.zeros(patch_map.shape)
        for n in top:
            colour_map[patch_map == num_to_name[n]] = color_idx[n]
        cmap_p = mcolors.ListedColormap(PATCH_COLORS)
        vmin, vmax = -0.5, len(names) + 0.5
        views_p = {'L': (30, 210), 'R': (30, -30)}
        imgs = surf_pair(infl, sulc, colour_map, cmap_p, vmin, vmax, views_p, hemi_arg=False)
        handles = [mpatches.Patch(color=cmap_p(color_idx[n]), label=n.replace('_', ' ')) for n in names]
        pair_figure(imgs, handles).savefig(out / 'fig3_dan_patches_reference.pdf', bbox_inches='tight')
        green = ca19_cmap(unassigned='#D6D6D6')
        imgs = surf_pair(infl, sulc, np.where(np.isin(patch_map, [num_to_name[n] for n in top]), DAN, 0),
                         green, 0, 12, views_p, hemi_arg=False)
        pair_figure(imgs).savefig(out / 'fig3_dan_patches_reference_uniformGreen.pdf', bbox_inches='tight')

        # Fig 3: DAN of two example subjects (whole network)
        imgs = {}
        for s in EXAMPLES_NPC:
            m = np.concatenate(patches.subject_dan_map(s, REF))
            imgs.update({(s, h): v for h, v in surf_pair(infl, sulc, m, green, 0, 12,
                                                         {'L': VIEW_L, 'R': VIEW_R}).items()})
        grid_figure(imgs, list(EXAMPLES_NPC), lambda s: f'Example subject\n{EXAMPLES_NPC[s]}').savefig(
            out / 'fig3_dan_examples.pdf', dpi=300)

    # DAN patch areas, territory assignment
    patch_areas = dan_patch_areas(ref_df, top).join(groups, how='inner')
    patch_measures = PARIETAL + [f'{h}_{l}' for l in OTHER_LOBES for h in 'LR']
    patch_stats, patch_terms = group_tests(patch_areas, patch_measures)
    family = [m for m in patch_measures if not m.startswith('bilateral')]   # the 8 reference patches
    corrected_table(patch_areas, patch_measures, patch_stats, patch_terms, family).to_csv(
        out / 'dan_patches_summary.csv')

    d_vals = {**effect_sizes(npc_areas, list(NPC_NETWORKS)), **effect_sizes(patch_areas, PARIETAL)}
    both = pd.concat([npc_areas['Dorsal-attention'], patch_areas['R_parietal-lateral']], axis=1).dropna()
    r, p_r = pearsonr(both.iloc[:, 0], both.iloc[:, 1])
    rho, p_rho = spearmanr(both.iloc[:, 0], both.iloc[:, 1])
    patch_vs_npc = {'pearson_r': float(r), 'p': float(p_r), 'spearman_rho': float(rho),
                    'p_spearman': float(p_rho), 'n': int(len(both))}

    if FIGURES:
        # Fig 3: group comparisons, one column: Visual2 and DAN in the NPC, R parietal-lateral patch
        rows = [(npc_areas, 'Visual2', npc_terms, 'Visual2 in NPC'),
                (npc_areas, 'Dorsal-attention', npc_terms, 'DAN in NPC'),
                (patch_areas, 'R_parietal-lateral', patch_terms, 'R parietal-lateral DAN patch')]
        group_bars_figure(rows).savefig(out / 'fig3_group_comparisons.pdf')

        # Fig 3: example subjects, right-hemisphere patches coloured by assigned territory
        fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.6))
        for ax, s in zip(axes, EXAMPLES_PATCH):
            m = patches.subject_patch_map(s, REF, ref_df, method='territory')
            cm = np.zeros(m.shape)
            for n in top:
                cm[m == num_to_name[n]] = color_idx[n]
            ax.imshow(render_surf_panel(infl['R'], sulc['R'], cm[surfaces.hemi_slice('R')],
                                        views_p['R'], cmap_p, vmin, vmax, darkness=1.0))
            ax.axis('off')
            area = patch_areas.loc[s, 'R_parietal-lateral']
            add_subpanel_label(ax, f'sub-{s:02d} ({GROUP_LABELS[groups[s]]})\n{area:.0f} cm²',
                               dy=1.03, fontsize=7)
        fig.savefig(out / 'fig3_dan_patches_examples.pdf', bbox_inches='tight')

    # Supplement: visuospatial IQ ~ area of each DAN patch (partial Spearman, group covariate)
    from statsmodels.stats.multitest import multipletests
    cog_me = load_cognitive()['me']
    iq = patch_areas.join(cog_me)
    patch_iq = {}
    for m in patch_measures:
        s = iq[[m, 'me', 'group']].dropna()
        rho, p, n = partial_spearman(s[m], s['me'], s['group'])
        patch_iq[m] = {'rho': rho, 'p': p, 'n': n}
    for m, pc in zip(family, multipletests([patch_iq[m]['p'] for m in family], method='fdr_bh')[1]):
        patch_iq[m]['p_fdr_bh'] = float(pc)
    fmt = lambda p: '<0.001' if p < 0.0005 else f'{p:.3f}'
    pd.DataFrame([{'DAN patch': m.replace('_', ' '), 'n': v['n'], 'rho (partial)': f"{v['rho']:.2f}",
                   'p': fmt(v['p']), 'p (FDR)': fmt(v['p_fdr_bh']) if 'p_fdr_bh' in v else ''}
                  for m, v in patch_iq.items()]).to_csv(out / 'supp_table_dan_patches_visuospatial_iq.csv',
                                                        index=False)

    # Supplement: the three findings per labelling rule
    lab_stats, lab_rows, lab_iq = {}, [], {}
    for rule, ref in LABELLING.items():
        a = npc_network_areas(npc, ref)
        d = pd.DataFrame({'npc_visual2': a['Visual2'], 'npc_dan': a['Dorsal-attention'],
                          'R_parietal-lateral': dan_patch_areas(ref_df, top, ref)['R_parietal-lateral']}
                         ).join(groups, how='inner')
        lab_stats[rule], terms = group_tests(d, list(FINDINGS))
        s = d[['npc_dan', 'group']].join(cog_me).dropna()
        rho, p, n = partial_spearman(s['npc_dan'], s['me'], s['group'])
        lab_iq[rule] = {'rho': rho, 'p': p, 'n': n}
        table = compact_summary_table(d, list(FINDINGS), terms, group_labels=GROUP_LABELS,
                                      unit='cm²', decimals=1)
        table.insert(0, 'labelling', rule)
        lab_rows.append(table.rename(index=FINDINGS))
    pd.concat(lab_rows).to_csv(out / 'supp_labelling_rules_findings.csv')

    # per-subject measures for Fig 4: the three measures of interest only
    subj = pd.DataFrame({'group': groups,
                         'npc_visual2_cm2': npc_areas['Visual2'],
                         'npc_dan_cm2': npc_areas['Dorsal-attention'],
                         'dan_patch_R_parietal_lateral_cm2': patch_areas['R_parietal-lateral']})
    subj.index.name = 'subject'
    subj.to_csv(config.PFM_SUBJECT_MEASURES)

    write_section('pfm_networks', __file__,
                  {'pfm_root': str(config.PFM_ROOT), 'reference': REF, 'groups': str(config.GROUP_FILE), 'qc_nsi': str(config.PFM_QC_NSI),
                   'cognitive_iq': str(config.COGNITIVE_FILES['iq'])}, {
        'labelling': 'plurality', 'patch_assignment': 'territory (reference patches >= 10 vertices)',
        'reference_patches_analysed': top,
        'npc_networks': npc_stats, 'dan_patches': patch_stats, 'effect_sizes': d_vals,
        'R_parietal_lateral_vs_npc_dan': patch_vs_npc,
        'dan_patches_visuospatial_iq': patch_iq,
        'data_quality_pfm_nsi': nsi_quality(groups),
        'wholebrain_networks': whole_stats, 'labelling_rules': lab_stats,
        'labelling_rules_visuospatial_iq_npc_dan': lab_iq, 'wholebrain_n_subjects_with_network': n_present,
    })

    for name, st in {**npc_stats, **patch_stats}.items():
        print(f"{name:28s} {st['test'][:1]} = {st['statistic']:7.2f}  p = {st['p']:.3f}  "
              f"C {st['control']['mean']:.1f} ± {st['control']['sd']:.1f} (n={st['control']['n']})  "
              f"D {st['dyscalculia']['mean']:.1f} ± {st['dyscalculia']['sd']:.1f} (n={st['dyscalculia']['n']})")
    print(f'wrote {out}/ and {config.NUMBERS_FILE}')


if __name__ == '__main__':
    main(FIGURES='--no-figures' not in sys.argv)   # --no-figures: numbers and tables only
