"""nPRF model fit in the NPC: Fig 2, summary tables, threshold sensitivity, native-T1w
robustness check, per-subject measures.

    python analysis/03_nprf.py

Environment: neural (`numrefields`; nilearn, neuromaps).

Inputs (config.py): per-subject nPRF R² maps in fsLR 32k and T1w under NPRF_DIR
(pipelines/nprf/), NPC masks (fsLR: NPC_MASK_DIR; native T1w: IPS_MASK_DIR), individual
vertex areas (PFM_ROOT, pipelines/pfm/ step 06), GROUP_FILE. Subjects 1–66 without
NPRF_EXCLUDE (n = 65).

Decodability: per subject, Pearson r between decoded and presented numerosity (right NPC),
read from DECODING_R_FILE. Measures within the NPC (fsLR 32k): mean and median R², and the share of NPC area with
R² > 0.02 (%, individual vertex areas). Effect sizes (Cohen's d, bootstrap CI;
analysis/effect_sizes.py); decodability ~ mean R² (Spearman). Threshold sensitivity: area share above 0.01–0.05 and mean
R² of the top 2–20% vertices. Robustness: the same in native T1w space (voxel counts).
Group tests: t-test if the pooled measure passes normaltest (alpha .05), else
Mann-Whitney U (two-sided).

Outputs (config.OUT_NPRF): fig2_nprf_r2.pdf (A group-mean R² surfaces, B group comparisons),
summary tables (CSV), nprf_subject_measures.csv (read by Fig 4), section 'nprf_r2' of
config.NUMBERS_FILE.

Converted from parietal_patterns/prep_results/paperDD_neuralFig1_v2.ipynb.
"""
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.transforms import Bbox
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import config  # noqa: E402
from paper_numbers import write_section  # noqa: E402
from effect_sizes import effect_sizes  # noqa: E402
from plotting import (set_style, render_surf_panel, plot_group_comparison_panel,  # noqa: E402
                      add_panel_heading_fig, GROUP_LABELS)
from pfm_maps import data as pfm_data, surfaces  # noqa: E402
from pfm_maps.stats import between_group_comparison, compact_summary_table  # noqa: E402

SUBJECTS = [s for s in range(1, 67) if s not in config.NPRF_EXCLUDE]
R2_THR = 0.02
PCT = f'pct_NPC(r2>{R2_THR})'
THRESHOLDS = [0.01, 0.02, 0.03, 0.04, 0.05]
TOP_PCTS = [2, 5, 10, 20]
VMIN, VMAX = 0.02, 0.03
VIEW = {'L': (30, 225), 'R': (30, -45)}      # 'slight posterior-lateral' camera (as Fig 3)


def r2_fslr(sub):
    d = config.NPRF_DIR / f'sub-{sub:02d}' / 'ses-1' / 'func'
    return np.concatenate([nib.load(d / f'sub-{sub:02d}_ses-1_desc-r2.optim_space-fsLR_den-32k_hemi-{h}.func.gii')
                           .agg_data() for h in 'LR'])


def r2_t1w_npc(sub):
    """R² values inside the native-T1w NPC mask; None if the map or a mask is missing."""
    from nilearn import image
    s = f'sub-{sub:02d}'
    r2 = config.NPRF_DIR / s / 'ses-1' / 'func' / f'{s}_ses-1_desc-r2.optim_space-T1w_pars.nii.gz'
    masks = [config.IPS_MASK_DIR / s / f'{s}_space-T1w_desc-NPC_{h}.nii.gz' for h in 'LR']
    if not all(f.exists() for f in [r2, *masks]):
        return None
    img = nib.load(r2)
    mask = np.zeros(img.shape[:3], dtype=bool)
    for m in masks:
        mask |= image.resample_to_img(str(m), img, interpolation='nearest').get_fdata().squeeze() > 0
    return img.get_fdata()[mask]


def group_tests(df, measures):
    out, terms = {}, {}
    for m in measures:
        sub = df[[m, 'group']].dropna()
        stat, term = between_group_comparison(sub, m, group_names=(0, 1))
        terms[m] = (stat, term)
        out[m] = {'test': 't-test' if term == 't' else 'Mann-Whitney U',
                  'statistic': float(stat.statistic), 'p': float(stat.pvalue)}
        for g, name in [(0, 'control'), (1, 'dyscalculia')]:
            v = sub.loc[sub['group'] == g, m]
            out[m][name] = {'mean': float(v.mean()), 'sd': float(v.std()), 'n': int(len(v))}
    return out, terms


def fslr_surfaces():
    from neuromaps.datasets import fetch_atlas
    fslr = fetch_atlas('fsLR', '32k')
    tmp = tempfile.mkdtemp()
    sulc = {}
    for h in 'LR':
        g = nib.load(getattr(fslr['sulc'], h))
        g.darrays[0].data = -g.darrays[0].data          # HCP sign → FreeSurfer shading
        sulc[h] = str(Path(tmp) / f'sulc_{h}.shape.gii')
        nib.save(g, sulc[h])
    return {h: str(getattr(fslr['inflated'], h)) for h in 'LR'}, sulc


def median_or_under(face_vals):
    """Per-face median; a face touching a sub-threshold vertex gets the 'under' grey."""
    return np.median(face_vals) if face_vals.min() >= VMIN else VMIN - 1


def figure2(maps, groups, df, terms):
    cmap = plt.get_cmap('magma').copy()
    cmap.set_under('#D6D6D6')
    infl, sulc = fslr_surfaces()
    imgs = {}
    for g, label in GROUP_LABELS.items():
        mean = maps.loc[groups[groups == g].index].mean(axis=0).values.astype(float)
        mean[~(mean >= R2_THR)] = VMIN - 1
        for h in 'LR':
            imgs[(label, h)] = render_surf_panel(infl[h], sulc[h], mean[surfaces.hemi_slice(h)],
                                                 VIEW[h], cmap, VMIN, VMAX,
                                                 hemi='left' if h == 'L' else 'right',
                                                 darkness=1.0, avg_method=median_or_under)

    # layout in inches (journal double column 7.25 in), as in the notebook
    W = 7.25
    A_L, A_W = 0.32, 4.30
    img_w = A_W / 2
    img_h = img_w * np.mean([im.size[1] / im.size[0] for im in imgs.values()])
    gap, cb_b, cb_h = 0.10, 0.30, 0.09
    a_b = cb_b + cb_h + 0.40
    a_t = a_b + 2 * img_h + gap
    H = a_t + 0.45
    b_l, b_w, b_t, b_bot, b_gap = 5.45, 1.55, a_t - 0.02, 0.42, 0.62
    b_h = (b_t - b_bot - b_gap) / 2
    box = lambda x, y, w, h: [x / W, y / H, w / W, h / H]

    fig = plt.figure(figsize=(W, H))
    for i, label in enumerate(GROUP_LABELS.values()):
        y0 = a_b + (1 - i) * (img_h + gap)
        for j, h in enumerate('LR'):
            ax = fig.add_axes(box(A_L + j * img_w, y0, img_w, img_h))
            ax.imshow(imgs[(label, h)])
            ax.axis('off')
        fig.text((A_L - 0.12) / W, (y0 + img_h / 2) / H, label, rotation=90,
                 ha='center', va='center', fontsize=9)
    cax = fig.add_axes(box(A_L + (A_W - 1.6) / 2, cb_b, 1.6, cb_h))
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(VMIN, VMAX)),
                 cax=cax, orientation='horizontal')
    cax.set_title('Mean nPRF R²', fontsize=8, pad=3)
    cax.tick_params(labelsize=7, length=2)

    d = df.reset_index()
    d['group_label'] = d['group'].map(GROUP_LABELS)
    for k, (m, ylabel) in enumerate([('mean_R2', 'Mean R² (NPC)'),
                                     (PCT, f'NPC area with R² > {R2_THR} (%)')]):
        ax = fig.add_axes(box(b_l, b_t - b_h - k * (b_h + b_gap), b_w, b_h))
        plot_group_comparison_panel(ax, d, m, ylabel, terms[m][0], dot_size=3)
        ax.yaxis.label.set_size(9)
        sns.despine(ax=ax, offset=5, trim=True)

    y = (H - 0.26) / H
    kw = dict(fontsize=14, letter_weight='normal')
    add_panel_heading_fig(fig, 'A', 'Group-wise mean quality of nPRF model fit (R²)', 0.02, y,
                          heading_x=(A_L + A_W / 2) / W, **kw)
    add_panel_heading_fig(fig, 'B', 'Group comparisons', (b_l - 0.78) / W, y,
                          heading_x=(b_l + b_w / 2) / W, **kw)
    return fig, Bbox.from_bounds(0, 0, W, H)


def main():
    out = Path(config.OUT_NPRF)
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    groups = pd.read_csv(config.GROUP_FILE).set_index('subject')['group'].loc[SUBJECTS]
    npc = surfaces.get_NPC_mask()

    maps = pd.DataFrame({s: r2_fslr(s) for s in SUBJECTS}).T
    rows, rows_thr = [], []
    for s in SUBJECTS:
        r2, va = maps.loc[s].values[npc], pfm_data.load_vertex_areas(s)[npc]
        rows.append({'subject': s, 'mean_R2': r2.mean(), 'median_R2': np.median(r2),
                     PCT: 100 * va[r2 > R2_THR].sum() / va.sum()})
        top = np.sort(r2)[::-1]
        row = {'subject': s}
        row.update({f'pct_NPC(r2>{t})': 100 * va[r2 > t].sum() / va.sum() for t in THRESHOLDS})
        row.update({f'mean_R2(top{p}%)': top[:int(round(p / 100 * npc.sum()))].mean() for p in TOP_PCTS})
        rows_thr.append(row)
    df = pd.DataFrame(rows).set_index('subject').join(groups)
    dec = pd.read_csv(config.DECODING_R_FILE).set_index('subject')['r']
    df.insert(0, 'decodability_r', dec.reindex(df.index))
    df_thr = pd.DataFrame(rows_thr).set_index('subject').join(groups)
    t1_vals = {s: r2_t1w_npc(s) for s in SUBJECTS}
    t1_missing = [s for s, v in t1_vals.items() if v is None]
    t1 = pd.DataFrame([{'subject': s, 'mean_R2': v.mean(), 'median_R2': np.median(v),
                        f'n_voxels(r2>{R2_THR})': int((v > R2_THR).sum())}
                       for s, v in t1_vals.items() if v is not None]).set_index('subject').join(groups)

    measures = ['mean_R2', 'median_R2', PCT]
    stats_fslr, terms = group_tests(df, measures)
    stats_dec, _ = group_tests(df, ['decodability_r'])
    rho, p = spearmanr(df['decodability_r'], df['mean_R2'], nan_policy='omit')
    dec_vs_r2 = {'test': 'Spearman', 'rho': float(rho), 'p': float(p),
                 'n': int(df[['decodability_r', 'mean_R2']].dropna().shape[0])}
    stats_thr, terms_thr = group_tests(df_thr, [c for c in df_thr.columns if c != 'group'])
    stats_t1, _ = group_tests(t1, [c for c in t1.columns if c != 'group'])

    compact_summary_table(df, measures, terms, group_labels=GROUP_LABELS,
                          decimals={'mean_R2': 4, 'median_R2': 4, PCT: 1}).to_csv(out / 'nprf_r2_summary.csv')
    compact_summary_table(df_thr, list(terms_thr), terms_thr, group_labels=GROUP_LABELS,
                          decimals={m: (1 if m.startswith('pct') else 4) for m in terms_thr}
                          ).to_csv(out / 'nprf_r2_threshold_sensitivity_summary.csv')
    df[['group', 'decodability_r', 'mean_R2']].to_csv(config.NPRF_SUBJECT_MEASURES)   # for Fig 4

    fig, bbox = figure2(maps, groups, df, terms)
    fig.savefig(out / 'fig2_nprf_r2.pdf', bbox_inches=bbox)

    write_section('nprf_r2', __file__,
                  {'r2_maps': str(config.NPRF_DIR), 'decodability': str(config.DECODING_R_FILE), 'npc_mask': str(config.NPC_MASK_DIR),
                   'npc_mask_T1w': str(config.IPS_MASK_DIR), 'vertex_areas': str(config.PFM_ROOT)}, {
        'n_subjects': len(SUBJECTS), 'excluded': config.NPRF_EXCLUDE, 'r2_threshold': R2_THR,
        'fsLR_npc': stats_fslr, 'fsLR_npc_effect_sizes': effect_sizes(df, measures),
        'decodability': stats_dec, 'decodability_vs_mean_R2': dec_vs_r2, 'threshold_sensitivity': stats_thr, 'native_T1w_npc': stats_t1,
        'native_T1w_missing_mask': t1_missing,
    })
    for name, st in {**stats_fslr, **{f'T1w {k}': v for k, v in stats_t1.items()}}.items():
        print(f"{name:26s} {st['test'][:1]} = {st['statistic']:7.2f}  p = {st['p']:.4f}  "
              f"C {st['control']['mean']:.4f} (n={st['control']['n']})  D {st['dyscalculia']['mean']:.4f}")
    print(f'wrote {out}/ and {config.NUMBERS_FILE}')


if __name__ == '__main__':
    main()
