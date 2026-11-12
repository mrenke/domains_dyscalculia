"""Supp Fig 3: individual DAN (PFM) and nPRF R² maps overlaid on the cortical surface (fsLR 32k),
showing how the nPRFs sit within the parietal DAN patches.

    python analysis/supplement/supp_fig3_dan_nprf_overlay.py --subjects 1 2 45 46 [--threshold 0.02]

Environment: neural (`numrefields`; nilearn, neuromaps).

Inputs (config.py): per-subject PFM network maps (PFM_ROOT, reference PFM_REF) and nPRF R²
maps in fsLR 32k (NPRF_DIR). Per vertex: DAN only, R² > threshold only, or both; vertices
outside the cortex or in neither stay uncoloured. One row per subject, L and R hemisphere.

Output: config.OUT_NPRF / supp_fig3_dan_nprf_overlay.pdf

Converted from parietal_patterns/prep_results/thesis_ch-DD-neuro_03_scloud.ipynb (section 3),
now in fsLR 32k (no resampling of the DAN maps to fsaverage5).
"""
import argparse
import sys
import tempfile
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'analysis')]
import config  # noqa: E402
from plotting import set_style, render_surf_panel, GROUP_LABELS  # noqa: E402
from pfm_maps import data, patches, surfaces  # noqa: E402

COLORS = {'DAN (PFM)': '#2CA02C', 'nPRF R²': '#D62728', 'overlap': '#9467BD'}
VIEW = {'L': (30, 210), 'R': (30, -30)}


def r2_fslr(sub):
    d = config.NPRF_DIR / f'sub-{sub:02d}' / 'ses-1' / 'func'
    return np.concatenate([nib.load(d / f'sub-{sub:02d}_ses-1_desc-r2.optim_space-fsLR_den-32k_hemi-{h}.func.gii')
                           .agg_data() for h in 'LR'])


def overlay(sub, threshold):
    """1 = DAN only, 2 = R² > threshold only, 3 = both; NaN elsewhere and outside the cortex."""
    dan = data.load_network_map(sub, config.PFM_REF) == patches.network_label(config.PFM_REF)
    nprf = r2_fslr(sub) > threshold
    out = np.full(dan.shape, np.nan)
    out[dan & ~nprf], out[~dan & nprf], out[dan & nprf] = 1, 2, 3
    out[~surfaces.cortex_mask()] = np.nan
    return out


def fslr_surfaces():
    from neuromaps.datasets import fetch_atlas
    fslr = fetch_atlas('fsLR', '32k')
    tmp, sulc = tempfile.mkdtemp(), {}
    for h in 'LR':
        g = nib.load(getattr(fslr['sulc'], h))
        g.darrays[0].data = -g.darrays[0].data          # HCP sign → FreeSurfer shading
        sulc[h] = str(Path(tmp) / f'sulc_{h}.shape.gii')
        nib.save(g, sulc[h])
    return {h: str(getattr(fslr['inflated'], h)) for h in 'LR'}, sulc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--subjects', type=int, nargs='+', required=True)
    ap.add_argument('--threshold', type=float, default=0.02)
    a = ap.parse_args()
    set_style()
    groups = pd.read_csv(config.GROUP_FILE).set_index('subject')['group']
    infl, sulc = fslr_surfaces()
    cmap = ListedColormap(list(COLORS.values()))

    fig, axes = plt.subplots(len(a.subjects), 2, figsize=(4.4, 2.2 * len(a.subjects)), squeeze=False)
    for i, s in enumerate(a.subjects):
        m = overlay(s, a.threshold)
        for j, h in enumerate('LR'):
            axes[i, j].imshow(render_surf_panel(infl[h], sulc[h], m[surfaces.hemi_slice(h)], VIEW[h],
                                                cmap, 1, 3, darkness=0.3))
            axes[i, j].axis('off')
        axes[i, 0].text(-0.06, 0.5, f'sub-{s:02d}\n{GROUP_LABELS[groups[s]]}', transform=axes[i, 0].transAxes,
                        rotation=90, va='center', ha='center', fontsize=8)
    for j, h in enumerate('LR'):
        axes[0, j].set_title(h, fontsize=9)
    handles = [mpatches.Patch(color=c, label=l) for l, c in
               [('DAN (PFM)', COLORS['DAN (PFM)']), (f'nPRF R² > {a.threshold}', COLORS['nPRF R²']),
                ('overlap', COLORS['overlap'])]]
    fig.subplots_adjust(wspace=0.0, hspace=0.05, left=0.08, right=0.99, top=0.95, bottom=0.07)
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=7)
    out = Path(config.OUT_NPRF)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'supp_fig3_dan_nprf_overlay.pdf', dpi=300)
    print(f'wrote {out / "supp_fig3_dan_nprf_overlay.pdf"}')


if __name__ == '__main__':
    main()
