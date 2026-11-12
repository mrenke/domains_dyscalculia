"""Supp Fig 3: individual DAN (PFM) and nPRF R² maps overlaid on the cortical surface (fsLR 32k),
showing how the nPRFs sit within the parietal DAN patches.

    python analysis/supplement/supp_fig3_dan_nprf_overlay.py

Environment: neural (`numrefields`; nilearn, neuromaps).

Inputs (config.py): per-subject PFM network maps (PFM_ROOT, reference PFM_REF) and nPRF R²
maps in fsLR 32k (NPRF_DIR). Two control and two dyscalculic example subjects, each with its
own R² threshold (sub-12 has very strong R² maps). Colours: DAN without supra-threshold R² in
the DAN green of Fig 3; supra-threshold R² inside the DAN in the R² colormap of Fig 2 (magma);
supra-threshold R² outside the DAN in dark grey.

Output: config.OUT_NPRF / supp_fig3_dan_nprf_overlay.pdf
"""
import colorsys
import sys
import tempfile
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, Normalize

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'analysis')]
import config  # noqa: E402
from plotting import set_style, render_surf_panel, GROUP_LABELS  # noqa: E402
from pfm_maps import data, patches, surfaces  # noqa: E402
from pfm_maps._settings import CA19_RGBA  # noqa: E402

EXAMPLES = {1: 0.02, 12: 0.05, 17: 0.02, 51: 0.02}     # subject: R² threshold (sub-12: very strong R²)
R2_MAX = 0.08                                            # top of the R² colour scale
VIEW = {'L': (30, 210), 'R': (30, -30)}

# DAN green as in Fig 3 (ca19 colour, muted the same way)
_h, _s, _v = colorsys.rgb_to_hsv(*CA19_RGBA[patches.network_label(config.PFM_REF)][:3])
DAN_GREEN = (*colorsys.hsv_to_rgb(_h, _s * 0.75, _v * 0.95), 1.0)
OUTSIDE_GREY = '#4D4D4D'
R2_CMAP = ListedColormap(plt.get_cmap('magma')(np.linspace(0.2, 1.0, 256)))   # no near-black end
CMAP = ListedColormap([DAN_GREEN, OUTSIDE_GREY] + list(R2_CMAP.colors))       # codes 0, 1, 2..257


def r2_fslr(sub):
    d = config.NPRF_DIR / f'sub-{sub:02d}' / 'ses-1' / 'func'
    return np.concatenate([nib.load(d / f'sub-{sub:02d}_ses-1_desc-r2.optim_space-fsLR_den-32k_hemi-{h}.func.gii')
                           .agg_data() for h in 'LR'])


def overlay_codes(sub, threshold):
    """0 = DAN without nPRF, 1 = nPRF outside the DAN, 2..257 = nPRF inside the DAN (by R²);
    NaN elsewhere and outside the cortex."""
    dan = data.load_network_map(sub, config.PFM_REF) == patches.network_label(config.PFM_REF)
    r2 = r2_fslr(sub)
    nprf = r2 > threshold
    out = np.full(dan.shape, np.nan)
    out[dan & ~nprf] = 0
    out[~dan & nprf] = 1
    scaled = np.clip((r2 - 0.02) / (R2_MAX - 0.02), 0, 1)
    out[dan & nprf] = 2 + np.round(255 * scaled[dan & nprf])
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
    set_style()
    groups = pd.read_csv(config.GROUP_FILE).set_index('subject')['group']
    infl, sulc = fslr_surfaces()

    n = len(EXAMPLES)
    fig, axes = plt.subplots(n, 2, figsize=(4.4, 2.2 * n + 0.6), squeeze=False)
    for i, (s, thr) in enumerate(EXAMPLES.items()):
        codes = overlay_codes(s, thr)
        for j, h in enumerate('LR'):
            axes[i, j].imshow(render_surf_panel(infl[h], sulc[h], codes[surfaces.hemi_slice(h)], VIEW[h],
                                                CMAP, 0, 257, darkness=0.3))
            axes[i, j].axis('off')
        axes[i, 0].text(-0.06, 0.5, f'sub-{s:02d} ({GROUP_LABELS[groups[s]]})\nR² > {thr}',
                        transform=axes[i, 0].transAxes, rotation=90, va='center', ha='center', fontsize=7.5)
    for j, h in enumerate('LR'):
        axes[0, j].set_title(h, fontsize=9)
    fig.subplots_adjust(wspace=0.0, hspace=0.05, left=0.08, right=0.99, top=0.96, bottom=0.11)

    handles = [mpatches.Patch(color=DAN_GREEN, label='DAN (PFM)'),
               mpatches.Patch(color=OUTSIDE_GREY, label='nPRF outside DAN')]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.06, 0.0), ncol=1,
               frameon=False, fontsize=7)
    cax = fig.add_axes([0.55, 0.045, 0.38, 0.015])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=R2_CMAP, norm=Normalize(0.02, R2_MAX)),
                      cax=cax, orientation='horizontal')
    cb.set_label('nPRF R² (inside DAN)', fontsize=7)
    cax.tick_params(labelsize=6, length=2)

    out = Path(config.OUT_NPRF)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'supp_fig3_dan_nprf_overlay.pdf', dpi=300)
    print(f'wrote {out / "supp_fig3_dan_nprf_overlay.pdf"}')


if __name__ == '__main__':
    main()
