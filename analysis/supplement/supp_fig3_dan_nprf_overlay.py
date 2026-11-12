"""Supp Fig 3: individual DAN (PFM) and nPRF R² maps overlaid on the cortical surface (fsLR 32k),
showing how the nPRFs sit within the parietal DAN patches.

    python analysis/supplement/supp_fig3_dan_nprf_overlay.py

Environment: neural (`numrefields`; nilearn, neuromaps).

Inputs (config.py): per-subject PFM network maps (PFM_ROOT, reference PFM_REF) and nPRF R²
maps in fsLR 32k (NPRF_DIR). Two control and two dyscalculic example subjects, each with its
own R² threshold (sub-12 has very strong R² maps); isolated supra-threshold pieces smaller
than MIN_PATCH_MM2 are not shown. Colours: DAN without supra-threshold R² in
the DAN green of Fig 3; supra-threshold R² inside the DAN in the R² colormap of Fig 2 (magma);
supra-threshold R² outside the DAN in dark grey; remaining cortex light grey (as Fig 2 / Fig 3).

Output (config.OUT_NPRF_PFM): sub-XX_dan_nprf_overlay.pdf per subject and
supp_fig3_dan_nprf_overlay.pdf (2 x 2: controls left, dyscalculia right).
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
MIN_PATCH_MM2 = 100    # drop isolated supra-threshold R² pieces smaller than this (template area)
VIEW = {'L': (30, 225), 'R': (30, -45)}   # posterior-lateral, as the Fig 3 example subjects
DARKNESS = 1.0          # sulcal shading as in the Fig 3 surface panels

# DAN green as in Fig 3 (ca19 colour, muted the same way)
_h, _s, _v = colorsys.rgb_to_hsv(*CA19_RGBA[patches.network_label(config.PFM_REF)][:3])
DAN_GREEN = (*colorsys.hsv_to_rgb(_h, _s * 0.75, _v * 0.95), 1.0)
OUTSIDE_GREY = '#4D4D4D'
R2_CMAP = ListedColormap(plt.get_cmap('magma')(np.linspace(0.2, 1.0, 256)))   # no near-black end
BACKGROUND = '#D6D6D6'                                                         # as Fig 2 / Fig 3
CMAP = ListedColormap([BACKGROUND, DAN_GREEN, OUTSIDE_GREY] + list(R2_CMAP.colors))   # codes 0, 1, 2, 3..258


def r2_fslr(sub):
    d = config.NPRF_DIR / f'sub-{sub:02d}' / 'ses-1' / 'func'
    return np.concatenate([nib.load(d / f'sub-{sub:02d}_ses-1_desc-r2.optim_space-fsLR_den-32k_hemi-{h}.func.gii')
                           .agg_data() for h in 'LR'])


def drop_small_patches(mask, min_mm2=MIN_PATCH_MM2):
    """Remove connected pieces of `mask` (per hemisphere, template mesh) smaller than min_mm2."""
    from scipy.sparse.csgraph import connected_components
    out = mask.copy()
    area = surfaces.template_vertex_areas()
    for h in 'LR':
        sl = surfaces.hemi_slice(h)
        adj, _ = surfaces.template_adj_and_coords(h)
        verts = np.flatnonzero(mask[sl])
        n, comp = connected_components(adj[verts][:, verts], directed=False)
        sizes = np.bincount(comp, weights=area[sl][verts], minlength=n)
        out[sl.start + verts[sizes[comp] < min_mm2]] = False
    return out


def overlay_codes(sub, threshold):
    """0 = background (light grey, as the other surface figures), 1 = DAN without nPRF,
    2 = nPRF outside the DAN, 3..258 = nPRF inside the DAN (by R²)."""
    dan = data.load_network_map(sub, config.PFM_REF) == patches.network_label(config.PFM_REF)
    r2 = r2_fslr(sub)
    nprf = drop_small_patches(r2 > threshold)
    out = np.zeros(dan.shape)
    out[dan & ~nprf] = 1
    out[~dan & nprf] = 2
    scaled = np.clip((r2 - 0.02) / (R2_MAX - 0.02), 0, 1)
    out[dan & nprf] = 3 + np.round(255 * scaled[dan & nprf])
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


def pair_image(left, right, gap=20):
    """L and R panels side by side as one image (white gap)."""
    from PIL import Image
    h = max(left.height, right.height)
    out = Image.new('RGB', (left.width + gap + right.width, h), 'white')
    out.paste(left, (0, (h - left.height) // 2))
    out.paste(right, (left.width + gap, (h - right.height) // 2))
    return out


def legend(fig, y=0.02):
    """Patch legend and R² colorbar, centred under the whole figure (one row)."""
    handles = [mpatches.Patch(color=DAN_GREEN, label='DAN (PFM)'),
               mpatches.Patch(color=OUTSIDE_GREY, label='nPRF outside DAN')]
    fig.legend(handles=handles, loc='lower right', bbox_to_anchor=(0.5, y - 0.005), ncol=2,
               frameon=False, fontsize=7)
    cax = fig.add_axes([0.53, y + 0.035, 0.22, 0.018])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=R2_CMAP, norm=Normalize(0.02, R2_MAX)),
                      cax=cax, orientation='horizontal')
    cb.set_label('nPRF R² (inside DAN)', fontsize=7)
    cax.tick_params(labelsize=6, length=2)


def main():
    set_style()
    groups = pd.read_csv(config.GROUP_FILE).set_index('subject')['group']
    infl, sulc = fslr_surfaces()
    out = Path(config.OUT_NPRF_PFM)
    out.mkdir(parents=True, exist_ok=True)

    imgs = {}
    for s, thr in EXAMPLES.items():
        codes = overlay_codes(s, thr)
        lr = [render_surf_panel(infl[h], sulc[h], codes[surfaces.hemi_slice(h)], VIEW[h],
                                CMAP, 0, 258, darkness=DARKNESS) for h in 'LR']
        imgs[s] = pair_image(*lr)
        # individual subject map
        fig = plt.figure(figsize=(4.4, 2.1))
        ax = fig.add_axes([0, 0.22, 1, 0.68])
        ax.imshow(imgs[s])
        ax.axis('off')
        ax.set_title(f'sub-{s:02d} ({GROUP_LABELS[groups[s]]}), R² > {thr}', fontsize=8)
        legend(fig, y=0.0)
        fig.savefig(out / f'sub-{s:02d}_dan_nprf_overlay.pdf', dpi=300)
        plt.close(fig)

    # Supp Fig 3: 2 x 2, controls left column, dyscalculia right column
    cols = {g: [s for s in EXAMPLES if groups[s] == g] for g in (0, 1)}
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 3.6))
    for c, g in enumerate((0, 1)):
        axes[0, c].set_title(GROUP_LABELS[g], fontsize=10, pad=12)
        for r, s in enumerate(cols[g]):
            ax = axes[r, c]
            ax.imshow(imgs[s])
            ax.axis('off')
            ax.text(0.5, 1.0, f'sub-{s:02d}, R² > {EXAMPLES[s]}', transform=ax.transAxes,
                    ha='center', va='bottom', fontsize=7.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.18, left=0.01, right=0.99, top=0.9, bottom=0.14)
    legend(fig)
    fig.savefig(out / 'supp_fig3_dan_nprf_overlay.pdf', dpi=300)
    print(f'wrote {out}/')


if __name__ == '__main__':
    main()
