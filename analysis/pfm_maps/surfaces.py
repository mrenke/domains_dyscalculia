"""
fsLR 32k template geometry: cortex mask, mesh adjacency + coordinates, template vertex
areas, template-space ROI masks (e.g. NPC), and a coarse lobe lookup for centroids.
"""
from functools import lru_cache

import nibabel as nib
import numpy as np
from scipy.sparse import csr_matrix

from ._settings import config

N_VERTS_HEMI = 32492
HEMIS = ('L', 'R')


def hemi_slice(hemi: str) -> slice:
    """Index range of one hemisphere in a full (64,984,) map."""
    return slice(0, N_VERTS_HEMI) if hemi == 'L' else slice(N_VERTS_HEMI, 2 * N_VERTS_HEMI)


def template_surface(kind: str, hemi: str):
    """fsLR 32k template surface (kind: midthickness, inflated, veryinflated, sphere)."""
    return config.NEUROMAPS_FSLR / f'tpl-fsLR_den-32k_hemi-{hemi}_{kind}.surf.gii'


@lru_cache(maxsize=None)
def cortex_mask() -> np.ndarray:
    """(64,984,) bool, False on the medial wall (29,696 L + 29,716 R = 59,412 True)."""
    return np.concatenate([
        nib.load(config.NEUROMAPS_FSLR / f'tpl-fsLR_den-32k_hemi-{h}_desc-nomedialwall_dparc.label.gii')
        .darrays[0].data.astype(bool) for h in HEMIS])


@lru_cache(maxsize=None)
def template_vertex_areas() -> np.ndarray:
    """(64,984,) group-average fsLR 32k midthickness vertex areas (mm²)."""
    return np.concatenate([
        nib.load(config.NEUROMAPS_FSLR / f'tpl-fsLR_den-32k_hemi-{h}_desc-vaavg_midthickness.shape.gii')
        .darrays[0].data for h in HEMIS])


def build_adj_and_coords(surf_path):
    """Vertex adjacency (CSR, from triangle edges) and coordinates of a .surf.gii mesh."""
    surf = nib.load(surf_path)
    coords = surf.darrays[0].data          # (n_verts, 3)
    faces  = surf.darrays[1].data          # (n_faces, 3)
    n = coords.shape[0]
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    adj = csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    return adj, coords


@lru_cache(maxsize=None)
def template_adj_and_coords(hemi: str, kind: str = 'midthickness'):
    """(adj, coords) of the fsLR 32k template surface, cached. Patches and centroids
    use the midthickness (as in the DD paper); adjacency is the same on every fsLR mesh."""
    return build_adj_and_coords(template_surface(kind, hemi))


def get_roi_mask(roi: str, hemi: str = 'both', space: str = 'fslr_den-32k') -> np.ndarray:
    """
    (64,984,) bool template-space ROI from config.ROI_DIR
    (desc-<roi>_<H>_space-<space>_hemi-<lh|rh>.label.gii). hemi 'L' / 'R' zeroes the other side.
    """
    masks = {h: nib.load(config.ROI_DIR / f'desc-{roi}_{h}_space-{space}_hemi-{fs}.label.gii').agg_data()
             for h, fs in (('L', 'lh'), ('R', 'rh'))}
    if hemi in HEMIS:
        other = 'R' if hemi == 'L' else 'L'
        masks[other] = np.zeros_like(masks[other])
    elif hemi != 'both':
        raise ValueError(f"hemi must be 'both', 'L' or 'R', got {hemi!r}")
    return np.concatenate([masks['L'], masks['R']]).astype(bool)


def get_NPC_mask(hemi: str = 'both') -> np.ndarray:
    """Numerosity-processing cortex (parietal; DNumRisk nPRF R² mask), fsLR 32k."""
    return get_roi_mask('NPC', hemi=hemi)


def centroid_to_lobe(centroid):
    """Approximate anatomical lobe label from patch centroid (fsLR MNI-like coords).
    Hand-tuned for the DAN patches of ca19magjudgeDDnr; check before reusing for other networks."""
    x, y, z = centroid
    ax = abs(x)
    if y < -30 and z > 20:
        return 'parietal-lateral'
    if ax < 20 and z > 30:
        return 'frontal-medial-dorsal'
    if y > -20 and z > 15 and ax > 15:
        return 'frontal-lateral'
    if z < 5 and ax > 30 and y < -10:
        return 'temporal'
    if y > 30 and z < 20:
        return 'frontal-medial'
    return 'frontal-insula'
