"""
Load per-subject PFM outputs as full fsLR 32k surface arrays (64,984 = 2 × 32,492).

Files (written by the pipeline, under config.OUTPUT_ROOT/<sub>/):
  networks/<stem>_consensus_ref-<ref>_communities.npz   04b  network_labels (n_valid,)
  cm/<stem>_cm_meta.npz                                 03   valid_mask (59,412,)
  anat/<sub>_<ses>_hemi-<H>_vertex_areas_fsLR32k.shape.gii  06  mm² per vertex (32,492,)
"""
from functools import lru_cache

import nibabel as nib
import numpy as np

from ._settings import config
SESSION = config.SESSION

from . import surfaces


def subject_label(s) -> str:
    """1 / '01' / 'sub-01' → 'sub-01'; 101 → 'sub-101'; 'average' → 'sub-average'."""
    label = str(s).removeprefix('sub-')
    return f'sub-{int(label):02d}' if label.isdigit() else f'sub-{label}'


def _stem(sub: str) -> str:
    """Pipeline file stem; config.fslr_stem adds _task-<task> on multi-task datasets (SMILE)."""
    if hasattr(config, 'fslr_stem'):
        return config.fslr_stem(sub)
    return f'{sub}_{SESSION}_space-fsLR32k'


def network_file(subject, ref: str):
    sub = subject_label(subject)
    return config.OUTPUT_ROOT / sub / 'networks' / f'{_stem(sub)}_consensus_ref-{ref}_communities.npz'


def meta_file(subject):
    sub = subject_label(subject)
    return config.OUTPUT_ROOT / sub / 'cm' / f'{_stem(sub)}_cm_meta.npz'


def vertex_area_file(subject, hemi: str):
    sub = subject_label(subject)
    return config.OUTPUT_ROOT / sub / 'anat' / f'{sub}_{SESSION}_hemi-{hemi}_vertex_areas_fsLR32k.shape.gii'


def has_network_map(subject, ref: str) -> bool:
    return network_file(subject, ref).exists() and meta_file(subject).exists()


def load_valid_mask(subject) -> np.ndarray:
    """(64,984,) bool: vertex is cortex (not medial wall) and survived step 03's variance check."""
    valid = np.zeros(2 * surfaces.N_VERTS_HEMI, dtype=bool)
    valid[surfaces.cortex_mask()] = np.load(meta_file(subject))['valid_mask']
    return valid


def load_network_map(subject, ref: str) -> np.ndarray:
    """
    (64,984,) int consensus network labels (04b, reference `ref`).
    0 = unassigned, medial wall, or dropped in step 03 (see load_valid_mask to tell apart).
    """
    labels = np.load(network_file(subject, ref))['network_labels']
    surf_map = np.zeros(2 * surfaces.N_VERTS_HEMI, dtype=int)
    surf_map[load_valid_mask(subject)] = labels
    return surf_map


@lru_cache(maxsize=None)
def _vertex_areas(sub: str) -> np.ndarray:
    return np.concatenate([nib.load(vertex_area_file(sub, h)).darrays[0].data for h in ('L', 'R')])


def load_vertex_areas(subject) -> np.ndarray:
    """(64,984,) float32 individual-anatomy vertex areas (mm²) on fsLR 32k (step 06)."""
    return _vertex_areas(subject_label(subject))


def get_groups() -> dict:
    """{'sub-XX': group} from the dataset config ({} if the dataset has no group file)."""
    try:
        return config.get_groups()
    except (AttributeError, FileNotFoundError):
        return {}
