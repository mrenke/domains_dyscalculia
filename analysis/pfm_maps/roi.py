"""
Network composition inside a template-space ROI (e.g. the parietal NPC mask): how much
of the ROI each network covers per subject (vertex count or surface area).
"""
import numpy as np
import pandas as pd

from ._settings import config

from . import data, surfaces
from .surfaces import N_VERTS_HEMI

METHODS = ('vertex_count', 'template_area', 'individual_area')


def network_sizes(surf_map: np.ndarray, roi_mask: np.ndarray | None = None,
                  weights: np.ndarray | None = None, valid: np.ndarray | None = None) -> dict:
    """
    {label: size} over the vertices in roi_mask (and valid, if given) of a full (64,984,)
    map; size = vertex count, or sum of `weights` (e.g. mm² per vertex).
    """
    keep = np.ones(len(surf_map), dtype=bool) if valid is None else valid.copy()
    if roi_mask is not None:
        keep &= roi_mask
    labels = surf_map[keep]
    w = np.ones(len(labels)) if weights is None else weights[keep]
    return {lbl: w[labels == lbl].sum() for lbl in np.unique(labels)}


def network_sizes_for_subject(subject, ref: str, roi_mask: np.ndarray | None = None,
                              method: str = 'individual_area') -> dict | None:
    """
    {label: size} for one subject's consensus map (04b, `ref`) inside roi_mask (64,984,);
    None if the subject's files are missing. Only vertices that entered the CM count
    (medial wall and step-03 dropouts excluded), so label 0 = unassigned only.
    method: 'vertex_count' | 'template_area' (mm²) | 'individual_area' (mm², step 06).
    """
    if not data.has_network_map(subject, ref):
        return None
    if method == 'individual_area' and not data.vertex_area_file(subject, 'L').exists():
        return None
    weights = {'vertex_count':    lambda: None,
               'template_area':   surfaces.template_vertex_areas,
               'individual_area': lambda: data.load_vertex_areas(subject)}[method]()
    return network_sizes(data.load_network_map(subject, ref), roi_mask, weights,
                         valid=data.load_valid_mask(subject))


def to_dataframe(results: dict, ref: str, method: str, groups: dict | None = None) -> pd.DataFrame:
    """
    {subject: {label: size}} → long DataFrame (subject, group, network_id, network, size,
    method); unassigned (0) dropped, areas converted mm² → cm². groups: {'sub-XX': group},
    default data.get_groups().
    """
    groups = data.get_groups() if groups is None else groups
    names = config.ATLAS_NETWORK_NAMES[ref]
    div = 1 if method == 'vertex_count' else 100   # mm² → cm²
    rows = []
    for subject, sizes in results.items():
        sub = data.subject_label(subject)
        for lbl, size in sizes.items():
            if lbl == 0:
                continue
            rows.append({
                'subject':    sub,
                'group':      groups.get(sub, np.nan),
                'network_id': lbl,
                'network':    names.get(lbl, f'Net-{lbl}'),
                'size':       size / div,
                'method':     method,
            })
    return pd.DataFrame(rows, columns=['subject', 'group', 'network_id', 'network', 'size', 'method'])


def roi_network_table(subjects, ref: str, roi_mask: np.ndarray,
                      method: str = 'individual_area', groups: dict | None = None) -> pd.DataFrame:
    """network_sizes_for_subject for all subjects → to_dataframe (subjects with missing files skipped)."""
    results = {}
    for s in subjects:
        r = network_sizes_for_subject(s, ref, roi_mask, method)
        if r is not None:
            results[s] = r
    return to_dataframe(results, ref, method, groups)


def npc_masked_network_map(subject, ref: str, roi_mask: np.ndarray | None = None):
    """(L, R) network-label maps (32,492,) each, zeroed outside roi_mask (default NPC)."""
    roi_mask = surfaces.get_NPC_mask() if roi_mask is None else roi_mask
    surf_map = data.load_network_map(subject, ref)
    surf_map[~roi_mask] = 0
    return surf_map[:N_VERTS_HEMI], surf_map[N_VERTS_HEMI:]
