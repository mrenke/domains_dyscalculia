"""
Spatially contiguous patches of a network (connected components on the fsLR 32k mesh),
named reference patches from a group atlas, and matching of subject patches to them.

Typical use (DAN patches):
    ref_df, pmap = reference_patches('ca19magjudgeDDnr')           # DAN; specks < 10 vertices dropped
    sub_df       = pd.concat([subject_patches(s, 'ca19magjudgeDDnr') for s in subjects], ignore_index=True)
    matched      = match_patches(sub_df, ref_df)                     # territory rule (default)
    sizes        = patch_sizes(matched, top_reference_patches(ref_df, n_per_hemi=4))

Assignment variants (see analysis/README.md, section 2):
    'territory'  (default) whole subject patch → reference territory holding most of it
    'centroid'   whole subject patch → reference patch with the nearest centroid (DD paper)
    split        no patches: each DAN vertex → the territory it lies in (split_patch_sizes)
Territories (reference_territories): every vertex → geodesically nearest reference patch;
built automatically from ref_df (cached) unless passed explicitly.
DD paper exactly: reference_patches(ref, min_verts=0) + match_patches(..., method='centroid').
"""
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial.distance import cdist

from ._settings import config

from . import data, surfaces
from .surfaces import HEMIS, N_VERTS_HEMI, hemi_slice

DAN_NAMES = ('Dorsal-attention', 'DorsAttn')   # ca19 / gordon17


def network_label(ref: str, names=DAN_NAMES) -> int:
    """Integer label of a network in reference `ref`'s label set, by (any of) its names."""
    names = (names,) if isinstance(names, str) else names
    for lbl, name in config.ATLAS_NETWORK_NAMES[ref].items():
        if name in names:
            return lbl
    raise KeyError(f'None of {names} in the {config.label_set(ref)} label set')


def connected_patches(hemi_map: np.ndarray, adj, target_label: int) -> list:
    """Vertex-index arrays of the connected components of `target_label` in one
    hemisphere's map, in scipy's component order (not sorted)."""
    net_verts = np.where(hemi_map == target_label)[0]
    sub_adj = adj[net_verts][:, net_verts]
    n_comp, comp_labels = connected_components(sub_adj, directed=False)
    return [net_verts[comp_labels == c] for c in range(n_comp)]


def get_surface_patches(hemi_map: np.ndarray, adj, target_label: int) -> list:
    """As connected_patches, sorted largest first."""
    return sorted(connected_patches(hemi_map, adj, target_label), key=len, reverse=True)


def network_patches(surf_map: np.ndarray, target_label: int, areas: np.ndarray | None = None,
                    surface: str = 'midthickness') -> pd.DataFrame:
    """
    One row per patch of `target_label` in a full (64,984,) map: hemi, patch (index within
    hemi, component order), n_verts, area_cm2 (sum of `areas` in mm² / 100; NaN if no
    areas given), centroid (mean template-`surface` coordinate), verts (indices in the hemi).
    """
    rows = []
    for hemi in HEMIS:
        adj, coords = surfaces.template_adj_and_coords(hemi, surface)
        sl = hemi_slice(hemi)
        area_hemi = areas[sl] if areas is not None else None
        for c, verts in enumerate(connected_patches(surf_map[sl], adj, target_label)):
            rows.append({
                'hemi':     hemi,
                'patch':    c,
                'n_verts':  len(verts),
                'area_cm2': area_hemi[verts].sum() / 100 if area_hemi is not None else np.nan,
                'centroid': coords[verts].mean(axis=0),
                'verts':    verts,
            })
    return pd.DataFrame(rows, columns=['hemi', 'patch', 'n_verts', 'area_cm2', 'centroid', 'verts'])


def subject_patches(subject, ref: str, label: int | None = None, area: str = 'individual') -> pd.DataFrame:
    """
    Patches of network `label` (default: DAN) in a subject's consensus map (04b, `ref`).
    area: 'individual' (step-06 anatomy), 'template' (fsLR group-average) or None.
    """
    label = network_label(ref) if label is None else label
    areas = {'individual': lambda: data.load_vertex_areas(subject),
             'template':   surfaces.template_vertex_areas,
             None:         lambda: None}[area]()
    df = network_patches(data.load_network_map(subject, ref), label, areas)
    df.insert(0, 'subject', data.subject_label(subject))
    return df


def get_dan_patches(subject, ref: str) -> pd.DataFrame:
    """DAN patches of one subject, individual-anatomy area (DD paper, Fig. 2 D/E)."""
    return subject_patches(subject, ref, network_label(ref), area='individual')


def reference_patches(ref: str, label: int | None = None, atlas_labels: np.ndarray | None = None,
                      min_verts: int = 10):
    """
    Named patches of network `label` (default: DAN) in a group reference atlas.

    Each patch is named <hemi>_<lobe> by its centroid (surfaces.centroid_to_lobe); within
    a (hemi, lobe) the largest gets the plain name, smaller ones -2, -3, …
    Returns (ref_df, patch_map): ref_df has ref_patch, hemi, n_verts, centroid, lobe,
    patch_num; patch_map (64,984,) holds patch_num per vertex (0 = not in a patch), also
    kept as ref_df.attrs['patch_map'] (survives row subsets) for the territory rule.
    min_verts: patches with fewer vertices are dropped *before* naming and matching
    (patch_num keeps counting all components). Tiny specks otherwise compete in matching
    and swallow subject area (DNumRisk: 2–3-vertex frontal specks). The DD paper kept all
    for matching (min_verts=0) and used ≥ 10 only for display.
    """
    label = network_label(ref) if label is None else label
    if atlas_labels is None:
        atlas_labels = np.load(config.atlas_path(ref))['labels']      # (64,984,)
    df = network_patches(atlas_labels, label)
    # patch numbers 1.. across both hemispheres, L first
    df['patch_num'] = np.arange(1, len(df) + 1)
    df['lobe'] = [surfaces.centroid_to_lobe(c) for c in df['centroid']]
    df = df[df['n_verts'] >= min_verts].reset_index(drop=True)

    patch_map = np.zeros_like(atlas_labels)
    for hemi, verts, num in zip(df['hemi'], df['verts'], df['patch_num']):
        patch_map[verts + (0 if hemi == 'L' else N_VERTS_HEMI)] = num

    names = [None] * len(df)
    groups = defaultdict(list)
    for i, (hemi, lobe) in enumerate(zip(df['hemi'], df['lobe'])):
        groups[(hemi, lobe)].append(i)
    for (hemi, lobe), idx in groups.items():
        for rank, i in enumerate(sorted(idx, key=lambda i: df['n_verts'].iat[i], reverse=True)):
            names[i] = f'{hemi}_{lobe}' if rank == 0 else f'{hemi}_{lobe}-{rank + 1}'
    df.insert(0, 'ref_patch', names)
    df = df.drop(columns=['patch', 'area_cm2', 'verts'])
    df.attrs['patch_map'] = patch_map
    return df, patch_map


def top_reference_patches(ref_df: pd.DataFrame, n_per_hemi: int = 4) -> list:
    """Names of the n_per_hemi largest reference patches per hemisphere (L first)."""
    return [name for hemi in HEMIS
            for name in ref_df[ref_df['hemi'] == hemi]
            .sort_values('n_verts', ascending=False, kind='stable')['ref_patch'][:n_per_hemi]]


def reference_territories(patch_map: np.ndarray, surface: str = 'midthickness') -> np.ndarray:
    """
    (64,984,) patch_num of the reference patch nearest to each vertex, by geodesic distance
    along the template mesh (multi-source Dijkstra, edge length weights), per hemisphere —
    i.e. a surface Voronoi partition seeded by the reference patches (patch vertices are
    their own territory). Paths may cross the medial wall (part of the template mesh).
    """
    out = np.zeros_like(patch_map)
    for hemi in HEMIS:
        adj, coords = surfaces.template_adj_and_coords(hemi, surface)
        a = adj.tocoo()
        graph = csr_matrix((np.linalg.norm(coords[a.row] - coords[a.col], axis=1), (a.row, a.col)),
                           shape=adj.shape)
        pm = patch_map[hemi_slice(hemi)]
        seeds = np.flatnonzero(pm)
        if len(seeds) == 0:
            continue
        _, _, sources = dijkstra(graph, directed=False, indices=seeds, min_only=True,
                                 return_predecessors=True)
        out[hemi_slice(hemi)] = np.where(sources >= 0, pm[np.maximum(sources, 0)], 0)
    return out


_TERRITORY_CACHE = {}


def territories_for(ref_df: pd.DataFrame) -> np.ndarray:
    """reference_territories of exactly the patches in ref_df (e.g. after dropping some),
    from ref_df.attrs['patch_map'] (set by reference_patches); cached."""
    pm = ref_df.attrs.get('patch_map')
    if pm is None:
        raise ValueError('ref_df has no attrs["patch_map"] (not from reference_patches) — '
                         'pass territories=reference_territories(patch_map)')
    nums = tuple(sorted(int(n) for n in ref_df['patch_num']))
    key = (hash(pm.tobytes()), nums)
    if key not in _TERRITORY_CACHE:
        _TERRITORY_CACHE[key] = reference_territories(np.where(np.isin(pm, nums), pm, 0))
    return _TERRITORY_CACHE[key]


def match_patches(sub_df: pd.DataFrame, ref_df: pd.DataFrame, method: str = 'territory',
                  territories: np.ndarray | None = None) -> pd.DataFrame:
    """
    Assign each subject patch (whole) to one reference patch, same hemisphere.
    method 'territory' (default): the reference territory holding most of the patch's
    vertices; adds `share` = that fraction (< 1: the patch spans several territories).
    Territories default to territories_for(ref_df). 'centroid': nearest centroid (DD paper;
    a patch can go to a far-off or tiny reference patch, see analysis/README.md).
    Adds ref_patch and dist_mm (centroid distance to the chosen reference patch; large =
    no counterpart in the atlas). Several subject patches can map to one reference
    patch — patch_sizes sums them.
    """
    if method == 'territory':
        territories = territories_for(ref_df) if territories is None else territories
        return _match_by_territory(sub_df, ref_df, territories)
    if method != 'centroid':
        raise ValueError(f"method must be 'centroid' or 'territory', got {method!r}")
    out = sub_df.copy()
    ref_patch = np.full(len(out), None, dtype=object)
    dist = np.full(len(out), np.nan)
    hemis = out['hemi'].to_numpy()
    centroids = out['centroid'].to_numpy()
    for hemi in HEMIS:
        cand = ref_df[ref_df['hemi'] == hemi]
        rows = np.flatnonzero(hemis == hemi)    # positional: works with any (duplicate) index
        if len(rows) == 0:
            continue
        d = cdist(np.stack(centroids[rows]), np.stack(cand['centroid']))
        ref_patch[rows] = cand['ref_patch'].to_numpy()[d.argmin(axis=1)]
        dist[rows] = d.min(axis=1)
    out['ref_patch'], out['dist_mm'] = ref_patch, dist
    return out


def _match_by_territory(sub_df, ref_df, territories):
    num2name = dict(zip(ref_df['patch_num'], ref_df['ref_patch']))
    name2centroid = dict(zip(ref_df['ref_patch'], ref_df['centroid']))
    names, shares, dists = [], [], []
    for hemi, verts, centroid in zip(sub_df['hemi'], sub_df['verts'], sub_df['centroid']):
        terr = territories[hemi_slice(hemi)][verts]
        nums, counts = np.unique(terr[np.isin(terr, list(num2name))], return_counts=True)
        if len(nums) == 0:                       # no reference patch in this hemisphere
            names.append(None); shares.append(np.nan); dists.append(np.nan)
            continue
        best = num2name[nums[counts.argmax()]]
        names.append(best)
        shares.append(counts.max() / len(verts))
        dists.append(float(np.linalg.norm(centroid - name2centroid[best])))
    out = sub_df.copy()
    out['ref_patch'], out['dist_mm'], out['share'] = names, dists, shares
    return out


def split_patch_sizes(subjects, ref: str, ref_df: pd.DataFrame, territories: np.ndarray | None = None,
                      ref_patches: list | None = None, label: int | None = None,
                      area: str = 'individual') -> pd.DataFrame:
    """
    Wide table subject × reference patch: area (cm²) of the subject's network inside each
    reference territory — every network vertex is credited to the territory it lies in;
    patches/connectivity play no role. 0 = no network vertex in that territory (not NaN).
    area: 'individual' | 'template' | None (vertex count).
    """
    label = network_label(ref) if label is None else label
    territories = territories_for(ref_df) if territories is None else territories
    num2name = dict(zip(ref_df['patch_num'], ref_df['ref_patch']))
    rows = {}
    for s in subjects:
        net = data.load_network_map(s, ref) == label
        w = {'individual': lambda: data.load_vertex_areas(s) / 100,
             'template':   lambda: surfaces.template_vertex_areas() / 100,
             None:         lambda: np.ones(len(net))}[area]()
        sums = pd.Series(w[net]).groupby(territories[net]).sum()
        rows[data.subject_label(s)] = {num2name[n]: v for n, v in sums.items() if n in num2name}
    wide = pd.DataFrame.from_dict(rows, orient='index').fillna(0.0)
    wide = wide.reindex(columns=ref_patches if ref_patches is not None else list(ref_df['ref_patch']),
                        fill_value=0.0)
    wide.index.name = 'subject'
    return wide


def patch_sizes(matched: pd.DataFrame, ref_patches: list | None = None,
                value: str = 'area_cm2') -> pd.DataFrame:
    """
    Wide table subject × reference patch: summed `value` (area_cm2 or n_verts) of all
    subject patches matched to it. NaN = subject has no patch there (kept NaN, not 0,
    as in the DD paper → per-patch n differs).
    """
    df = matched if ref_patches is None else matched[matched['ref_patch'].isin(ref_patches)]
    wide = df.groupby(['subject', 'ref_patch'])[value].sum().unstack('ref_patch')
    if ref_patches is not None:
        wide = wide.reindex(columns=ref_patches)
    wide.columns.name = None
    return wide


def subject_patch_map(subject, ref: str, ref_df: pd.DataFrame, label: int | None = None,
                      method: str = 'territory', territories: np.ndarray | None = None) -> np.ndarray:
    """(64,984,) map: per vertex of the subject's network patches, the patch_num of the
    reference patch it was matched to (match_patches, `method`); 0 elsewhere. Same coding
    as reference_patches' patch_map → plotting.patch_color_map works on both.
    For the split variant use np.where(network_mask, territories, 0) instead."""
    matched = match_patches(subject_patches(subject, ref, label, area=None), ref_df, method, territories)
    num = dict(zip(ref_df['ref_patch'], ref_df['patch_num']))
    out = np.zeros(2 * N_VERTS_HEMI, dtype=int)
    for hemi, verts, name in zip(matched['hemi'], matched['verts'], matched['ref_patch']):
        out[verts + (0 if hemi == 'L' else N_VERTS_HEMI)] = num[name]
    return out


def subject_dan_map(subject, ref: str):
    """(L, R) maps (32,492,) each with the DAN label where the subject has DAN, else 0
    — whole DAN extent (not ROI-restricted, not split into patches); for plotting."""
    label = network_label(ref)
    surf_map = data.load_network_map(subject, ref)
    dan_only = np.where(surf_map == label, label, 0)
    return dan_only[:N_VERTS_HEMI], dan_only[N_VERTS_HEMI:]
