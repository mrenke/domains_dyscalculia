"""Settings for the PFM-map helpers, taken from this repo's config.py.

Replaces the pipeline config (pfm_pattern_pipeline/pfm/config.py) the original modules read;
only what they use, for the reference of this paper (label set ca19).
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as _repo  # noqa: E402

# Cole-Anticevic network partition (Ji et al. 2019), label 0 = unassigned
CA19_NAMES = {0: 'Unassigned', 1: 'Visual1', 2: 'Visual2', 3: 'Somatomotor',
              4: 'Cingulo-Opercular', 5: 'Dorsal-attention', 6: 'Language',
              7: 'Frontoparietal', 8: 'Auditory', 9: 'Default', 10: 'Posterior-Multimodal',
              11: 'Ventral-Multimodal', 12: 'Orbito-Affective'}
# network colours as in hcp_utils.ca_network['rgba'] (labels 1-12); 0 = grey
CA19_RGBA = [(0.5, 0.5, 0.5, 1.0)] + [(0.0, 0.0, 1.0, 1.0), (0.392157, 0.0, 1.0, 1.0), (0.0, 1.0, 1.0, 1.0), (0.6, 0.0, 0.6, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.603922, 0.603922, 1.0), (1.0, 1.0, 0.0, 1.0), (0.976471, 0.239216, 0.984314, 1.0), (1.0, 0.0, 0.0, 1.0), (0.694118, 0.34902, 0.156863, 1.0), (1.0, 0.611765, 0.0, 1.0), (0.254902, 0.486275, 0.0, 1.0)]


def label_set(ref):
    if not ref.startswith('ca19'):
        raise ValueError(f'only ca19 references are set up here, got {ref!r}')
    return 'ca19'


class _NamesByRef(dict):
    def __missing__(self, ref):
        return CA19_NAMES if label_set(ref) == 'ca19' else None


def atlas_path(ref):
    return _repo.PFM_ROOT / 'atlases' / f'{ref.split("_match-")[0]}_space-fsLR_den-32k_cortex.npz'


def get_groups():
    """{'sub-XX': group} (1 = dyscalculia, 0 = control) from config.GROUP_FILE."""
    g = pd.read_csv(_repo.GROUP_FILE)
    return {f'sub-{int(s):02d}': int(v) for s, v in zip(g['subject'], g['group'])}


config = SimpleNamespace(
    OUTPUT_ROOT=_repo.PFM_ROOT, SESSION='ses-1', NEUROMAPS_FSLR=_repo.NEUROMAPS_FSLR,
    ROI_DIR=_repo.NPC_MASK_DIR, ATLAS_NETWORK_NAMES=_NamesByRef(), GROUP_NAMES={0: 'TD', 1: 'DD'},
    label_set=label_set, atlas_path=atlas_path, get_groups=get_groups)


def ca19_cmap(unassigned=None):
    """ListedColormap of the ca19 networks (index = label); optional colour for label 0."""
    from matplotlib.colors import ListedColormap, to_rgba
    colors = list(CA19_RGBA)
    if unassigned is not None:
        colors[0] = to_rgba(unassigned)
    return ListedColormap(colors)
