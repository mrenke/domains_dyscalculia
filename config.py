"""All paths in one place.

Every script reads its inputs and writes its outputs through the names defined here.
Set the environment variable DNUMRISK_ROOT to run on a machine where the dataset lives
elsewhere (e.g. the Mac copy under ~/data/ds-dnumrisk).
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# --- inputs -------------------------------------------------------------------------------
DNUMRISK_ROOT = Path(os.environ.get(
    'DNUMRISK_ROOT', '/mnt_AdaBD_largefiles/Data/SMILE_Data/DNumRisk/ds-dnumrisk'))

# subject -> group (0 = control, 1 = dyscalculia). The copy under /mnt_03/ds-dnumrisk is
# byte-identical (checked 2026-11-11); this one is the single source for the repo.
GROUP_FILE = DNUMRISK_ROOT / 'group_assignment.csv'

# raw BIDS dataset (magjudge events) plus the raw cognitive-test tables
BIDS_RAW = Path(os.environ.get('DNUMRISK_BIDS', '/mnt_03/ds-dnumrisk'))
PHENOTYPE_RAW = BIDS_RAW / 'derivatives' / 'phenotype'
COGNITIVE_FILES = {
    'iq': PHENOTYPE_RAW / 'iq-scores_ids2.csv',                             # me, kn
    'math': PHENOTYPE_RAW / 'math_skill&confidence&anxiety-means.csv',       # skill_score (DEMAT)
    'corsi': PHENOTYPE_RAW / 'visio-spatial-WM_CBTtask-params.csv',          # erfassungsspanne
    'panamath': BIDS_RAW / 'add_tables' / 'panamath_AllRunsSummary.csv',     # Weber fraction
}

COGMODELS_DIR = DNUMRISK_ROOT / 'derivatives' / 'cogmodels_magjudge'
# Main PMC-RDM fit: race diffusion model, group term on all 6 parameters (see CLAUDE.md).
PMC_RDM_TRACE = COGMODELS_DIR / 'model-rdm_max_cont_hn_trace.nc'
# Choice-only PMC (Supp Note 1, "Choice-only PMC"); group term on the two noise SDs.
PMC_CHOICE_TRACE = BIDS_RAW / 'derivatives' / 'cogmodels_magjudge' / 'model-choice_pm_hn_trace.nc'
# DDM, group term on 4 parameters: LOO / PPC comparison with the RDM (Supp Fig 4).
# Copied from sciencecluster:/shares/zne.uzh/gdehol/dyscalculic_ddm/ on 2026-11-12.
DDM_TRACE = COGMODELS_DIR / 'model-ddm_full_cont_hn_trace.nc'
# Probit model 2 (bambi): chose_n2 ~ x + x*n1*group + (x*n1|subject)
PROBIT_TRACE = COGMODELS_DIR / 'probit_model-2_trace.netcdf'   # copied from the Mac 2026-11-11

# PFM network maps (pipelines/pfm/) and what the analyses on them need (analysis/pfm_maps/)
PFM_ROOT = BIDS_RAW / 'derivatives' / 'pfm_fslr'            # sub-*/networks, cm, anat; atlases/
PFM_REF = 'ca19magjudgeDDnr'                                 # reference map used for labelling
NPC_MASK_DIR = BIDS_RAW / 'derivatives' / 'surface_masks'    # desc-NPC_<H>_space-fslr_den-32k_*.label.gii
NEUROMAPS_FSLR = Path(os.environ.get('NEUROMAPS_FSLR', '/home/ubuntu/neuromaps-data/atlases/fsLR'))

# nPRF derivatives (pipelines/nprf/)
NPRF_DIR = BIDS_RAW / 'derivatives' / 'encoding_model.denoise'       # R² maps, T1w + fsLR 32k
IPS_MASK_DIR = BIDS_RAW / 'derivatives' / 'ips_masks'                # native-T1w NPC masks
DECODING_R_FILE = DNUMRISK_ROOT / 'derivatives' / 'phenotype' / 'decoding_r.csv'  # nPRF decodability per subject (2024-08)
NPRF_EXCLUDE = [3]                                                   # sub-03: no nPRF fit (n = 65)

# --- outputs ------------------------------------------------------------------------------
# Fresh, versioned folder written only by this repo. Never write into the files directly
# under paper_materials/ (submitted version, old names).
OUTPUT_VERSION = 'v01'
OUTPUT_DIR = DNUMRISK_ROOT / 'paper_materials' / f'domains_dyscalculia_{OUTPUT_VERSION}'
NUMBERS_FILE = OUTPUT_DIR / 'numbers.json'

# one subfolder per result section
OUT_BEHAVIOUR = OUTPUT_DIR / 'behaviour'
OUT_NPRF = OUTPUT_DIR / 'nprf'
OUT_PFM = OUTPUT_DIR / 'pfm'
OUT_BRAIN_BEHAVIOUR = OUTPUT_DIR / 'brain_behaviour'

# --- interim inputs (to be replaced) ----------------------------------------------------------
# Fig 4's neural measures until the nPRF (Fig 2) and PFM (Fig 3) notebooks are ported and
# write their own per-subject files (PLAN.md §5a, decision 3). Provenance is unclear for some.
INTERIM_PHENOTYPE = DNUMRISK_ROOT / 'derivatives' / 'phenotype'
INTERIM_NEURAL_FILES = {
    'decoding_r': INTERIM_PHENOTYPE / 'decoding_r.csv',               # 2024-08, writer commented out
    'nprf_r2': INTERIM_PHENOTYPE / 'nPRF_R2area.csv',                 # writer not found; Mac name nPRF_r2area.csv
    'npc_networks': INTERIM_PHENOTYPE / 'netsPFM_indArea_NPC.csv',    # 2026-05-20, reference unclear
    'dan_patches': INTERIM_PHENOTYPE / 'netsPFM_DANpatches_refAtlas-ca19magjudgeDDnr.csv',  # nearest-centroid
}

# subject-level raw accuracy / RT and probit estimates, written by analysis/01_behaviour_raw_probit.py
RAW_PROBIT_SUBJECT = OUT_BEHAVIOUR / 'raw_probit_subject_measures.csv'
# subject-level PMC-RDM parameters, written by analysis/02_behaviour_pmc.py and read by
# every downstream script (Fig 4, Supp Figs 1-2, Supp Note 1) -- never numrisk's registry
PMC_RDM_SUBJECT_PARAMS = OUT_BEHAVIOUR / 'pmc_rdm_subject_params.csv'
# subject-level neural measures, written by 03 / 04 and read by Fig 4
NPRF_SUBJECT_MEASURES = OUT_NPRF / 'nprf_subject_measures.csv'
PFM_SUBJECT_MEASURES = OUT_PFM / 'pfm_subject_measures.csv'
# all subject-level task measures behind Supp Figs 1-2 (raw, probit, PMC-RDM, choice-only PMC)
TASK_SUBJECT_MEASURES = OUT_BEHAVIOUR / 'task_subject_measures.csv'
