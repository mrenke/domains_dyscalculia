"""All paths in one place.

Every analysis script reads its inputs from, and writes its outputs to, one dataset root
(DNUMRISK_ROOT: the ds-dnumrisk folder on the AdaBD share). On another machine set the
environment variable DNUMRISK_ROOT to where that folder is mounted, e.g.
    export DNUMRISK_ROOT=/Volumes/G_ADABD_Largefiles$/Data/SMILE_Data/DNumRisk/ds-dnumrisk
The pipelines (pipelines/) keep their own paths; they ran on the cloud VM.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# --- inputs -------------------------------------------------------------------------------
DNUMRISK_ROOT = Path(os.environ.get(
    'DNUMRISK_ROOT', '/mnt_AdaBD_largefiles/Data/SMILE_Data/DNumRisk/ds-dnumrisk'))

# subject -> group (0 = control, 1 = dyscalculia)
GROUP_FILE = DNUMRISK_ROOT / 'group_assignment.csv'

# BIDS events (sub-*/ses-1/func/*magjudge*_events.tsv) and the cognitive-test tables
BIDS_RAW = DNUMRISK_ROOT
PHENOTYPE_RAW = DNUMRISK_ROOT / 'derivatives' / 'phenotype'
COGNITIVE_FILES = {
    'iq': PHENOTYPE_RAW / 'iq-scores_ids2.csv',                             # me, kn
    'math': PHENOTYPE_RAW / 'math_skill-confidence-anxiety-means.csv',       # skill_score (DEMAT)
    'corsi': PHENOTYPE_RAW / 'visio-spatial-WM_CBTtask-params.csv',          # erfassungsspanne
    'panamath': BIDS_RAW / 'add_tables' / 'panamath_AllRunsSummary.csv',     # Weber fraction
}
# BIDS participants file (participant_id, age, sex, group) and phenotype/ (test scores, one
# TSV per instrument). Read by 06; the other scripts still read COGNITIVE_FILES (same values).
PARTICIPANTS_FILE = BIDS_RAW / 'participants.tsv'
PHENOTYPE_BIDS = {name: BIDS_RAW / 'phenotype' / f'{name}.tsv'
                  for name in ['ids2', 'demat', 'math_attitudes', 'corsi', 'panamath']}

COGMODELS_DIR = DNUMRISK_ROOT / 'derivatives' / 'cogmodels_magjudge'
# Main PMC-RDM fit: race diffusion model, group term on all 6 parameters (see CLAUDE.md).
PMC_RDM_TRACE = COGMODELS_DIR / 'model-rdm_max_cont_hn_trace.nc'
# Choice-only PMC (Supp Note 1, "Choice-only PMC"); group term on the two noise SDs.
PMC_CHOICE_TRACE = COGMODELS_DIR / 'model-choice_pm_hn_trace.nc'
# DDM, group term on 4 parameters: LOO / PPC comparison with the RDM (Supp Fig 4).
# Copied from sciencecluster:/shares/zne.uzh/gdehol/dyscalculic_ddm/ on 2026-11-12.
DDM_TRACE = COGMODELS_DIR / 'model-ddm_full_cont_hn_trace.nc'
# Probit model 2 (bambi): chose_n2 ~ x + x*n1*group + (x*n1|subject)
PROBIT_TRACE = COGMODELS_DIR / 'probit_model-2_trace.netcdf'   # copied from the Mac 2026-11-11

# PFM network maps (pipelines/pfm/) and what the analyses on them need (analysis/pfm_maps/)
PFM_ROOT = DNUMRISK_ROOT / 'derivatives' / 'pfm_fslr'       # sub-*/networks, cm (meta), anat; atlases/
PFM_REF = 'ca19magjudgeDDnr'                                 # reference map used for labelling
PFM_QC_NSI = PFM_ROOT / 'qc_nsi' / 'qc_nsi_summary.csv'     # PFM-NSI data quality per subject (pipelines/pfm step 09)
NPC_MASK_DIR = DNUMRISK_ROOT / 'derivatives' / 'surface_masks'   # desc-NPC_<H>_space-fslr_den-32k_*.label.gii
# fsLR templates of neuromaps (neuromaps.datasets.fetch_atlas('fsLR', '32k') downloads them)
NEUROMAPS_FSLR = Path(os.environ.get('NEUROMAPS_FSLR', Path.home() / 'neuromaps-data' / 'atlases' / 'fsLR'))

# nPRF derivatives (pipelines/nprf/)
NPRF_DIR = DNUMRISK_ROOT / 'derivatives' / 'encoding_model.denoise'  # R² maps, T1w + fsLR 32k
IPS_MASK_DIR = DNUMRISK_ROOT / 'derivatives' / 'ips_masks'           # native-T1w NPC masks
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
OUT_NPRF_PFM = OUTPUT_DIR / 'nprf_pfm'
OUT_BRAIN_BEHAVIOUR = OUTPUT_DIR / 'brain_behaviour'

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
