# PFM pipeline — the version that produced the paper's individual network maps

Precision functional mapping after Gordon et al. (2017) in fsLR 32k. Steps 01 (denoise) to
06 (individual vertex areas), as run for the DD paper. Methods text:
`pfm_pattern_pipeline/projects/dnumrisk/PFM_methods_dnumrisk.md`.

**Source:** `mrenke/pfm_pattern_pipeline` @ `9cec5ed` (2026-05-30, "PFM - DAN patches"),
copied unchanged on 2026-11-12. That repo is still under construction (later changes:
config per dataset, new labelling rules, QC), so this frozen copy is what this paper cites.

**Why this commit:** the maps the paper uses date from 2026-04-27 (correlation matrices,
reference atlas), 2026-05-12 (vertex areas) and 2026-05-19 (consensus maps). The commit
before them (`d890f71`, 05-15) lacks the removal of pieces < 30 mm² that the methods
describe; `9cec5ed` adds it. The paper maps show no tiny pieces (checked for sub-01, 02,
45: only a few of 20–30 mm² remain, i.e. the filter was applied, with slightly different
vertex areas), so they were most likely made with this code before it was committed.

**Run** from this folder (scripts import the local `config.py`; paths for the VM are set
there):

```bash
python run_pipeline.py                     # steps 01–04b, all subjects 1–66
python run_pipeline.py --steps 03 04 04b   # only some steps
python 06_comp_indVertexArea.py            # individual vertex areas (cm² in the analyses)
```

**Outputs:** `/mnt_03/ds-dnumrisk/derivatives/pfm_fslr/sub-*/` (`cm/`, `networks/`, `anat/`).
The analyses read `networks/*_consensus_ref-ca19magjudgeDDnr_communities.npz`.

**Not in this copy:**
- **The reference atlas** (`pfm_fslr/atlases/ca19magjudgeDDnr_*`, 2026-04-27): the
  DNumRisk magjudge group-average map from the earlier fsaverage5 implementation, labelled
  against Cole-Anticevic (Ji et al. 2019) and resampled to fsLR 32k. Created outside these
  scripts (`make_ref_atlas.py` in later versions of `pfm_pattern_pipeline`).
- **Reference name:** here `caNets_DDnr`, renamed `ca19magjudgeDDnr` on 2026-10-28 (files on
  disk carry the new name; labels unchanged).
- **The Jaccard labelling variants** (Supp Note): later `04b_relabel.py` rules,
  `pfm_pattern_pipeline` @ `00ef9db` and `projects/dnumrisk/paperDD_labelling_sensitivity.py`.

Environment: neural (`numrefields`) plus Connectome Workbench (`wb_command`), FreeSurfer
`mris_convert`, Infomap, HCP `standard_mesh_atlases`.
